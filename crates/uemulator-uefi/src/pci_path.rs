//! The host's PCI path to a passed-through device: the bridges from its root bus down to it,
//! which the library recreates for the guest (`uemulator::PassthroughLocation`). Found by
//! config reads alone, so the hardware-independent part runs under `cargo test`.

use alloc::vec::Vec;
use uemulator::{PassthroughBridge, PassthroughBridgeKind, PassthroughLocation};

const CFG_VENDOR_ID: u16 = 0x00;
const CFG_STATUS: u16 = 0x06;
const CFG_HEADER_TYPE: u16 = 0x0e;
const CFG_BUS_NUMBERS: u16 = 0x18;
const CFG_CAPABILITIES_POINTER: u16 = 0x34;
const STATUS_CAPABILITIES_LIST: u32 = 1 << 4;
const HEADER_TYPE_MASK: u32 = 0x7f;
const HEADER_TYPE_BRIDGE: u32 = 0x01;
const HEADER_MULTI_FUNCTION: u32 = 0x80;
const NO_DEVICE: u32 = 0xffff;
const CAP_ID_PCI_EXPRESS: u32 = 0x10;
const CAPABILITY_LIST_START: u16 = 0x40;
const CONFIG_SPACE_END: u16 = 0x100;
/// A capability list longer than this loops.
const MAX_CAPABILITIES: usize = 48;
/// PCI Express capability: device/port type in bits 7:4 of the capabilities register (+2), link
/// capabilities at +0x0c and link status at +0x12 (PCIe 6.0 7.5.3).
const PCIE_CAPABILITIES_REGISTER: u16 = 2;
const PCIE_PORT_TYPE_SHIFT: u32 = 4;
const PCIE_PORT_TYPE_MASK: u32 = 0xf;
const PCIE_ROOT_PORT: u32 = 0x4;
const PCIE_SWITCH_UPSTREAM: u32 = 0x5;
const PCIE_SWITCH_DOWNSTREAM: u32 = 0x6;
const PCIE_LINK_CAPABILITIES: u16 = 0x0c;
const PCIE_LINK_STATUS: u16 = 0x12;
const DEVICES_PER_BUS: u8 = 32;
const FUNCTIONS_PER_DEVICE: u8 = 8;
/// A path deeper than this is a loop in broken bus numbers (PCIe allows at most 255 buses).
const MAX_DEPTH: usize = 32;

/// The size of a memory BAR from what its register (`low`) and, for a 64-bit BAR, the next one
/// (`high`) read back after all ones were written: `None` for an unimplemented BAR. A 64-bit BAR
/// of 4 GiB or more (a GPU's framebuffer) has no size bits in `low` at all, only its flags, so
/// the two halves are one mask.
pub fn memory_bar_size(low: u32, high: Option<u32>) -> Option<u64> {
    const FLAG_BITS: u32 = 0xf;
    let low_size_bits = low & !FLAG_BITS;
    let implemented = match high {
        // A 32-bit BAR is all in `low`.
        None => low_size_bits != 0,
        // Only both halves zero is empty: a 4 GiB BAR has no size bits in `low`, and with
        // `high` all ones its mask is the very one an empty 32-bit BAR would make.
        Some(high) => low_size_bits != 0 || high != 0,
    };
    let mask = low_size_bits as u64 | (high.unwrap_or(u32::MAX) as u64) << 32;
    // A mask that is not all ones down to some bit gives a size that is no power of two, which
    // the library refuses with the BAR's number.
    implemented.then_some((!mask).wrapping_add(1))
}

/// Reads `size` bytes at `offset` of `bus`:`device`.`function`'s config space in the device's
/// segment, all ones for an absent function or a bus the segment has no ECAM for.
pub trait ConfigReader {
    fn read(&self, bus: u8, device: u8, function: u8, offset: u16, size: u8) -> u32;
}

fn pcie_capability(reader: &impl ConfigReader, bus: u8, device: u8, function: u8) -> Option<u16> {
    let read = |offset, size| reader.read(bus, device, function, offset, size);
    if read(CFG_STATUS, 2) & STATUS_CAPABILITIES_LIST == 0 {
        return None;
    }
    let mut at = (read(CFG_CAPABILITIES_POINTER, 1) & !0b11) as u16;
    for _ in 0..MAX_CAPABILITIES {
        if !(CAPABILITY_LIST_START..CONFIG_SPACE_END).contains(&at) {
            return None;
        }
        let header = read(at, 2);
        if header & 0xff == CAP_ID_PCI_EXPRESS {
            return Some(at);
        }
        at = ((header >> 8) & !0b11) as u16;
    }
    None
}

/// The bridge whose secondary bus is `bus`, searched on the segment's buses `buses`.
fn bridge_above(
    reader: &impl ConfigReader,
    buses: core::ops::RangeInclusive<u8>,
    bus: u8,
) -> Option<PassthroughBridge> {
    for parent in buses {
        // A bridge sits on a lower-numbered bus than the one it opens (depth-first numbering).
        if parent >= bus {
            break;
        }
        for device in 0..DEVICES_PER_BUS {
            for function in 0..FUNCTIONS_PER_DEVICE {
                let read = |offset, size| reader.read(parent, device, function, offset, size);
                if read(CFG_VENDOR_ID, 2) == NO_DEVICE {
                    if function == 0 {
                        break;
                    }
                    continue;
                }
                let header_type = read(CFG_HEADER_TYPE, 1);
                if header_type & HEADER_TYPE_MASK == HEADER_TYPE_BRIDGE {
                    let numbers = read(CFG_BUS_NUMBERS, 4).to_le_bytes();
                    if numbers[1] == bus {
                        return Some(describe_bridge(reader, parent, device, function, numbers));
                    }
                }
                if function == 0 && header_type & HEADER_MULTI_FUNCTION == 0 {
                    break;
                }
            }
        }
    }
    None
}

fn describe_bridge(
    reader: &impl ConfigReader,
    bus: u8,
    device: u8,
    function: u8,
    numbers: [u8; 4],
) -> PassthroughBridge {
    let pcie = pcie_capability(reader, bus, device, function);
    let read = |offset, size| reader.read(bus, device, function, offset, size);
    let kind = match pcie.map(|at| {
        read(at + PCIE_CAPABILITIES_REGISTER, 2) >> PCIE_PORT_TYPE_SHIFT & PCIE_PORT_TYPE_MASK
    }) {
        Some(PCIE_ROOT_PORT) => PassthroughBridgeKind::RootPort,
        Some(PCIE_SWITCH_UPSTREAM) => PassthroughBridgeKind::SwitchUpstreamPort,
        Some(PCIE_SWITCH_DOWNSTREAM) => PassthroughBridgeKind::SwitchDownstreamPort,
        // PCIe-to-PCI bridges and anything else with a bus behind it.
        _ => PassthroughBridgeKind::PciBridge,
    };
    let (link_capabilities, link_status) = match (kind, pcie) {
        (PassthroughBridgeKind::PciBridge, _) | (_, None) => (0, 0),
        (_, Some(at)) => (
            read(at + PCIE_LINK_CAPABILITIES, 4),
            read(at + PCIE_LINK_STATUS, 2) as u16,
        ),
    };
    PassthroughBridge {
        bus,
        device,
        function,
        secondary_bus: numbers[1],
        subordinate_bus: numbers[2],
        kind,
        link_capabilities,
        link_status,
    }
}

/// The path from the segment's root bus to `bus`:`device`.`function`, whose ECAM covers buses
/// `buses`. A device on a root bus has no bridges.
pub fn host_location(
    reader: &impl ConfigReader,
    buses: core::ops::RangeInclusive<u8>,
    bus: u8,
    device: u8,
    function: u8,
) -> PassthroughLocation {
    let mut bridges = Vec::new();
    let mut below = bus;
    while bridges.len() < MAX_DEPTH {
        let Some(bridge) = bridge_above(reader, buses.clone(), below) else {
            break;
        };
        below = bridge.bus;
        bridges.push(bridge);
    }
    bridges.reverse();
    PassthroughLocation {
        bus,
        device,
        function,
        bridges,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::BTreeMap;
    use alloc::vec;

    /// Config spaces by (bus, device, function), 256 bytes each.
    #[derive(Default)]
    struct FakeSegment(BTreeMap<(u8, u8, u8), [u8; 256]>);

    impl FakeSegment {
        fn function(
            &mut self,
            bus: u8,
            device: u8,
            function: u8,
            header_type: u8,
        ) -> &mut [u8; 256] {
            let config = self.0.entry((bus, device, function)).or_insert([0; 256]);
            config[0..4].copy_from_slice(&0x1234_1022u32.to_le_bytes());
            config[CFG_HEADER_TYPE as usize] = header_type;
            config
        }

        fn bridge(&mut self, at: (u8, u8, u8), secondary: u8, subordinate: u8, port: Option<u8>) {
            let config = self.function(at.0, at.1, at.2, HEADER_TYPE_BRIDGE as u8);
            config[0x19] = secondary;
            config[0x1a] = subordinate;
            if let Some(port) = port {
                config[CFG_STATUS as usize] = STATUS_CAPABILITIES_LIST as u8;
                config[CFG_CAPABILITIES_POINTER as usize] = 0x50;
                // A power management capability first, then PCI Express.
                config[0x50] = 0x01;
                config[0x51] = 0x60;
                config[0x60] = CAP_ID_PCI_EXPRESS as u8;
                config[0x62] = port << PCIE_PORT_TYPE_SHIFT | 2;
                config[0x6c..0x70].copy_from_slice(&0x0100_0c44u32.to_le_bytes());
                config[0x72..0x74].copy_from_slice(&0x1044u16.to_le_bytes());
            }
        }
    }

    impl ConfigReader for FakeSegment {
        fn read(&self, bus: u8, device: u8, function: u8, offset: u16, size: u8) -> u32 {
            let Some(config) = self.0.get(&(bus, device, function)) else {
                return u32::MAX >> (32 - 8 * size as u32);
            };
            let mut bytes = [0u8; 4];
            let at = offset as usize;
            bytes[..size as usize].copy_from_slice(&config[at..at + size as usize]);
            u32::from_le_bytes(bytes)
        }
    }

    #[test]
    fn a_device_behind_a_switch_has_the_root_port_and_both_switch_ports_above_it() {
        let mut segment = FakeSegment::default();
        // AMD's layout: a dummy host bridge at 00:01.0, root ports at 00:01.1 and 00:01.2.
        segment.function(0, 0, 0, 0);
        segment.function(0, 1, 0, HEADER_MULTI_FUNCTION as u8);
        segment.bridge((0, 1, 1), 1, 1, Some(PCIE_ROOT_PORT as u8));
        segment.bridge((0, 1, 2), 2, 5, Some(PCIE_ROOT_PORT as u8));
        segment.bridge((2, 0, 0), 3, 5, Some(PCIE_SWITCH_UPSTREAM as u8));
        segment.bridge((3, 0, 0), 4, 4, Some(PCIE_SWITCH_DOWNSTREAM as u8));
        segment.bridge((3, 1, 0), 5, 5, Some(PCIE_SWITCH_DOWNSTREAM as u8));
        segment.function(5, 0, 0, 0);
        let location = host_location(&segment, 0..=255, 5, 0, 0);
        assert_eq!(
            (location.bus, location.device, location.function),
            (5, 0, 0)
        );
        let path: Vec<_> = location
            .bridges
            .iter()
            .map(|bridge| (bridge.bus, bridge.device, bridge.function, bridge.kind))
            .collect();
        assert_eq!(
            path,
            vec![
                (0, 1, 2, PassthroughBridgeKind::RootPort),
                (2, 0, 0, PassthroughBridgeKind::SwitchUpstreamPort),
                (3, 1, 0, PassthroughBridgeKind::SwitchDownstreamPort),
            ]
        );
        let root_port = location.bridges[0];
        assert_eq!((root_port.secondary_bus, root_port.subordinate_bus), (2, 5));
        assert_eq!(root_port.link_capabilities, 0x0100_0c44);
        assert_eq!(root_port.link_status, 0x1044);
    }

    #[test]
    fn bar_sizes_come_from_both_halves_of_a_64_bit_bar() {
        // A 16 KiB 32-bit BAR, a 1 GiB and a 16 GiB 64-bit prefetchable one, and nothing there.
        assert_eq!(memory_bar_size(0xffff_c000, None), Some(0x4000));
        assert_eq!(memory_bar_size(0xc000_000c, Some(u32::MAX)), Some(1 << 30));
        assert_eq!(
            memory_bar_size(0x0000_000c, Some(0xffff_fffc)),
            Some(16 << 30)
        );
        assert_eq!(
            memory_bar_size(0x0000_000c, Some(u32::MAX)),
            Some(4 << 30),
            "exactly 4 GiB: the same mask as an empty 32-bit BAR"
        );
        assert_eq!(memory_bar_size(0, None), None);
        assert_eq!(memory_bar_size(0x4, Some(0)), None);
    }

    #[test]
    fn a_root_complex_device_has_no_bridges_and_a_conventional_bridge_no_link() {
        let mut segment = FakeSegment::default();
        segment.function(0, 0x17, 0, 0);
        segment.bridge((0, 0x1e, 0), 1, 1, None);
        segment.function(1, 2, 0, 0);
        assert!(
            host_location(&segment, 0..=255, 0, 0x17, 0)
                .bridges
                .is_empty()
        );
        let behind = host_location(&segment, 0..=255, 1, 2, 0);
        assert_eq!(behind.bridges.len(), 1);
        assert_eq!(behind.bridges[0].kind, PassthroughBridgeKind::PciBridge);
        assert_eq!(behind.bridges[0].link_capabilities, 0);
    }

    #[test]
    fn a_second_root_bus_is_where_the_search_stops() {
        let mut segment = FakeSegment::default();
        segment.function(0x80, 0, 0, 0);
        segment.function(0x80, 1, 0, HEADER_MULTI_FUNCTION as u8);
        segment.bridge((0x80, 1, 1), 0x81, 0x81, Some(PCIE_ROOT_PORT as u8));
        segment.function(0x81, 0, 0, 0);
        let location = host_location(&segment, 0..=255, 0x81, 0, 0);
        assert_eq!(location.bridges.len(), 1);
        assert_eq!(location.bridges[0].bus, 0x80);
    }
}
