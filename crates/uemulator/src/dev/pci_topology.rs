//! Where passed-through devices go on the guest's PCI buses, and the bridges that get them there
//! (`docs/plans/36-arm64-metal.md`, "PCIe topology"). A device that says where it is on the
//! host (`PassthroughDevice::location`) keeps its bus, device and function: the guest gets an
//! emulated copy of every bridge on the host's path, with the host's bus numbers, so `lspci` and
//! anything keyed by the address (a driver's quirk table, a udev rule, a script) see the same
//! tree. The rest of the bus is the emulator's: virtio functions keep bus 0 and step around the
//! slots the mirrored paths take.
//!
//! The emulated bridges are config space only. Routing does not depend on them: every function
//! is decoded by its own (bus, devfn) and BAR, so a guest that renumbers buses or moves a window
//! changes nothing it can reach. They exist so the guest's enumeration finds the buses, and
//! their memory windows cover exactly the BARs below them, laid out here, so Linux keeps the
//! assignment instead of redoing it.

#[cfg(freestanding)]
use crate::prelude::*;

use super::passthrough::{PassthroughBridgeKind, PassthroughLocation};
use super::pci::BridgeWindows;

/// Bus 0 slots the emulated chipset owns, never given to a mirrored path: the root complex and
/// its IOMMU function (00:00), the FCH (00:14), the data fabric (00:18).
const CHIPSET_SLOTS: [u8; 3] = [
    0,
    super::fch::FCH_SLOT,
    super::data_fabric::DATA_FABRIC_SLOT,
];
const SLOTS_PER_BUS: u8 = 32;
const FUNCTIONS_PER_SLOT: u8 = 8;
const DEVFN_SLOT_SHIFT: u32 = 3;
const ROOT_BUS: u8 = 0;

fn devfn(device: u8, function: u8) -> u8 {
    device << DEVFN_SLOT_SHIFT | function
}

fn slot_of(devfn: u8) -> u8 {
    devfn >> DEVFN_SLOT_SHIFT
}

/// An emulated bridge, as placed on the guest's buses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BridgePlacement {
    pub bus: u8,
    pub devfn: u8,
    pub secondary_bus: u8,
    pub subordinate_bus: u8,
    pub kind: PassthroughBridgeKind,
    pub link_capabilities: u32,
    pub link_status: u16,
}

impl BridgePlacement {
    fn buses(&self) -> core::ops::RangeInclusive<u8> {
        self.secondary_bus..=self.subordinate_bus
    }

    /// Whether `other`, a bridge not yet placed, would open a bus this one already has: the same
    /// secondary bus, an overlapping range beside it on one bus, or a bus inside its range from
    /// outside it.
    fn conflicts_with(&self, other: &BridgePlacement) -> bool {
        let overlaps = self.buses().contains(&other.secondary_bus)
            || other.buses().contains(&self.secondary_bus);
        self.secondary_bus == other.secondary_bus
            || (self.bus == other.bus && overlaps)
            || (self.buses().contains(&other.secondary_bus) && !self.buses().contains(&other.bus))
    }
}

/// Where every passed-through device and emulated bridge goes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Topology {
    /// Per device, in `MachineConfig` order: (bus, devfn), or `None` for a device that goes on
    /// bus 0 after the virtio functions (`default_slot`).
    pub mirrored: Vec<Option<(u8, u8)>>,
    pub bridges: Vec<BridgePlacement>,
    /// Bus 0 slots the mirrored paths take, as a bit per slot; the virtio functions skip them.
    pub root_slots: u32,
}

impl Topology {
    /// Lays out `locations`, one per passed-through device. Paths that are inconsistent or
    /// collide with one laid out before them fall back to the default placement.
    pub fn plan(locations: &[Option<PassthroughLocation>]) -> Topology {
        let mut topology = Topology::default();
        // Where the top of each host path went on bus 0: (host bus, host devfn) -> guest devfn.
        let mut tops: Vec<((u8, u8), u8)> = Vec::new();
        for location in locations {
            let placed = location
                .as_ref()
                .and_then(|location| topology.try_place(location, &mut tops));
            topology.mirrored.push(placed);
        }
        topology
    }

    fn occupied(&self, bus: u8, devfn: u8) -> bool {
        self.bridges
            .iter()
            .any(|bridge| bridge.bus == bus && bridge.devfn == devfn)
            || self.mirrored.contains(&Some((bus, devfn)))
    }

    fn root_slot_free(&self, slot: u8) -> bool {
        !CHIPSET_SLOTS.contains(&slot) && self.root_slots & (1 << slot) == 0
    }

    /// The guest devfn on bus 0 for the top of a path at host `(bus, devfn)`: the same devfn
    /// when that slot is not the chipset's, else function 0 of the first free slot.
    fn top_devfn(&self, host: (u8, u8), tops: &[((u8, u8), u8)]) -> Option<u8> {
        if let Some(&(_, guest)) = tops.iter().find(|(known, _)| *known == host) {
            return Some(guest);
        }
        let wanted = host.1;
        if !CHIPSET_SLOTS.contains(&slot_of(wanted)) && !self.occupied(ROOT_BUS, wanted) {
            return Some(wanted);
        }
        (1..SLOTS_PER_BUS)
            .find(|&slot| self.root_slot_free(slot))
            .map(|slot| devfn(slot, 0))
    }

    fn try_place(
        &mut self,
        location: &PassthroughLocation,
        tops: &mut Vec<((u8, u8), u8)>,
    ) -> Option<(u8, u8)> {
        if location.device >= SLOTS_PER_BUS || location.function >= FUNCTIONS_PER_SLOT {
            return None;
        }
        let device_devfn = devfn(location.device, location.function);
        // The chain must hold together: each bridge on the bus the one above it opens, inside
        // its range, and the device on the last one's secondary bus.
        let mut range = (ROOT_BUS, u8::MAX);
        let mut parent_secondary = None;
        for bridge in &location.bridges {
            if bridge.device >= SLOTS_PER_BUS
                || bridge.function >= FUNCTIONS_PER_SLOT
                || parent_secondary.is_some_and(|secondary| secondary != bridge.bus)
                || bridge.secondary_bus == ROOT_BUS
                || bridge.secondary_bus <= range.0 && parent_secondary.is_some()
                || bridge.secondary_bus > bridge.subordinate_bus
                || bridge.subordinate_bus > range.1
            {
                return None;
            }
            range = (bridge.secondary_bus, bridge.subordinate_bus);
            parent_secondary = Some(bridge.secondary_bus);
        }
        let device_bus = match parent_secondary {
            Some(secondary) if secondary == location.bus => secondary,
            Some(_) => return None,
            None => ROOT_BUS,
        };
        let host_top = match location.bridges.first() {
            Some(bridge) => (bridge.bus, devfn(bridge.device, bridge.function)),
            None => (location.bus, device_devfn),
        };
        let top = self.top_devfn(host_top, tops)?;
        let mut new_bridges = Vec::new();
        for (depth, bridge) in location.bridges.iter().enumerate() {
            let (bus, bridge_devfn) = if depth == 0 {
                (ROOT_BUS, top)
            } else {
                (bridge.bus, devfn(bridge.device, bridge.function))
            };
            let placement = BridgePlacement {
                bus,
                devfn: bridge_devfn,
                secondary_bus: bridge.secondary_bus,
                subordinate_bus: bridge.subordinate_bus,
                kind: bridge.kind,
                link_capabilities: bridge.link_capabilities,
                link_status: bridge.link_status,
            };
            match self
                .bridges
                .iter()
                .find(|known| known.bus == bus && known.devfn == bridge_devfn)
            {
                // Shared with a device placed before: it must be the same bridge.
                Some(known) if known.secondary_bus == placement.secondary_bus => {}
                Some(_) => return None,
                None => {
                    if self.mirrored.contains(&Some((bus, bridge_devfn)))
                        || self
                            .bridges
                            .iter()
                            .any(|known| known.conflicts_with(&placement))
                    {
                        return None;
                    }
                    new_bridges.push(placement);
                }
            }
        }
        let address = if location.bridges.is_empty() {
            (ROOT_BUS, top)
        } else {
            (device_bus, device_devfn)
        };
        if self.occupied(address.0, address.1) {
            return None;
        }
        tops.push((host_top, top));
        self.root_slots |= 1 << slot_of(top);
        self.bridges.extend(new_bridges);
        Some(address)
    }

    /// Function 0 stand-ins: a slot with a function other than 0 must have a function 0 too, or
    /// the guest's enumeration never looks at the others.
    pub fn placeholders(&self) -> Vec<(u8, u8)> {
        let mut functions: Vec<(u8, u8)> = self
            .bridges
            .iter()
            .map(|bridge| (bridge.bus, bridge.devfn))
            .chain(self.mirrored.iter().flatten().copied())
            .collect();
        functions.sort_unstable();
        let mut placeholders: Vec<(u8, u8)> = functions
            .iter()
            .filter(|&&(_, devfn)| devfn & (FUNCTIONS_PER_SLOT - 1) != 0)
            .map(|&(bus, devfn)| (bus, devfn & !(FUNCTIONS_PER_SLOT - 1)))
            .filter(|function_zero| functions.binary_search(function_zero).is_err())
            .collect();
        placeholders.dedup();
        placeholders
    }

    /// Whether the slot of `(bus, devfn)` holds more than one function, which function 0's
    /// header type must say.
    pub fn multi_function(&self, bus: u8, devfn: u8) -> bool {
        let slot = slot_of(devfn);
        self.bridges
            .iter()
            .map(|bridge| (bridge.bus, bridge.devfn))
            .chain(self.mirrored.iter().flatten().copied())
            .chain(self.placeholders())
            .filter(|&(other_bus, other)| other_bus == bus && slot_of(other) == slot)
            .count()
            > 1
    }

    /// The highest bus number anything is on.
    #[cfg(test)]
    pub fn last_bus(&self) -> u8 {
        self.bridges
            .iter()
            .map(|bridge| bridge.subordinate_bus)
            .max()
            .unwrap_or(ROOT_BUS)
    }
}

/// Config header and PCI Express capability offsets of a type 1 (bridge) function.
const CFG_VENDOR_ID: usize = 0x00;
const CFG_COMMAND: usize = 0x04;
const CFG_REVISION_AND_CLASS: usize = 0x08;
const CFG_HEADER_TYPE_DWORD: usize = 0x0c;
const CFG_BUS_NUMBERS: usize = 0x18;
#[cfg(test)]
const CFG_IO_BASE_AND_SECONDARY_STATUS: usize = 0x1c;
const CFG_MEMORY_WINDOW: usize = 0x20;
/// Prefetchable base and limit (low 16 bits each), then the upper 32 bits of each.
const CFG_PREFETCHABLE_WINDOW: usize = 0x24;
const CFG_PREFETCHABLE_BASE_UPPER: usize = 0x28;
const CFG_PREFETCHABLE_LIMIT_UPPER: usize = 0x2c;
/// The low nibble of the prefetchable base and limit: 1 says the window decodes 64 bits.
const PREFETCHABLE_64_BIT: u32 = 0x1;
const CFG_CAPABILITIES_POINTER: usize = 0x34;
const CFG_INTERRUPT_AND_BRIDGE_CONTROL: usize = 0x3c;
const CONFIG_SPACE_SIZE: usize = 256;
const STATUS_CAPABILITIES_LIST: u32 = 1 << 4;
const HEADER_TYPE_BRIDGE: u32 = 0x01;
const HEADER_TYPE_ENDPOINT: u32 = 0x00;
const HEADER_MULTI_FUNCTION: u32 = 0x80;
const HEADER_TYPE_SHIFT: u32 = 16;
/// Red Hat's IDs for QEMU's generic devices: Linux has no quirk keyed on them, and they read as
/// what they are, not as any real vendor's part.
const VENDOR_RED_HAT: u16 = 0x1b36;
const DEVICE_PCIE_PORT: u16 = 0x000c;
const DEVICE_PCI_BRIDGE: u16 = 0x0001;
const DEVICE_HOST_BRIDGE: u16 = 0x0008;
/// Class codes (base, sub, interface) in the top three bytes of the dword at 0x08.
const CLASS_PCI_BRIDGE: u32 = 0x06_04_00;
const CLASS_HOST_BRIDGE: u32 = 0x06_00_00;
const CLASS_UNASSIGNED: u32 = 0xff_00_00;
const CLASS_SHIFT: u32 = 8;
/// What the guest may set in a bridge's command register: memory space, bus master, parity
/// error response and SERR#. Nothing hangs off them.
const BRIDGE_COMMAND_WRITABLE: u32 = 0b1_0100_0110;
/// Memory base and limit (PCI-to-PCI bridge 3.2.5.8): bits 15:4 of each are address bits 31:20.
const WINDOW_GRANULE_SHIFT: u32 = 20;
const WINDOW_REGISTER_SHIFT: u32 = 4;
const WINDOW_REGISTER_MASK: u32 = 0xfff0;
/// A base above the limit is a closed window.
const WINDOW_CLOSED: u32 = 0x0000_fff0;
pub(crate) const WINDOW_ALIGNMENT: u64 = 1 << WINDOW_GRANULE_SHIFT;
/// Interrupt line and bridge control are the guest's; the pin reads 0 (no INTx).
const LINE_AND_BRIDGE_CONTROL_WRITABLE: u32 = 0xffff_00ff;

/// The PCI Express capability (PCIe 6.0 7.5.3), right after the header and alone in the list.
const PCIE_CAPABILITY_AT: usize = 0x40;
const CAP_ID_PCI_EXPRESS: u32 = 0x10;
const PCIE_CAPABILITY_VERSION: u32 = 2;
const PCIE_PORT_TYPE_SHIFT: u32 = 4;
const PCIE_ROOT_PORT: u32 = 0x4;
const PCIE_SWITCH_UPSTREAM: u32 = 0x5;
const PCIE_SWITCH_DOWNSTREAM: u32 = 0x6;
const PCIE_CAPABILITIES_REGISTER_SHIFT: u32 = 16;
const PCIE_DEVICE_CONTROL: usize = 0x08;
const PCIE_LINK_CAPABILITIES: usize = 0x0c;
const PCIE_LINK_CONTROL: usize = 0x10;
const PCIE_ROOT_CONTROL: usize = 0x1c;
/// Of the host's Link Capabilities: speed (3:0), width (9:4), Data Link Layer Link Active
/// reporting (20) and the port number (31:24). ASPM, clock power management and bandwidth
/// notification stay off: nothing behind them is emulated, and Linux would program them.
const LINK_CAPABILITIES_SHOWN: u32 = 0xff10_03ff;
/// Of the host's Link Status: speed, width, slot clock (12) and Data Link Layer Link Active (13).
const LINK_STATUS_SHOWN: u32 = 0x33ff;
const LINK_STATUS_SHIFT: u32 = 16;
/// The low halves (control) of device, link and root control the guest may write; the status
/// halves stay the host's view.
const CONTROL_HALF: u32 = 0xffff;

fn dword_at(config: &[u8; CONFIG_SPACE_SIZE], at: usize) -> u32 {
    u32::from_le_bytes(config[at..at + 4].try_into().unwrap())
}

fn put(config: &mut [u8; CONFIG_SPACE_SIZE], at: usize, value: u32) {
    config[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// An emulated bridge's config space: its placement and what the guest wrote.
pub(crate) struct EmulatedBridge {
    pub placement: BridgePlacement,
    config: [u8; CONFIG_SPACE_SIZE],
    /// Writable bits per dword of `config`.
    writable: [u32; CONFIG_SPACE_SIZE / 4],
}

impl EmulatedBridge {
    /// `windows` are where the BARs below the bridge were placed; a `None` window is closed.
    pub fn new(placement: BridgePlacement, windows: BridgeWindows, multi_function: bool) -> Self {
        let mut config = [0u8; CONFIG_SPACE_SIZE];
        let mut writable = [0u32; CONFIG_SPACE_SIZE / 4];
        let device = match placement.kind {
            PassthroughBridgeKind::PciBridge => DEVICE_PCI_BRIDGE,
            _ => DEVICE_PCIE_PORT,
        };
        put(
            &mut config,
            CFG_VENDOR_ID,
            VENDOR_RED_HAT as u32 | (device as u32) << 16,
        );
        let port_type = match placement.kind {
            PassthroughBridgeKind::RootPort => Some(PCIE_ROOT_PORT),
            PassthroughBridgeKind::SwitchUpstreamPort => Some(PCIE_SWITCH_UPSTREAM),
            PassthroughBridgeKind::SwitchDownstreamPort => Some(PCIE_SWITCH_DOWNSTREAM),
            PassthroughBridgeKind::PciBridge => None,
        };
        let status = if port_type.is_some() {
            STATUS_CAPABILITIES_LIST
        } else {
            0
        };
        put(&mut config, CFG_COMMAND, status << 16);
        writable[CFG_COMMAND / 4] = BRIDGE_COMMAND_WRITABLE;
        put(
            &mut config,
            CFG_REVISION_AND_CLASS,
            CLASS_PCI_BRIDGE << CLASS_SHIFT,
        );
        let header_type = HEADER_TYPE_BRIDGE
            | if multi_function {
                HEADER_MULTI_FUNCTION
            } else {
                0
            };
        put(
            &mut config,
            CFG_HEADER_TYPE_DWORD,
            header_type << HEADER_TYPE_SHIFT,
        );
        // Primary, secondary and subordinate bus, secondary latency timer 0. Read-only: routing
        // does not follow them (see the module comment), so a renumbering guest would only lie
        // to itself.
        put(
            &mut config,
            CFG_BUS_NUMBERS,
            u32::from_le_bytes([
                placement.bus,
                placement.secondary_bus,
                placement.subordinate_bus,
                0,
            ]),
        );
        // The I/O window reads zero and ignores writes, which tells the guest the bridge has
        // none: passthrough offers no I/O BARs. 64-bit prefetchable BARs are above RAM, in the
        // prefetchable window; every other BAR is below 4 GiB, in the memory window.
        let memory_window = match windows.memory {
            Some((first, last)) => {
                ((first >> WINDOW_GRANULE_SHIFT) as u32) << WINDOW_REGISTER_SHIFT
                    | ((last >> WINDOW_GRANULE_SHIFT) as u32) << (16 + WINDOW_REGISTER_SHIFT)
            }
            None => WINDOW_CLOSED,
        };
        put(&mut config, CFG_MEMORY_WINDOW, memory_window);
        writable[CFG_MEMORY_WINDOW / 4] = WINDOW_REGISTER_MASK | WINDOW_REGISTER_MASK << 16;
        let (prefetchable_first, prefetchable_last) = windows
            .prefetchable
            // Closed: base above limit.
            .unwrap_or((WINDOW_ALIGNMENT, 0));
        let granule = |address: u64| {
            ((address >> WINDOW_GRANULE_SHIFT) as u32 & 0xfff) << WINDOW_REGISTER_SHIFT
        };
        put(
            &mut config,
            CFG_PREFETCHABLE_WINDOW,
            (granule(prefetchable_first) | PREFETCHABLE_64_BIT)
                | (granule(prefetchable_last) | PREFETCHABLE_64_BIT) << 16,
        );
        put(
            &mut config,
            CFG_PREFETCHABLE_BASE_UPPER,
            (prefetchable_first >> 32) as u32,
        );
        put(
            &mut config,
            CFG_PREFETCHABLE_LIMIT_UPPER,
            (prefetchable_last >> 32) as u32,
        );
        writable[CFG_PREFETCHABLE_WINDOW / 4] = WINDOW_REGISTER_MASK | WINDOW_REGISTER_MASK << 16;
        writable[CFG_PREFETCHABLE_BASE_UPPER / 4] = u32::MAX;
        writable[CFG_PREFETCHABLE_LIMIT_UPPER / 4] = u32::MAX;
        writable[CFG_INTERRUPT_AND_BRIDGE_CONTROL / 4] = LINE_AND_BRIDGE_CONTROL_WRITABLE;
        if let Some(port_type) = port_type {
            put(
                &mut config,
                CFG_CAPABILITIES_POINTER,
                PCIE_CAPABILITY_AT as u32,
            );
            let capabilities = PCIE_CAPABILITY_VERSION | port_type << PCIE_PORT_TYPE_SHIFT;
            put(
                &mut config,
                PCIE_CAPABILITY_AT,
                CAP_ID_PCI_EXPRESS | capabilities << PCIE_CAPABILITIES_REGISTER_SHIFT,
            );
            put(
                &mut config,
                PCIE_CAPABILITY_AT + PCIE_LINK_CAPABILITIES,
                placement.link_capabilities & LINK_CAPABILITIES_SHOWN,
            );
            put(
                &mut config,
                PCIE_CAPABILITY_AT + PCIE_LINK_CONTROL,
                (placement.link_status as u32 & LINK_STATUS_SHOWN) << LINK_STATUS_SHIFT,
            );
            for control in [PCIE_DEVICE_CONTROL, PCIE_LINK_CONTROL, PCIE_ROOT_CONTROL] {
                writable[(PCIE_CAPABILITY_AT + control) / 4] = CONTROL_HALF;
            }
        }
        EmulatedBridge {
            placement,
            config,
            writable,
        }
    }

    /// One dword, `reg` dword-aligned and below 256.
    pub fn config_read_dword(&self, reg: usize) -> u32 {
        dword_at(&self.config, reg)
    }

    /// A write of `bytes` bytes at `reg`, not crossing a dword.
    pub fn config_write(&mut self, reg: usize, bytes: usize, value: u32) {
        if reg >= CONFIG_SPACE_SIZE {
            return;
        }
        let aligned = reg & !3;
        let shift = 8 * (reg - aligned);
        let lanes = if bytes >= 4 {
            u32::MAX
        } else {
            ((1u32 << (8 * bytes)) - 1) << shift
        };
        let mask = lanes & self.writable[aligned / 4];
        let old = dword_at(&self.config, aligned);
        put(
            &mut self.config,
            aligned,
            (old & !mask) | ((value << shift) & mask),
        );
    }

    #[cfg(test)]
    fn window(&self) -> Option<(u64, u64)> {
        let register = dword_at(&self.config, CFG_MEMORY_WINDOW);
        let base = ((register & WINDOW_REGISTER_MASK) as u64) << (WINDOW_GRANULE_SHIFT - 4);
        let limit = (((register >> 16) & WINDOW_REGISTER_MASK) as u64)
            << (WINDOW_GRANULE_SHIFT - 4)
            | (WINDOW_ALIGNMENT - 1);
        (base <= limit).then_some((base, limit))
    }

    #[cfg(test)]
    fn prefetchable_window(&self) -> Option<(u64, u64)> {
        let register = dword_at(&self.config, CFG_PREFETCHABLE_WINDOW);
        let base = ((register & WINDOW_REGISTER_MASK) as u64) << (WINDOW_GRANULE_SHIFT - 4)
            | (dword_at(&self.config, CFG_PREFETCHABLE_BASE_UPPER) as u64) << 32;
        let limit = (((register >> 16) & WINDOW_REGISTER_MASK) as u64)
            << (WINDOW_GRANULE_SHIFT - 4)
            | (WINDOW_ALIGNMENT - 1)
            | (dword_at(&self.config, CFG_PREFETCHABLE_LIMIT_UPPER) as u64) << 32;
        (base <= limit).then_some((base, limit))
    }
}

/// Function 0 of a slot whose other functions are mirrored and whose own is not: no BARs, no
/// capabilities, nothing a driver binds to. A host bridge on bus 0, as the "dummy host bridge"
/// functions in front of AMD's root ports are, and an unclassified device elsewhere.
pub(crate) fn placeholder_config_dword(bus: u8, reg: usize) -> u32 {
    match reg {
        CFG_VENDOR_ID => VENDOR_RED_HAT as u32 | (DEVICE_HOST_BRIDGE as u32) << 16,
        CFG_REVISION_AND_CLASS => {
            let class = if bus == ROOT_BUS {
                CLASS_HOST_BRIDGE
            } else {
                CLASS_UNASSIGNED
            };
            class << CLASS_SHIFT
        }
        CFG_HEADER_TYPE_DWORD => {
            (HEADER_TYPE_ENDPOINT | HEADER_MULTI_FUNCTION) << HEADER_TYPE_SHIFT
        }
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::passthrough::PassthroughBridge;

    fn bridge(
        bus: u8,
        device: u8,
        function: u8,
        secondary: u8,
        subordinate: u8,
        kind: PassthroughBridgeKind,
    ) -> PassthroughBridge {
        PassthroughBridge {
            bus,
            device,
            function,
            secondary_bus: secondary,
            subordinate_bus: subordinate,
            kind,
            link_capabilities: 0x0073_3c43,
            link_status: 0x1043,
        }
    }

    fn root_port(device: u8, function: u8, secondary: u8, subordinate: u8) -> PassthroughBridge {
        bridge(
            0,
            device,
            function,
            secondary,
            subordinate,
            PassthroughBridgeKind::RootPort,
        )
    }

    fn at(
        bus: u8,
        device: u8,
        function: u8,
        bridges: Vec<PassthroughBridge>,
    ) -> Option<PassthroughLocation> {
        Some(PassthroughLocation {
            bus,
            device,
            function,
            bridges,
        })
    }

    #[test]
    fn a_device_behind_a_root_port_keeps_its_address_and_the_port_its_slot() {
        let topology = Topology::plan(&[at(1, 0, 0, vec![root_port(1, 1, 1, 1)])]);
        assert_eq!(topology.mirrored, [Some((1, 0))]);
        assert_eq!(topology.bridges.len(), 1);
        assert_eq!(
            (topology.bridges[0].bus, topology.bridges[0].devfn),
            (0, devfn(1, 1))
        );
        assert_eq!(topology.root_slots, 1 << 1);
        assert_eq!(topology.placeholders(), [(0, devfn(1, 0))], "AMD's 00:01.0");
        assert!(topology.multi_function(0, devfn(1, 0)));
        assert!(!topology.multi_function(1, 0));
        assert_eq!(topology.last_bus(), 1);
    }

    #[test]
    fn a_switch_is_mirrored_port_by_port_and_shared_by_the_devices_below_it() {
        let path = |downstream: u8, bus: u8| {
            vec![
                root_port(3, 1, 4, 8),
                bridge(4, 0, 0, 5, 8, PassthroughBridgeKind::SwitchUpstreamPort),
                bridge(
                    5,
                    downstream,
                    0,
                    bus,
                    bus,
                    PassthroughBridgeKind::SwitchDownstreamPort,
                ),
            ]
        };
        let topology = Topology::plan(&[at(6, 0, 0, path(0, 6)), at(7, 0, 0, path(1, 7))]);
        assert_eq!(topology.mirrored, [Some((6, 0)), Some((7, 0))]);
        assert_eq!(
            topology.bridges.len(),
            4,
            "root port, upstream, two downstream"
        );
        assert_eq!(topology.last_bus(), 8);
    }

    #[test]
    fn a_root_complex_endpoint_keeps_its_bus_0_slot() {
        let topology = Topology::plan(&[at(0, 0x17, 0, vec![])]);
        assert_eq!(topology.mirrored, [Some((0, devfn(0x17, 0)))]);
        assert!(topology.bridges.is_empty());
        assert_eq!(topology.root_slots, 1 << 0x17);
    }

    #[test]
    fn a_path_on_a_chipset_slot_moves_to_a_free_one_and_keeps_the_rest() {
        // Intel's xHCI is at 00:14.0, where the emulated FCH is.
        let topology = Topology::plan(&[
            at(0, 0x14, 0, vec![]),
            at(2, 0, 0, vec![root_port(0, 1, 2, 2)]),
        ]);
        assert_eq!(topology.mirrored, [Some((0, devfn(1, 0))), Some((2, 0))]);
        assert_eq!(
            (topology.bridges[0].bus, topology.bridges[0].devfn),
            (0, devfn(2, 0))
        );
    }

    #[test]
    fn a_second_root_complex_puts_its_root_port_on_bus_0() {
        let mut port = root_port(1, 1, 0xc1, 0xc1);
        port.bus = 0xc0;
        let topology = Topology::plan(&[at(0xc1, 0, 0, vec![port])]);
        assert_eq!(topology.mirrored, [Some((0xc1, 0))]);
        assert_eq!(
            (topology.bridges[0].bus, topology.bridges[0].devfn),
            (0, devfn(1, 1))
        );
    }

    #[test]
    fn a_path_that_does_not_chain_or_collides_falls_back_to_the_default() {
        let topology = Topology::plan(&[
            // The device is not on the port's secondary bus.
            at(2, 0, 0, vec![root_port(1, 1, 1, 1)]),
            // The secondary bus is outside the parent's range.
            at(
                9,
                0,
                0,
                vec![
                    root_port(1, 2, 4, 5),
                    bridge(4, 0, 0, 9, 9, PassthroughBridgeKind::SwitchUpstreamPort),
                ],
            ),
            at(3, 0, 0, vec![root_port(1, 3, 3, 3)]),
            // Another port claiming bus 3 (as a second PCI segment could).
            at(3, 0, 0, vec![root_port(2, 1, 3, 3)]),
            // The same address as the third device.
            at(3, 0, 0, vec![root_port(1, 3, 3, 3)]),
            None,
        ]);
        assert_eq!(
            topology.mirrored,
            [None, None, Some((3, 0)), None, None, None]
        );
        assert_eq!(topology.bridges.len(), 1);
    }

    #[test]
    fn the_functions_of_one_device_share_its_slot() {
        let topology = Topology::plan(&[
            at(1, 0, 0, vec![root_port(1, 1, 1, 1)]),
            at(1, 0, 1, vec![root_port(1, 1, 1, 1)]),
        ]);
        assert_eq!(topology.mirrored, [Some((1, 0)), Some((1, 1))]);
        assert!(topology.multi_function(1, 0));
        assert_eq!(topology.placeholders(), [(0, devfn(1, 0))]);
    }

    #[test]
    fn a_root_port_reads_as_a_pcie_bridge_with_the_host_bus_numbers_and_its_window() {
        let topology = Topology::plan(&[at(1, 0, 0, vec![root_port(1, 1, 1, 1)])]);
        let mut port = EmulatedBridge::new(
            topology.bridges[0],
            BridgeWindows {
                memory: Some((0xd000_0000, 0xd01f_ffff)),
                prefetchable: Some((1 << 40, (1 << 40) + (16 << 30) - 1)),
            },
            true,
        );
        assert_eq!(port.config_read_dword(CFG_VENDOR_ID), 0x000c_1b36);
        assert_eq!(
            port.config_read_dword(CFG_REVISION_AND_CLASS) >> 8,
            0x06_04_00
        );
        assert_eq!(
            port.config_read_dword(CFG_HEADER_TYPE_DWORD) >> 16 & 0xff,
            0x81
        );
        assert_eq!(port.config_read_dword(CFG_BUS_NUMBERS), 0x0001_0100);
        assert_eq!(port.window(), Some((0xd000_0000, 0xd01f_ffff)));
        assert_ne!(
            port.config_read_dword(CFG_COMMAND) >> 16 & STATUS_CAPABILITIES_LIST,
            0
        );
        let pcie = port.config_read_dword(PCIE_CAPABILITY_AT);
        assert_eq!(pcie & 0xff, CAP_ID_PCI_EXPRESS);
        assert_eq!(pcie >> 16 >> PCIE_PORT_TYPE_SHIFT & 0xf, PCIE_ROOT_PORT);
        assert_eq!(
            port.config_read_dword(PCIE_CAPABILITY_AT + PCIE_LINK_CAPABILITIES),
            0x0073_3c43 & LINK_CAPABILITIES_SHOWN,
            "no ASPM"
        );
        assert_eq!(
            port.prefetchable_window(),
            Some((1 << 40, (1 << 40) + (16 << 30) - 1))
        );
        assert_eq!(
            port.config_read_dword(CFG_PREFETCHABLE_WINDOW) & 0xf,
            PREFETCHABLE_64_BIT
        );
        // Bus numbers do not move; the I/O window stays absent; the memory windows and the
        // command register take writes.
        port.config_write(CFG_BUS_NUMBERS, 4, 0x00ff_0500);
        port.config_write(CFG_IO_BASE_AND_SECONDARY_STATUS, 2, 0xe0f0);
        port.config_write(CFG_MEMORY_WINDOW, 4, 0xd030_d020);
        port.config_write(CFG_COMMAND, 2, 0xffff);
        assert_eq!(port.config_read_dword(CFG_BUS_NUMBERS), 0x0001_0100);
        assert_eq!(port.config_read_dword(CFG_IO_BASE_AND_SECONDARY_STATUS), 0);
        assert_eq!(port.window(), Some((0xd020_0000, 0xd03f_ffff)));
        assert_eq!(
            port.config_read_dword(CFG_COMMAND) & 0xffff,
            BRIDGE_COMMAND_WRITABLE
        );
    }

    #[test]
    fn a_bridge_with_nothing_below_has_its_window_closed_and_a_pci_bridge_no_pcie_capability() {
        let placement = BridgePlacement {
            bus: 0,
            devfn: devfn(2, 0),
            secondary_bus: 1,
            subordinate_bus: 1,
            kind: PassthroughBridgeKind::PciBridge,
            link_capabilities: 0,
            link_status: 0,
        };
        let bridge = EmulatedBridge::new(placement, BridgeWindows::default(), false);
        assert_eq!(bridge.window(), None);
        assert_eq!(bridge.prefetchable_window(), None);
        assert_eq!(bridge.config_read_dword(CFG_CAPABILITIES_POINTER), 0);
        assert_eq!(
            bridge.config_read_dword(CFG_COMMAND) >> 16 & STATUS_CAPABILITIES_LIST,
            0
        );
        assert_eq!(
            bridge.config_read_dword(CFG_HEADER_TYPE_DWORD) >> 16 & 0xff,
            0x01
        );
    }

    #[test]
    fn a_placeholder_is_a_multi_function_host_bridge_on_bus_0_and_unclassified_elsewhere() {
        assert_eq!(placeholder_config_dword(0, CFG_VENDOR_ID), 0x0008_1b36);
        assert_eq!(
            placeholder_config_dword(0, CFG_REVISION_AND_CLASS) >> 8,
            CLASS_HOST_BRIDGE
        );
        assert_eq!(
            placeholder_config_dword(3, CFG_REVISION_AND_CLASS) >> 8,
            CLASS_UNASSIGNED
        );
        assert_eq!(
            placeholder_config_dword(3, CFG_HEADER_TYPE_DWORD) >> 16,
            0x80
        );
        assert_eq!(placeholder_config_dword(3, 0x10), 0, "no BAR");
    }
}
