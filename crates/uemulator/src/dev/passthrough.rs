//! A host PCI function handed to the guest whole (`MachineConfig::pci_passthrough`,
//! `docs/plans/36-arm64-metal.md` M3 and M4). The device itself is the host's: its registers are
//! reached through `PassthroughDevice::bar_read`/`bar_write`, and its DMA goes straight to guest
//! RAM through an IOMMU the embedder programs from `PassthroughDevice::guest_ram`, with device
//! addresses equal to guest-physical ones. What the library virtualizes is what the guest must
//! not touch on the real device or what has to mean something else here:
//!
//! - The config header: the IDs and class are the device's, the BARs are this machine's (placed
//!   in its PCI window, decoded here), INTx is hidden (no pin; the host keeps INTx disabled), and
//!   the expansion ROM reads as absent.
//! - The capability list is rebuilt from the device's own with only power management, PCI
//!   Express and MSI-X kept, read through from the device but never written (a guest putting the
//!   function in D3 or changing its link would do it to the host's device). Plain MSI is hidden:
//!   a device without MSI-X gets no interrupts.
//! - MSI-X: the guest's table and pending bits live here. The host points every vector of the
//!   real table at a doorbell of its own (`set_msix_enabled`) and reports raised vectors through
//!   `take_interrupts`; each becomes the message the guest put in its table, or a pending bit
//!   while the guest has it masked.
//!
//! The emulator does not see the device's DMA, so when an interrupt arrives (PCIe orders it
//! after the data it announces) every page with translated code is treated as rewritten
//! (`GuestMem::assume_code_pages_written`): the JIT must not keep running a translation of a page
//! the device just filled with a new program. That is correct and coarse; it costs translations
//! under heavy I/O, which an IOMMU with dirty tracking could narrow.

#[cfg(freestanding)]
use crate::prelude::*;

use super::guestmem::GuestMem;
use super::iommu::InterruptRequest;

/// A memory BAR of the host's device. I/O BARs are not offered: many arm64 hosts have no PCI I/O
/// space to back them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassthroughBar {
    /// A power of two, as PCI requires.
    pub size: u64,
    pub is_64bit: bool,
    pub prefetchable: bool,
}

/// Guest RAM as the device must reach it: device address `guest_physical + n` is host memory
/// `host_address + n`, for `bytes` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestRamRegion {
    pub guest_physical: u64,
    pub host_address: usize,
    pub bytes: u64,
}

/// What a bridge on the way to a passed-through device is on the host. The guest gets an
/// emulated bridge of the same kind in its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassthroughBridgeKind {
    /// A PCI Express root port.
    RootPort,
    /// The upstream port of a PCI Express switch.
    SwitchUpstreamPort,
    /// A downstream port of a PCI Express switch.
    SwitchDownstreamPort,
    /// A conventional PCI-to-PCI bridge (no PCI Express capability).
    PciBridge,
}

/// One bridge on the host's path from the root complex to a passed-through device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassthroughBridge {
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub secondary_bus: u8,
    pub subordinate_bus: u8,
    pub kind: PassthroughBridgeKind,
    /// The host bridge's PCI Express Link Capabilities and Link Status registers, which the
    /// emulated bridge shows (speed, width and port number; ASPM and the rest read as absent).
    /// Zero for a conventional bridge.
    pub link_capabilities: u32,
    pub link_status: u16,
}

/// Where a passed-through device is on the host: its own bus, device and function, and the
/// bridges above it, root port first. The guest sees the device at the same address behind
/// emulated copies of the bridges, with the same bus numbers. The top of the path goes on the
/// guest's bus 0 at the host's device and function, even when the host's root bus has another
/// number (hosts with several root complexes), unless the emulated chipset owns that slot
/// (00:00, 00:14, 00:18), which moves it to a free one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PassthroughLocation {
    pub bus: u8,
    pub device: u8,
    pub function: u8,
    pub bridges: Vec<PassthroughBridge>,
}

/// The host side of a passed-through PCI function. Every method may be called from any vCPU
/// thread (under the machine's device lock), except `guest_ram` and `reset`, which come from the
/// thread that builds and rebuilds the machine.
pub trait PassthroughDevice: Send {
    /// The device's configuration space as the host sees it; `offset` below 4096, `size` 1, 2
    /// or 4 and naturally aligned.
    fn config_read(&mut self, offset: u16, size: u8) -> u32;
    /// Only the command register is ever written, with INTx disabled and the I/O space bit
    /// clear: the library keeps everything else to itself.
    fn config_write(&mut self, offset: u16, size: u8, value: u32);
    /// The memory BAR at `index` (0 to 5), `None` for an unimplemented or I/O BAR and for the
    /// upper half of a 64-bit BAR.
    fn bar(&self, index: u8) -> Option<PassthroughBar>;
    /// A register access at `offset` into BAR `index`, of 1, 2, 4 or 8 bytes.
    fn bar_read(&mut self, index: u8, offset: u64, size: u8) -> u64;
    fn bar_write(&mut self, index: u8, offset: u64, size: u8, value: u64);
    /// The guest turned MSI-X on or off. On: every vector of the real table targets the host's
    /// doorbell, unmasked, and MSI-X is enabled on the device; masking is the library's. Off: the
    /// device's MSI-X goes off.
    fn set_msix_enabled(&mut self, enabled: bool);
    /// Hands over every vector the device raised since the last call.
    fn take_interrupts(&mut self, raised: &mut dyn FnMut(u16));
    /// Guest RAM is (now) here: map it for the device's DMA, replacing any earlier mapping. Called
    /// before the guest first runs and again after every reboot, which moves the RAM.
    fn guest_ram(&mut self, regions: &[GuestRamRegion]);
    /// The machine reset or ended: stop the device's DMA and interrupts (bus mastering and MSI-X
    /// off) before its RAM goes away.
    fn reset(&mut self);
    /// Where the device sits on the host, for the guest to see it there too. `None`, the
    /// default, puts it on bus 0 in a slot after the virtio devices. A path that does not hold
    /// together (bus numbers that do not chain), or that collides with another device's, gets
    /// that default too.
    fn location(&mut self) -> Option<PassthroughLocation> {
        None
    }
}

const CONFIG_SPACE_SIZE: usize = 256;
const BAR_COUNT: usize = 6;

const CFG_VENDOR_ID: usize = 0x00;
const CFG_COMMAND: usize = 0x04;
const CFG_STATUS: usize = 0x06;
const CFG_REVISION: usize = 0x08;
const CFG_HEADER_TYPE: usize = 0x0e;
const CFG_BAR0: usize = 0x10;
/// One past the last BAR register; the CardBus CIS pointer (0x28) follows.
const CFG_BARS_END: usize = CFG_BAR0 + BAR_COUNT * BAR_BYTES;
const CFG_SUBSYSTEM_VENDOR_ID: usize = 0x2c;
const CFG_CAPABILITIES_POINTER: usize = 0x34;
const CFG_INTERRUPT_LINE: usize = 0x3c;
/// Where capabilities may start: the type 0 header is 64 bytes.
const HEADER_BYTES: usize = 0x40;
const BAR_BYTES: usize = 4;

const COMMAND_IO_SPACE: u16 = 1 << 0;
const COMMAND_MEMORY_SPACE: u16 = 1 << 1;
const COMMAND_BUS_MASTER: u16 = 1 << 2;
const COMMAND_INTX_DISABLE: u16 = 1 << 10;
/// What a guest may set in the virtual command register.
const COMMAND_WRITABLE: u16 = COMMAND_MEMORY_SPACE | COMMAND_BUS_MASTER | COMMAND_INTX_DISABLE;
const STATUS_CAPABILITIES_LIST: u16 = 1 << 4;
/// Header type 0: only endpoints are passed through. The multi-function bit is the guest's
/// slot's, not the host's (`PassthroughFunction::multi_function`).
const HEADER_TYPE_ENDPOINT: u8 = 0;
const HEADER_MULTI_FUNCTION: u8 = 0x80;
const HEADER_TYPE_SHIFT: u32 = 16;
/// Cache line size, latency timer, header type and BIST.
const CFG_CACHE_LINE_SIZE: usize = 0x0c;
/// The cache line size and latency timer bytes of that dword; the header type is built here and
/// BIST reads zero.
const CACHE_LINE_AND_LATENCY_MASK: u32 = 0xffff;

const BAR_MEMORY_64_BIT: u32 = 0b100;
const BAR_PREFETCHABLE: u32 = 1 << 3;
const BAR_FLAG_BITS: u32 = 0xf;

const CAP_ID_POWER_MANAGEMENT: u8 = 0x01;
const CAP_ID_PCI_EXPRESS: u8 = 0x10;
const CAP_ID_MSIX: u8 = 0x11;
/// How many bytes of each kept capability are read through: PM is 8 bytes, the PCIe capability
/// structure 0x3c (version 2), MSI-X 12.
const KEPT_CAPABILITIES: [(u8, usize); 3] = [
    (CAP_ID_POWER_MANAGEMENT, 8),
    (CAP_ID_PCI_EXPRESS, 0x3c),
    (CAP_ID_MSIX, 12),
];
/// A capability list longer than this is broken (a loop); there is no room for more in 256
/// bytes of 4-byte-aligned capabilities anyway.
const MAX_CAPABILITIES: usize = 48;
const CAP_NEXT_FIELD: usize = 1;

const MSIX_CONTROL_FIELD: usize = 2;
const MSIX_TABLE_FIELD: usize = 4;
const MSIX_PBA_FIELD: usize = 8;
const MSIX_CONTROL_TABLE_SIZE_MASK: u16 = 0x7ff;
const MSIX_CONTROL_FUNCTION_MASK: u16 = 1 << 14;
const MSIX_CONTROL_ENABLE: u16 = 1 << 15;
const MSIX_BIR_MASK: u32 = 0b111;
const MSIX_ENTRY_BYTES: u64 = 16;
const MSIX_ENTRY_ADDRESS_LOW: u64 = 0;
const MSIX_ENTRY_ADDRESS_HIGH: u64 = 4;
const MSIX_ENTRY_DATA: u64 = 8;
const MSIX_ENTRY_VECTOR_CONTROL: u64 = 12;
const MSIX_VECTOR_MASKED: u32 = 1 << 0;
const PBA_BITS_PER_QWORD: u64 = 64;
const QWORD_BYTES: u64 = 8;

/// The guest's view of one MSI-X vector.
#[derive(Clone, Copy, Debug)]
struct MsixEntry {
    address: u64,
    data: u32,
    masked: bool,
    pending: bool,
}

/// Where the device keeps its table and PBA, and the guest's copy of both.
struct Msix {
    /// Offset of the MSI-X capability in config space.
    capability: usize,
    table_bar: u8,
    table_offset: u64,
    pba_bar: u8,
    pba_offset: u64,
    entries: Vec<MsixEntry>,
    enabled: bool,
    function_masked: bool,
}

impl Msix {
    fn table_bytes(&self) -> u64 {
        self.entries.len() as u64 * MSIX_ENTRY_BYTES
    }

    fn pba_bytes(&self) -> u64 {
        (self.entries.len() as u64).div_ceil(PBA_BITS_PER_QWORD) * QWORD_BYTES
    }

    /// The control register as the guest reads it.
    fn control(&self) -> u16 {
        ((self.entries.len() - 1) as u16 & MSIX_CONTROL_TABLE_SIZE_MASK)
            | if self.function_masked {
                MSIX_CONTROL_FUNCTION_MASK
            } else {
                0
            }
            | if self.enabled { MSIX_CONTROL_ENABLE } else { 0 }
    }

    fn table_read_dword(&self, offset: u64) -> u32 {
        let Some(entry) = self.entries.get((offset / MSIX_ENTRY_BYTES) as usize) else {
            return 0;
        };
        match offset % MSIX_ENTRY_BYTES {
            MSIX_ENTRY_ADDRESS_LOW => entry.address as u32,
            MSIX_ENTRY_ADDRESS_HIGH => (entry.address >> 32) as u32,
            MSIX_ENTRY_DATA => entry.data,
            MSIX_ENTRY_VECTOR_CONTROL if entry.masked => MSIX_VECTOR_MASKED,
            _ => 0,
        }
    }

    fn table_write_dword(&mut self, offset: u64, value: u32) {
        let Some(entry) = self.entries.get_mut((offset / MSIX_ENTRY_BYTES) as usize) else {
            return;
        };
        match offset % MSIX_ENTRY_BYTES {
            MSIX_ENTRY_ADDRESS_LOW => {
                entry.address = (entry.address & !0xffff_ffff) | value as u64;
            }
            MSIX_ENTRY_ADDRESS_HIGH => {
                entry.address = (entry.address & 0xffff_ffff) | ((value as u64) << 32);
            }
            MSIX_ENTRY_DATA => entry.data = value,
            MSIX_ENTRY_VECTOR_CONTROL => entry.masked = value & MSIX_VECTOR_MASKED != 0,
            _ => {}
        }
    }

    fn pba_read_dword(&self, offset: u64) -> u32 {
        let first = offset * 8;
        (0..32).fold(0, |bits, bit| {
            let pending = self
                .entries
                .get((first + bit) as usize)
                .is_some_and(|entry| entry.pending);
            bits | ((pending as u32) << bit)
        })
    }

    /// The message a pending vector sends once nothing masks it.
    fn deliverable(&mut self, vector: usize) -> Option<(u64, u32)> {
        let entry = self.entries.get_mut(vector)?;
        if !entry.pending || !self.enabled || self.function_masked || entry.masked {
            return None;
        }
        entry.pending = false;
        Some((entry.address, entry.data))
    }
}

/// One BAR as the guest sees it.
#[derive(Clone, Copy, Debug)]
struct VirtualBar {
    host: PassthroughBar,
    /// The guest-programmed base, all address bits; 0 is unassigned.
    base: u64,
}

pub(crate) struct PassthroughFunction {
    device: Box<dyn PassthroughDevice>,
    pub bus: u8,
    pub devfn: u8,
    /// Other functions share the guest slot (`pci_topology`), which the header type says.
    pub multi_function: bool,
    bars: [Option<VirtualBar>; BAR_COUNT],
    command: u16,
    interrupt_line: u8,
    /// The device's own header bytes the guest reads unchanged (IDs, class, subsystem).
    header: [u8; HEADER_BYTES],
    /// Kept capabilities: (offset, bytes, next offset in the rebuilt list, 0 at the end).
    capabilities: Vec<(usize, usize, u8)>,
    msix: Option<Msix>,
    /// An interrupt arrived since the device thread last invalidated code pages.
    raised_since_invalidation: bool,
}

/// Why a device cannot be passed through.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    NotAnEndpoint,
    BarSize(u8),
}

impl core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Refusal::NotAnEndpoint => {
                write!(
                    f,
                    "only endpoints (header type 0) can be passed through, not bridges"
                )
            }
            Refusal::BarSize(index) => write!(f, "BAR {index} is not a power of two in size"),
        }
    }
}

fn dword(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

impl PassthroughFunction {
    /// Reads what it needs from the device; `place` gives each BAR its address (size → base,
    /// `None` when the window is full, which leaves the BAR unassigned).
    pub fn new(
        mut device: Box<dyn PassthroughDevice>,
        (bus, devfn): (u8, u8),
        place: &mut dyn FnMut(PassthroughBar) -> Option<u64>,
    ) -> Result<PassthroughFunction, Refusal> {
        let mut header = [0u8; HEADER_BYTES];
        for at in (0..HEADER_BYTES).step_by(4) {
            header[at..at + 4].copy_from_slice(&device.config_read(at as u16, 4).to_le_bytes());
        }
        if header[CFG_HEADER_TYPE] & !HEADER_MULTI_FUNCTION != HEADER_TYPE_ENDPOINT {
            return Err(Refusal::NotAnEndpoint);
        }
        let mut bars = [None; BAR_COUNT];
        let mut index = 0;
        while index < BAR_COUNT {
            if let Some(host) = device.bar(index as u8) {
                if !host.size.is_power_of_two() {
                    return Err(Refusal::BarSize(index as u8));
                }
                let base = place(host).unwrap_or(0);
                bars[index] = Some(VirtualBar { host, base });
                if host.is_64bit {
                    index += 1;
                }
            }
            index += 1;
        }
        let capabilities = Self::kept_capabilities(&header, &mut *device);
        let msix = capabilities
            .iter()
            .find(|(at, ..)| device.config_read(*at as u16, 1) as u8 == CAP_ID_MSIX)
            .map(|&(at, ..)| {
                let control = device.config_read((at + MSIX_CONTROL_FIELD) as u16, 2) as u16;
                let table = device.config_read((at + MSIX_TABLE_FIELD) as u16, 4);
                let pba = device.config_read((at + MSIX_PBA_FIELD) as u16, 4);
                let vectors = (control & MSIX_CONTROL_TABLE_SIZE_MASK) as usize + 1;
                Msix {
                    capability: at,
                    table_bar: (table & MSIX_BIR_MASK) as u8,
                    table_offset: (table & !MSIX_BIR_MASK) as u64,
                    pba_bar: (pba & MSIX_BIR_MASK) as u8,
                    pba_offset: (pba & !MSIX_BIR_MASK) as u64,
                    entries: vec![
                        MsixEntry {
                            address: 0,
                            data: 0,
                            masked: true,
                            pending: false,
                        };
                        vectors
                    ],
                    enabled: false,
                    function_masked: false,
                }
            });
        Ok(PassthroughFunction {
            device,
            bus,
            devfn,
            multi_function: false,
            bars,
            command: 0,
            interrupt_line: 0,
            header,
            capabilities,
            msix,
            raised_since_invalidation: false,
        })
    }

    /// The device's capabilities that are passed on, linked to each other in their order.
    fn kept_capabilities(
        header: &[u8; HEADER_BYTES],
        device: &mut dyn PassthroughDevice,
    ) -> Vec<(usize, usize, u8)> {
        let status = u16::from_le_bytes([header[CFG_STATUS], header[CFG_STATUS + 1]]);
        let mut kept = Vec::new();
        if status & STATUS_CAPABILITIES_LIST == 0 {
            return kept;
        }
        let mut at = (header[CFG_CAPABILITIES_POINTER] & !0b11) as usize;
        for _ in 0..MAX_CAPABILITIES {
            if !(HEADER_BYTES..CONFIG_SPACE_SIZE).contains(&at) {
                break;
            }
            let id_and_next = device.config_read(at as u16, 2);
            let id = id_and_next as u8;
            if let Some(&(_, bytes)) = KEPT_CAPABILITIES.iter().find(|(kept, _)| *kept == id)
                && at + bytes <= CONFIG_SPACE_SIZE
            {
                kept.push((at, bytes, 0));
            }
            at = ((id_and_next >> 8) as u8 & !0b11) as usize;
        }
        for index in 1..kept.len() {
            let next = kept[index].0 as u8;
            kept[index - 1].2 = next;
        }
        kept
    }

    pub fn device(&mut self) -> &mut dyn PassthroughDevice {
        &mut *self.device
    }

    pub fn into_device(self) -> Box<dyn PassthroughDevice> {
        self.device
    }

    /// One dword of the guest's config space, `reg` dword-aligned and below 256.
    pub fn config_read_dword(&mut self, reg: usize) -> u32 {
        if reg < HEADER_BYTES {
            return self.header_dword(reg);
        }
        let Some(&(at, bytes, next)) = self
            .capabilities
            .iter()
            .find(|(at, bytes, _)| (*at..*at + bytes).contains(&reg))
        else {
            return 0;
        };
        let mut value = self.device.config_read(reg as u16, 4).to_le_bytes();
        // Bytes of the dword past the capability belong to whatever the device has there, which
        // the guest must not see.
        for (lane, byte) in value.iter_mut().enumerate() {
            let offset = reg + lane;
            if offset >= at + bytes {
                *byte = 0;
            } else if offset == at + CAP_NEXT_FIELD {
                *byte = next;
            }
        }
        if let Some(msix) = &self.msix
            && msix.capability == at
            && reg == at
        {
            let control = msix.control().to_le_bytes();
            value[MSIX_CONTROL_FIELD] = control[0];
            value[MSIX_CONTROL_FIELD + 1] = control[1];
        }
        u32::from_le_bytes(value)
    }

    fn header_dword(&self, reg: usize) -> u32 {
        match reg {
            CFG_COMMAND => {
                let status =
                    u16::from_le_bytes([self.header[CFG_STATUS], self.header[CFG_STATUS + 1]]);
                let status = if self.capabilities.is_empty() {
                    status & !STATUS_CAPABILITIES_LIST
                } else {
                    status | STATUS_CAPABILITIES_LIST
                };
                self.command as u32 | (status as u32) << 16
            }
            CFG_BAR0..CFG_BARS_END => self.bar_register((reg - CFG_BAR0) / BAR_BYTES),
            CFG_CAPABILITIES_POINTER => self.capabilities.first().map_or(0, |(at, ..)| *at as u32),
            // Line as the guest wrote it, pin 0: no INTx.
            CFG_INTERRUPT_LINE => self.interrupt_line as u32,
            // The expansion ROM (0x30) and the reserved dwords read as absent.
            CFG_VENDOR_ID | CFG_REVISION | CFG_SUBSYSTEM_VENDOR_ID => dword(&self.header, reg),
            CFG_CACHE_LINE_SIZE => {
                let header_type = if self.multi_function {
                    HEADER_MULTI_FUNCTION
                } else {
                    HEADER_TYPE_ENDPOINT
                };
                dword(&self.header, reg) & CACHE_LINE_AND_LATENCY_MASK
                    | (header_type as u32) << HEADER_TYPE_SHIFT
            }
            _ => 0,
        }
    }

    /// The BAR register at `index` as the guest reads it: its base with the type bits, or the
    /// upper half of the 64-bit BAR before it.
    fn bar_register(&self, index: usize) -> u32 {
        if let Some(bar) = self.bars[index] {
            let mut flags = 0;
            if bar.host.is_64bit {
                flags |= BAR_MEMORY_64_BIT;
            }
            if bar.host.prefetchable {
                flags |= BAR_PREFETCHABLE;
            }
            return (bar.base as u32 & !BAR_FLAG_BITS) | flags;
        }
        match index.checked_sub(1).and_then(|lower| self.bars[lower]) {
            Some(bar) if bar.host.is_64bit => (bar.base >> 32) as u32,
            _ => 0,
        }
    }

    /// A guest config write of `size` bytes at `reg` (not crossing a dword).
    pub fn config_write(&mut self, reg: usize, size: usize, value: u32) {
        let aligned = reg & !3;
        let shift = 8 * (reg - aligned);
        let mask = if size == 4 {
            u32::MAX
        } else {
            ((1u32 << (8 * size)) - 1) << shift
        };
        let merge = |old: u32| (old & !mask) | ((value << shift) & mask);
        match aligned {
            CFG_COMMAND => {
                // Status is read-only here (its error bits are write-one-to-clear on the device,
                // which keeps them).
                let old = self.command as u32;
                let command = merge(old) as u16 & COMMAND_WRITABLE;
                if command != self.command {
                    self.command = command;
                    self.write_host_command();
                }
            }
            CFG_BAR0..CFG_BARS_END => {
                let index = (aligned - CFG_BAR0) / BAR_BYTES;
                let written = merge(self.bar_register(index));
                self.write_bar(index, written);
            }
            CFG_INTERRUPT_LINE => self.interrupt_line = merge(self.interrupt_line as u32) as u8,
            _ => self.capability_write(aligned, merge),
        }
    }

    fn write_bar(&mut self, index: usize, written: u32) {
        if let Some(bar) = &mut self.bars[index] {
            // The bits below the size read back as zero: what makes the all-ones sizing write
            // return the size.
            let size_mask = !(bar.host.size - 1);
            let low = (written & !BAR_FLAG_BITS) as u64;
            bar.base = ((bar.base & !0xffff_ffff) | low) & size_mask;
        } else if let Some(bar) = index
            .checked_sub(1)
            .and_then(|lower| self.bars[lower].as_mut())
            && bar.host.is_64bit
        {
            let size_mask = !(bar.host.size - 1);
            bar.base = ((bar.base & 0xffff_ffff) | ((written as u64) << 32)) & size_mask;
        }
    }

    /// Writes into the capabilities: the MSI-X control word reaches the library's MSI-X state,
    /// anything else is dropped (see the module comment).
    fn capability_write(&mut self, aligned: usize, merge: impl Fn(u32) -> u32) {
        let Some(msix) = &mut self.msix else {
            return;
        };
        if aligned != msix.capability {
            return;
        }
        let old = (msix.control() as u32) << 16;
        let control = (merge(old) >> 16) as u16;
        let enabled = control & MSIX_CONTROL_ENABLE != 0;
        msix.function_masked = control & MSIX_CONTROL_FUNCTION_MASK != 0;
        if enabled != msix.enabled {
            msix.enabled = enabled;
            self.device.set_msix_enabled(enabled);
        }
    }

    /// The device's own command register follows the guest's memory and bus-master bits, never
    /// with INTx or I/O space.
    fn write_host_command(&mut self) {
        let host =
            (self.command & (COMMAND_MEMORY_SPACE | COMMAND_BUS_MASTER)) | COMMAND_INTX_DISABLE;
        debug_assert_eq!(host & COMMAND_IO_SPACE, 0);
        self.device.config_write(CFG_COMMAND as u16, 2, host as u32);
    }

    /// The BAR and offset `phys_addr` falls in, if the guest has memory decoding on.
    fn decode(&self, phys_addr: u64) -> Option<(u8, u64)> {
        if self.command & COMMAND_MEMORY_SPACE == 0 {
            return None;
        }
        self.bars.iter().enumerate().find_map(|(index, bar)| {
            let bar = bar.as_ref()?;
            // A guest that sizes a 64-bit BAR with decoding on has it end at 2^64.
            let offset = phys_addr.wrapping_sub(bar.base);
            (bar.base != 0 && offset < bar.host.size).then_some((index as u8, offset))
        })
    }

    pub fn decodes(&self, phys_addr: u64) -> bool {
        self.decode(phys_addr).is_some()
    }

    /// Which of the MSI-X structures `(bar, offset)` is in: the table or the PBA, with the
    /// offset into it.
    fn msix_region(&self, bar: u8, offset: u64) -> Option<(bool, u64)> {
        let msix = self.msix.as_ref()?;
        if bar == msix.table_bar
            && (msix.table_offset..msix.table_offset + msix.table_bytes()).contains(&offset)
        {
            return Some((true, offset - msix.table_offset));
        }
        if bar == msix.pba_bar
            && (msix.pba_offset..msix.pba_offset + msix.pba_bytes()).contains(&offset)
        {
            return Some((false, offset - msix.pba_offset));
        }
        None
    }

    pub fn mmio_read(&mut self, phys_addr: u64, size: u8) -> Option<u64> {
        let (bar, offset) = self.decode(phys_addr)?;
        if let Some((table, at)) = self.msix_region(bar, offset) {
            let msix = self.msix.as_ref()?;
            // Composed from dwords, so a qword read of an address pair works too.
            let mut value = 0u64;
            for byte in 0..size as u64 {
                let position = at + byte;
                let dword = if table {
                    msix.table_read_dword(position & !3)
                } else {
                    msix.pba_read_dword(position & !3)
                };
                value |= ((dword >> (8 * (position & 3))) as u8 as u64) << (8 * byte);
            }
            return Some(value);
        }
        Some(self.device.bar_read(bar, offset, size))
    }

    /// False when nothing here decodes `phys_addr`.
    pub fn mmio_write(&mut self, phys_addr: u64, size: u8, value: u64) -> bool {
        let Some((bar, offset)) = self.decode(phys_addr) else {
            return false;
        };
        match self.msix_region(bar, offset) {
            Some((true, at)) => {
                let msix = self.msix.as_mut().unwrap();
                for byte in 0..size as u64 {
                    let position = at + byte;
                    let aligned = position & !3;
                    let lane = 8 * (position & 3);
                    let old = msix.table_read_dword(aligned);
                    let new =
                        (old & !(0xff << lane)) | (((value >> (8 * byte)) as u8 as u32) << lane);
                    msix.table_write_dword(aligned, new);
                }
            }
            // The PBA is read-only.
            Some((false, _)) => {}
            None => self.device.bar_write(bar, offset, size, value),
        }
        true
    }

    /// Takes the device's interrupts and appends the messages due to `messages`; pending
    /// vectors the guest has since unmasked go too. Every page with translated code counts as
    /// rewritten once an interrupt came (see the module comment).
    pub fn poll(&mut self, mem: &mut GuestMem, messages: &mut Vec<InterruptRequest>) {
        let PassthroughFunction {
            device,
            msix,
            raised_since_invalidation,
            ..
        } = self;
        device.take_interrupts(&mut |vector| {
            *raised_since_invalidation = true;
            if let Some(entry) = msix
                .as_mut()
                .and_then(|msix| msix.entries.get_mut(vector as usize))
            {
                entry.pending = true;
            }
        });
        if core::mem::take(&mut self.raised_since_invalidation) {
            mem.assume_code_pages_written();
        }
        let Some(msix) = &mut self.msix else {
            return;
        };
        for vector in 0..msix.entries.len() {
            if let Some((address, data)) = msix.deliverable(vector) {
                messages.push(InterruptRequest {
                    requester: (self.bus as u16) << 8 | self.devfn as u16,
                    address,
                    data,
                });
            }
        }
    }

    /// The machine reset or ended: the device stops, and the guest's view starts over.
    pub fn reset(&mut self) {
        self.device.reset();
        self.command = 0;
        if let Some(msix) = &mut self.msix {
            msix.enabled = false;
            msix.function_masked = false;
            msix.entries.fill(MsixEntry {
                address: 0,
                data: 0,
                masked: true,
                pending: false,
            });
        }
    }
}

/// Whether `devices` can go on the bus beside `virtio_functions` virtio devices: endpoints with
/// power-of-two BARs that all fit in the passthrough window, together.
pub(crate) fn check(
    devices: &mut [Box<dyn PassthroughDevice>],
    virtio_functions: usize,
    e1000e_nics: usize,
) -> Result<(), String> {
    super::pci::PassthroughLayout::new(devices, virtio_functions, e1000e_nics).map(|_| ())
}

impl PassthroughFunction {
    /// What `new` reads, without taking the device: `place` is called for each BAR as `new`
    /// would.
    pub fn check(
        device: &mut dyn PassthroughDevice,
        place: &mut dyn FnMut(PassthroughBar) -> Option<u64>,
    ) -> Result<(), Refusal> {
        if device.config_read(CFG_HEADER_TYPE as u16, 1) as u8 & !HEADER_MULTI_FUNCTION
            != HEADER_TYPE_ENDPOINT
        {
            return Err(Refusal::NotAnEndpoint);
        }
        let mut index = 0;
        while index < BAR_COUNT {
            if let Some(bar) = device.bar(index as u8) {
                if !bar.size.is_power_of_two() {
                    return Err(Refusal::BarSize(index as u8));
                }
                place(bar);
                if bar.is_64bit {
                    index += 1;
                }
            }
            index += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::guestmem::GuestMem;
    use crate::sync::{Arc, Mutex};

    const VENDOR_DEVICE: u32 = 0x5845_1b36;
    /// Class 01h/08h/02h (NVM Express), revision 2.
    const CLASS_REVISION: u32 = 0x0108_0202;
    const SUBSYSTEM: u32 = 0x1100_1af4;
    const CAP_MSI: u8 = 0x05;
    const CAP_VENDOR: u8 = 0x09;
    /// The device's capabilities: MSI at 0x40, PM at 0x50, vendor at 0x60, MSI-X at 0x70, PCIe
    /// at 0x80.
    const PM_AT: usize = 0x50;
    const MSIX_AT: usize = 0x70;
    const PCIE_AT: usize = 0x80;
    const VECTORS: usize = 4;
    const TABLE_OFFSET: u64 = 0x2000;
    const PBA_OFFSET: u64 = 0x3000;
    const BAR0_SIZE: u64 = 0x4000;
    const BAR2_SIZE: u64 = 0x1_0000;
    const MSI_ADDRESS: u64 = 0xfee0_0000;
    const MSI_DATA: u32 = 0x41;
    const DEVFN: u8 = 3 << 3;

    #[derive(Default)]
    struct Seen {
        config_writes: Vec<(u16, u8, u32)>,
        bar_reads: Vec<(u8, u64, u8)>,
        bar_writes: Vec<(u8, u64, u8, u64)>,
        msix_enabled: Vec<bool>,
        raised: Vec<u16>,
        ram: Vec<Vec<GuestRamRegion>>,
        resets: usize,
    }

    struct FakeDevice {
        config: [u8; 4096],
        bars: [Option<PassthroughBar>; 6],
        seen: Arc<Mutex<Seen>>,
    }

    fn capability(config: &mut [u8; 4096], at: usize, id: u8, next: usize) {
        config[at] = id;
        config[at + 1] = next as u8;
    }

    impl FakeDevice {
        fn new() -> (FakeDevice, Arc<Mutex<Seen>>) {
            let mut config = [0u8; 4096];
            config[0..4].copy_from_slice(&VENDOR_DEVICE.to_le_bytes());
            config[CFG_STATUS] = STATUS_CAPABILITIES_LIST as u8;
            config[8..12].copy_from_slice(&CLASS_REVISION.to_le_bytes());
            config[0x2c..0x30].copy_from_slice(&SUBSYSTEM.to_le_bytes());
            config[CFG_CAPABILITIES_POINTER] = 0x40;
            // The device's interrupt pin is A; the guest must see none.
            config[0x3d] = 1;
            capability(&mut config, 0x40, CAP_MSI, PM_AT);
            capability(&mut config, PM_AT, CAP_ID_POWER_MANAGEMENT, 0x60);
            config[PM_AT + 2] = 0x03;
            capability(&mut config, 0x60, CAP_VENDOR, MSIX_AT);
            capability(&mut config, MSIX_AT, CAP_ID_MSIX, PCIE_AT);
            let control = (VECTORS as u16 - 1).to_le_bytes();
            config[MSIX_AT + 2..MSIX_AT + 4].copy_from_slice(&control);
            config[MSIX_AT + 4..MSIX_AT + 8].copy_from_slice(&(TABLE_OFFSET as u32).to_le_bytes());
            config[MSIX_AT + 8..MSIX_AT + 12].copy_from_slice(&(PBA_OFFSET as u32).to_le_bytes());
            capability(&mut config, PCIE_AT, CAP_ID_PCI_EXPRESS, 0);
            config[PCIE_AT + 2] = 0x02;
            // Something after the PCIe capability the guest must not see.
            config[0xc0] = 0xee;
            let mut bars = [None; 6];
            bars[0] = Some(PassthroughBar {
                size: BAR0_SIZE,
                is_64bit: true,
                prefetchable: false,
            });
            bars[2] = Some(PassthroughBar {
                size: BAR2_SIZE,
                is_64bit: false,
                prefetchable: true,
            });
            let seen = Arc::new(Mutex::new(Seen::default()));
            (
                FakeDevice {
                    config,
                    bars,
                    seen: seen.clone(),
                },
                seen,
            )
        }
    }

    impl PassthroughDevice for FakeDevice {
        fn config_read(&mut self, offset: u16, size: u8) -> u32 {
            let at = offset as usize;
            let mut bytes = [0u8; 4];
            bytes[..size as usize].copy_from_slice(&self.config[at..at + size as usize]);
            u32::from_le_bytes(bytes)
        }
        fn config_write(&mut self, offset: u16, size: u8, value: u32) {
            self.seen
                .lock()
                .unwrap()
                .config_writes
                .push((offset, size, value));
        }
        fn bar(&self, index: u8) -> Option<PassthroughBar> {
            self.bars[index as usize]
        }
        fn bar_read(&mut self, index: u8, offset: u64, size: u8) -> u64 {
            self.seen
                .lock()
                .unwrap()
                .bar_reads
                .push((index, offset, size));
            0x1234_5678_9abc_def0
        }
        fn bar_write(&mut self, index: u8, offset: u64, size: u8, value: u64) {
            self.seen
                .lock()
                .unwrap()
                .bar_writes
                .push((index, offset, size, value));
        }
        fn set_msix_enabled(&mut self, enabled: bool) {
            self.seen.lock().unwrap().msix_enabled.push(enabled);
        }
        fn take_interrupts(&mut self, raised: &mut dyn FnMut(u16)) {
            for vector in core::mem::take(&mut self.seen.lock().unwrap().raised) {
                raised(vector);
            }
        }
        fn guest_ram(&mut self, regions: &[GuestRamRegion]) {
            self.seen.lock().unwrap().ram.push(regions.to_vec());
        }
        fn reset(&mut self) {
            self.seen.lock().unwrap().resets += 1;
        }
    }

    fn function() -> (PassthroughFunction, Arc<Mutex<Seen>>) {
        let (device, seen) = FakeDevice::new();
        let mut placer = crate::dev::pci::BarPlacer::new(0);
        let function =
            PassthroughFunction::new(Box::new(device), (0, DEVFN), &mut |bar| placer.place(bar))
                .unwrap();
        (function, seen)
    }

    fn bar_base(function: &mut PassthroughFunction, index: usize) -> u64 {
        (function.config_read_dword(CFG_BAR0 + 4 * index) & !BAR_FLAG_BITS) as u64
    }

    /// Memory decoding and bus mastering on, as a driver leaves them.
    fn enable(function: &mut PassthroughFunction) {
        function.config_write(
            CFG_COMMAND,
            2,
            (COMMAND_MEMORY_SPACE | COMMAND_BUS_MASTER) as u32,
        );
    }

    fn msix_entry_address(function: &mut PassthroughFunction, vector: u64) -> u64 {
        bar_base(function, 0) + TABLE_OFFSET + vector * MSIX_ENTRY_BYTES
    }

    /// Fills vector `vector`'s table entry, unmasked, and turns MSI-X on.
    fn program_vector(function: &mut PassthroughFunction, vector: u64) {
        let entry = msix_entry_address(function, vector);
        function.mmio_write(entry, 8, MSI_ADDRESS);
        function.mmio_write(entry + MSIX_ENTRY_DATA, 4, MSI_DATA as u64);
        function.mmio_write(entry + MSIX_ENTRY_VECTOR_CONTROL, 4, 0);
        function.config_write(MSIX_AT + 2, 2, MSIX_CONTROL_ENABLE as u32);
    }

    fn poll(function: &mut PassthroughFunction) -> Vec<InterruptRequest> {
        let mut ram = vec![0u8; 4096 * 4];
        let flags = [0u8; 4];
        let mut mem = GuestMem::new(&mut ram, &flags);
        let mut messages = Vec::new();
        function.poll(&mut mem, &mut messages);
        messages
    }

    #[test]
    fn a_64_bit_bar_sized_with_decoding_on_ends_at_the_top_of_the_address_space() {
        let (mut function, _) = function();
        enable(&mut function);
        let assigned = bar_base(&mut function, 0);
        for register in [CFG_BAR0, CFG_BAR0 + 4] {
            function.config_write(register, 4, u32::MAX);
        }
        assert!(!function.decodes(assigned));
        assert!(function.decodes(u64::MAX - BAR0_SIZE + 1));
        assert!(function.decodes(u64::MAX));
        assert!(!function.decodes(0));
    }

    #[test]
    fn the_guest_sees_the_devices_ids_and_class_but_no_interrupt_pin_or_rom() {
        let (mut function, _) = function();
        assert_eq!(function.config_read_dword(CFG_VENDOR_ID), VENDOR_DEVICE);
        assert_eq!(function.config_read_dword(CFG_REVISION), CLASS_REVISION);
        assert_eq!(
            function.config_read_dword(CFG_SUBSYSTEM_VENDOR_ID),
            SUBSYSTEM
        );
        assert_eq!(function.config_read_dword(CFG_INTERRUPT_LINE), 0);
        assert_eq!(function.config_read_dword(0x30), 0, "no expansion ROM");
        assert_eq!(
            function.config_read_dword(CFG_CACHE_LINE_SIZE) >> 16,
            0,
            "header type 0"
        );
    }

    #[test]
    fn the_capability_list_keeps_power_management_msix_and_pci_express_only() {
        let (mut function, _) = function();
        assert_ne!(
            function.config_read_dword(CFG_COMMAND) >> 16 & STATUS_CAPABILITIES_LIST as u32,
            0
        );
        let mut at = function.config_read_dword(CFG_CAPABILITIES_POINTER) as usize;
        let mut ids = Vec::new();
        while at != 0 {
            let header = function.config_read_dword(at);
            ids.push((at, header as u8));
            at = (header >> 8) as u8 as usize;
        }
        assert_eq!(
            ids,
            [
                (PM_AT, CAP_ID_POWER_MANAGEMENT),
                (MSIX_AT, CAP_ID_MSIX),
                (PCIE_AT, CAP_ID_PCI_EXPRESS)
            ]
        );
        assert_eq!(function.config_read_dword(0x40), 0, "MSI is hidden");
        assert_eq!(
            function.config_read_dword(0x60),
            0,
            "vendor capability is hidden"
        );
        assert_eq!(
            function.config_read_dword(0xc0),
            0,
            "nor is anything past the list read"
        );
        assert_eq!(
            function.config_read_dword(PM_AT) >> 16,
            0x03,
            "kept ones read through"
        );
    }

    #[test]
    fn writes_into_kept_capabilities_never_reach_the_device() {
        let (mut function, seen) = function();
        // D3hot through the PM control register, and a PCIe device control write.
        function.config_write(PM_AT + 4, 2, 0x3);
        function.config_write(PCIE_AT + 8, 2, 0xffff);
        assert!(seen.lock().unwrap().config_writes.is_empty());
    }

    #[test]
    fn bars_are_placed_in_the_window_and_size_like_real_ones() {
        let (mut function, _) = function();
        let bar0 = function.config_read_dword(CFG_BAR0);
        assert_eq!(bar0 & BAR_FLAG_BITS, BAR_MEMORY_64_BIT);
        assert_eq!(bar0 as u64 & !(BAR_FLAG_BITS as u64), PASSTHROUGH_START);
        assert_eq!(
            function.config_read_dword(CFG_BAR0 + 4),
            0,
            "upper half of BAR 0"
        );
        let bar2 = function.config_read_dword(CFG_BAR0 + 8);
        assert_eq!(bar2 & BAR_FLAG_BITS, BAR_PREFETCHABLE);
        assert_eq!(
            (bar2 & !BAR_FLAG_BITS) as u64 % BAR2_SIZE,
            0,
            "naturally aligned"
        );
        function.config_write(CFG_BAR0 + 8, 4, u32::MAX);
        assert_eq!(
            function.config_read_dword(CFG_BAR0 + 8),
            !(BAR2_SIZE as u32 - 1) & !BAR_FLAG_BITS | BAR_PREFETCHABLE
        );
        function.config_write(CFG_BAR0 + 4, 4, u32::MAX);
        assert_eq!(function.config_read_dword(CFG_BAR0 + 4), u32::MAX);
        assert_eq!(
            function.config_read_dword(CFG_BAR0 + 12),
            0,
            "unimplemented BAR"
        );
    }

    /// The window starts a page above the virtio BARs, where the EHCI controller's register block
    /// is; BAR 0, 16 KiB, is placed at the first multiple of its size after that.
    const PASSTHROUGH_START: u64 = (crate::dev::pci::MMIO_BASE
        + crate::dev::pci::MAX_VIRTIO_FUNCTIONS as u64 * crate::dev::pci::BAR_SIZE
        + 0x1000
        + BAR0_SIZE
        - 1)
        & !(BAR0_SIZE - 1);

    #[test]
    fn every_header_dword_reads_and_writes_without_trouble() {
        let (mut function, seen) = function();
        for reg in (0..HEADER_BYTES).step_by(4) {
            function.config_read_dword(reg);
        }
        // The CardBus CIS pointer, right after the BARs, is not a seventh BAR.
        function.config_write(0x28, 4, u32::MAX);
        assert_eq!(function.config_read_dword(0x28), 0);
        assert!(seen.lock().unwrap().config_writes.is_empty());
    }

    #[test]
    fn the_command_register_reaches_the_device_with_intx_off_and_no_io_space() {
        let (mut function, seen) = function();
        function.config_write(CFG_COMMAND, 2, 0xffff);
        assert_eq!(
            seen.lock().unwrap().config_writes,
            [(
                CFG_COMMAND as u16,
                2,
                (COMMAND_MEMORY_SPACE | COMMAND_BUS_MASTER | COMMAND_INTX_DISABLE) as u32
            )]
        );
        assert_eq!(
            function.config_read_dword(CFG_COMMAND) as u16,
            COMMAND_WRITABLE,
            "the guest reads back what it may set"
        );
    }

    #[test]
    fn bar_accesses_reach_the_device_at_their_offset_only_with_decoding_on() {
        let (mut function, seen) = function();
        let base = bar_base(&mut function, 2);
        assert_eq!(function.mmio_read(base + 0x10, 4), None);
        enable(&mut function);
        assert_eq!(
            function.mmio_read(base + 0x10, 8),
            Some(0x1234_5678_9abc_def0)
        );
        assert!(function.mmio_write(base + 0x20, 4, 7));
        assert!(!function.mmio_write(base + BAR2_SIZE, 4, 7));
        let seen = seen.lock().unwrap();
        assert_eq!(seen.bar_reads, [(2, 0x10, 8)]);
        assert_eq!(seen.bar_writes, [(2, 0x20, 4, 7)]);
    }

    #[test]
    fn the_msix_table_is_the_guests_and_never_reaches_the_device() {
        let (mut function, seen) = function();
        enable(&mut function);
        let entry = msix_entry_address(&mut function, 1);
        assert_eq!(
            function.mmio_read(entry + MSIX_ENTRY_VECTOR_CONTROL, 4),
            Some(MSIX_VECTOR_MASKED as u64),
            "masked from reset"
        );
        function.mmio_write(entry, 8, MSI_ADDRESS | 0x1_0000_0000);
        function.mmio_write(entry + MSIX_ENTRY_DATA, 4, MSI_DATA as u64);
        assert_eq!(
            function.mmio_read(entry, 8),
            Some(MSI_ADDRESS | 0x1_0000_0000)
        );
        assert_eq!(
            function.mmio_read(entry + MSIX_ENTRY_DATA, 2),
            Some(MSI_DATA as u64)
        );
        let seen = seen.lock().unwrap();
        assert!(seen.bar_writes.is_empty() && seen.bar_reads.is_empty());
    }

    #[test]
    fn turning_msix_on_and_off_tells_the_device() {
        let (mut function, seen) = function();
        function.config_write(MSIX_AT + 2, 2, MSIX_CONTROL_ENABLE as u32);
        function.config_write(
            MSIX_AT + 2,
            2,
            (MSIX_CONTROL_ENABLE | MSIX_CONTROL_FUNCTION_MASK) as u32,
        );
        function.config_write(MSIX_AT, 4, 0);
        assert_eq!(seen.lock().unwrap().msix_enabled, [true, false]);
        assert_eq!(
            function.config_read_dword(MSIX_AT) >> 16,
            VECTORS as u32 - 1,
            "the table size reads back, enable and mask clear"
        );
    }

    #[test]
    fn a_raised_vector_sends_the_guests_message() {
        let (mut function, seen) = function();
        enable(&mut function);
        program_vector(&mut function, 2);
        seen.lock().unwrap().raised.push(2);
        let messages = poll(&mut function);
        assert_eq!(messages.len(), 1);
        assert_eq!(
            (messages[0].requester, messages[0].address, messages[0].data),
            (DEVFN as u16, MSI_ADDRESS, MSI_DATA)
        );
        assert!(poll(&mut function).is_empty(), "once");
    }

    #[test]
    fn a_masked_vector_waits_in_the_pba_until_unmasked() {
        let (mut function, seen) = function();
        enable(&mut function);
        program_vector(&mut function, 1);
        let entry = msix_entry_address(&mut function, 1);
        function.mmio_write(
            entry + MSIX_ENTRY_VECTOR_CONTROL,
            4,
            MSIX_VECTOR_MASKED as u64,
        );
        seen.lock().unwrap().raised.push(1);
        assert!(poll(&mut function).is_empty());
        let pba = bar_base(&mut function, 0) + PBA_OFFSET;
        assert_eq!(function.mmio_read(pba, 8), Some(0b10));
        function.mmio_write(entry + MSIX_ENTRY_VECTOR_CONTROL, 4, 0);
        assert_eq!(poll(&mut function).len(), 1);
        assert_eq!(function.mmio_read(pba, 8), Some(0));
    }

    #[test]
    fn the_function_mask_holds_every_vector_back() {
        let (mut function, seen) = function();
        enable(&mut function);
        program_vector(&mut function, 0);
        function.config_write(
            MSIX_AT + 2,
            2,
            (MSIX_CONTROL_ENABLE | MSIX_CONTROL_FUNCTION_MASK) as u32,
        );
        seen.lock().unwrap().raised.push(0);
        assert!(poll(&mut function).is_empty());
        function.config_write(MSIX_AT + 2, 2, MSIX_CONTROL_ENABLE as u32);
        assert_eq!(poll(&mut function).len(), 1);
    }

    #[test]
    fn an_interrupt_makes_every_code_page_count_as_rewritten() {
        let (mut function, seen) = function();
        let mut ram = vec![0u8; 4096 * 4];
        let flags = [0u8, 1, 0, 1];
        let mut messages = Vec::new();
        let mut mem = GuestMem::new(&mut ram, &flags);
        function.poll(&mut mem, &mut messages);
        assert!(
            mem.code_pages_written.is_empty(),
            "nothing raised, nothing assumed"
        );
        seen.lock().unwrap().raised.push(0);
        function.poll(&mut mem, &mut messages);
        assert_eq!(mem.code_pages_written, [1, 3]);
    }

    #[test]
    fn a_reset_stops_the_device_and_masks_the_guests_table_again() {
        let (mut function, seen) = function();
        enable(&mut function);
        program_vector(&mut function, 0);
        function.reset();
        assert_eq!(seen.lock().unwrap().resets, 1);
        assert_eq!(function.config_read_dword(CFG_COMMAND) as u16, 0);
        enable(&mut function);
        let entry = msix_entry_address(&mut function, 0);
        assert_eq!(
            function.mmio_read(entry + MSIX_ENTRY_VECTOR_CONTROL, 4),
            Some(MSIX_VECTOR_MASKED as u64)
        );
    }

    #[test]
    fn bridges_and_odd_bars_are_refused_and_multi_function_devices_taken() {
        let (mut device, _) = FakeDevice::new();
        device.config[CFG_HEADER_TYPE] = 0x81;
        let mut devices: Vec<Box<dyn PassthroughDevice>> = vec![Box::new(device)];
        assert!(check(&mut devices, 0, 0).unwrap_err().contains("endpoints"));
        let (mut device, _) = FakeDevice::new();
        device.config[CFG_HEADER_TYPE] = 0x80;
        let mut devices: Vec<Box<dyn PassthroughDevice>> = vec![Box::new(device)];
        assert!(check(&mut devices, 0, 0).is_ok());
        let (mut device, _) = FakeDevice::new();
        device.bars[2] = Some(PassthroughBar {
            size: 0x3000,
            is_64bit: false,
            prefetchable: false,
        });
        let mut devices: Vec<Box<dyn PassthroughDevice>> = vec![Box::new(device)];
        assert!(check(&mut devices, 0, 0).unwrap_err().contains("BAR 2"));
    }

    #[test]
    fn bars_that_do_not_fit_the_window_are_refused() {
        let (mut device, _) = FakeDevice::new();
        device.bars[2] = Some(PassthroughBar {
            size: 1 << 30,
            is_64bit: false,
            prefetchable: true,
        });
        let mut devices: Vec<Box<dyn PassthroughDevice>> = vec![Box::new(device)];
        assert!(
            check(&mut devices, 0, 0)
                .unwrap_err()
                .contains("do not fit")
        );
        let (device, _) = FakeDevice::new();
        let mut devices: Vec<Box<dyn PassthroughDevice>> = vec![Box::new(device)];
        assert!(check(&mut devices, 0, 0).is_ok());
    }

    #[test]
    fn only_a_machine_with_e1000e_nics_gives_up_the_top_of_the_window() {
        // 256 MiB lands at 0xD000_0000 and ends at the window's end, so it fits only while no
        // e1000e BARs take the window's top 8 MiB.
        let big = || {
            let (mut device, _) = FakeDevice::new();
            device.bars[2] = Some(PassthroughBar {
                size: 256 << 20,
                is_64bit: false,
                prefetchable: false,
            });
            let devices: Vec<Box<dyn PassthroughDevice>> = vec![Box::new(device)];
            devices
        };
        assert!(check(&mut big(), 0, 0).is_ok());
        assert!(check(&mut big(), 0, 1).unwrap_err().contains("do not fit"));
    }
}
