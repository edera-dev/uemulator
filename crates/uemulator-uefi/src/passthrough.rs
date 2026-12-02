//! The host side of PCI passthrough (`docs/plans/36-arm64-metal.md`, M3 and M4): a physical PCI
//! function handed to the emulated machine (`uemulator::PassthroughDevice`).
//!
//! The library calls into this from any vCPU thread, and those run on processors that must not
//! call the firmware (`mp.rs`), so after `open` nothing here does: config space is reached
//! through the segment's ECAM (from the ACPI MCFG) and the BARs at the addresses the firmware
//! gave them, both as plain device-memory loads and stores. The firmware is used once, on the
//! boot processor, to disconnect its own drivers from the device.
//!
//! DMA goes through the IOMMU the ACPI tables put the device behind: an SMMUv3 found in the
//! IORT on arm64 (`smmu.rs`), an Intel VT-d unit found in the DMAR (`vtd.rs`) or an AMD IOMMU
//! found in the IVRS (`amdvi.rs`) on x86. Device
//! address = guest-physical address, mapped onto the host memory holding guest RAM. Interrupts
//! do not go to the host's interrupt controller, which the firmware owns: every vector of the
//! device's real MSI-X table targets a slot of a doorbell page the IOMMU maps for it, so an
//! interrupt is a 4-byte DMA write into RAM, and `take_interrupts` collects them from the device
//! thread's poll. On x86 the doorbell is kept outside 0xFEEx_xxxx, which VT-d and AMD-Vi would
//! take for an interrupt rather than a write.

use alloc::alloc::{Layout, alloc_zeroed};
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, Ordering};

use uefi::boot;
use uefi::proto::unsafe_protocol;
use uemulator::{GuestRamRegion, PassthroughBar, PassthroughDevice, PassthroughLocation};

use crate::acpi;
#[cfg(target_arch = "x86_64")]
use crate::amdvi::AmdVi;
use crate::config::PciLocation;
use crate::io_tables::PAGE_SIZE;
#[cfg(target_arch = "aarch64")]
use crate::smmu::Smmu;
#[cfg(target_arch = "x86_64")]
use crate::vtd::Vtd;

const CFG_COMMAND: usize = 0x04;
const CFG_STATUS: usize = 0x06;
const CFG_BAR0: usize = 0x10;
const CFG_CAPABILITIES_POINTER: usize = 0x34;
const BAR_COUNT: usize = 6;
const BAR_BYTES: usize = 4;
const BAR_IO_SPACE: u32 = 1 << 0;
const BAR_TYPE_64_BIT: u32 = 0b100;
const BAR_PREFETCHABLE: u32 = 1 << 3;
const BAR_FLAG_BITS: u32 = 0xf;
const COMMAND_INTX_DISABLE: u16 = 1 << 10;
const COMMAND_MEMORY_SPACE: u16 = 1 << 1;
const COMMAND_BUS_MASTER: u16 = 1 << 2;
const STATUS_CAPABILITIES_LIST: u16 = 1 << 4;
const CAP_ID_MSIX: u8 = 0x11;
const MAX_CAPABILITIES: usize = 48;
const CONFIG_HEADER_BYTES: usize = 0x40;
const CONFIG_SPACE_BYTES: usize = 0x100;
const MSIX_CONTROL_FIELD: usize = 2;
const MSIX_TABLE_FIELD: usize = 4;
const MSIX_CONTROL_TABLE_SIZE_MASK: u16 = 0x7ff;
const MSIX_CONTROL_FUNCTION_MASK: u16 = 1 << 14;
const MSIX_CONTROL_ENABLE: u16 = 1 << 15;
const MSIX_BIR_MASK: u32 = 0b111;
const MSIX_ENTRY_BYTES: u64 = 16;
const MSIX_ENTRY_ADDRESS_LOW: u64 = 0;
const MSIX_ENTRY_ADDRESS_HIGH: u64 = 4;
const MSIX_ENTRY_DATA: u64 = 8;
const MSIX_ENTRY_VECTOR_CONTROL: u64 = 12;
/// What a doorbell slot holds after the device rang it; any nonzero value would do.
const DOORBELL_RUNG: u32 = 1;
const DOORBELL_SLOT_BYTES: u64 = 4;
/// Doorbell pages sit at the top of the devices' address space, far above guest RAM, one
/// `DOORBELL_STRIDE` apart, for at most `MAX_DEVICES` devices behind one IOMMU.
const DOORBELL_STRIDE: u64 = 1 << 20;
const MAX_DEVICES: u64 = 64;
/// ECAM: bus, device and function select 1 MiB, 32 KiB and 4 KiB of the segment's window.
const ECAM_BUS_SHIFT: u32 = 20;
const ECAM_DEVICE_SHIFT: u32 = 15;
const ECAM_FUNCTION_SHIFT: u32 = 12;
/// A requester ID packs bus, device and function, as the SMMU's stream mapping and the IVRS's
/// device IDs take it.
const RID_BUS_SHIFT: u32 = 8;
const RID_DEVICE_SHIFT: u32 = 3;

/// `EFI_PCI_IO_PROTOCOL` (UEFI 2.10, 14.4), declared up to `GetLocation`, the only member used:
/// fifteen function pointers precede it (`Mem`, `Io` and `Pci` are pairs).
#[repr(C)]
struct PciIoProtocol {
    before_get_location: [usize; 14],
    get_location: unsafe extern "efiapi" fn(
        this: *const PciIoProtocol,
        segment: *mut usize,
        bus: *mut usize,
        device: *mut usize,
        function: *mut usize,
    ) -> uefi::Status,
}

#[repr(transparent)]
#[unsafe_protocol("4cf5b200-68b8-4ca5-9eec-b23e3f50029a")]
struct PciIo(PciIoProtocol);

/// How the IOMMU knows a device: an SMMUv3 by stream ID, a VT-d unit by requester ID, an AMD
/// IOMMU by the device ID the IVRS gives (the requester ID, or an alias of it).
#[derive(Clone, Copy)]
enum DeviceId {
    #[cfg(target_arch = "aarch64")]
    Stream(u32),
    #[cfg(target_arch = "x86_64")]
    Requester { bus: u8, devfn: u8 },
    #[cfg(target_arch = "x86_64")]
    AmdVi(u16),
}

/// Which IOMMU unit a device sits behind, and what it calls the device.
#[derive(Clone, Copy)]
struct Route {
    base: u64,
    device: DeviceId,
    /// The unit's own table walks snoop the CPU's caches (the SMMU's IORT flag, the IVHD's
    /// coherent flag; VT-d reads it from its ECAP itself).
    coherent_walks: bool,
}

/// The arm64 route: the IORT maps the requester ID through the root complex to an SMMUv3, and a
/// root complex whose DMA is not coherent is refused.
#[cfg(target_arch = "aarch64")]
fn route(location: PciLocation, _: &PassthroughLocation) -> Result<Route, String> {
    let iort = acpi::find_table(acpi::IORT_SIGNATURE)
        .ok_or("PCI passthrough needs an SMMUv3, and the ACPI tables have no IORT")?;
    let rid = (location.bus as u16) << RID_BUS_SHIFT
        | (location.device as u16) << RID_DEVICE_SHIFT
        | location.function as u16;
    let route = acpi::smmu_route(iort, location.segment, rid)
        .ok_or_else(|| format!("{location} is behind no SMMUv3: its DMA could reach any memory"))?;
    if !route.device_coherent {
        return Err(format!(
            "{location}: the root complex's DMA is not cache coherent, and x86 drivers never \
             clean caches"
        ));
    }
    Ok(Route {
        base: route.smmu_base,
        device: DeviceId::Stream(route.stream_id),
        coherent_walks: route.smmu_coherent,
    })
}

/// The x86 route: the DMAR's remapping unit for the device on Intel, the IVRS's IOMMU on AMD.
/// PCIe DMA on x86 snoops the caches.
#[cfg(target_arch = "x86_64")]
fn route(location: PciLocation, path: &PassthroughLocation) -> Result<Route, String> {
    let requester = (location.bus as u16) << RID_BUS_SHIFT
        | (location.device as u16) << RID_DEVICE_SHIFT
        | location.function as u16;
    if let Some(dmar) = acpi::find_table(acpi::DMAR_SIGNATURE) {
        let bridges: Vec<_> = path
            .bridges
            .iter()
            .map(|bridge| (bridge.bus, bridge.device, bridge.function))
            .collect();
        let base = acpi::vtd_unit(
            dmar,
            location.segment,
            (location.bus, location.device, location.function),
            &bridges,
        )
        .ok_or_else(|| {
            format!("{location} is behind no VT-d unit: its DMA could reach any memory")
        })?;
        return Ok(Route {
            base,
            device: DeviceId::Requester {
                bus: location.bus,
                devfn: location.device << RID_DEVICE_SHIFT | location.function,
            },
            coherent_walks: false,
        });
    }
    if let Some(ivrs) = acpi::find_table(acpi::IVRS_SIGNATURE) {
        let route = acpi::amdvi_route(ivrs, location.segment, requester).ok_or_else(|| {
            format!("{location} is behind no AMD IOMMU: its DMA could reach any memory")
        })?;
        return Ok(Route {
            base: route.base,
            device: DeviceId::AmdVi(route.device_id),
            coherent_walks: route.coherent,
        });
    }
    Err(
        "PCI passthrough on x86 needs an IOMMU, and the ACPI tables have neither a DMAR (Intel \
         VT-d) nor an IVRS (AMD-Vi): turn the IOMMU on in the firmware setup"
            .into(),
    )
}

/// The IOMMU unit itself.
enum Unit {
    #[cfg(target_arch = "aarch64")]
    Smmu(Smmu),
    #[cfg(target_arch = "x86_64")]
    Vtd(Vtd),
    #[cfg(target_arch = "x86_64")]
    AmdVi(AmdVi),
}

impl Unit {
    fn take_over(route: &Route) -> Result<Unit, String> {
        #[cfg(target_arch = "aarch64")]
        return Ok(Unit::Smmu(Smmu::take_over(
            route.base,
            route.coherent_walks,
        )?));
        #[cfg(target_arch = "x86_64")]
        return Ok(match route.device {
            DeviceId::Requester { .. } => Unit::Vtd(Vtd::take_over(route.base)?),
            DeviceId::AmdVi(_) => Unit::AmdVi(AmdVi::take_over(route.base, route.coherent_walks)?),
        });
    }

    fn input_bits(&self) -> u32 {
        match self {
            #[cfg(target_arch = "aarch64")]
            Unit::Smmu(_) => crate::io_tables::ARM_STAGE1_INPUT_BITS,
            #[cfg(target_arch = "x86_64")]
            Unit::Vtd(vtd) => vtd.input_bits(),
            #[cfg(target_arch = "x86_64")]
            Unit::AmdVi(amdvi) => amdvi.input_bits(),
        }
    }

    fn attach(&mut self, device: DeviceId) -> Result<(), String> {
        match (self, device) {
            #[cfg(target_arch = "aarch64")]
            (Unit::Smmu(smmu), DeviceId::Stream(stream)) => smmu.attach(stream),
            #[cfg(target_arch = "x86_64")]
            (Unit::Vtd(vtd), DeviceId::Requester { bus, devfn }) => vtd.attach(bus, devfn),
            #[cfg(target_arch = "x86_64")]
            (Unit::AmdVi(amdvi), DeviceId::AmdVi(device_id)) => amdvi.attach(device_id),
            #[cfg(target_arch = "x86_64")]
            _ => Err("the IOMMU names its devices differently than this one is named".into()),
        }
    }

    fn map(&mut self, mappings: &[(u64, u64, u64)]) -> Result<(), String> {
        match self {
            #[cfg(target_arch = "aarch64")]
            Unit::Smmu(smmu) => smmu.map(mappings),
            #[cfg(target_arch = "x86_64")]
            Unit::Vtd(vtd) => vtd.map(mappings),
            #[cfg(target_arch = "x86_64")]
            Unit::AmdVi(amdvi) => amdvi.map(mappings),
        }
    }

    fn block(&mut self) -> Result<(), String> {
        match self {
            #[cfg(target_arch = "aarch64")]
            Unit::Smmu(smmu) => smmu.block(),
            #[cfg(target_arch = "x86_64")]
            Unit::Vtd(vtd) => vtd.block(),
            #[cfg(target_arch = "x86_64")]
            Unit::AmdVi(amdvi) => amdvi.block(),
        }
    }
}

/// The address space every passed-through device behind one IOMMU unit shares: guest RAM, and
/// each device's doorbell page.
struct Domain {
    unit: Unit,
    base: u64,
    ram: Vec<(u64, u64, u64)>,
    doorbells: Vec<(u64, u64, u64)>,
    /// Device address of the first doorbell page.
    doorbell_base: u64,
}

impl Domain {
    fn remap(&mut self) -> Result<(), String> {
        if let Some((start, _, bytes)) = self
            .ram
            .iter()
            .find(|(start, _, bytes)| start + bytes > self.doorbell_base)
        {
            return Err(format!(
                "guest RAM up to {:#x} does not fit below the doorbells at {:#x}",
                start + bytes,
                self.doorbell_base
            ));
        }
        let mappings: Vec<_> = self.ram.iter().chain(&self.doorbells).copied().collect();
        self.unit.map(&mappings)
    }
}

/// The IOMMU units passthrough has taken over, shared by the devices behind each.
#[derive(Default)]
pub struct Domains(Vec<Arc<spin::Mutex<Domain>>>);

impl Domains {
    fn for_route(&mut self, route: &Route) -> Result<Arc<spin::Mutex<Domain>>, String> {
        if let Some(domain) = self.0.iter().find(|d| d.lock().base == route.base) {
            return Ok(domain.clone());
        }
        let unit = Unit::take_over(route)?;
        let doorbell_base = (1u64 << unit.input_bits()) - MAX_DEVICES * DOORBELL_STRIDE;
        let domain = Arc::new(spin::Mutex::new(Domain {
            unit,
            base: route.base,
            ram: Vec::new(),
            doorbells: Vec::new(),
            doorbell_base,
        }));
        self.0.push(domain.clone());
        Ok(domain)
    }
}

#[derive(Clone, Copy)]
struct HostBar {
    address: u64,
    bar: PassthroughBar,
}

struct HostMsix {
    capability: usize,
    table_bar: u8,
    table_offset: u64,
    vectors: usize,
}

/// A function's 4 KiB of ECAM.
#[derive(Clone, Copy)]
struct ConfigSpace(usize);

impl ConfigSpace {
    fn read(self, offset: usize, size: u8) -> u32 {
        let address = self.0 + offset;
        unsafe {
            match size {
                1 => core::ptr::read_volatile(address as *const u8) as u32,
                2 => core::ptr::read_volatile(address as *const u16) as u32,
                _ => core::ptr::read_volatile(address as *const u32),
            }
        }
    }

    fn write(self, offset: usize, size: u8, value: u32) {
        let address = self.0 + offset;
        unsafe {
            match size {
                1 => core::ptr::write_volatile(address as *mut u8, value as u8),
                2 => core::ptr::write_volatile(address as *mut u16, value as u16),
                _ => core::ptr::write_volatile(address as *mut u32, value),
            }
        }
    }

    /// The memory BARs, sized the standard way (all ones, read back, restore) with decoding off,
    /// at the addresses the firmware gave them.
    fn probe_bars(self, location: PciLocation) -> Result<[Option<HostBar>; BAR_COUNT], String> {
        let mut bars = [None; BAR_COUNT];
        let mut index = 0;
        while index < BAR_COUNT {
            let register = CFG_BAR0 + index * BAR_BYTES;
            let original = self.read(register, 4);
            if original & BAR_IO_SPACE != 0 {
                index += 1;
                continue;
            }
            let is_64bit = original & BAR_TYPE_64_BIT != 0;
            let original_high = if is_64bit {
                self.read(register + BAR_BYTES, 4)
            } else {
                0
            };
            self.write(register, 4, u32::MAX);
            let mut mask = (self.read(register, 4) & !BAR_FLAG_BITS) as u64;
            self.write(register, 4, original);
            if is_64bit {
                self.write(register + BAR_BYTES, 4, u32::MAX);
                mask |= (self.read(register + BAR_BYTES, 4) as u64) << 32;
                self.write(register + BAR_BYTES, 4, original_high);
            } else {
                mask |= 0xffff_ffff_0000_0000;
            }
            if mask & 0xffff_ffff != 0 {
                let address = (original & !BAR_FLAG_BITS) as u64 | (original_high as u64) << 32;
                if address == 0 {
                    return Err(format!(
                        "{location}: the firmware left BAR {index} unassigned"
                    ));
                }
                bars[index] = Some(HostBar {
                    address,
                    bar: PassthroughBar {
                        size: (!mask).wrapping_add(1),
                        is_64bit,
                        prefetchable: original & BAR_PREFETCHABLE != 0,
                    },
                });
            }
            index += if is_64bit { 2 } else { 1 };
        }
        Ok(bars)
    }

    fn find_msix(self) -> Option<HostMsix> {
        if self.read(CFG_STATUS, 2) as u16 & STATUS_CAPABILITIES_LIST == 0 {
            return None;
        }
        let mut at = (self.read(CFG_CAPABILITIES_POINTER, 1) & !0b11) as usize;
        for _ in 0..MAX_CAPABILITIES {
            if !(CONFIG_HEADER_BYTES..CONFIG_SPACE_BYTES).contains(&at) {
                return None;
            }
            let header = self.read(at, 2);
            if header as u8 == CAP_ID_MSIX {
                let control = self.read(at + MSIX_CONTROL_FIELD, 2) as u16;
                let table = self.read(at + MSIX_TABLE_FIELD, 4);
                return Some(HostMsix {
                    capability: at,
                    table_bar: (table & MSIX_BIR_MASK) as u8,
                    table_offset: (table & !MSIX_BIR_MASK) as u64,
                    vectors: (control & MSIX_CONTROL_TABLE_SIZE_MASK) as usize + 1,
                });
            }
            at = ((header >> 8) & !0b11) as usize;
        }
        None
    }
}

pub struct HostDevice {
    location: PciLocation,
    /// The bridges above it, for the guest to see the same tree.
    host_location: PassthroughLocation,
    config: ConfigSpace,
    bars: [Option<HostBar>; BAR_COUNT],
    msix: Option<HostMsix>,
    domain: Arc<spin::Mutex<Domain>>,
    /// One slot per MSI-X vector, written by the device.
    doorbell: &'static [AtomicU32],
    doorbell_device_address: u64,
}

// The library serializes every call under its device lock; the registers and the doorbell are
// plain memory any processor may touch.
unsafe impl Send for HostDevice {}

fn ecam_region(location: PciLocation) -> Result<acpi::Ecam, String> {
    let mcfg = acpi::find_table(acpi::MCFG_SIGNATURE)
        .ok_or("PCI passthrough needs the ACPI MCFG table")?;
    acpi::ecam_regions(mcfg)
        .into_iter()
        .find(|ecam| {
            ecam.segment == location.segment
                && (ecam.first_bus..=ecam.last_bus).contains(&location.bus)
        })
        .ok_or_else(|| format!("no ECAM covers {location}"))
}

/// The config space of `bus`:`device`.`function` in `ecam`'s segment, or `None` for a bus it
/// does not cover.
fn ecam_function(ecam: &acpi::Ecam, bus: u8, device: u8, function: u8) -> Option<ConfigSpace> {
    (ecam.first_bus..=ecam.last_bus).contains(&bus).then(|| {
        ConfigSpace(
            (ecam.base
                + (((bus - ecam.first_bus) as u64) << ECAM_BUS_SHIFT)
                + ((device as u64) << ECAM_DEVICE_SHIFT)
                + ((function as u64) << ECAM_FUNCTION_SHIFT)) as usize,
        )
    })
}

impl crate::pci_path::ConfigReader for acpi::Ecam {
    fn read(&self, bus: u8, device: u8, function: u8, offset: u16, size: u8) -> u32 {
        match ecam_function(self, bus, device, function) {
            Some(config) => config.read(offset as usize, size),
            None => u32::MAX >> (32 - 8 * size as u32),
        }
    }
}

/// Disconnects every firmware driver from the device at `location`, so nothing but the guest
/// drives it from here on. A device the firmware has no handle for (no driver bound, or a
/// firmware that enumerates lazily) needs nothing.
fn disconnect_firmware(location: PciLocation) -> Result<(), String> {
    for handle in boot::find_handles::<PciIo>().unwrap_or_default() {
        let Ok(io) = (unsafe {
            boot::open_protocol::<PciIo>(
                boot::OpenProtocolParams {
                    handle,
                    agent: boot::image_handle(),
                    controller: None,
                },
                boot::OpenProtocolAttributes::GetProtocol,
            )
        }) else {
            continue;
        };
        let (mut segment, mut bus, mut device, mut function) = (0, 0, 0, 0);
        let status = unsafe {
            (io.0.get_location)(&io.0, &mut segment, &mut bus, &mut device, &mut function)
        };
        if status.is_error()
            || (segment, bus, device, function)
                != (
                    location.segment as usize,
                    location.bus as usize,
                    location.device as usize,
                    location.function as usize,
                )
        {
            continue;
        }
        drop(io);
        // NOT_FOUND: no driver was bound to begin with.
        return match boot::disconnect_controller(handle, None, None) {
            Ok(()) => Ok(()),
            Err(error) if error.status() == uefi::Status::NOT_FOUND => Ok(()),
            Err(error) => Err(format!(
                "{location}: the firmware keeps its driver: {error}"
            )),
        };
    }
    Ok(())
}

impl HostDevice {
    /// Takes the device at `location` from the firmware: its drivers disconnected, decoding and
    /// DMA off, its stream in the SMMU aborting until the machine maps guest RAM. `index`
    /// numbers the passed-through devices, for their doorbell addresses. Boot processor only.
    pub fn open(
        location: PciLocation,
        index: usize,
        domains: &mut Domains,
    ) -> Result<HostDevice, String> {
        /// What an absent function's vendor ID reads as.
        const NO_DEVICE: u32 = 0xffff;
        let ecam = ecam_region(location)?;
        let config = ecam_function(&ecam, location.bus, location.device, location.function)
            .ok_or_else(|| format!("no ECAM covers {location}"))?;
        if config.read(0, 2) == NO_DEVICE {
            return Err(format!("no PCI function at {location}"));
        }
        if index as u64 >= MAX_DEVICES {
            return Err(format!(
                "{location}: at most {MAX_DEVICES} devices can be passed through"
            ));
        }
        let host_location = crate::pci_path::host_location(
            &ecam,
            ecam.first_bus..=ecam.last_bus,
            location.bus,
            location.device,
            location.function,
        );
        let route = route(location, &host_location)?;
        disconnect_firmware(location)?;
        // The firmware turns bus mastering off on the bridges above a device when its driver lets
        // go (EDK2 does): the device's DMA would then stop at its switch, with no IOMMU fault and
        // no error anywhere, only commands that never complete. The guest's emulated bridges do
        // not reach these, so they stay on, decoding too, from here.
        for bridge in &host_location.bridges {
            if let Some(config) = ecam_function(&ecam, bridge.bus, bridge.device, bridge.function) {
                let command = config.read(CFG_COMMAND, 2) as u16;
                config.write(
                    CFG_COMMAND,
                    2,
                    (command | COMMAND_MEMORY_SPACE | COMMAND_BUS_MASTER) as u32,
                );
            }
        }
        // DMA and decoding off while the BARs are sized and the IOMMU set up.
        config.write(CFG_COMMAND, 2, COMMAND_INTX_DISABLE as u32);
        let bars = config.probe_bars(location)?;
        let msix = config.find_msix();
        let vectors = msix.as_ref().map_or(1, |msix| msix.vectors);
        let doorbell_bytes = (vectors as u64 * DOORBELL_SLOT_BYTES).div_ceil(PAGE_SIZE) * PAGE_SIZE;
        let layout = Layout::from_size_align(doorbell_bytes as usize, PAGE_SIZE as usize)
            .map_err(|_| "bad doorbell size")?;
        // Never freed: the device may still ring it after the machine is gone, until its MSI-X is
        // off.
        let page = unsafe { alloc_zeroed(layout) };
        if page.is_null() {
            return Err("no memory for the doorbell page".into());
        }
        let domain = domains.for_route(&route)?;
        let doorbell_device_address = {
            let mut shared = domain.lock();
            let address = shared.doorbell_base + index as u64 * DOORBELL_STRIDE;
            shared
                .doorbells
                .push((address, page as u64, doorbell_bytes));
            shared.unit.attach(route.device)?;
            address
        };
        Ok(HostDevice {
            location,
            host_location,
            config,
            bars,
            msix,
            domain,
            doorbell: unsafe { core::slice::from_raw_parts(page.cast::<AtomicU32>(), vectors) },
            doorbell_device_address,
        })
    }

    pub fn pci_location(&self) -> PciLocation {
        self.location
    }

    /// The bridges above the device, root port first, as `bus:device.function` text.
    pub fn bridges(&self) -> String {
        let names: Vec<String> = self
            .host_location
            .bridges
            .iter()
            .map(|bridge| {
                format!(
                    "{:02x}:{:02x}.{}",
                    bridge.bus, bridge.device, bridge.function
                )
            })
            .collect();
        names.join(" -> ")
    }

    fn bar_address(&self, index: u8, offset: u64, size: u8) -> Option<usize> {
        let bar = self.bars.get(index as usize).copied().flatten()?;
        (offset + size as u64 <= bar.bar.size).then_some((bar.address + offset) as usize)
    }

    fn msix_control(&self, msix: &HostMsix, enable: bool) {
        let control = self.config.read(msix.capability + MSIX_CONTROL_FIELD, 2) as u16;
        let control = if enable {
            (control | MSIX_CONTROL_ENABLE) & !MSIX_CONTROL_FUNCTION_MASK
        } else {
            control & !MSIX_CONTROL_ENABLE
        };
        self.config
            .write(msix.capability + MSIX_CONTROL_FIELD, 2, control as u32);
    }
}

/// A device register store of `size` bytes. The barrier first makes the stores before it (the
/// guest's descriptors in RAM) visible to the device before the register write: x86 orders a
/// store to memory before a later store to MMIO, arm64 does not order normal memory against
/// device memory without one.
fn write_mmio(address: usize, size: u8, value: u64) {
    unsafe {
        #[cfg(target_arch = "aarch64")]
        core::arch::asm!("dsb st", options(nostack, preserves_flags));
        // x86 already orders a store to uncached MMIO after earlier stores; the fence covers a
        // BAR the firmware mapped write-combining.
        #[cfg(target_arch = "x86_64")]
        core::arch::x86_64::_mm_sfence();
        match size {
            1 => core::ptr::write_volatile(address as *mut u8, value as u8),
            2 => core::ptr::write_volatile(address as *mut u16, value as u16),
            4 => core::ptr::write_volatile(address as *mut u32, value as u32),
            _ => core::ptr::write_volatile(address as *mut u64, value),
        }
    }
}

impl PassthroughDevice for HostDevice {
    fn config_read(&mut self, offset: u16, size: u8) -> u32 {
        self.config.read(offset as usize, size)
    }

    fn config_write(&mut self, offset: u16, size: u8, value: u32) {
        self.config.write(offset as usize, size, value);
    }

    fn bar(&self, index: u8) -> Option<PassthroughBar> {
        Some(self.bars.get(index as usize).copied().flatten()?.bar)
    }

    fn bar_read(&mut self, index: u8, offset: u64, size: u8) -> u64 {
        let Some(address) = self.bar_address(index, offset, size) else {
            return 0;
        };
        unsafe {
            match size {
                1 => core::ptr::read_volatile(address as *const u8) as u64,
                2 => core::ptr::read_volatile(address as *const u16) as u64,
                4 => core::ptr::read_volatile(address as *const u32) as u64,
                _ => core::ptr::read_volatile(address as *const u64),
            }
        }
    }

    fn bar_write(&mut self, index: u8, offset: u64, size: u8, value: u64) {
        if let Some(address) = self.bar_address(index, offset, size) {
            write_mmio(address, size, value);
        }
    }

    fn set_msix_enabled(&mut self, enabled: bool) {
        let Some(msix) = &self.msix else {
            return;
        };
        if enabled {
            for vector in 0..msix.vectors as u64 {
                let entry = msix.table_offset + vector * MSIX_ENTRY_BYTES;
                let doorbell = self.doorbell_device_address + vector * DOORBELL_SLOT_BYTES;
                for (field, value) in [
                    (MSIX_ENTRY_ADDRESS_LOW, doorbell & 0xffff_ffff),
                    (MSIX_ENTRY_ADDRESS_HIGH, doorbell >> 32),
                    (MSIX_ENTRY_DATA, DOORBELL_RUNG as u64),
                    (MSIX_ENTRY_VECTOR_CONTROL, 0),
                ] {
                    if let Some(address) = self.bar_address(msix.table_bar, entry + field, 4) {
                        write_mmio(address, 4, value);
                    }
                }
            }
        }
        self.msix_control(msix, enabled);
    }

    fn take_interrupts(&mut self, raised: &mut dyn FnMut(u16)) {
        for (vector, slot) in self.doorbell.iter().enumerate() {
            // Acquire: whatever the device wrote by DMA before ringing is visible after.
            if slot.load(Ordering::Relaxed) != 0 && slot.swap(0, Ordering::Acquire) != 0 {
                raised(vector as u16);
            }
        }
    }

    fn guest_ram(&mut self, regions: &[GuestRamRegion]) {
        let mut domain = self.domain.lock();
        domain.ram = regions
            .iter()
            .map(|region| {
                (
                    region.guest_physical,
                    region.host_address as u64,
                    region.bytes.div_ceil(PAGE_SIZE) * PAGE_SIZE,
                )
            })
            .collect();
        if let Err(error) = domain.remap() {
            crate::console::print(&format!("uemulator: {}: {error}\n", self.location));
        }
    }

    fn reset(&mut self) {
        self.config
            .write(CFG_COMMAND, 2, COMMAND_INTX_DISABLE as u32);
        if let Some(msix) = &self.msix {
            self.msix_control(msix, false);
        }
        for slot in self.doorbell {
            slot.store(0, Ordering::Relaxed);
        }
        if let Err(error) = self.domain.lock().unit.block() {
            crate::console::print(&format!("uemulator: {}: {error}\n", self.location));
        }
    }

    fn location(&mut self) -> Option<PassthroughLocation> {
        Some(self.host_location.clone())
    }
}
