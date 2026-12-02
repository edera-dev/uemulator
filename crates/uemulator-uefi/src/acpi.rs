//! What the machine's own ACPI tables say: its processors, for starting them without MP
//! services (`psci.rs`): which cores exist (MADT GICC entries, by MPIDR) and how to reach the
//! PSCI firmware (FADT `ARM_BOOT_ARCH`); and its PCI, for passthrough (`passthrough.rs`): where
//! each segment's ECAM is (MCFG) and which SMMUv3 a device sits behind, with what stream ID
//! (IORT on arm64, DMAR on x86). Plain byte parsing, tested on the host.

// Each architecture reads its own tables: MADT, FADT and IORT on arm64, DMAR on x86. The parsers
// are all built everywhere for the host tests.
#![cfg_attr(target_os = "uefi", allow(dead_code))]

use alloc::vec::Vec;

const SIGNATURE_BYTES: usize = 4;
const TABLE_LENGTH_OFFSET: usize = 4;
/// Every ACPI table starts with this header (ACPI 6.5, 5.2.6).
const HEADER_BYTES: usize = 36;
/// XSDT entries are 64-bit physical addresses after the header.
const XSDT_ENTRY_BYTES: usize = 8;
/// RSDP (ACPI 6.5, 5.2.5.3): revision at 15, XSDT address at 24.
const RSDP_REVISION_OFFSET: usize = 15;
const RSDP_XSDT_OFFSET: usize = 24;
const RSDP_ACPI2_REVISION: u8 = 2;
const RSDP_SIGNATURE: &[u8; 8] = b"RSD PTR ";

pub const FADT_SIGNATURE: &[u8; 4] = b"FACP";
pub const MADT_SIGNATURE: &[u8; 4] = b"APIC";
/// FADT `ARM_BOOT_ARCH` (ACPI 6.5, 5.2.9, offset 129): PSCI is implemented, and is called with
/// HVC rather than SMC.
const FADT_ARM_BOOT_ARCH_OFFSET: usize = 129;
const ARM_BOOT_ARCH_PSCI_COMPLIANT: u16 = 1 << 0;
const ARM_BOOT_ARCH_PSCI_USE_HVC: u16 = 1 << 1;

/// MADT (ACPI 6.5, 5.2.12): the interrupt controller structures start after the header and two
/// 32-bit fields; each starts with its type and length.
const MADT_ENTRIES_OFFSET: usize = HEADER_BYTES + 8;
const MADT_TYPE_GICC: u8 = 0x0b;
/// GICC structure (ACPI 6.5, 5.2.12.14): flags at 12, MPIDR at 68.
const GICC_FLAGS_OFFSET: usize = 12;
const GICC_MPIDR_OFFSET: usize = 68;
const GICC_MIN_BYTES: usize = GICC_MPIDR_OFFSET + 8;
const GICC_FLAG_ENABLED: u32 = 1 << 0;
/// Online Capable (ACPI 6.5): not enabled now, but the OS may bring the core online.
const GICC_FLAG_ONLINE_CAPABLE: u32 = 1 << 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conduit {
    Hvc,
    Smc,
}

fn u16_at(bytes: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes.get(offset..offset + 2)?.try_into().ok()?,
    ))
}

fn u32_at(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

fn u64_at(bytes: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes.get(offset..offset + 8)?.try_into().ok()?,
    ))
}

/// The length a table's header claims, for reading the rest of it.
pub fn table_length(header: &[u8]) -> Option<usize> {
    u32_at(header, TABLE_LENGTH_OFFSET).map(|length| length as usize)
}

pub fn signature_of(table: &[u8]) -> Option<&[u8]> {
    table.get(..SIGNATURE_BYTES)
}

/// The XSDT's address from an ACPI 2.0+ RSDP.
pub fn xsdt_address(rsdp: &[u8]) -> Option<u64> {
    if rsdp.get(..RSDP_SIGNATURE.len())? != RSDP_SIGNATURE
        || *rsdp.get(RSDP_REVISION_OFFSET)? < RSDP_ACPI2_REVISION
    {
        return None;
    }
    u64_at(rsdp, RSDP_XSDT_OFFSET)
}

/// The tables the XSDT lists.
pub fn xsdt_entries(xsdt: &[u8]) -> Vec<u64> {
    let length = table_length(xsdt).unwrap_or(0).min(xsdt.len());
    (HEADER_BYTES..length)
        .step_by(XSDT_ENTRY_BYTES)
        .filter_map(|offset| u64_at(xsdt, offset))
        .collect()
}

/// How to call PSCI, or `None` when the FADT says it is not there.
pub fn psci_conduit(fadt: &[u8]) -> Option<Conduit> {
    let flags = u16_at(fadt, FADT_ARM_BOOT_ARCH_OFFSET)?;
    if flags & ARM_BOOT_ARCH_PSCI_COMPLIANT == 0 {
        return None;
    }
    Some(if flags & ARM_BOOT_ARCH_PSCI_USE_HVC != 0 {
        Conduit::Hvc
    } else {
        Conduit::Smc
    })
}

/// The MPIDR of every core the MADT lists as usable, in table order.
pub fn core_mpidrs(madt: &[u8]) -> Vec<u64> {
    let length = table_length(madt).unwrap_or(0).min(madt.len());
    let mut cores = Vec::new();
    let mut offset = MADT_ENTRIES_OFFSET;
    while offset + 2 <= length {
        let kind = madt[offset];
        let entry_length = madt[offset + 1] as usize;
        if entry_length == 0 || offset + entry_length > length {
            break;
        }
        let entry = &madt[offset..offset + entry_length];
        if kind == MADT_TYPE_GICC
            && entry_length >= GICC_MIN_BYTES
            && let (Some(flags), Some(mpidr)) = (
                u32_at(entry, GICC_FLAGS_OFFSET),
                u64_at(entry, GICC_MPIDR_OFFSET),
            )
            && flags & (GICC_FLAG_ENABLED | GICC_FLAG_ONLINE_CAPABLE) != 0
        {
            cores.push(mpidr);
        }
        offset += entry_length;
    }
    cores
}

pub const MCFG_SIGNATURE: &[u8; 4] = b"MCFG";
pub const IORT_SIGNATURE: &[u8; 4] = b"IORT";

/// MCFG (PCI Firmware Specification 3.3, 4.1.2): 8 reserved bytes after the header, then one
/// 16-byte allocation per segment: base, segment, first and last bus.
const MCFG_ENTRIES_OFFSET: usize = HEADER_BYTES + 8;
const MCFG_ENTRY_BYTES: usize = 16;

/// One segment's ECAM: config space of bus `b` starts at `base + (b << 20)`, for the buses
/// `first_bus..=last_bus`. `base` is where bus 0 would be even when the entry starts at a later
/// bus (PCI Firmware Specification 3.3, 4.1.2; Linux and EDK2 read it so): a host with an entry
/// for buses 0x80 to 0x9f has bus 0x81 at `base + 0x81 << 20`, not one bus past `base`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ecam {
    pub base: u64,
    pub segment: u16,
    pub first_bus: u8,
    pub last_bus: u8,
}

impl Ecam {
    /// Where `bus`:`device`.`function`'s 4 KiB of config space are, or `None` for a bus this
    /// entry does not cover.
    pub fn function_address(&self, bus: u8, device: u8, function: u8) -> Option<u64> {
        const BUS_SHIFT: u32 = 20;
        const DEVICE_SHIFT: u32 = 15;
        const FUNCTION_SHIFT: u32 = 12;
        (self.first_bus..=self.last_bus).contains(&bus).then(|| {
            self.base
                + ((bus as u64) << BUS_SHIFT)
                + ((device as u64) << DEVICE_SHIFT)
                + ((function as u64) << FUNCTION_SHIFT)
        })
    }
}

pub fn ecam_regions(mcfg: &[u8]) -> Vec<Ecam> {
    let length = table_length(mcfg).unwrap_or(0).min(mcfg.len());
    (MCFG_ENTRIES_OFFSET..length)
        .step_by(MCFG_ENTRY_BYTES)
        .filter(|at| at + MCFG_ENTRY_BYTES <= length)
        .filter_map(|at| {
            Some(Ecam {
                base: u64_at(mcfg, at)?,
                segment: u16_at(mcfg, at + 8)?,
                first_bus: *mcfg.get(at + 10)?,
                last_bus: *mcfg.get(at + 11)?,
            })
        })
        .collect()
}

/// IORT (Arm DEN0049E): node count at 36 and the offset of the first node at 40; every node has
/// its type, length, ID mapping count and the offset of its mappings in the same places.
const IORT_NODE_COUNT_OFFSET: usize = 36;
const IORT_NODES_OFFSET: usize = 40;
const NODE_TYPE_OFFSET: usize = 0;
const NODE_LENGTH_OFFSET: usize = 1;
const NODE_MAPPING_COUNT_OFFSET: usize = 8;
const NODE_MAPPINGS_OFFSET: usize = 12;
const NODE_DATA_OFFSET: usize = 16;
const NODE_TYPE_ROOT_COMPLEX: u8 = 2;
const NODE_TYPE_SMMU_V3: u8 = 4;
/// Root complex node data: the memory access properties' cache coherency attribute first
/// (1 = fully coherent), the PCI segment at +12.
const ROOT_COMPLEX_COHERENCY_OFFSET: usize = NODE_DATA_OFFSET;
const ROOT_COMPLEX_SEGMENT_OFFSET: usize = NODE_DATA_OFFSET + 12;
const COHERENCY_FULLY_COHERENT: u32 = 1;
/// SMMUv3 node data: the register base first, then flags; flag bit 0 is COHACC Override (the
/// SMMU's own table walks are coherent).
const SMMU_BASE_OFFSET: usize = NODE_DATA_OFFSET;
const SMMU_FLAGS_OFFSET: usize = NODE_DATA_OFFSET + 8;
const SMMU_FLAG_COHERENT_ACCESS: u32 = 1 << 0;
/// An ID mapping: input base, number of IDs minus one, output base, output node (an offset
/// into the IORT), flags (bit 0: one ID only, for the node's own ID).
const MAPPING_BYTES: usize = 20;
const MAPPING_FLAG_SINGLE: u32 = 1 << 0;
/// A broken table could link nodes in a loop; real ones are a few levels deep.
const MAX_MAPPING_HOPS: usize = 8;

/// Where a PCI requester's DMA goes: through the SMMUv3 at `smmu_base`, as `stream_id`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmmuRoute {
    pub smmu_base: u64,
    pub stream_id: u32,
    /// The root complex says its DMA is cache coherent; x86 drivers assume it is.
    pub device_coherent: bool,
    /// The SMMU's own table walks are coherent; when not, its tables must be cleaned to memory.
    pub smmu_coherent: bool,
}

fn iort_nodes(iort: &[u8]) -> Vec<usize> {
    let length = table_length(iort).unwrap_or(0).min(iort.len());
    let count = u32_at(iort, IORT_NODE_COUNT_OFFSET).unwrap_or(0) as usize;
    let mut at = u32_at(iort, IORT_NODES_OFFSET).unwrap_or(0) as usize;
    let mut nodes = Vec::new();
    for _ in 0..count {
        let Some(node_length) = u16_at(iort, at + NODE_LENGTH_OFFSET) else {
            break;
        };
        if node_length == 0 || at + node_length as usize > length {
            break;
        }
        nodes.push(at);
        at += node_length as usize;
    }
    nodes
}

/// Follows `id` through `node`'s mappings to an SMMUv3: (the SMMU node's offset, the ID it sees).
fn map_id(iort: &[u8], mut node: usize, mut id: u32) -> Option<(usize, u32)> {
    for _ in 0..MAX_MAPPING_HOPS {
        if *iort.get(node + NODE_TYPE_OFFSET)? == NODE_TYPE_SMMU_V3 {
            return Some((node, id));
        }
        let count = u32_at(iort, node + NODE_MAPPING_COUNT_OFFSET)? as usize;
        let mappings = node + u32_at(iort, node + NODE_MAPPINGS_OFFSET)? as usize;
        let (next, mapped) = (0..count).find_map(|index| {
            let at = mappings + index * MAPPING_BYTES;
            let input = u32_at(iort, at)?;
            let last = input.checked_add(u32_at(iort, at + 4)?)?;
            let output = u32_at(iort, at + 8)?;
            let target = u32_at(iort, at + 12)? as usize;
            let flags = u32_at(iort, at + 16)?;
            (flags & MAPPING_FLAG_SINGLE == 0 && (input..=last).contains(&id))
                .then(|| (target, output + (id - input)))
        })?;
        node = next;
        id = mapped;
    }
    None
}

/// The SMMUv3 route of requester `rid` (bus << 8 | devfn) on PCI segment `segment`, or `None`
/// when no IORT root complex maps it to one (no SMMU, or an ITS only).
pub fn smmu_route(iort: &[u8], segment: u16, rid: u16) -> Option<SmmuRoute> {
    let root = iort_nodes(iort).into_iter().find(|&node| {
        iort.get(node + NODE_TYPE_OFFSET) == Some(&NODE_TYPE_ROOT_COMPLEX)
            && u32_at(iort, node + ROOT_COMPLEX_SEGMENT_OFFSET) == Some(segment as u32)
    })?;
    let (smmu, stream_id) = map_id(iort, root, rid as u32)?;
    Some(SmmuRoute {
        smmu_base: u64_at(iort, smmu + SMMU_BASE_OFFSET)?,
        stream_id,
        device_coherent: u32_at(iort, root + ROOT_COMPLEX_COHERENCY_OFFSET)?
            == COHERENCY_FULLY_COHERENT,
        smmu_coherent: u32_at(iort, smmu + SMMU_FLAGS_OFFSET)? & SMMU_FLAG_COHERENT_ACCESS != 0,
    })
}

pub const DMAR_SIGNATURE: &[u8; 4] = b"DMAR";

/// DMAR (Intel VT-d spec 8.1): host address width and flags after the header, 10 reserved
/// bytes, then remapping structures, each starting with a 16-bit type and length.
const DMAR_STRUCTURES_OFFSET: usize = HEADER_BYTES + 12;
const DMAR_TYPE_DRHD: u16 = 0;
/// DRHD (8.3): flags, size, segment, register base, then device scopes.
const DRHD_FLAGS_OFFSET: usize = 4;
const DRHD_SEGMENT_OFFSET: usize = 6;
const DRHD_BASE_OFFSET: usize = 8;
const DRHD_SCOPES_OFFSET: usize = 16;
/// The unit covers every device on its segment that no other unit's scope names.
const DRHD_INCLUDE_PCI_ALL: u8 = 1 << 0;
/// Device scope (8.3.1): type, length, reserved, enumeration ID, start bus, then a path of
/// (device, function) pairs from that bus.
const SCOPE_TYPE_PCI_ENDPOINT: u8 = 1;
/// A bridge and everything below it (QEMU's DMAR names its root ports this way, with no
/// catch-all unit).
const SCOPE_TYPE_PCI_SUB_HIERARCHY: u8 = 2;
const SCOPE_START_BUS_OFFSET: usize = 5;
const SCOPE_PATH_OFFSET: usize = 6;
const SCOPE_PATH_ENTRY_BYTES: usize = 2;

/// The VT-d unit that remaps the DMA of the PCI function `requester` (bus, device, function) on
/// `segment`, below the bridges `bridges` (root port first): the one whose device scope names
/// it, else the one whose sub-hierarchy scope names the nearest of its bridges, else the
/// segment's catch-all one. Scopes are matched by a single (device, function) on their start
/// bus; one named through a longer bridge path is not followed (the paths name bridges by
/// position, which needs their bus numbers read back).
pub fn vtd_unit(
    dmar: &[u8],
    segment: u16,
    requester: (u8, u8, u8),
    bridges: &[(u8, u8, u8)],
) -> Option<u64> {
    let length = table_length(dmar).unwrap_or(0).min(dmar.len());
    let mut catch_all = None;
    // (depth of the bridge, unit): the deepest one wins.
    let mut below_bridge: Option<(usize, u64)> = None;
    let mut at = DMAR_STRUCTURES_OFFSET;
    while at + 4 <= length {
        let kind = u16_at(dmar, at)?;
        let structure_length = u16_at(dmar, at + 2)? as usize;
        if structure_length == 0 || at + structure_length > length {
            break;
        }
        if kind == DMAR_TYPE_DRHD && u16_at(dmar, at + DRHD_SEGMENT_OFFSET)? == segment {
            let base = u64_at(dmar, at + DRHD_BASE_OFFSET)?;
            if dmar[at + DRHD_FLAGS_OFFSET] & DRHD_INCLUDE_PCI_ALL != 0 {
                catch_all = Some(base);
            }
            let mut scope = at + DRHD_SCOPES_OFFSET;
            while scope + SCOPE_PATH_OFFSET <= at + structure_length {
                let scope_length = dmar[scope + 1] as usize;
                if scope_length < SCOPE_PATH_OFFSET || scope + scope_length > at + structure_length
                {
                    break;
                }
                if scope_length == SCOPE_PATH_OFFSET + SCOPE_PATH_ENTRY_BYTES {
                    let named = (
                        dmar[scope + SCOPE_START_BUS_OFFSET],
                        dmar[scope + SCOPE_PATH_OFFSET],
                        dmar[scope + SCOPE_PATH_OFFSET + 1],
                    );
                    match dmar[scope] {
                        SCOPE_TYPE_PCI_ENDPOINT if named == requester => return Some(base),
                        SCOPE_TYPE_PCI_SUB_HIERARCHY => {
                            if let Some(depth) = bridges.iter().position(|&b| b == named)
                                && below_bridge.is_none_or(|(known, _)| depth > known)
                            {
                                below_bridge = Some((depth, base));
                            }
                        }
                        _ => {}
                    }
                }
                scope += scope_length;
            }
        }
        at += structure_length;
    }
    below_bridge.map(|(_, base)| base).or(catch_all)
}

pub const IVRS_SIGNATURE: &[u8; 4] = b"IVRS";

/// IVRS (AMD IOMMU spec 48882, 5.2): IVinfo and 8 reserved bytes after the header, then IVHD
/// blocks (and IVMD blocks, skipped), each starting with type, flags and a 16-bit length.
const IVRS_BLOCKS_OFFSET: usize = HEADER_BYTES + 12;
/// IVHD types 10h, 11h and 40h describe the same IOMMU in more and more detail; any one is
/// enough for its base and the devices it covers.
const IVHD_TYPES: [u8; 3] = [0x10, 0x11, 0x40];
const IVHD_TYPE_LEGACY: u8 = 0x10;
const IVHD_FLAGS_OFFSET: usize = 1;
const IVHD_LENGTH_OFFSET: usize = 2;
const IVHD_BASE_OFFSET: usize = 8;
const IVHD_SEGMENT_OFFSET: usize = 16;
const IVHD_LEGACY_ENTRIES_OFFSET: usize = 24;
const IVHD_EXTENDED_ENTRIES_OFFSET: usize = 40;
/// IVHD flag: the IOMMU's own table walks snoop the processor caches.
const IVHD_FLAG_COHERENT: u8 = 1 << 5;
/// Device entries (5.2.2.2): 4 bytes below type 64, 8 bytes up to 127, variable from 0xF0.
const ENTRY_ALL: u8 = 1;
const ENTRY_SELECT: u8 = 2;
const ENTRY_RANGE_START: u8 = 3;
const ENTRY_RANGE_END: u8 = 4;
const ENTRY_ALIAS_SELECT: u8 = 66;
const ENTRY_ALIAS_RANGE_START: u8 = 67;
const ENTRY_EXTENDED_SELECT: u8 = 70;
const ENTRY_EXTENDED_RANGE_START: u8 = 71;
const ENTRY_EIGHT_BYTE_FIRST: u8 = 64;
const ENTRY_VARIABLE_FIRST: u8 = 128;
const ENTRY_ACPI_HID: u8 = 0xf0;
/// An ACPI HID entry is 22 bytes plus its UID, whose length is byte 21.
const ACPI_HID_ENTRY_BYTES: usize = 22;
const ACPI_HID_UID_LENGTH_OFFSET: usize = 21;
const ENTRY_DEVICE_ID_OFFSET: usize = 1;
const ENTRY_ALIAS_OFFSET: usize = 5;

/// Where a requester's DMA goes on an AMD host: the IOMMU at `base`, which knows it as
/// `device_id` (its own requester ID, or the alias the IVRS gives it, as for a device behind a
/// PCIe-to-PCI bridge).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmdViRoute {
    pub base: u64,
    pub device_id: u16,
    pub coherent: bool,
}

/// The device entries of one IVHD: (device ID covered, ID the IOMMU sees) for every device it
/// names, ranges expanded lazily through `covers`.
fn ivhd_covers(entries: &[u8], requester: u16) -> Option<u16> {
    let mut at = 0;
    // An open range: its first device ID and the alias every device in it takes, if any.
    let mut range: Option<(u16, Option<u16>)> = None;
    while at < entries.len() {
        let kind = entries[at];
        let length = match kind {
            ENTRY_ACPI_HID => {
                ACPI_HID_ENTRY_BYTES + *entries.get(at + ACPI_HID_UID_LENGTH_OFFSET)? as usize
            }
            kind if kind >= ENTRY_VARIABLE_FIRST => return None,
            kind if kind >= ENTRY_EIGHT_BYTE_FIRST => 8,
            _ => 4,
        };
        let entry = entries.get(at..at + length)?;
        let device_id = || u16_at(entry, ENTRY_DEVICE_ID_OFFSET);
        match kind {
            ENTRY_ALL => return Some(requester),
            ENTRY_SELECT | ENTRY_EXTENDED_SELECT if device_id()? == requester => {
                return Some(requester);
            }
            ENTRY_ALIAS_SELECT if device_id()? == requester => {
                return u16_at(entry, ENTRY_ALIAS_OFFSET);
            }
            ENTRY_RANGE_START | ENTRY_EXTENDED_RANGE_START => range = Some((device_id()?, None)),
            ENTRY_ALIAS_RANGE_START => {
                range = Some((device_id()?, Some(u16_at(entry, ENTRY_ALIAS_OFFSET)?)));
            }
            ENTRY_RANGE_END => {
                if let Some((first, alias)) = range.take()
                    && (first..=device_id()?).contains(&requester)
                {
                    return Some(alias.unwrap_or(requester));
                }
            }
            _ => {}
        }
        at += length;
    }
    None
}

/// The AMD IOMMU that remaps requester `requester` (bus << 8 | devfn) on `segment`, from the
/// IVRS, or `None` when no IVHD names it.
pub fn amdvi_route(ivrs: &[u8], segment: u16, requester: u16) -> Option<AmdViRoute> {
    let length = table_length(ivrs).unwrap_or(0).min(ivrs.len());
    let mut at = IVRS_BLOCKS_OFFSET;
    while at + 4 <= length {
        let kind = ivrs[at];
        let block_length = u16_at(ivrs, at + IVHD_LENGTH_OFFSET)? as usize;
        if block_length == 0 || at + block_length > length {
            break;
        }
        if IVHD_TYPES.contains(&kind) && u16_at(ivrs, at + IVHD_SEGMENT_OFFSET)? == segment {
            let entries_offset = if kind == IVHD_TYPE_LEGACY {
                IVHD_LEGACY_ENTRIES_OFFSET
            } else {
                IVHD_EXTENDED_ENTRIES_OFFSET
            };
            let entries = ivrs.get(at + entries_offset..at + block_length)?;
            if let Some(device_id) = ivhd_covers(entries, requester) {
                return Some(AmdViRoute {
                    base: u64_at(ivrs, at + IVHD_BASE_OFFSET)?,
                    device_id,
                    coherent: ivrs[at + IVHD_FLAGS_OFFSET] & IVHD_FLAG_COHERENT != 0,
                });
            }
        }
        at += block_length;
    }
    None
}

/// The ACPI table with `signature`, from the firmware's configuration table.
#[cfg(target_os = "uefi")]
pub fn find_table(signature: &[u8; 4]) -> Option<&'static [u8]> {
    /// Enough of the RSDP and of a table header to read the XSDT address and a table's length.
    const RSDP_BYTES: usize = 36;
    let rsdp = uefi::system::with_config_table(|entries| {
        entries
            .iter()
            .find(|entry| entry.guid == uefi::table::cfg::ConfigTableEntry::ACPI2_GUID)
            .map(|entry| entry.address as usize)
    })?;
    // UEFI identity-maps memory: the tables' physical addresses can be read directly.
    let rsdp = unsafe { core::slice::from_raw_parts(rsdp as *const u8, RSDP_BYTES) };
    let xsdt = xsdt_address(rsdp)? as usize;
    let table_at = |address: usize| -> Option<&'static [u8]> {
        let header = unsafe { core::slice::from_raw_parts(address as *const u8, HEADER_BYTES) };
        let length = table_length(header)?;
        Some(unsafe { core::slice::from_raw_parts(address as *const u8, length) })
    };
    xsdt_entries(table_at(xsdt)?)
        .into_iter()
        .filter_map(|address| table_at(address as usize))
        .find(|table| signature_of(table) == Some(&signature[..]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// GICC structures are 80 bytes in ACPI 6.3 and later.
    const GICC_BYTES: usize = 80;

    fn table(signature: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut table = vec![0u8; HEADER_BYTES];
        table[..4].copy_from_slice(signature);
        table.extend_from_slice(body);
        let length = table.len() as u32;
        table[4..8].copy_from_slice(&length.to_le_bytes());
        table
    }

    fn gicc(mpidr: u64, flags: u32) -> Vec<u8> {
        let mut entry = vec![0u8; GICC_BYTES];
        entry[0] = MADT_TYPE_GICC;
        entry[1] = GICC_BYTES as u8;
        entry[GICC_FLAGS_OFFSET..GICC_FLAGS_OFFSET + 4].copy_from_slice(&flags.to_le_bytes());
        entry[GICC_MPIDR_OFFSET..GICC_MPIDR_OFFSET + 8].copy_from_slice(&mpidr.to_le_bytes());
        entry
    }

    fn madt(entries: &[Vec<u8>]) -> Vec<u8> {
        let mut body = vec![0u8; 8];
        for entry in entries {
            body.extend_from_slice(entry);
        }
        table(MADT_SIGNATURE, &body)
    }

    fn fadt(arm_boot_arch: u16) -> Vec<u8> {
        let mut body = vec![0u8; 276 - HEADER_BYTES];
        let at = FADT_ARM_BOOT_ARCH_OFFSET - HEADER_BYTES;
        body[at..at + 2].copy_from_slice(&arm_boot_arch.to_le_bytes());
        table(FADT_SIGNATURE, &body)
    }

    #[test]
    fn the_madt_lists_the_enabled_and_online_capable_cores() {
        // A GICD entry (type 0x0c, 24 bytes) between the cores is skipped by its length.
        let mut distributor = vec![0u8; 24];
        distributor[0] = 0x0c;
        distributor[1] = 24;
        let table = madt(&[
            gicc(0x0, GICC_FLAG_ENABLED),
            distributor,
            gicc(0x1, GICC_FLAG_ENABLED),
            gicc(0x100, 0),
            gicc(0x1_0000_0101, GICC_FLAG_ONLINE_CAPABLE),
        ]);
        assert_eq!(core_mpidrs(&table), [0x0, 0x1, 0x1_0000_0101]);
    }

    #[test]
    fn a_truncated_or_looping_madt_stops_without_reading_past_it() {
        let mut table = madt(&[gicc(0x0, GICC_FLAG_ENABLED), gicc(0x1, GICC_FLAG_ENABLED)]);
        let length = table.len() - 10;
        table[4..8].copy_from_slice(&(length as u32).to_le_bytes());
        assert_eq!(core_mpidrs(&table), [0x0]);
        let mut zero_length = madt(&[gicc(0x0, GICC_FLAG_ENABLED)]);
        zero_length[MADT_ENTRIES_OFFSET + 1] = 0;
        assert!(core_mpidrs(&zero_length).is_empty());
    }

    #[test]
    fn the_fadt_says_whether_psci_is_there_and_how_to_call_it() {
        assert_eq!(psci_conduit(&fadt(0)), None);
        assert_eq!(
            psci_conduit(&fadt(ARM_BOOT_ARCH_PSCI_COMPLIANT)),
            Some(Conduit::Smc)
        );
        assert_eq!(
            psci_conduit(&fadt(
                ARM_BOOT_ARCH_PSCI_COMPLIANT | ARM_BOOT_ARCH_PSCI_USE_HVC
            )),
            Some(Conduit::Hvc)
        );
        assert_eq!(psci_conduit(&[0; 100]), None, "too short for the field");
    }

    #[test]
    fn the_xsdt_lists_its_tables_and_the_rsdp_finds_it() {
        let mut body = Vec::new();
        for address in [0x1000u64, 0x2000] {
            body.extend_from_slice(&address.to_le_bytes());
        }
        assert_eq!(xsdt_entries(&table(b"XSDT", &body)), [0x1000, 0x2000]);

        let mut rsdp = vec![0u8; 36];
        rsdp[..8].copy_from_slice(RSDP_SIGNATURE);
        rsdp[RSDP_REVISION_OFFSET] = RSDP_ACPI2_REVISION;
        rsdp[RSDP_XSDT_OFFSET..RSDP_XSDT_OFFSET + 8].copy_from_slice(&0x8000u64.to_le_bytes());
        assert_eq!(xsdt_address(&rsdp), Some(0x8000));
        rsdp[RSDP_REVISION_OFFSET] = 0;
        assert_eq!(xsdt_address(&rsdp), None, "ACPI 1.0 has no XSDT");
    }

    fn mcfg(entries: &[(u64, u16, u8, u8)]) -> Vec<u8> {
        let mut body = vec![0u8; 8];
        for &(base, segment, first, last) in entries {
            body.extend_from_slice(&base.to_le_bytes());
            body.extend_from_slice(&segment.to_le_bytes());
            body.extend_from_slice(&[first, last, 0, 0, 0, 0]);
        }
        table(MCFG_SIGNATURE, &body)
    }

    #[test]
    fn an_entry_that_starts_above_bus_0_still_counts_from_bus_0() {
        let ecam = Ecam {
            base: 0xe000_0000,
            segment: 0,
            first_bus: 0x80,
            last_bus: 0x9f,
        };
        assert_eq!(
            ecam.function_address(0x81, 2, 3),
            Some(0xe000_0000 + (0x81 << 20) + (2 << 15) + (3 << 12))
        );
        assert_eq!(ecam.function_address(0x7f, 0, 0), None);
        assert_eq!(ecam.function_address(0xa0, 0, 0), None);
    }

    #[test]
    fn the_mcfg_lists_each_segments_ecam() {
        let table = mcfg(&[
            (0x40_1000_0000, 0, 0, 0xff),
            (0x80_0000_0000, 1, 0x10, 0x1f),
        ]);
        assert_eq!(
            ecam_regions(&table),
            [
                Ecam {
                    base: 0x40_1000_0000,
                    segment: 0,
                    first_bus: 0,
                    last_bus: 0xff
                },
                Ecam {
                    base: 0x80_0000_0000,
                    segment: 1,
                    first_bus: 0x10,
                    last_bus: 0x1f
                },
            ]
        );
    }

    /// An IORT node: type, its type-specific data from +16, and its ID mappings after that.
    fn node(kind: u8, data: &[u8], mappings: &[(u32, u32, u32, u32, u32)]) -> Vec<u8> {
        let mappings_at = NODE_DATA_OFFSET + data.len();
        let length = mappings_at + mappings.len() * MAPPING_BYTES;
        let mut node = vec![0u8; NODE_DATA_OFFSET];
        node[0] = kind;
        node[1..3].copy_from_slice(&(length as u16).to_le_bytes());
        node[8..12].copy_from_slice(&(mappings.len() as u32).to_le_bytes());
        node[12..16].copy_from_slice(&(mappings_at as u32).to_le_bytes());
        node.extend_from_slice(data);
        for &(input, count, output, target, flags) in mappings {
            for value in [input, count, output, target, flags] {
                node.extend_from_slice(&value.to_le_bytes());
            }
        }
        node
    }

    const SMMU_BASE: u64 = 0x0905_0000;

    /// An IORT like QEMU's `virt,iommu=smmuv3`: an ITS group, an SMMUv3 whose own interrupts go
    /// to the ITS, and segment 0's root complex mapping every RID to the SMMU.
    fn iort(coherent: bool) -> Vec<u8> {
        let its = node(0, &[0u8; 8], &[]);
        let nodes_at = HEADER_BYTES + 12;
        let smmu_at = nodes_at + its.len();
        let mut smmu_data = vec![0u8; 52];
        smmu_data[0..8].copy_from_slice(&SMMU_BASE.to_le_bytes());
        smmu_data[8] = coherent as u8;
        let smmu = node(
            NODE_TYPE_SMMU_V3,
            &smmu_data,
            &[(0, 0, 0, nodes_at as u32, MAPPING_FLAG_SINGLE)],
        );
        let mut root_data = vec![0u8; 20];
        root_data[0] = coherent as u8;
        // Segment 0 at +12; a second root complex for segment 1 has no SMMU.
        let root = node(
            NODE_TYPE_ROOT_COMPLEX,
            &root_data,
            &[(0, 0xffff, 0x1_0000, smmu_at as u32, 0)],
        );
        let mut other_data = vec![0u8; 20];
        other_data[12] = 1;
        let other = node(
            NODE_TYPE_ROOT_COMPLEX,
            &other_data,
            &[(0, 0xffff, 0, nodes_at as u32, 0)],
        );
        let mut body = vec![0u8; 12];
        body[0..4].copy_from_slice(&4u32.to_le_bytes());
        body[4..8].copy_from_slice(&(nodes_at as u32).to_le_bytes());
        for part in [its, smmu, root, other] {
            body.extend_from_slice(&part);
        }
        table(IORT_SIGNATURE, &body)
    }

    #[test]
    fn a_requester_behind_the_smmu_gets_its_stream_id_and_coherence() {
        let route = smmu_route(&iort(true), 0, 0x0018).unwrap();
        assert_eq!(
            route,
            SmmuRoute {
                smmu_base: SMMU_BASE,
                stream_id: 0x1_0018,
                device_coherent: true,
                smmu_coherent: true,
            }
        );
        let route = smmu_route(&iort(false), 0, 0x0100).unwrap();
        assert!(!route.device_coherent && !route.smmu_coherent);
        assert_eq!(route.stream_id, 0x1_0100);
    }

    #[test]
    fn a_segment_with_no_smmu_or_no_root_complex_has_no_route() {
        assert_eq!(
            smmu_route(&iort(true), 1, 0x0018),
            None,
            "mapped to the ITS only"
        );
        assert_eq!(smmu_route(&iort(true), 2, 0x0018), None);
        assert_eq!(smmu_route(&[0u8; 20], 0, 0), None);
    }

    /// A DRHD: flags, segment 0, base, and endpoint scopes (bus, device, function).
    /// Scopes as (type, start bus, device, function).
    fn drhd(flags: u8, base: u64, scopes: &[(u8, u8, u8, u8)]) -> Vec<u8> {
        let mut structure = vec![0u8; DRHD_SCOPES_OFFSET];
        structure[DRHD_FLAGS_OFFSET] = flags;
        structure[DRHD_BASE_OFFSET..DRHD_BASE_OFFSET + 8].copy_from_slice(&base.to_le_bytes());
        for &(kind, bus, device, function) in scopes {
            structure.extend_from_slice(&[kind, 8, 0, 0, 0, bus, device, function]);
        }
        let length = structure.len() as u16;
        structure[2..4].copy_from_slice(&length.to_le_bytes());
        structure
    }

    fn dmar(structures: &[Vec<u8>]) -> Vec<u8> {
        // Host address width 39 (stored minus one), no flags, reserved.
        let mut body = vec![0u8; 12];
        body[0] = 38;
        for structure in structures {
            body.extend_from_slice(structure);
        }
        table(DMAR_SIGNATURE, &body)
    }

    #[test]
    fn a_device_named_in_a_scope_belongs_to_that_unit_others_to_the_catch_all() {
        // Like a client part: one unit for the graphics device alone, one for everything else.
        let table = dmar(&[
            drhd(0, 0xfed9_0000, &[(SCOPE_TYPE_PCI_ENDPOINT, 0, 2, 0)]),
            drhd(DRHD_INCLUDE_PCI_ALL, 0xfed9_1000, &[]),
        ]);
        assert_eq!(vtd_unit(&table, 0, (0, 2, 0), &[]), Some(0xfed9_0000));
        assert_eq!(vtd_unit(&table, 0, (0, 3, 0), &[]), Some(0xfed9_1000));
        assert_eq!(
            vtd_unit(&table, 0, (5, 0, 0), &[(0, 1, 0)]),
            Some(0xfed9_1000)
        );
    }

    #[test]
    fn a_device_below_a_bridge_scope_belongs_to_that_unit() {
        // QEMU's layout: no catch-all, every root-bus device named, root ports as sub-hierarchies.
        let table = dmar(&[drhd(
            0,
            0xfed9_0000,
            &[
                (SCOPE_TYPE_PCI_ENDPOINT, 0, 2, 0),
                (SCOPE_TYPE_PCI_SUB_HIERARCHY, 0, 5, 0),
            ],
        )]);
        let path = [(0, 5, 0), (1, 0, 0), (2, 0, 0)];
        assert_eq!(vtd_unit(&table, 0, (3, 0, 0), &path), Some(0xfed9_0000));
        assert_eq!(vtd_unit(&table, 0, (3, 0, 0), &path[1..]), None);
    }

    #[test]
    fn a_segment_or_table_without_a_unit_has_none() {
        let table = dmar(&[drhd(0, 0xfed9_0000, &[(SCOPE_TYPE_PCI_ENDPOINT, 0, 2, 0)])]);
        assert_eq!(
            vtd_unit(&table, 0, (0, 3, 0), &[]),
            None,
            "no catch-all unit"
        );
        let table = dmar(&[drhd(DRHD_INCLUDE_PCI_ALL, 0xfed9_1000, &[])]);
        assert_eq!(vtd_unit(&table, 1, (0, 3, 0), &[]), None, "another segment");
        assert_eq!(vtd_unit(&[0u8; 20], 0, (0, 0, 0), &[]), None);
    }

    /// An IVHD of `kind` at `base` on segment 0 with these device entries.
    fn ivhd(kind: u8, base: u64, flags: u8, entries: &[u8]) -> Vec<u8> {
        let header = if kind == IVHD_TYPE_LEGACY {
            IVHD_LEGACY_ENTRIES_OFFSET
        } else {
            IVHD_EXTENDED_ENTRIES_OFFSET
        };
        let mut block = vec![0u8; header];
        block[0] = kind;
        block[IVHD_FLAGS_OFFSET] = flags;
        block[IVHD_BASE_OFFSET..IVHD_BASE_OFFSET + 8].copy_from_slice(&base.to_le_bytes());
        block.extend_from_slice(entries);
        let length = block.len() as u16;
        block[IVHD_LENGTH_OFFSET..IVHD_LENGTH_OFFSET + 2].copy_from_slice(&length.to_le_bytes());
        block
    }

    fn ivrs(blocks: &[Vec<u8>]) -> Vec<u8> {
        let mut body = vec![0u8; 12];
        for block in blocks {
            body.extend_from_slice(block);
        }
        table(IVRS_SIGNATURE, &body)
    }

    fn select(kind: u8, device_id: u16) -> [u8; 4] {
        let id = device_id.to_le_bytes();
        [kind, id[0], id[1], 0]
    }

    fn alias(kind: u8, device_id: u16, alias: u16) -> [u8; 8] {
        let (id, to) = (device_id.to_le_bytes(), alias.to_le_bytes());
        [kind, id[0], id[1], 0, 0, to[0], to[1], 0]
    }

    const BASE: u64 = 0xfd20_0000;

    #[test]
    fn a_device_in_a_select_or_range_entry_maps_to_itself() {
        let mut entries = Vec::new();
        entries.extend_from_slice(&select(ENTRY_SELECT, 0x0010));
        entries.extend_from_slice(&select(ENTRY_RANGE_START, 0x0100));
        entries.extend_from_slice(&select(ENTRY_RANGE_END, 0x01ff));
        let table = ivrs(&[ivhd(0x40, BASE, IVHD_FLAG_COHERENT, &entries)]);
        let route = amdvi_route(&table, 0, 0x0010).unwrap();
        assert_eq!(
            route,
            AmdViRoute {
                base: BASE,
                device_id: 0x0010,
                coherent: true
            }
        );
        assert_eq!(amdvi_route(&table, 0, 0x0180).unwrap().device_id, 0x0180);
        assert_eq!(amdvi_route(&table, 0, 0x0200), None, "past the range");
        assert_eq!(amdvi_route(&table, 1, 0x0010), None, "another segment");
    }

    #[test]
    fn an_aliased_device_is_known_by_its_alias() {
        // A conventional PCI device behind a PCIe-to-PCI bridge reaches the IOMMU as the bridge.
        let mut entries = Vec::new();
        entries.extend_from_slice(&alias(ENTRY_ALIAS_SELECT, 0x0408, 0x0300));
        entries.extend_from_slice(&alias(ENTRY_ALIAS_RANGE_START, 0x0500, 0x0410));
        entries.extend_from_slice(&select(ENTRY_RANGE_END, 0x05ff));
        let table = ivrs(&[ivhd(0x11, BASE, 0, &entries)]);
        assert_eq!(amdvi_route(&table, 0, 0x0408).unwrap().device_id, 0x0300);
        assert_eq!(amdvi_route(&table, 0, 0x0510).unwrap().device_id, 0x0410);
        assert!(!amdvi_route(&table, 0, 0x0408).unwrap().coherent);
    }

    #[test]
    fn an_all_entry_covers_everything_and_hid_entries_are_stepped_over() {
        let mut entries = vec![ENTRY_ACPI_HID];
        entries.extend_from_slice(&[0u8; ACPI_HID_ENTRY_BYTES - 1]);
        entries[ACPI_HID_UID_LENGTH_OFFSET] = 2;
        entries.extend_from_slice(&[0, 0]);
        entries.extend_from_slice(&select(ENTRY_ALL, 0));
        let table = ivrs(&[ivhd(IVHD_TYPE_LEGACY, BASE, 0, &entries)]);
        assert_eq!(amdvi_route(&table, 0, 0x1234).unwrap().device_id, 0x1234);
        assert_eq!(amdvi_route(&[0u8; 30], 0, 0), None);
    }
}
