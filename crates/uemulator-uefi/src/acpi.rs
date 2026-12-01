//! What the machine's own ACPI tables say about its processors, for starting them without MP
//! services (`psci.rs`): which cores exist (MADT GICC entries, by MPIDR) and how to reach the
//! PSCI firmware (FADT `ARM_BOOT_ARCH`). Plain byte parsing, tested on the host.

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

pub fn signature(table: &[u8]) -> Option<&[u8]> {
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
}
