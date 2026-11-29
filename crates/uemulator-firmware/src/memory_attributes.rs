//! `EFI_MEMORY_ATTRIBUTES_TABLE` (UEFI 2.10 section 4.6.4): the protections an OS may apply to
//! the runtime regions when it maps them for runtime services, so firmware code need not be
//! writable and firmware data need not be executable.
//!
//! Linux checks every entry against the memory map it got from `GetMemoryMap`
//! (`drivers/firmware/efi/memattr.c`) and ignores the whole table if one fails: an entry must lie
//! inside one runtime region and carry that region's type. So the firmware image, which the map
//! reports as one `RuntimeServicesCode` region (`memory.rs` says why), is described as two
//! `RuntimeServicesCode` entries, read-only code and non-executable data, the way EDK2 splits
//! a runtime driver's image by section.

use crate::memory_map::{PAGE_SIZE, Region};
use crate::uefi::memory_attribute::{RUNTIME, XP};
use crate::uefi::memory_type::{RUNTIME_SERVICES_CODE, RUNTIME_SERVICES_DATA};
use crate::uefi::{MEMORY_DESCRIPTOR_STRIDE, MemoryDescriptor};

/// Version 1, whose last header field is reserved. 2.10's version 2 only names that field
/// `Flags` (bit 0: forward control-flow guard, which an x86 firmware leaves clear), and Linux
/// before 6.2 drops a table whose version is above 1.
const VERSION: u32 = 1;
/// Version, NumberOfEntries, DescriptorSize, Reserved.
pub const HEADER_BYTES: usize = 16;

/// A runtime code range whose layout the firmware knows, with the protection it gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KnownCode {
    pub start: u64,
    pub end: u64,
    /// `RO` for code, `XP` for data.
    pub protection: u64,
}

/// The entries for the runtime regions of `regions` (sorted, as the map keeps them): data is
/// never executable; code is split by `known` (sorted, page-aligned), and code the firmware did
/// not lay out itself (a runtime driver someone loaded) gets no protection, which the spec
/// allows and which keeps a driver whose sections share pages working.
pub fn entries(regions: &[Region], known: &[KnownCode], mut emit: impl FnMut(MemoryDescriptor)) {
    let mut range = |kind: u32, start: u64, end: u64, protection: u64| {
        if start < end {
            emit(MemoryDescriptor {
                kind,
                pad: 0,
                physical_start: start,
                virtual_start: 0,
                number_of_pages: (end - start) / PAGE_SIZE,
                attribute: RUNTIME | protection,
            });
        }
    };
    for region in regions {
        match region.kind {
            RUNTIME_SERVICES_DATA => range(region.kind, region.start, region.end(), XP),
            RUNTIME_SERVICES_CODE => {
                let mut cursor = region.start;
                for code in known {
                    let start = code.start.max(region.start);
                    let end = code.end.min(region.end());
                    if start >= end {
                        continue;
                    }
                    range(region.kind, cursor, start, 0);
                    range(region.kind, start, end, code.protection);
                    cursor = end;
                }
                range(region.kind, cursor, region.end(), 0);
            }
            _ => {}
        }
    }
}

/// Writes the table into `buffer`; `None` when its entries do not all fit.
pub fn write(buffer: &mut [u8], regions: &[Region], known: &[KnownCode]) -> Option<usize> {
    let mut count = 0usize;
    let mut fits = true;
    entries(regions, known, |descriptor| {
        let at = HEADER_BYTES + count * MEMORY_DESCRIPTOR_STRIDE;
        let Some(slot) = buffer.get_mut(at..at + MEMORY_DESCRIPTOR_STRIDE) else {
            fits = false;
            return;
        };
        slot.fill(0);
        slot[0..4].copy_from_slice(&descriptor.kind.to_le_bytes());
        slot[8..16].copy_from_slice(&descriptor.physical_start.to_le_bytes());
        slot[16..24].copy_from_slice(&descriptor.virtual_start.to_le_bytes());
        slot[24..32].copy_from_slice(&descriptor.number_of_pages.to_le_bytes());
        slot[32..40].copy_from_slice(&descriptor.attribute.to_le_bytes());
        count += 1;
    });
    if !fits || buffer.len() < HEADER_BYTES {
        return None;
    }
    buffer[0..4].copy_from_slice(&VERSION.to_le_bytes());
    buffer[4..8].copy_from_slice(&(count as u32).to_le_bytes());
    buffer[8..12].copy_from_slice(&(MEMORY_DESCRIPTOR_STRIDE as u32).to_le_bytes());
    buffer[12..16].fill(0);
    Some(HEADER_BYTES + count * MEMORY_DESCRIPTOR_STRIDE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uefi::memory_attribute::{RO, WRITE_BACK};
    use crate::uefi::memory_type::{CONVENTIONAL, MEMORY_MAPPED_IO};

    const FIRMWARE: u64 = 0x10_0000;
    const DATA: u64 = 0x18_0000;
    const FIRMWARE_END: u64 = 0x30_0000;

    fn region(start: u64, end: u64, kind: u32) -> Region {
        Region {
            start,
            pages: (end - start) / PAGE_SIZE,
            kind,
            attribute: WRITE_BACK | RUNTIME,
        }
    }

    fn firmware() -> [KnownCode; 2] {
        [
            KnownCode {
                start: FIRMWARE,
                end: DATA,
                protection: RO,
            },
            KnownCode {
                start: DATA,
                end: FIRMWARE_END,
                protection: XP,
            },
        ]
    }

    fn collect(regions: &[Region], known: &[KnownCode]) -> alloc::vec::Vec<(u32, u64, u64, u64)> {
        let mut out = alloc::vec::Vec::new();
        entries(regions, known, |descriptor| {
            out.push((
                descriptor.kind,
                descriptor.physical_start,
                descriptor.number_of_pages * PAGE_SIZE,
                descriptor.attribute,
            ))
        });
        out
    }

    #[test]
    fn the_firmware_image_is_read_only_code_then_non_executable_data_of_the_same_type() {
        let regions = [
            region(0, FIRMWARE, CONVENTIONAL),
            region(FIRMWARE, FIRMWARE_END, RUNTIME_SERVICES_CODE),
            region(0x40_0000, 0x40_2000, RUNTIME_SERVICES_DATA),
            region(0xfec0_0000, 0xfec0_1000, MEMORY_MAPPED_IO),
        ];
        assert_eq!(
            collect(&regions, &firmware()),
            [
                (
                    RUNTIME_SERVICES_CODE,
                    FIRMWARE,
                    DATA - FIRMWARE,
                    RUNTIME | RO
                ),
                (
                    RUNTIME_SERVICES_CODE,
                    DATA,
                    FIRMWARE_END - DATA,
                    RUNTIME | XP
                ),
                (RUNTIME_SERVICES_DATA, 0x40_0000, 0x2000, RUNTIME | XP),
            ]
        );
    }

    #[test]
    fn runtime_code_the_firmware_did_not_lay_out_gets_no_protection() {
        // A runtime driver allocated right after the image merges into its region.
        let regions = [region(FIRMWARE, 0x30_4000, RUNTIME_SERVICES_CODE)];
        assert_eq!(
            collect(&regions, &firmware()),
            [
                (
                    RUNTIME_SERVICES_CODE,
                    FIRMWARE,
                    DATA - FIRMWARE,
                    RUNTIME | RO
                ),
                (
                    RUNTIME_SERVICES_CODE,
                    DATA,
                    FIRMWARE_END - DATA,
                    RUNTIME | XP
                ),
                (RUNTIME_SERVICES_CODE, FIRMWARE_END, 0x4000, RUNTIME),
            ]
        );
        let driver = [region(0x50_0000, 0x50_3000, RUNTIME_SERVICES_CODE)];
        assert_eq!(
            collect(&driver, &firmware()),
            [(RUNTIME_SERVICES_CODE, 0x50_0000, 0x3000, RUNTIME)]
        );
    }

    #[test]
    fn the_table_has_its_header_and_full_stride_entries() {
        let regions = [
            region(FIRMWARE, FIRMWARE_END, RUNTIME_SERVICES_CODE),
            region(0x40_0000, 0x40_1000, RUNTIME_SERVICES_DATA),
        ];
        let mut buffer = [0xaau8; HEADER_BYTES + 3 * MEMORY_DESCRIPTOR_STRIDE];
        let length = write(&mut buffer, &regions, &firmware()).unwrap();
        assert_eq!(length, buffer.len());
        let word = |at: usize| u32::from_le_bytes(buffer[at..at + 4].try_into().unwrap());
        let quad = |at: usize| u64::from_le_bytes(buffer[at..at + 8].try_into().unwrap());
        assert_eq!(
            [word(0), word(4), word(8), word(12)],
            [1, 3, MEMORY_DESCRIPTOR_STRIDE as u32, 0]
        );
        let last = HEADER_BYTES + 2 * MEMORY_DESCRIPTOR_STRIDE;
        assert_eq!(word(last), RUNTIME_SERVICES_DATA);
        assert_eq!(quad(last + 8), 0x40_0000);
        assert_eq!(quad(last + 16), 0, "no virtual address");
        assert_eq!(quad(last + 24), 1);
        assert_eq!(quad(last + 32), RUNTIME | XP);
        assert!(
            buffer[last + 40..last + 48].iter().all(|&byte| byte == 0),
            "padding cleared"
        );
    }

    #[test]
    fn a_table_that_does_not_fit_is_refused() {
        let regions = [region(FIRMWARE, FIRMWARE_END, RUNTIME_SERVICES_CODE)];
        let mut buffer = [0u8; HEADER_BYTES + MEMORY_DESCRIPTOR_STRIDE];
        assert_eq!(write(&mut buffer, &regions, &firmware()), None);
    }
}
