//! Translation tables for a passed-through device's DMA (`passthrough.rs`): device address
//! (guest-physical) to the host memory holding guest RAM, in 4 KiB pages. One walker for both
//! IOMMUs the application drives; they differ in their descriptor bits and depth:
//!
//! - `Format::ArmStage1`: Armv8-A stage 1, 4 KiB granule, 48-bit input, four levels (Arm ARM D8),
//!   what an SMMUv3 context descriptor points at (`smmu.rs`).
//! - `Format::VtdSecondLevel`: Intel VT-d second-level tables (VT-d spec 9.8, 3.6), three levels
//!   for 39-bit and four for 48-bit device addresses, what a legacy-mode context entry points at
//!   (`vtd.rs`).
//! - `Format::AmdVi`: AMD IOMMU host page tables (AMD spec 48882, 2.2.3), three or four levels,
//!   what a device table entry points at (`amdvi.rs`).
//!
//! The IOMMU reads the tables at their (identity-mapped) addresses, so they live in boxes that
//! never move, freed only with the whole address space once nothing walks it.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec::Vec;

pub const PAGE_SIZE: u64 = 4096;
const PAGE_SHIFT: u32 = 12;
const ENTRIES_PER_TABLE: usize = 512;
const INDEX_BITS: u32 = 9;
/// Bits 51:12 of a descriptor hold the next table's or the page's address in every format.
const DESCRIPTOR_ADDRESS_MASK: u64 = 0x000f_ffff_ffff_f000;

/// 48-bit input addresses: T0SZ = 64 - 48, and the walk starts at level 0.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
pub const ARM_STAGE1_INPUT_BITS: u32 = 48;
const ARM_STAGE1_LEVELS: u32 = 4;
/// Arm stage 1 descriptors (Arm ARM D8.3): valid and table/page are bits 0 and 1; a page sets the
/// access flag, inner shareable, read-write at any EL (AP[2:1] = 01) and MAIR attribute 0.
const ARM_VALID: u64 = 1 << 0;
const ARM_TABLE_OR_PAGE: u64 = 1 << 1;
const ARM_ATTR_INDEX_SHIFT: u32 = 2;
const ARM_MAIR_INDEX_NORMAL: u64 = 0;
const ARM_AP_READ_WRITE_ANY: u64 = 0b01 << 6;
const ARM_INNER_SHAREABLE: u64 = 0b11 << 8;
const ARM_ACCESS_FLAG: u64 = 1 << 10;
/// VT-d second-level entries (VT-d spec 9.8): read and write permission in bits 0 and 1, on the
/// tables as well as the pages; an entry with neither is not present.
const VTD_READ: u64 = 1 << 0;
const VTD_WRITE: u64 = 1 << 1;
/// AMD IOMMU page table entries (48882, 2.2.3): present in bit 0, the level of the table the entry
/// points at in bits 11:9 (0 for a 4 KiB page), and read and write permission in bits 61 and 62,
/// which every level must grant.
const AMD_PRESENT: u64 = 1 << 0;
const AMD_NEXT_LEVEL_SHIFT: u32 = 9;
const AMD_READ: u64 = 1 << 61;
const AMD_WRITE: u64 = 1 << 62;

/// An arm64 build walks only `ArmStage1` tables and an x86 one only the other two; all are built
/// everywhere for the host tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    ArmStage1,
    /// `levels` is 3 (39-bit device addresses) or 4 (48-bit).
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    VtdSecondLevel { levels: u32 },
    /// `levels` is 3 or 4, the device table entry's Mode.
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    AmdVi { levels: u32 },
}

impl Format {
    fn levels(self) -> u32 {
        match self {
            Format::ArmStage1 => ARM_STAGE1_LEVELS,
            Format::VtdSecondLevel { levels } | Format::AmdVi { levels } => levels,
        }
    }

    /// How many bits of device address the tables translate.
    pub fn input_bits(self) -> u32 {
        PAGE_SHIFT + INDEX_BITS * self.levels()
    }

    fn present(self, entry: u64) -> bool {
        match self {
            Format::ArmStage1 => entry & ARM_VALID != 0,
            Format::VtdSecondLevel { .. } => entry & (VTD_READ | VTD_WRITE) != 0,
            Format::AmdVi { .. } => entry & AMD_PRESENT != 0,
        }
    }

    /// An entry pointing at `table`, made in a table `depth` levels below the root.
    fn table_descriptor(self, table: u64, depth: u32) -> u64 {
        let address = table & DESCRIPTOR_ADDRESS_MASK;
        match self {
            Format::ArmStage1 => address | ARM_VALID | ARM_TABLE_OR_PAGE,
            Format::VtdSecondLevel { .. } => address | VTD_READ | VTD_WRITE,
            // The root is level `levels`; what an entry at `depth` points at is one below it.
            Format::AmdVi { levels } => {
                let next_level = (levels - depth - 1) as u64;
                address | AMD_PRESENT | next_level << AMD_NEXT_LEVEL_SHIFT | AMD_READ | AMD_WRITE
            }
        }
    }

    fn page_descriptor(self, page: u64) -> u64 {
        let address = page & DESCRIPTOR_ADDRESS_MASK;
        match self {
            Format::ArmStage1 => {
                address
                    | ARM_VALID
                    | ARM_TABLE_OR_PAGE
                    | ARM_MAIR_INDEX_NORMAL << ARM_ATTR_INDEX_SHIFT
                    | ARM_AP_READ_WRITE_ANY
                    | ARM_INNER_SHAREABLE
                    | ARM_ACCESS_FLAG
            }
            Format::VtdSecondLevel { .. } => address | VTD_READ | VTD_WRITE,
            // Next level 0: a 4 KiB page.
            Format::AmdVi { .. } => address | AMD_PRESENT | AMD_READ | AMD_WRITE,
        }
    }
}

/// A 4 KiB translation table, aligned as the walkers need.
#[repr(C, align(4096))]
pub struct Table(pub [u64; ENTRIES_PER_TABLE]);

impl Table {
    fn zeroed() -> Box<Table> {
        Box::new(Table([0; ENTRIES_PER_TABLE]))
    }

    pub fn address(&self) -> u64 {
        self as *const Table as u64
    }
}

/// An address space of 4 KiB pages.
pub struct PageTables {
    format: Format,
    /// `tables[0]` is the root; the others are found through it. Kept here so they are freed only
    /// when the address space is.
    tables: Vec<Box<Table>>,
    /// The position in `tables` of the table at each address, for following a descriptor down.
    /// Guest RAM of tens of GiB is millions of pages and thousands of tables: a search through
    /// `tables` per step made mapping it quadratic, minutes before a guest's first instruction.
    by_address: BTreeMap<u64, usize>,
}

impl PageTables {
    pub fn new(format: Format) -> PageTables {
        let root = Table::zeroed();
        let mut by_address = BTreeMap::new();
        by_address.insert(root.address(), 0);
        PageTables {
            format,
            tables: alloc::vec![root],
            by_address,
        }
    }

    pub fn root(&self) -> u64 {
        self.tables[0].address()
    }

    /// Every table, for flushing them to memory for an IOMMU whose walks are not coherent.
    pub fn table_ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.tables.iter().map(|table| (table.address(), PAGE_SIZE))
    }

    fn index(&self, address: u64, level: u32) -> usize {
        let shift = PAGE_SHIFT + INDEX_BITS * (self.format.levels() - 1 - level);
        ((address >> shift) as usize) & (ENTRIES_PER_TABLE - 1)
    }

    /// Maps `bytes` of device addresses from `device_address` onto host memory from `host`,
    /// read-write, a page at a time; all three page aligned and inside the format's input range.
    pub fn map(&mut self, device_address: u64, host: u64, bytes: u64) {
        debug_assert!((device_address | host | bytes).is_multiple_of(PAGE_SIZE));
        debug_assert!(device_address + bytes <= 1 << self.format.input_bits());
        let last_level = self.format.levels() - 1;
        let mut leaf = None;
        for page in 0..bytes / PAGE_SIZE {
            let address = device_address + page * PAGE_SIZE;
            let index = self.index(address, last_level);
            // A new leaf table only every `ENTRIES_PER_TABLE` pages.
            let table = match leaf {
                Some(table) if index != 0 => table,
                _ => self.leaf_table(address),
            };
            leaf = Some(table);
            self.tables[table].0[index] = self.format.page_descriptor(host + page * PAGE_SIZE);
        }
    }

    /// The position in `tables` of the last-level table covering `address`, made as needed.
    fn leaf_table(&mut self, address: u64) -> usize {
        let mut table = 0;
        for level in 0..self.format.levels() - 1 {
            let index = self.index(address, level);
            let entry = self.tables[table].0[index];
            table = if self.format.present(entry) {
                let next = entry & DESCRIPTOR_ADDRESS_MASK;
                *self
                    .by_address
                    .get(&next)
                    .expect("a table descriptor points at one of ours")
            } else {
                let next = Table::zeroed();
                self.tables[table].0[index] = self.format.table_descriptor(next.address(), level);
                self.by_address.insert(next.address(), self.tables.len());
                self.tables.push(next);
                self.tables.len() - 1
            };
        }
        table
    }

    /// The host address `device_address` translates to, as the IOMMU's walk would find it.
    #[cfg(test)]
    pub fn translate(&self, device_address: u64) -> Option<u64> {
        let levels = self.format.levels();
        let mut table = &self.tables[0];
        for level in 0..levels {
            let entry = table.0[self.index(device_address, level)];
            if !self.format.present(entry) {
                return None;
            }
            let next = entry & DESCRIPTOR_ADDRESS_MASK;
            if level == levels - 1 {
                return Some(next | (device_address % PAGE_SIZE));
            }
            table = self
                .tables
                .iter()
                .find(|candidate| candidate.address() == next)?;
        }
        None
    }

    #[cfg(test)]
    fn last_entry(&self) -> u64 {
        self.tables.last().unwrap().0[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;
    const FORMATS: [Format; 5] = [
        Format::ArmStage1,
        Format::VtdSecondLevel { levels: 3 },
        Format::VtdSecondLevel { levels: 4 },
        Format::AmdVi { levels: 3 },
        Format::AmdVi { levels: 4 },
    ];

    #[test]
    fn mapped_pages_translate_to_their_host_pages_and_nothing_else_does() {
        for format in FORMATS {
            let mut tables = PageTables::new(format);
            let host = 0x8_0000_0000;
            tables.map(0, host, 4 * PAGE_SIZE);
            tables.map(4 * GIB, host + GIB, 2 * PAGE_SIZE);
            assert_eq!(tables.translate(0x10), Some(host + 0x10), "{format:?}");
            assert_eq!(
                tables.translate(3 * PAGE_SIZE + 0xfff),
                Some(host + 3 * PAGE_SIZE + 0xfff)
            );
            assert_eq!(tables.translate(4 * PAGE_SIZE), None);
            assert_eq!(
                tables.translate(4 * GIB + PAGE_SIZE),
                Some(host + GIB + PAGE_SIZE)
            );
            assert_eq!(tables.translate(GIB), None);
        }
    }

    #[test]
    fn mappings_share_the_tables_above_their_pages() {
        for (format, levels) in [
            (Format::ArmStage1, 4),
            (Format::VtdSecondLevel { levels: 3 }, 3),
        ] {
            let mut tables = PageTables::new(format);
            tables.map(0, 0x1000_0000, 512 * PAGE_SIZE);
            // One table per level: 512 pages fit one last-level table.
            assert_eq!(tables.table_ranges().count(), levels);
            tables.map(512 * PAGE_SIZE, 0x2000_0000, PAGE_SIZE);
            assert_eq!(tables.table_ranges().count(), levels + 1);
        }
    }

    #[test]
    fn a_large_mapping_from_the_middle_of_a_table_translates_across_table_boundaries() {
        // 4 GiB of guest RAM, starting 3 pages into a leaf table: a million pages and two
        // thousand leaf tables, each found once.
        const START: u64 = 3 * PAGE_SIZE;
        const BYTES: u64 = 4 << 30;
        const HOST: u64 = 0x10_0000_0000;
        let mut tables = PageTables::new(Format::VtdSecondLevel { levels: 4 });
        tables.map(START, HOST, BYTES);
        let leaf_span = PAGE_SIZE * ENTRIES_PER_TABLE as u64;
        for address in [
            START,
            leaf_span - PAGE_SIZE,
            leaf_span,
            START + BYTES - PAGE_SIZE,
        ] {
            assert_eq!(
                tables.translate(address),
                Some(HOST + address - START),
                "{address:#x}"
            );
        }
        assert_eq!(tables.translate(START + BYTES), None);
        assert_eq!(tables.translate(0), None);
    }

    #[test]
    fn the_formats_cover_39_and_48_bit_device_addresses() {
        assert_eq!(Format::ArmStage1.input_bits(), ARM_STAGE1_INPUT_BITS);
        assert_eq!(Format::VtdSecondLevel { levels: 3 }.input_bits(), 39);
        assert_eq!(Format::VtdSecondLevel { levels: 4 }.input_bits(), 48);
    }

    #[test]
    fn tables_are_page_aligned_for_the_walker() {
        let mut tables = PageTables::new(Format::ArmStage1);
        tables.map(1 << 40, 0x4000_0000, PAGE_SIZE);
        assert!(
            tables
                .table_ranges()
                .all(|(start, _)| start % PAGE_SIZE == 0)
        );
    }

    #[test]
    fn arm_pages_are_valid_accessed_shareable_read_write_normal_memory() {
        let mut tables = PageTables::new(Format::ArmStage1);
        tables.map(0, 0x1234_5000, PAGE_SIZE);
        let leaf = tables.last_entry();
        assert_eq!(leaf & DESCRIPTOR_ADDRESS_MASK, 0x1234_5000);
        assert_eq!(leaf & 0b11, 0b11, "valid page");
        assert_eq!((leaf >> 2) & 0b111, 0, "MAIR attribute 0");
        assert_eq!((leaf >> 6) & 0b11, 0b01, "read-write");
        assert_eq!((leaf >> 8) & 0b11, 0b11, "inner shareable");
        assert_ne!(leaf & ARM_ACCESS_FLAG, 0);
    }

    #[test]
    fn vtd_pages_and_tables_are_read_write_with_nothing_else_set() {
        let mut tables = PageTables::new(Format::VtdSecondLevel { levels: 3 });
        tables.map(0, 0x1234_5000, PAGE_SIZE);
        assert_eq!(tables.last_entry(), 0x1234_5000 | 0b11);
        let root = tables.tables[0].0[0];
        assert_eq!(
            root & !DESCRIPTOR_ADDRESS_MASK,
            0b11,
            "table entry: R and W only"
        );
    }

    #[test]
    fn amd_entries_name_the_level_below_and_grant_read_and_write_at_every_level() {
        let mut tables = PageTables::new(Format::AmdVi { levels: 4 });
        tables.map(0, 0x1234_5000, PAGE_SIZE);
        let next_levels: Vec<u64> = tables
            .tables
            .iter()
            .map(|table| (table.0[0] >> AMD_NEXT_LEVEL_SHIFT) & 0b111)
            .collect();
        assert_eq!(
            next_levels,
            [3, 2, 1, 0],
            "root points at level 3, the leaf is a page"
        );
        for table in &tables.tables {
            assert_eq!(
                table.0[0] & (AMD_PRESENT | AMD_READ | AMD_WRITE),
                AMD_PRESENT | AMD_READ | AMD_WRITE
            );
        }
        assert_eq!(tables.last_entry() & DESCRIPTOR_ADDRESS_MASK, 0x1234_5000);
    }
}
