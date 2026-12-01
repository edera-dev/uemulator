//! An Arm SMMUv3 driver just big enough for passthrough (`passthrough.rs`): every stream
//! bypasses translation as before, except the passed-through devices', which translate through
//! one stage-1 context whose tables map device address `a` (guest-physical) to the host memory
//! holding guest RAM, plus a doorbell page per device for its MSI-X writes.
//!
//! Reference: Arm IHI 0070 (SMMUv3), chapters 3 (operation), 5 (data structures: STE 5.2, CD
//! 5.4), 4 (commands) and 6 (registers); the page table format is the Armv8-A stage 1 one with a
//! 4 KiB granule (Arm ARM D8). Linux's `drivers/iommu/arm/arm-smmu-v3` was read for which fields
//! matter in practice.
//!
//! Everything but `Smmu` itself is plain data built in memory, tested on the host. The tables
//! are read by the SMMU at their (identity-mapped) addresses, so they live in boxes that never
//! move or get freed while the SMMU can walk them.

use alloc::boxed::Box;
use alloc::vec::Vec;

pub const PAGE_SIZE: u64 = 4096;
const PAGE_SHIFT: u32 = 12;
const ENTRIES_PER_TABLE: usize = 512;
const INDEX_BITS: u32 = 9;
/// 48-bit input addresses: T0SZ = 64 - 48, and the walk starts at level 0.
const INPUT_ADDRESS_BITS: u32 = 48;
const LEVELS: u32 = 4;

/// Stage 1 descriptors (Arm ARM D8.3): valid and table/page are bits 0 and 1; a page sets the
/// access flag, inner shareable, read-write at any EL (AP[2:1] = 01) and MAIR attribute 0.
const DESCRIPTOR_VALID: u64 = 1 << 0;
const DESCRIPTOR_TABLE_OR_PAGE: u64 = 1 << 1;
const DESCRIPTOR_ATTR_INDEX_SHIFT: u32 = 2;
const DESCRIPTOR_AP_READ_WRITE_ANY: u64 = 0b01 << 6;
const DESCRIPTOR_INNER_SHAREABLE: u64 = 0b11 << 8;
const DESCRIPTOR_ACCESS_FLAG: u64 = 1 << 10;
const DESCRIPTOR_ADDRESS_MASK: u64 = 0x0000_ffff_ffff_f000;
/// Attribute 0 of the context's MAIR: Normal memory, write-back read/write-allocate, inner and
/// outer. Guest RAM is ordinary cacheable host memory, and the device's accesses are coherent.
const MAIR_NORMAL_WRITE_BACK: u64 = 0xff;
const MAIR_INDEX_NORMAL: u64 = 0;

/// A 4 KiB translation table, aligned as the walker needs.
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

/// A stage 1 address space of 4 KiB pages.
pub struct PageTables {
    /// `tables[0]` is the level 0 root; the others are found through it. Kept here so they are
    /// freed only when the address space is.
    tables: Vec<Box<Table>>,
}

impl PageTables {
    pub fn new() -> PageTables {
        PageTables {
            tables: alloc::vec![Table::zeroed()],
        }
    }

    pub fn root(&self) -> u64 {
        self.tables[0].address()
    }

    /// Every table, for cleaning them to memory for an SMMU whose walks are not coherent.
    pub fn table_ranges(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.tables.iter().map(|table| (table.address(), PAGE_SIZE))
    }

    fn index(address: u64, level: u32) -> usize {
        let shift = PAGE_SHIFT + INDEX_BITS * (LEVELS - 1 - level);
        ((address >> shift) as usize) & (ENTRIES_PER_TABLE - 1)
    }

    /// Maps `bytes` of device addresses from `device_address` onto host memory from `host`,
    /// read-write, a page at a time; all three page aligned.
    pub fn map(&mut self, device_address: u64, host: u64, bytes: u64) {
        debug_assert!((device_address | host | bytes).is_multiple_of(PAGE_SIZE));
        debug_assert!(device_address + bytes <= 1 << INPUT_ADDRESS_BITS);
        for page in 0..bytes / PAGE_SIZE {
            let address = device_address + page * PAGE_SIZE;
            let leaf = self.leaf_table(address);
            self.tables[leaf].0[Self::index(address, LEVELS - 1)] = ((host + page * PAGE_SIZE)
                & DESCRIPTOR_ADDRESS_MASK)
                | DESCRIPTOR_VALID
                | DESCRIPTOR_TABLE_OR_PAGE
                | MAIR_INDEX_NORMAL << DESCRIPTOR_ATTR_INDEX_SHIFT
                | DESCRIPTOR_AP_READ_WRITE_ANY
                | DESCRIPTOR_INNER_SHAREABLE
                | DESCRIPTOR_ACCESS_FLAG;
        }
    }

    /// The position in `tables` of the level 3 table covering `address`, made as needed.
    fn leaf_table(&mut self, address: u64) -> usize {
        let mut table = 0;
        for level in 0..LEVELS - 1 {
            let index = Self::index(address, level);
            let entry = self.tables[table].0[index];
            table = if entry & DESCRIPTOR_VALID != 0 {
                let next = entry & DESCRIPTOR_ADDRESS_MASK;
                self.tables
                    .iter()
                    .position(|candidate| candidate.address() == next)
                    .expect("a table descriptor points at one of ours")
            } else {
                let next = Table::zeroed();
                self.tables[table].0[index] =
                    next.address() | DESCRIPTOR_VALID | DESCRIPTOR_TABLE_OR_PAGE;
                self.tables.push(next);
                self.tables.len() - 1
            };
        }
        table
    }

    /// The host address `device_address` translates to, as the SMMU's walk would find it.
    #[cfg(test)]
    pub fn translate(&self, device_address: u64) -> Option<u64> {
        let mut table = &self.tables[0];
        for level in 0..LEVELS {
            let entry = table.0[Self::index(device_address, level)];
            if entry & DESCRIPTOR_VALID == 0 {
                return None;
            }
            if level == LEVELS - 1 {
                return Some((entry & DESCRIPTOR_ADDRESS_MASK) | (device_address % PAGE_SIZE));
            }
            let next = entry & DESCRIPTOR_ADDRESS_MASK;
            table = self
                .tables
                .iter()
                .find(|candidate| candidate.address() == next)?;
        }
        None
    }
}

/// Stream table entry (IHI 0070, 5.2): 64 bytes; only the first two doublewords are needed for
/// bypass and stage 1.
pub const STE_WORDS: usize = 8;
const STE_VALID: u64 = 1 << 0;
const STE_CONFIG_SHIFT: u32 = 1;
const STE_CONFIG_ABORT: u64 = 0b000;
const STE_CONFIG_BYPASS: u64 = 0b100;
const STE_CONFIG_STAGE1: u64 = 0b101;
const STE_S1_CONTEXT_MASK: u64 = 0x000f_ffff_ffff_ffc0;
/// Word 1: the CD fetch's inner and outer cacheability (write-back read/write-allocate) and
/// shareability (inner), and SHCFG = incoming for bypass.
const STE_S1_CIR_WRITE_BACK: u64 = 1 << 2;
const STE_S1_COR_WRITE_BACK: u64 = 1 << 4;
const STE_S1_CSH_INNER: u64 = 0b11 << 6;
const STE_SHCFG_INCOMING: u64 = 0b01 << 44;

pub fn ste_abort() -> [u64; STE_WORDS] {
    let mut ste = [0; STE_WORDS];
    ste[0] = STE_VALID | STE_CONFIG_ABORT << STE_CONFIG_SHIFT;
    ste
}

pub fn ste_bypass() -> [u64; STE_WORDS] {
    let mut ste = [0; STE_WORDS];
    ste[0] = STE_VALID | STE_CONFIG_BYPASS << STE_CONFIG_SHIFT;
    ste[1] = STE_SHCFG_INCOMING;
    ste
}

/// Stage 1 through the single context descriptor at `context` (S1Fmt linear, S1CDMax 0).
pub fn ste_stage1(context: u64) -> [u64; STE_WORDS] {
    let mut ste = [0; STE_WORDS];
    ste[0] = STE_VALID | STE_CONFIG_STAGE1 << STE_CONFIG_SHIFT | (context & STE_S1_CONTEXT_MASK);
    ste[1] = STE_S1_CIR_WRITE_BACK | STE_S1_COR_WRITE_BACK | STE_S1_CSH_INNER;
    ste
}

/// Context descriptor (IHI 0070, 5.4): 64 bytes.
pub const CD_WORDS: usize = 8;
const CD_T0SZ: u64 = (64 - INPUT_ADDRESS_BITS) as u64;
const CD_TG0_4K: u64 = 0b00 << 6;
const CD_IR0_WRITE_BACK: u64 = 0b01 << 8;
const CD_OR0_WRITE_BACK: u64 = 0b01 << 10;
const CD_SH0_INNER: u64 = 0b11 << 12;
/// TTB1 is not used: walks of the upper half fault.
const CD_EPD1: u64 = 1 << 30;
const CD_VALID: u64 = 1 << 31;
const CD_IPS_SHIFT: u32 = 32;
/// Access flag faults are disabled: the pages are made with the flag set anyway.
const CD_AFFD: u64 = 1 << 35;
const CD_AA64: u64 = 1 << 41;
/// R: record faults; A: abort (not stall) on a fault. A PCIe device cannot stall.
const CD_RECORD_FAULTS: u64 = 1 << 45;
const CD_ABORT_ON_FAULT: u64 = 1 << 46;
/// ASET: the ASID is not shared with any CPU's, so broadcast TLB maintenance need not match it.
const CD_ASET: u64 = 1 << 47;
const CD_ASID_SHIFT: u32 = 48;
const CD_TTB0_MASK: u64 = 0x000f_ffff_ffff_fff0;
/// IPS field of the CD; IDR5.OAS uses the same encoding (0 = 32 bits ... 5 = 48 bits).
pub const IPS_48_BITS: u64 = 5;

/// A context descriptor where the SMMU can find it: an STE keeps only bits 51:6 of its address,
/// so one that is not 64-byte aligned is read from the 64 bytes before it.
#[repr(C, align(64))]
pub struct ContextDescriptor(pub [u64; CD_WORDS]);

pub fn context_descriptor(root: u64, asid: u16, ips: u64) -> [u64; CD_WORDS] {
    let mut cd = [0; CD_WORDS];
    cd[0] = CD_T0SZ
        | CD_TG0_4K
        | CD_IR0_WRITE_BACK
        | CD_OR0_WRITE_BACK
        | CD_SH0_INNER
        | CD_EPD1
        | CD_VALID
        | ips.min(IPS_48_BITS) << CD_IPS_SHIFT
        | CD_AFFD
        | CD_AA64
        | CD_RECORD_FAULTS
        | CD_ABORT_ON_FAULT
        | CD_ASET
        | (asid as u64) << CD_ASID_SHIFT;
    cd[1] = root & CD_TTB0_MASK;
    cd[3] = MAIR_NORMAL_WRITE_BACK;
    cd
}

/// Commands (IHI 0070, 4.1): two doublewords, the opcode in the low byte.
pub type Command = [u64; 2];
const OPCODE_CFGI_STE: u64 = 0x03;
const OPCODE_CFGI_ALL: u64 = 0x04;
const OPCODE_TLBI_NH_ALL: u64 = 0x10;
const OPCODE_SYNC: u64 = 0x46;
const CFGI_STE_SID_SHIFT: u32 = 32;
const CFGI_STE_LEAF: u64 = 1;
/// CFGI_ALL is CFGI_STE_RANGE with Range = 31: every stream.
const CFGI_ALL_RANGE: u64 = 31;

pub fn command_cfgi_ste(stream_id: u32) -> Command {
    [
        OPCODE_CFGI_STE | (stream_id as u64) << CFGI_STE_SID_SHIFT,
        CFGI_STE_LEAF,
    ]
}

pub fn command_cfgi_all() -> Command {
    [OPCODE_CFGI_ALL, CFGI_ALL_RANGE]
}

pub fn command_tlbi_nh_all() -> Command {
    [OPCODE_TLBI_NH_ALL, 0]
}

/// CMD_SYNC with no completion signal: completion is CONS reaching it.
pub fn command_sync() -> Command {
    [OPCODE_SYNC, 0]
}

/// Queue pointers (IHI 0070, 3.5): the index in the low `log2_size` bits and a wrap bit above
/// it, so a full queue and an empty one differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueuePointer {
    pub value: u32,
    pub log2_size: u32,
}

impl QueuePointer {
    pub fn index(self) -> usize {
        (self.value & ((1 << self.log2_size) - 1)) as usize
    }

    pub fn next(self) -> QueuePointer {
        let wrap_and_index = (1u32 << (self.log2_size + 1)) - 1;
        QueuePointer {
            value: (self.value + 1) & wrap_and_index,
            log2_size: self.log2_size,
        }
    }

    /// Whether the queue with this producer and `consumer` has no room for one more entry.
    pub fn is_full(self, consumer: QueuePointer) -> bool {
        self.index() == consumer.index() && self.value != consumer.value
    }
}

#[cfg(target_os = "uefi")]
pub use hardware::Smmu;

#[cfg(target_os = "uefi")]
mod hardware {
    use super::*;
    use alloc::alloc::{Layout, alloc_zeroed};
    use alloc::format;
    use alloc::string::String;
    use core::time::Duration;

    // Register offsets (IHI 0070, 6.2 and 6.3), all in page 0.
    const IDR0: usize = 0x00;
    const IDR1: usize = 0x04;
    const IDR5: usize = 0x14;
    const CR0: usize = 0x20;
    const CR0ACK: usize = 0x24;
    const CR1: usize = 0x28;
    const CR2: usize = 0x2c;
    const GERROR: usize = 0x60;
    const STRTAB_BASE: usize = 0x80;
    const STRTAB_BASE_CFG: usize = 0x88;
    const CMDQ_BASE: usize = 0x90;
    const CMDQ_PROD: usize = 0x98;
    const CMDQ_CONS: usize = 0x9c;

    const IDR0_S1P: u32 = 1 << 1;
    const IDR0_TTF_SHIFT: u32 = 2;
    const IDR0_TTF_AARCH64: u32 = 0b10;
    const IDR1_SIDSIZE_MASK: u32 = 0x3f;
    const IDR1_CMDQS_SHIFT: u32 = 21;
    const IDR1_QUEUE_SIZE_MASK: u32 = 0x1f;
    const IDR5_OAS_MASK: u32 = 0b111;
    const IDR5_GRAN4K: u32 = 1 << 4;
    const CR0_SMMUEN: u32 = 1 << 0;
    const CR0_CMDQEN: u32 = 1 << 3;
    /// Queues and tables: inner and outer write-back, inner shareable.
    const CR1_WRITE_BACK_INNER_SHAREABLE: u32 =
        0b01 | 0b01 << 2 | 0b11 << 4 | 0b01 << 6 | 0b01 << 8 | 0b11 << 10;
    /// Record faults on stream IDs past the table instead of dropping them silently.
    const CR2_RECINVSID: u32 = 1 << 1;
    const BASE_READ_ALLOCATE: u64 = 1 << 62;
    const STRTAB_ADDRESS_MASK: u64 = 0x000f_ffff_ffff_ffc0;
    const CMDQ_ADDRESS_MASK: u64 = 0x000f_ffff_ffff_ffe0;
    const CONS_ERROR_SHIFT: u32 = 24;
    const CONS_ERROR_MASK: u32 = 0x7f;
    const GERROR_CMDQ_ERR: u32 = 1 << 0;
    /// A linear stream table of 2^16 entries is 4 MiB; more stream ID bits would need the
    /// two-level format, which no passed-through device here needs.
    const MAX_STREAM_TABLE_LOG2: u32 = 16;
    const MAX_COMMAND_QUEUE_LOG2: u32 = 8;
    const STE_BYTES: usize = STE_WORDS * 8;
    const COMMAND_BYTES: usize = 16;
    /// How long a register acknowledgement or the command queue may take.
    const POLL_INTERVAL: Duration = Duration::from_micros(10);
    const POLL_ATTEMPTS: usize = 100_000;
    /// The one context every passed-through stream uses.
    const ASID: u16 = 1;

    /// The SMMU, with every stream it has bypassing translation except those `attach`ed.
    pub struct Smmu {
        base: usize,
        coherent: bool,
        stream_table: &'static mut [[u64; STE_WORDS]],
        command_queue: &'static mut [Command],
        producer: QueuePointer,
        context: Box<ContextDescriptor>,
        tables: PageTables,
        ips: u64,
        attached: Vec<u32>,
    }

    // Owned by the passthrough devices behind it, under their lock; only the boot processor
    // (machine build and reset) changes it.
    unsafe impl Send for Smmu {}

    /// Zeroed memory at `align`, never freed: the SMMU reads it for as long as the machine runs.
    fn leak_zeroed(bytes: usize, align: usize) -> Option<*mut u8> {
        let layout = Layout::from_size_align(bytes, align).ok()?;
        let pointer = unsafe { alloc_zeroed(layout) };
        (!pointer.is_null()).then_some(pointer)
    }

    /// Orders memory writes (tables, queue entries) before the register write that publishes
    /// them to the SMMU.
    fn barrier() {
        unsafe { core::arch::asm!("dsb sy", options(nostack, preserves_flags)) };
    }

    impl Smmu {
        fn read32(&self, register: usize) -> u32 {
            unsafe { core::ptr::read_volatile((self.base + register) as *const u32) }
        }

        fn write32(&self, register: usize, value: u32) {
            unsafe { core::ptr::write_volatile((self.base + register) as *mut u32, value) }
        }

        fn write64(&self, register: usize, value: u64) {
            unsafe { core::ptr::write_volatile((self.base + register) as *mut u64, value) }
        }

        fn wait_for(&self, what: &str, mut done: impl FnMut(&Smmu) -> bool) -> Result<(), String> {
            for _ in 0..POLL_ATTEMPTS {
                if done(self) {
                    return Ok(());
                }
                uefi::boot::stall(POLL_INTERVAL);
            }
            Err(format!("SMMU: timed out waiting for {what}"))
        }

        fn set_cr0(&self, value: u32) -> Result<(), String> {
            self.write32(CR0, value);
            self.wait_for("CR0ACK", |smmu| smmu.read32(CR0ACK) == value)
        }

        /// Takes the SMMU at `base` over: off, a stream table in which every stream bypasses,
        /// the command queue, then on again. `coherent` is the IORT's word on its table walks.
        pub fn take_over(base: u64, coherent: bool) -> Result<Smmu, String> {
            let base = base as usize;
            let read = |register: usize| unsafe {
                core::ptr::read_volatile((base + register) as *const u32)
            };
            let idr0 = read(IDR0);
            let idr1 = read(IDR1);
            let idr5 = read(IDR5);
            if idr0 & IDR0_S1P == 0
                || (idr0 >> IDR0_TTF_SHIFT) & IDR0_TTF_AARCH64 == 0
                || idr5 & IDR5_GRAN4K == 0
            {
                return Err("the SMMU has no stage 1 with AArch64 4 KiB tables".into());
            }
            let stream_log2 = (idr1 & IDR1_SIDSIZE_MASK).min(MAX_STREAM_TABLE_LOG2);
            let command_log2 =
                ((idr1 >> IDR1_CMDQS_SHIFT) & IDR1_QUEUE_SIZE_MASK).min(MAX_COMMAND_QUEUE_LOG2);
            let streams = 1usize << stream_log2;
            // A linear stream table is aligned to its size (IHI 0070, 6.3.24), the command queue
            // to its own or 32 bytes.
            let table_bytes = streams * STE_BYTES;
            let table = leak_zeroed(table_bytes, table_bytes)
                .ok_or("no memory for the SMMU's stream table")?;
            let queue_bytes = (1usize << command_log2) * COMMAND_BYTES;
            let queue = leak_zeroed(queue_bytes, queue_bytes.max(32))
                .ok_or("no memory for the SMMU's command queue")?;
            let tables = PageTables::new();
            let mut smmu = Smmu {
                base,
                coherent,
                stream_table: unsafe {
                    core::slice::from_raw_parts_mut(table.cast::<[u64; STE_WORDS]>(), streams)
                },
                command_queue: unsafe {
                    core::slice::from_raw_parts_mut(queue.cast::<Command>(), 1 << command_log2)
                },
                producer: QueuePointer {
                    value: 0,
                    log2_size: command_log2,
                },
                context: Box::new(ContextDescriptor(context_descriptor(
                    tables.root(),
                    ASID,
                    (idr5 & IDR5_OAS_MASK) as u64,
                ))),
                ips: (idr5 & IDR5_OAS_MASK) as u64,
                tables,
                attached: Vec::new(),
            };
            for entry in smmu.stream_table.iter_mut() {
                *entry = ste_bypass();
            }
            smmu.clean(table as u64, table_bytes as u64);
            smmu.set_cr0(0)?;
            smmu.write32(CR1, CR1_WRITE_BACK_INNER_SHAREABLE);
            smmu.write32(CR2, CR2_RECINVSID);
            smmu.write64(
                STRTAB_BASE,
                BASE_READ_ALLOCATE | (table as u64 & STRTAB_ADDRESS_MASK),
            );
            // FMT 0 (linear), LOG2SIZE.
            smmu.write32(STRTAB_BASE_CFG, stream_log2);
            smmu.write64(
                CMDQ_BASE,
                BASE_READ_ALLOCATE | (queue as u64 & CMDQ_ADDRESS_MASK) | command_log2 as u64,
            );
            smmu.write32(CMDQ_PROD, 0);
            smmu.write32(CMDQ_CONS, 0);
            barrier();
            smmu.set_cr0(CR0_CMDQEN)?;
            smmu.run(&[command_cfgi_all(), command_tlbi_nh_all()])?;
            smmu.set_cr0(CR0_CMDQEN | CR0_SMMUEN)?;
            Ok(smmu)
        }

        fn clean(&self, start: u64, bytes: u64) {
            if !self.coherent {
                crate::psci::clean_to_coherency(start as usize, bytes as usize);
            }
            barrier();
        }

        /// Issues `commands` and a CMD_SYNC, and waits until the SMMU has consumed all of them.
        fn run(&mut self, commands: &[Command]) -> Result<(), String> {
            for command in commands.iter().chain([&command_sync()]) {
                let consumer = QueuePointer {
                    value: self.read32(CMDQ_CONS),
                    log2_size: self.producer.log2_size,
                };
                if self.producer.is_full(consumer) {
                    self.drain()?;
                }
                let index = self.producer.index();
                self.command_queue[index] = *command;
                let entry = &self.command_queue[index] as *const Command as u64;
                self.clean(entry, COMMAND_BYTES as u64);
                self.producer = self.producer.next();
                self.write32(CMDQ_PROD, self.producer.value);
            }
            self.drain()
        }

        fn drain(&self) -> Result<(), String> {
            let producer = self.producer.value;
            let wrap_and_index = (1u32 << (self.producer.log2_size + 1)) - 1;
            self.wait_for("the command queue", |smmu| {
                let consumer = smmu.read32(CMDQ_CONS);
                consumer & wrap_and_index == producer
                    || (consumer >> CONS_ERROR_SHIFT) & CONS_ERROR_MASK != 0
                    || smmu.read32(GERROR) & GERROR_CMDQ_ERR != 0
            })?;
            let consumer = self.read32(CMDQ_CONS);
            let error = (consumer >> CONS_ERROR_SHIFT) & CONS_ERROR_MASK;
            if error != 0 {
                return Err(format!("SMMU: command error {error:#x}"));
            }
            Ok(())
        }

        fn write_ste(&mut self, stream_id: u32, ste: [u64; STE_WORDS]) -> Result<(), String> {
            let entry = self
                .stream_table
                .get_mut(stream_id as usize)
                .ok_or_else(|| format!("SMMU: stream {stream_id:#x} is past its stream table"))?;
            // Word 0 holds V: invalidate first, write the rest, then validate, so the SMMU never
            // reads a half-written entry (IHI 0070, 3.21.3).
            entry[0] = 0;
            entry[1..].copy_from_slice(&ste[1..]);
            let address = entry.as_ptr() as u64;
            self.clean(address, STE_BYTES as u64);
            self.run(&[command_cfgi_ste(stream_id)])?;
            self.stream_table[stream_id as usize][0] = ste[0];
            self.clean(address, STE_BYTES as u64);
            self.run(&[command_cfgi_ste(stream_id)])
        }

        /// The device behind `stream_id` aborts every access until `map` gives it memory.
        pub fn attach(&mut self, stream_id: u32) -> Result<(), String> {
            self.write_ste(stream_id, ste_abort())?;
            self.attached.push(stream_id);
            Ok(())
        }

        /// Replaces the address space of every attached stream with `mappings`: (device
        /// address, host address, bytes).
        pub fn map(&mut self, mappings: &[(u64, u64, u64)]) -> Result<(), String> {
            for &stream_id in &self.attached.clone() {
                self.write_ste(stream_id, ste_abort())?;
            }
            let mut tables = PageTables::new();
            for &(device_address, host, bytes) in mappings {
                tables.map(device_address, host, bytes);
            }
            for (start, bytes) in tables.table_ranges() {
                self.clean(start, bytes);
            }
            self.context.0 = context_descriptor(tables.root(), ASID, self.ips);
            let context = self.context.0.as_ptr() as u64;
            self.clean(context, (CD_WORDS * 8) as u64);
            // The old tables are unreachable now that no stream uses the context; the TLB
            // invalidation below drops what the SMMU cached of them.
            self.tables = tables;
            self.run(&[command_tlbi_nh_all()])?;
            for &stream_id in &self.attached.clone() {
                self.write_ste(stream_id, ste_stage1(context))?;
            }
            Ok(())
        }

        /// Every attached stream aborts again: for a machine reset, before guest RAM goes away.
        pub fn block(&mut self) -> Result<(), String> {
            for &stream_id in &self.attached.clone() {
                self.write_ste(stream_id, ste_abort())?;
            }
            self.run(&[command_tlbi_nh_all()])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn mapped_pages_translate_to_their_host_pages_and_nothing_else_does() {
        let mut tables = PageTables::new();
        let host = 0x8_0000_0000;
        tables.map(0, host, 4 * PAGE_SIZE);
        tables.map(4 * GIB, host + GIB, 2 * PAGE_SIZE);
        assert_eq!(tables.translate(0x10), Some(host + 0x10));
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

    #[test]
    fn mappings_share_the_tables_above_their_pages() {
        let mut tables = PageTables::new();
        tables.map(0, 0x1000_0000, 512 * PAGE_SIZE);
        // One table per level: 512 pages fit one level 3 table.
        assert_eq!(tables.table_ranges().count(), 4);
        tables.map(512 * PAGE_SIZE, 0x2000_0000, PAGE_SIZE);
        assert_eq!(tables.table_ranges().count(), 5);
    }

    #[test]
    fn tables_are_page_aligned_for_the_walker() {
        let mut tables = PageTables::new();
        tables.map(1 << 40, 0x4000_0000, PAGE_SIZE);
        assert!(
            tables
                .table_ranges()
                .all(|(start, _)| start % PAGE_SIZE == 0)
        );
    }

    #[test]
    fn pages_are_valid_accessed_shareable_read_write_normal_memory() {
        let mut tables = PageTables::new();
        tables.map(0, 0x1234_5000, PAGE_SIZE);
        let leaf = tables.tables.last().unwrap().0[0];
        assert_eq!(leaf & DESCRIPTOR_ADDRESS_MASK, 0x1234_5000);
        assert_eq!(leaf & 0b11, 0b11, "valid page");
        assert_eq!((leaf >> 2) & 0b111, 0, "MAIR attribute 0");
        assert_eq!((leaf >> 6) & 0b11, 0b01, "read-write");
        assert_eq!((leaf >> 8) & 0b11, 0b11, "inner shareable");
        assert_ne!(leaf & DESCRIPTOR_ACCESS_FLAG, 0);
    }

    #[test]
    fn stream_table_entries_bypass_abort_or_translate_through_one_context() {
        assert_eq!(ste_bypass()[0], 0b1001);
        assert_eq!(ste_abort()[0], 0b0001);
        let ste = ste_stage1(0x4000_1040);
        assert_eq!(ste[0] & 0xf, 0b1011, "valid, config 0b101");
        assert_eq!(ste[0] & STE_S1_CONTEXT_MASK, 0x4000_1040);
        assert_eq!(ste[0] >> 59, 0, "one context descriptor");
        assert_eq!(
            ste[1] & 0xff,
            0b1101_0100,
            "CD fetch write-back, inner shareable"
        );
    }

    #[test]
    fn the_context_describes_a_48_bit_4k_aarch64_space() {
        let cd = context_descriptor(0x8_1234_5000, 7, 2);
        assert_eq!(cd[0] & 0x3f, 16, "T0SZ");
        assert_eq!((cd[0] >> 6) & 0b11, 0, "4 KiB granule");
        assert_ne!(cd[0] & CD_VALID, 0);
        assert_ne!(cd[0] & CD_AA64, 0);
        assert_ne!(cd[0] & CD_EPD1, 0);
        assert_eq!((cd[0] >> 32) & 0b111, 2, "IPS from the SMMU's output size");
        assert_eq!(cd[0] >> 48, 7, "ASID");
        assert_eq!(cd[1], 0x8_1234_5000);
        assert_eq!(cd[3] & 0xff, MAIR_NORMAL_WRITE_BACK);
        assert_eq!((context_descriptor(0, 0, 6)[0] >> 32) & 0b111, IPS_48_BITS);
    }

    #[test]
    fn commands_carry_their_opcode_and_operands() {
        assert_eq!(command_cfgi_ste(0x1_0018), [0x0001_0018_0000_0003, 1]);
        assert_eq!(command_cfgi_all(), [0x04, 31]);
        assert_eq!(command_sync()[0] & 0xff, 0x46);
        assert_eq!(command_tlbi_nh_all()[0], 0x10);
    }

    #[test]
    fn queue_pointers_wrap_with_a_wrap_bit_and_tell_full_from_empty() {
        let mut producer = QueuePointer {
            value: 0,
            log2_size: 2,
        };
        let consumer = producer;
        assert!(!producer.is_full(consumer), "empty");
        for _ in 0..4 {
            producer = producer.next();
        }
        assert_eq!((producer.value, producer.index()), (0b100, 0));
        assert!(producer.is_full(consumer));
        for _ in 0..4 {
            producer = producer.next();
        }
        assert_eq!(producer.value, 0, "the wrap bit flips back");
    }

    #[test]
    fn a_context_descriptor_is_where_the_stream_table_entry_says() {
        let context = Box::new(ContextDescriptor([0; CD_WORDS]));
        let address = context.0.as_ptr() as u64;
        assert_eq!(address % 64, 0);
        assert_eq!(ste_stage1(address)[0] & STE_S1_CONTEXT_MASK, address);
    }
}
