//! A polling NVMe driver, enough for the boot path: the admin queue, one I/O queue pair, one
//! command in flight, no interrupts, namespace 1 with 512-byte blocks. The device model is
//! `crates/uemulator/src/dev/nvme.rs`; this follows NVM Express Base 1.4, 7.6.1 (initialization).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};

use crate::memory;
use crate::pci::{self, Function};
use crate::uefi::memory_type::BOOT_SERVICES_DATA;

pub const SECTOR_BYTES: usize = 512;
const PAGE_BYTES: usize = 4096;
/// Class 01h (storage), subclass 08h (non-volatile memory), interface 02h (NVMe).
const CLASS_NVME: u32 = 0x01_08_02;
const REGISTER_CLASS: u8 = 0x08;
const CLASS_SHIFT: u32 = 8;
const BAR_FLAG_BITS: u32 = 0xf;
const BAR_TYPE_MASK: u32 = 0b110;
const BAR_TYPE_64: u32 = 0b100;

const REG_CAP: usize = 0x00;
const REG_CC: usize = 0x14;
const REG_CSTS: usize = 0x1c;
const REG_AQA: usize = 0x24;
const REG_ASQ: usize = 0x28;
const REG_ACQ: usize = 0x30;
const DOORBELLS: usize = 0x1000;
const CAP_MQES_MASK: u64 = 0xffff;
const CAP_DSTRD_SHIFT: u32 = 32;
const CAP_DSTRD_MASK: u64 = 0xf;
const CC_ENABLE: u32 = 1;
/// 64-byte submission and 16-byte completion entries, as log2.
const CC_IOSQES: u32 = 6 << 16;
const CC_IOCQES: u32 = 4 << 20;
const CSTS_READY: u32 = 1;
const CSTS_FATAL: u32 = 1 << 1;

/// Entries per queue: plenty for one command at a time, and a single page either way.
const QUEUE_ENTRIES: u16 = 16;
const SQ_ENTRY_BYTES: usize = 64;
const CQ_ENTRY_BYTES: usize = 16;
const IO_QUEUE: u16 = 1;
pub const NAMESPACE_ID: u32 = 1;

const ADMIN_CREATE_SQ: u8 = 0x01;
const ADMIN_CREATE_CQ: u8 = 0x05;
const ADMIN_IDENTIFY: u8 = 0x06;
const IO_FLUSH: u8 = 0x00;
const IO_WRITE: u8 = 0x01;
const IO_READ: u8 = 0x02;
const IDENTIFY_NAMESPACE: u32 = 0x00;
const IDENTIFY_CONTROLLER: u32 = 0x01;
/// Identify Namespace: NSZE at 0, FLBAS at 26 (its low nibble picks the format), the formats from
/// 128, 4 bytes each with LBADS (log2 of the block size) in the third byte. Identify Controller:
/// MDTS at 77, EUI-64 of a namespace at 120 of Identify Namespace.
const NAMESPACE_SIZE: usize = 0;
const NAMESPACE_FORMATTED_LBA: usize = 26;
const NAMESPACE_FORMATS: usize = 128;
const NAMESPACE_EUI64: usize = 120;
const FORMAT_DATA_SIZE: usize = 2;
const CONTROLLER_MDTS: usize = 77;
/// Create I/O queue CDW11: physically contiguous, interrupts off.
const QUEUE_CONTIGUOUS: u32 = 1;
const STATUS_SHIFT: u32 = 17;
const STATUS_MASK: u32 = 0x7fff;
const PHASE: u32 = 1 << 16;

/// The bounce buffer, and so the largest transfer in one command: 16 pages, a PRP list of 15.
/// Callers' buffers have any alignment (BlockIO's IoAlign is 0), and PRP entries after the first
/// must be page aligned, so every transfer is copied through it.
const BOUNCE_PAGES: usize = 16;
/// The controller answers during the doorbell write in this emulator; this bound is for one that
/// never does.
const POLL_LIMIT: u32 = 50_000_000;

/// One page each: admin SQ and CQ, I/O SQ and CQ, the PRP list, then the bounce buffer.
const ADMIN_SQ_PAGE: usize = 0;
const ADMIN_CQ_PAGE: usize = 1;
const IO_SQ_PAGE: usize = 2;
const IO_CQ_PAGE: usize = 3;
const PRP_LIST_PAGE: usize = 4;
const BOUNCE_PAGE: usize = 5;
const MEMORY_PAGES: usize = BOUNCE_PAGE + BOUNCE_PAGES;

struct Queue {
    submissions: *mut u8,
    completions: *mut u8,
    tail: u16,
    head: u16,
    phase: bool,
    submission_doorbell: *mut u32,
    completion_doorbell: *mut u32,
}

pub struct Nvme {
    pub function: Function,
    registers: *mut u8,
    memory: *mut u8,
    admin: Queue,
    io: Queue,
    command_id: u16,
    /// Entries in every queue, admin and I/O alike.
    queue_entries: u16,
    max_transfer_bytes: usize,
    pub sector_count: u64,
    pub eui64: u64,
    pub read_only: bool,
}

/// The NVMe controllers on the bus whose namespace 1 has 512-byte blocks, ready.
// Boxed: the disks are leaked and BlockIO devices keep their addresses.
#[allow(clippy::vec_box)]
pub fn probe_all() -> Vec<Box<Nvme>> {
    pci::scan()
        .into_iter()
        .filter(|function| {
            pci::read32(function.device, function.function, REGISTER_CLASS) >> CLASS_SHIFT
                == CLASS_NVME
        })
        .filter_map(Nvme::new)
        .map(Box::new)
        .collect()
}

fn poll_until(mut done: impl FnMut() -> bool) -> bool {
    for _ in 0..POLL_LIMIT {
        if done() {
            return true;
        }
        core::hint::spin_loop();
    }
    false
}

impl Nvme {
    fn new(function: Function) -> Option<Self> {
        let (device, number) = (function.device, function.function);
        let low = pci::read32(device, number, pci::REGISTER_BAR0);
        let mut base = (low & !BAR_FLAG_BITS) as u64;
        if low & BAR_TYPE_MASK == BAR_TYPE_64 {
            base |= (pci::read32(device, number, pci::REGISTER_BAR0 + 4) as u64) << 32;
        }
        if base == 0 {
            return None;
        }
        let command = pci::read32(device, number, pci::REGISTER_COMMAND);
        pci::write32(
            device,
            number,
            pci::REGISTER_COMMAND,
            command | pci::COMMAND_MEMORY_SPACE | pci::COMMAND_BUS_MASTER,
        );
        let registers = base as *mut u8;
        let memory = memory::allocate_zeroed_pages(BOOT_SERVICES_DATA, MEMORY_PAGES as u64)?;
        let page = |index: usize| unsafe { memory.add(index * PAGE_BYTES) };
        let capabilities = unsafe { read_volatile(registers.add(REG_CAP).cast::<u64>()) };
        let stride = 4usize << ((capabilities >> CAP_DSTRD_SHIFT) & CAP_DSTRD_MASK);
        let entries = QUEUE_ENTRIES.min((capabilities & CAP_MQES_MASK) as u16 + 1);
        let doorbell = |index: usize| unsafe { registers.add(DOORBELLS + index * stride).cast() };
        let queue = |submissions: usize, completions: usize, id: usize| Queue {
            submissions: page(submissions),
            completions: page(completions),
            tail: 0,
            head: 0,
            phase: true,
            submission_doorbell: doorbell(2 * id),
            completion_doorbell: doorbell(2 * id + 1),
        };
        let mut nvme = Nvme {
            function,
            registers,
            memory,
            admin: queue(ADMIN_SQ_PAGE, ADMIN_CQ_PAGE, 0),
            io: queue(IO_SQ_PAGE, IO_CQ_PAGE, IO_QUEUE as usize),
            command_id: 0,
            queue_entries: entries,
            max_transfer_bytes: BOUNCE_PAGES * PAGE_BYTES,
            sector_count: 0,
            eui64: 0,
            read_only: false,
        };
        if nvme.start().is_none() {
            nvme.reset();
            memory::free_pages(memory as u64, MEMORY_PAGES as u64);
            return None;
        }
        Some(nvme)
    }

    fn register(&self, offset: usize) -> u32 {
        unsafe { read_volatile(self.registers.add(offset).cast::<u32>()) }
    }

    fn set_register(&self, offset: usize, value: u32) {
        unsafe { write_volatile(self.registers.add(offset).cast::<u32>(), value) }
    }

    fn set_register64(&self, offset: usize, value: u64) {
        self.set_register(offset, value as u32);
        self.set_register(offset + 4, (value >> 32) as u32);
    }

    fn page(&self, index: usize) -> *mut u8 {
        unsafe { self.memory.add(index * PAGE_BYTES) }
    }

    /// Disables the controller, sets up the admin queues, enables it, then reads the namespace
    /// and creates the I/O queue pair.
    fn start(&mut self) -> Option<()> {
        let entries = self.queue_entries;
        self.set_register(REG_CC, 0);
        if !poll_until(|| self.register(REG_CSTS) & CSTS_READY == 0) {
            return None;
        }
        let size = (entries - 1) as u32;
        self.set_register(REG_AQA, size | size << 16);
        self.set_register64(REG_ASQ, self.page(ADMIN_SQ_PAGE) as u64);
        self.set_register64(REG_ACQ, self.page(ADMIN_CQ_PAGE) as u64);
        self.set_register(REG_CC, CC_ENABLE | CC_IOSQES | CC_IOCQES);
        if !poll_until(|| self.register(REG_CSTS) & (CSTS_READY | CSTS_FATAL) != 0)
            || self.register(REG_CSTS) & CSTS_FATAL != 0
        {
            return None;
        }
        let identify = self.page(BOUNCE_PAGE) as u64;
        self.admin_command(ADMIN_IDENTIFY, 0, identify, [IDENTIFY_CONTROLLER, 0])?;
        let mdts = unsafe { self.page(BOUNCE_PAGE).add(CONTROLLER_MDTS).read() };
        if mdts != 0 {
            // MDTS is in units of the minimum page size, 4 KiB here (CAP.MPSMIN 0).
            let limit = PAGE_BYTES << mdts.min(20);
            self.max_transfer_bytes = self.max_transfer_bytes.min(limit);
        }
        self.admin_command(
            ADMIN_IDENTIFY,
            NAMESPACE_ID,
            identify,
            [IDENTIFY_NAMESPACE, 0],
        )?;
        let data = unsafe { core::slice::from_raw_parts(self.page(BOUNCE_PAGE), PAGE_BYTES) };
        let format = (data[NAMESPACE_FORMATTED_LBA] & 0xf) as usize;
        let block_shift = data[NAMESPACE_FORMATS + 4 * format + FORMAT_DATA_SIZE];
        if 1usize << block_shift != SECTOR_BYTES {
            return None;
        }
        self.sector_count =
            u64::from_le_bytes(data[NAMESPACE_SIZE..NAMESPACE_SIZE + 8].try_into().ok()?);
        self.eui64 =
            u64::from_be_bytes(data[NAMESPACE_EUI64..NAMESPACE_EUI64 + 8].try_into().ok()?);
        let queue_size = (entries as u32 - 1) << 16;
        self.admin_command(
            ADMIN_CREATE_CQ,
            0,
            self.page(IO_CQ_PAGE) as u64,
            [IO_QUEUE as u32 | queue_size, QUEUE_CONTIGUOUS],
        )?;
        self.admin_command(
            ADMIN_CREATE_SQ,
            0,
            self.page(IO_SQ_PAGE) as u64,
            [
                IO_QUEUE as u32 | queue_size,
                QUEUE_CONTIGUOUS | (IO_QUEUE as u32) << 16,
            ],
        )?;
        Some(())
    }

    fn admin_command(
        &mut self,
        opcode: u8,
        namespace: u32,
        prp1: u64,
        cdw: [u32; 2],
    ) -> Option<()> {
        let mut entry = [0u32; SQ_ENTRY_BYTES / 4];
        entry[1] = namespace;
        entry[6] = prp1 as u32;
        entry[7] = (prp1 >> 32) as u32;
        entry[10] = cdw[0];
        entry[11] = cdw[1];
        self.submit(false, opcode, entry).then_some(())
    }

    /// Puts the command on the admin or I/O queue, rings the doorbell and waits for its
    /// completion. True when it succeeded.
    fn submit(&mut self, io: bool, opcode: u8, mut entry: [u32; SQ_ENTRY_BYTES / 4]) -> bool {
        self.command_id = self.command_id.wrapping_add(1);
        entry[0] = opcode as u32 | (self.command_id as u32) << 16;
        let entries = self.queue_entries;
        let queue = if io { &mut self.io } else { &mut self.admin };
        unsafe {
            let slot = queue
                .submissions
                .add(queue.tail as usize * SQ_ENTRY_BYTES)
                .cast::<u32>();
            for (index, word) in entry.iter().enumerate() {
                write_volatile(slot.add(index), *word);
            }
            queue.tail = (queue.tail + 1) % entries;
            write_volatile(queue.submission_doorbell, queue.tail as u32);
            let completion = queue.completions.add(queue.head as usize * CQ_ENTRY_BYTES);
            let status_word = completion.add(12).cast::<u32>();
            let expected = if queue.phase { PHASE } else { 0 };
            if !poll_until(|| read_volatile(status_word) & PHASE == expected) {
                return false;
            }
            let status = (read_volatile(status_word) >> STATUS_SHIFT) & STATUS_MASK;
            queue.head = (queue.head + 1) % entries;
            if queue.head == 0 {
                queue.phase = !queue.phase;
            }
            write_volatile(queue.completion_doorbell, queue.head as u32);
            status == 0
        }
    }

    /// A read or write of `bytes` from `first` through the bounce buffer, which the caller filled
    /// before (a write) or empties after (a read).
    fn transfer(&mut self, opcode: u8, first: u64, bytes: usize) -> bool {
        let bounce = self.page(BOUNCE_PAGE) as u64;
        let pages = bytes.div_ceil(PAGE_BYTES);
        let prp2 = match pages {
            0 | 1 => 0,
            2 => bounce + PAGE_BYTES as u64,
            _ => {
                let list = self.page(PRP_LIST_PAGE).cast::<u64>();
                for index in 1..pages {
                    unsafe {
                        list.add(index - 1)
                            .write(bounce + (index * PAGE_BYTES) as u64)
                    };
                }
                list as u64
            }
        };
        let mut entry = [0u32; SQ_ENTRY_BYTES / 4];
        entry[1] = NAMESPACE_ID;
        entry[6] = bounce as u32;
        entry[7] = (bounce >> 32) as u32;
        entry[8] = prp2 as u32;
        entry[9] = (prp2 >> 32) as u32;
        entry[10] = first as u32;
        entry[11] = (first >> 32) as u32;
        entry[12] = (bytes / SECTOR_BYTES - 1) as u32;
        self.submit(true, opcode, entry)
    }

    pub fn read(&mut self, first_sector: u64, buffer: &mut [u8]) -> bool {
        if !buffer.len().is_multiple_of(SECTOR_BYTES)
            || first_sector + (buffer.len() / SECTOR_BYTES) as u64 > self.sector_count
        {
            return false;
        }
        let mut sector = first_sector;
        for chunk in buffer.chunks_mut(self.max_transfer_bytes) {
            if !self.transfer(IO_READ, sector, chunk.len()) {
                return false;
            }
            let bounce =
                unsafe { core::slice::from_raw_parts(self.page(BOUNCE_PAGE), chunk.len()) };
            chunk.copy_from_slice(bounce);
            sector += (chunk.len() / SECTOR_BYTES) as u64;
        }
        true
    }

    pub fn write(&mut self, first_sector: u64, buffer: &[u8]) -> bool {
        if self.read_only
            || !buffer.len().is_multiple_of(SECTOR_BYTES)
            || first_sector + (buffer.len() / SECTOR_BYTES) as u64 > self.sector_count
        {
            return false;
        }
        let mut sector = first_sector;
        for chunk in buffer.chunks(self.max_transfer_bytes) {
            let bounce =
                unsafe { core::slice::from_raw_parts_mut(self.page(BOUNCE_PAGE), chunk.len()) };
            bounce.copy_from_slice(chunk);
            if !self.transfer(IO_WRITE, sector, chunk.len()) {
                return false;
            }
            sector += (chunk.len() / SECTOR_BYTES) as u64;
        }
        true
    }

    pub fn flush(&mut self) -> bool {
        let mut entry = [0u32; SQ_ENTRY_BYTES / 4];
        entry[1] = NAMESPACE_ID;
        self.submit(true, IO_FLUSH, entry)
    }

    /// Disables the controller, which drops its queues, so the OS finds it as after power-on.
    pub fn reset(&mut self) {
        self.set_register(REG_CC, 0);
        poll_until(|| self.register(REG_CSTS) & CSTS_READY == 0);
    }
}
