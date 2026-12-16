//! A polling AHCI driver, enough for the boot path: each port with a device gets one command
//! slot, one command table and a bounce buffer, and runs one command at a time without
//! interrupts. Disks are read and written in their 512-byte sectors (READ/WRITE DMA EXT); CD/DVD
//! drives are read in 2048-byte sectors (READ(10) in a PACKET command), which is the block size
//! their BlockIO reports, as EDK2's does: Windows' boot manager finds the disc's UDF anchor by
//! block number. The device model is `crates/uemulator/src/dev/ahci.rs`; this follows AHCI 1.3.1,
//! 10.1.2 (system software initialization) and 10.3.1 (starting a port).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};

use crate::memory;
use crate::pci::{self, Function};
use crate::uefi::memory_type::BOOT_SERVICES_DATA;

pub const DISK_SECTOR_BYTES: usize = 512;
pub const CD_SECTOR_BYTES: usize = 2048;
const PAGE_BYTES: usize = 4096;
/// Class 01h (storage), subclass 06h (SATA), interface 01h (AHCI).
const CLASS_AHCI: u32 = 0x01_06_01;
const REGISTER_CLASS: u8 = 0x08;
const CLASS_SHIFT: u32 = 8;
/// ABAR, the register block, is BAR5.
const REGISTER_BAR5: u8 = pci::REGISTER_BAR0 + 5 * 4;
const BAR_FLAG_BITS: u32 = 0xf;

const REG_GHC: usize = 0x04;
const REG_PI: usize = 0x0c;
const GHC_AHCI_ENABLE: u32 = 1 << 31;
const PORT_REGISTERS: usize = 0x100;
const PORT_STRIDE: usize = 0x80;
const MAX_PORTS: usize = 32;

const PORT_CLB: usize = 0x00;
const PORT_CLBU: usize = 0x04;
const PORT_FB: usize = 0x08;
const PORT_FBU: usize = 0x0c;
const PORT_IS: usize = 0x10;
const PORT_CMD: usize = 0x18;
const PORT_TFD: usize = 0x20;
const PORT_SIG: usize = 0x24;
const PORT_SSTS: usize = 0x28;
const PORT_SERR: usize = 0x30;
const PORT_CI: usize = 0x38;
const CMD_START: u32 = 1;
const CMD_FIS_RECEIVE: u32 = 1 << 4;
const CMD_FIS_RUNNING: u32 = 1 << 14;
const CMD_LIST_RUNNING: u32 = 1 << 15;
const SSTS_DETECTION_MASK: u32 = 0xf;
/// A device present and the link up.
const SSTS_DETECTION_PRESENT: u32 = 3;
const SIGNATURE_ATAPI: u32 = 0xeb14_0101;
const SIGNATURE_DISK: u32 = 0x0000_0101;
const INTERRUPT_TASK_FILE_ERROR: u32 = 1 << 30;
const TFD_ERROR: u32 = 1;
const TFD_BUSY_OR_DRQ: u32 = 0x88;

/// Slot 0's header: CFL (the command FIS's dwords) in 4:0, ATAPI bit 5, write bit 6, PRDT
/// length from bit 16; then the byte count, then the table's address.
const HEADER_ATAPI: u32 = 1 << 5;
const HEADER_WRITE: u32 = 1 << 6;
const HEADER_COMMAND_FIS_DWORDS: u32 = 5;
const HEADER_ONE_PRD: u32 = 1 << 16;
const TABLE_ATAPI_COMMAND: usize = 0x40;
const TABLE_PRDT: usize = 0x80;
const FIS_REGISTER_HOST_TO_DEVICE: u8 = 0x27;
const FIS_COMMAND: u8 = 0x80;
const DEVICE_LBA: u8 = 0x40;
/// PACKET's features: the data moves by DMA.
const PACKET_DMA: u8 = 1;

const ATA_IDENTIFY: u8 = 0xec;
const ATA_READ_DMA_EXT: u8 = 0x25;
const ATA_WRITE_DMA_EXT: u8 = 0x35;
const ATA_FLUSH_CACHE_EXT: u8 = 0xea;
const ATA_PACKET: u8 = 0xa0;
const SCSI_TEST_UNIT_READY: u8 = 0x00;
const SCSI_READ_CAPACITY: u8 = 0x25;
const SCSI_READ_10: u8 = 0x28;
const PACKET_BYTES: usize = 12;
/// IDENTIFY words 100-103: the LBA48 sector count.
const IDENTIFY_LBA48_SECTORS: usize = 200;
const IDENTIFY_BYTES: usize = 512;

/// One page for the command list (1 KiB at 0), the received FIS area (256 bytes at 1 KiB) and
/// slot 0's command table (at 2 KiB, one PRD), then the bounce buffer, which one PRD covers.
/// Callers' buffers have any alignment and may sit anywhere, so every transfer is copied through
/// it.
const RECEIVED_FIS: usize = 0x400;
const COMMAND_TABLE: usize = 0x800;
const BOUNCE_PAGES: usize = 16;
const BOUNCE_BYTES: usize = BOUNCE_PAGES * PAGE_BYTES;
const MEMORY_PAGES: usize = 1 + BOUNCE_PAGES;
/// The controller answers during the PxCI write in this emulator; this bound is for one that
/// never does.
const POLL_LIMIT: u32 = 50_000_000;

pub struct AhciDrive {
    pub function: Function,
    /// The HBA port, for the `Sata` device path node.
    pub port: u16,
    pub atapi: bool,
    registers: *mut u8,
    memory: *mut u8,
    /// In `block_bytes` blocks: 512-byte sectors on a disk, 2048-byte ones on a disc.
    pub block_count: u64,
}

/// Every device on every AHCI controller, by controller and then port, ready.
// Boxed: the drives are leaked and BlockIO devices keep their addresses.
#[allow(clippy::vec_box)]
pub fn probe_all() -> Vec<Box<AhciDrive>> {
    let mut drives = Vec::new();
    for function in pci::scan() {
        let (device, number) = (function.device, function.function);
        if pci::read32(device, number, REGISTER_CLASS) >> CLASS_SHIFT != CLASS_AHCI {
            continue;
        }
        let base = (pci::read32(device, number, REGISTER_BAR5) & !BAR_FLAG_BITS) as u64;
        if base == 0 {
            continue;
        }
        let command = pci::read32(device, number, pci::REGISTER_COMMAND);
        pci::write32(
            device,
            number,
            pci::REGISTER_COMMAND,
            command | pci::COMMAND_MEMORY_SPACE | pci::COMMAND_BUS_MASTER,
        );
        let hba = base as *mut u8;
        unsafe {
            let control = read_volatile(hba.add(REG_GHC).cast::<u32>());
            write_volatile(hba.add(REG_GHC).cast::<u32>(), control | GHC_AHCI_ENABLE);
        }
        let implemented = unsafe { read_volatile(hba.add(REG_PI).cast::<u32>()) };
        for port in 0..MAX_PORTS {
            if implemented & (1 << port) == 0 {
                continue;
            }
            let registers = unsafe { hba.add(PORT_REGISTERS + port * PORT_STRIDE) };
            if let Some(drive) = AhciDrive::new(function, port as u16, registers) {
                drives.push(Box::new(drive));
            }
        }
    }
    drives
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

impl AhciDrive {
    fn new(function: Function, port: u16, registers: *mut u8) -> Option<Self> {
        let register =
            |offset: usize| unsafe { read_volatile(registers.add(offset).cast::<u32>()) };
        if register(PORT_SSTS) & SSTS_DETECTION_MASK != SSTS_DETECTION_PRESENT {
            return None;
        }
        let atapi = match register(PORT_SIG) {
            SIGNATURE_ATAPI => true,
            SIGNATURE_DISK => false,
            _ => return None,
        };
        let memory = memory::allocate_zeroed_pages(BOOT_SERVICES_DATA, MEMORY_PAGES as u64)?;
        let mut drive = AhciDrive {
            function,
            port,
            atapi,
            registers,
            memory,
            block_count: 0,
        };
        if drive.start().is_none() {
            drive.reset();
            memory::free_pages(memory as u64, MEMORY_PAGES as u64);
            return None;
        }
        Some(drive)
    }

    fn register(&self, offset: usize) -> u32 {
        unsafe { read_volatile(self.registers.add(offset).cast::<u32>()) }
    }

    fn set_register(&self, offset: usize, value: u32) {
        unsafe { write_volatile(self.registers.add(offset).cast::<u32>(), value) }
    }

    fn at(&self, offset: usize) -> *mut u8 {
        unsafe { self.memory.add(offset) }
    }

    fn bounce(&self) -> *mut u8 {
        self.at(PAGE_BYTES)
    }

    /// Stops the port, points it at our memory, starts it, and sizes the device.
    fn start(&mut self) -> Option<()> {
        self.stop()?;
        let list = self.memory as u64;
        let received = self.at(RECEIVED_FIS) as u64;
        self.set_register(PORT_CLB, list as u32);
        self.set_register(PORT_CLBU, (list >> 32) as u32);
        self.set_register(PORT_FB, received as u32);
        self.set_register(PORT_FBU, (received >> 32) as u32);
        self.set_register(PORT_SERR, u32::MAX);
        self.set_register(PORT_IS, u32::MAX);
        self.set_register(PORT_CMD, CMD_FIS_RECEIVE);
        poll_until(|| self.register(PORT_TFD) & TFD_BUSY_OR_DRQ == 0).then_some(())?;
        self.set_register(PORT_CMD, CMD_FIS_RECEIVE | CMD_START);
        self.block_count = if self.atapi {
            self.disc_capacity()?
        } else {
            self.disk_capacity()?
        };
        Some(())
    }

    /// Clears ST and then FRE, each once the HBA says it has stopped (AHCI 1.3.1 10.1.2).
    fn stop(&self) -> Option<()> {
        let command = self.register(PORT_CMD);
        self.set_register(PORT_CMD, command & !CMD_START);
        poll_until(|| self.register(PORT_CMD) & CMD_LIST_RUNNING == 0).then_some(())?;
        self.set_register(PORT_CMD, self.register(PORT_CMD) & !CMD_FIS_RECEIVE);
        poll_until(|| self.register(PORT_CMD) & CMD_FIS_RUNNING == 0).then_some(())
    }

    /// Runs `fis` (and with `packet`, that ATAPI command) in slot 0 with one PRD of `bytes` of
    /// the bounce buffer. True when it finished without an error.
    fn command(
        &self,
        fis: [u8; 20],
        packet: Option<[u8; PACKET_BYTES]>,
        bytes: usize,
        write: bool,
    ) -> bool {
        let table = self.at(COMMAND_TABLE);
        let bounce = self.bounce() as u64;
        let mut header = HEADER_COMMAND_FIS_DWORDS;
        if packet.is_some() {
            header |= HEADER_ATAPI;
        }
        if write {
            header |= HEADER_WRITE;
        }
        if bytes != 0 {
            header |= HEADER_ONE_PRD;
        }
        unsafe {
            let list = self.memory.cast::<u32>();
            write_volatile(list, header);
            write_volatile(list.add(1), 0);
            write_volatile(list.add(2), table as u32);
            write_volatile(list.add(3), (table as u64 >> 32) as u32);
            core::ptr::copy_nonoverlapping(fis.as_ptr(), table, fis.len());
            if let Some(packet) = packet {
                core::ptr::copy_nonoverlapping(
                    packet.as_ptr(),
                    table.add(TABLE_ATAPI_COMMAND),
                    PACKET_BYTES,
                );
            }
            let prd = table.add(TABLE_PRDT).cast::<u32>();
            write_volatile(prd, bounce as u32);
            write_volatile(prd.add(1), (bounce >> 32) as u32);
            write_volatile(prd.add(2), 0);
            write_volatile(prd.add(3), (bytes.max(1) - 1) as u32);
        }
        self.set_register(PORT_IS, u32::MAX);
        self.set_register(PORT_CI, 1);
        let finished = poll_until(|| {
            self.register(PORT_CI) & 1 == 0
                || self.register(PORT_IS) & INTERRUPT_TASK_FILE_ERROR != 0
        });
        let failed = !finished
            || self.register(PORT_IS) & INTERRUPT_TASK_FILE_ERROR != 0
            || self.register(PORT_TFD) & TFD_ERROR != 0;
        if failed {
            // A failed command halts the port until it is stopped and started again.
            let _ = self.stop();
            self.set_register(PORT_SERR, u32::MAX);
            self.set_register(PORT_IS, u32::MAX);
            self.set_register(PORT_CMD, CMD_FIS_RECEIVE);
            self.set_register(PORT_CMD, CMD_FIS_RECEIVE | CMD_START);
        }
        !failed
    }

    fn ata_fis(command: u8, lba: u64, count: u16) -> [u8; 20] {
        let mut fis = [0u8; 20];
        fis[0] = FIS_REGISTER_HOST_TO_DEVICE;
        fis[1] = FIS_COMMAND;
        fis[2] = command;
        fis[4] = lba as u8;
        fis[5] = (lba >> 8) as u8;
        fis[6] = (lba >> 16) as u8;
        fis[7] = DEVICE_LBA;
        fis[8] = (lba >> 24) as u8;
        fis[9] = (lba >> 32) as u8;
        fis[10] = (lba >> 40) as u8;
        fis[12..14].copy_from_slice(&count.to_le_bytes());
        fis
    }

    fn packet(&self, packet: [u8; PACKET_BYTES], bytes: usize) -> bool {
        let mut fis = Self::ata_fis(ATA_PACKET, 0, 0);
        fis[3] = PACKET_DMA;
        // The byte count limit, in LBA mid and high, for a drive that transfers by PIO.
        fis[5] = bytes as u8;
        fis[6] = (bytes >> 8) as u8;
        self.command(fis, Some(packet), bytes, false)
    }

    fn disk_capacity(&self) -> Option<u64> {
        if !self.command(
            Self::ata_fis(ATA_IDENTIFY, 0, 0),
            None,
            IDENTIFY_BYTES,
            false,
        ) {
            return None;
        }
        let identify = unsafe { core::slice::from_raw_parts(self.bounce(), IDENTIFY_BYTES) };
        let sectors = u64::from_le_bytes(
            identify[IDENTIFY_LBA48_SECTORS..IDENTIFY_LBA48_SECTORS + 8]
                .try_into()
                .ok()?,
        );
        Some(sectors)
    }

    /// READ CAPACITY's last block plus one. A drive just reset reports a unit attention first,
    /// which TEST UNIT READY takes.
    fn disc_capacity(&self) -> Option<u64> {
        let mut packet = [0u8; PACKET_BYTES];
        packet[0] = SCSI_TEST_UNIT_READY;
        let _ = self.packet(packet, 0);
        packet[0] = SCSI_READ_CAPACITY;
        if !self.packet(packet, 8) {
            return None;
        }
        let reply = unsafe { core::slice::from_raw_parts(self.bounce(), 8) };
        let last = u32::from_be_bytes(reply[..4].try_into().ok()?);
        let block = u32::from_be_bytes(reply[4..8].try_into().ok()?);
        (block as usize == CD_SECTOR_BYTES).then_some(last as u64 + 1)
    }

    pub fn block_bytes(&self) -> usize {
        if self.atapi {
            CD_SECTOR_BYTES
        } else {
            DISK_SECTOR_BYTES
        }
    }

    fn fits(&self, first: u64, bytes: usize) -> bool {
        bytes.is_multiple_of(self.block_bytes())
            && first
                .checked_add((bytes / self.block_bytes()) as u64)
                .is_some_and(|end| end <= self.block_count)
    }

    pub fn read(&mut self, first: u64, buffer: &mut [u8]) -> bool {
        if !self.fits(first, buffer.len()) {
            return false;
        }
        let block = self.block_bytes();
        let mut lba = first;
        for chunk in buffer.chunks_mut(BOUNCE_BYTES) {
            let blocks = chunk.len() / block;
            let done = if self.atapi {
                let mut packet = [0u8; PACKET_BYTES];
                packet[0] = SCSI_READ_10;
                packet[2..6].copy_from_slice(&(lba as u32).to_be_bytes());
                packet[7..9].copy_from_slice(&(blocks as u16).to_be_bytes());
                self.packet(packet, chunk.len())
            } else {
                self.command(
                    Self::ata_fis(ATA_READ_DMA_EXT, lba, blocks as u16),
                    None,
                    chunk.len(),
                    false,
                )
            };
            if !done {
                return false;
            }
            chunk.copy_from_slice(unsafe {
                core::slice::from_raw_parts(self.bounce(), chunk.len())
            });
            lba += blocks as u64;
        }
        true
    }

    pub fn write(&mut self, first: u64, buffer: &[u8]) -> bool {
        if self.atapi || !self.fits(first, buffer.len()) {
            return false;
        }
        let mut lba = first;
        for chunk in buffer.chunks(BOUNCE_BYTES) {
            let blocks = chunk.len() / DISK_SECTOR_BYTES;
            unsafe { core::ptr::copy_nonoverlapping(chunk.as_ptr(), self.bounce(), chunk.len()) };
            if !self.command(
                Self::ata_fis(ATA_WRITE_DMA_EXT, lba, blocks as u16),
                None,
                chunk.len(),
                true,
            ) {
                return false;
            }
            lba += blocks as u64;
        }
        true
    }

    pub fn flush(&mut self) -> bool {
        self.atapi || self.command(Self::ata_fis(ATA_FLUSH_CACHE_EXT, 0, 0), None, 0, false)
    }

    /// Stops the port, so the HBA holds no address in memory the OS will reuse.
    pub fn reset(&mut self) {
        let _ = self.stop();
        self.set_register(PORT_CLB, 0);
        self.set_register(PORT_CLBU, 0);
        self.set_register(PORT_FB, 0);
        self.set_register(PORT_FBU, 0);
    }
}
