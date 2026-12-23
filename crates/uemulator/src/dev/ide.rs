//! A PIIX3-style IDE controller: two channels on the legacy ports (1F0h-1F7h and 3F6h on IRQ 14,
//! 170h-177h and 376h on IRQ 15), each with up to two devices, ATA disks or ATAPI CD-ROMs, all
//! PIO. Its PCI face (8086:7010 at 00:14.1, where AMD's southbridges kept their IDE function) is
//! `PciConfig`, which `PciHost` serves; the registers and the drives are here, in `Devices`.
//!
//! Only machines that ask for it have one (`DevConfig::ide`): it is how Windows XP, DOS and
//! older Linux reach their disks and the CD they install from.
//!
//! Behaviour follows ATA/ATAPI-6 (T13 1410D) for the task file, the PIO protocols and IDENTIFY,
//! MMC-2 for the packet commands, and QEMU's `hw/ide/core.c` and `atapi.c` where those leave a
//! choice (what an absent device reads as, the INQUIRY strings' layout).
//!
//! A transfer is cut into DRQ blocks (one sector, the READ MULTIPLE count, or the ATAPI byte
//! count limit) read from the backend as the guest reaches them, so a 128 MiB READ(10) never
//! holds more than one block. No bus mastering: the function says so (programming interface 0)
//! and IDENTIFY offers no DMA mode, so drivers stay on PIO.

use super::ata::*;
use crate::disk::Disk;
#[cfg(freestanding)]
use crate::prelude::*;

pub(crate) const PRIMARY_COMMAND_BASE: u16 = 0x1f0;
pub(crate) const PRIMARY_CONTROL: u16 = 0x3f6;
pub(crate) const SECONDARY_COMMAND_BASE: u16 = 0x170;
pub(crate) const SECONDARY_CONTROL: u16 = 0x376;
const COMMAND_BLOCK_PORTS: u16 = 8;
const PRIMARY_COMMAND_END: u16 = PRIMARY_COMMAND_BASE + COMMAND_BLOCK_PORTS;
const SECONDARY_COMMAND_END: u16 = SECONDARY_COMMAND_BASE + COMMAND_BLOCK_PORTS;
pub(crate) const IRQ_PRIMARY: u8 = 14;
pub(crate) const IRQ_SECONDARY: u8 = 15;
const CHANNEL_IRQS: [u8; 2] = [IRQ_PRIMARY, IRQ_SECONDARY];

/// Offsets in the command block.
const REG_DATA: u16 = 0;
/// Error on read, features on write.
const REG_ERROR_FEATURES: u16 = 1;
/// The ATAPI interrupt reason on read.
const REG_SECTOR_COUNT: u16 = 2;
const REG_LBA_LOW: u16 = 3;
/// The ATAPI byte count's low byte.
const REG_LBA_MID: u16 = 4;
const REG_LBA_HIGH: u16 = 5;
const REG_DEVICE: u16 = 6;
const REG_STATUS_COMMAND: u16 = 7;

const DEVICE_SELECT_SLAVE: u8 = 0x10;
const DEVICE_LBA: u8 = 0x40;
/// Bits 7 and 5 are obsolete and read as one on every drive of the era.
const DEVICE_OBSOLETE_ONES: u8 = 0xa0;
const DEVICE_HEAD_MASK: u8 = 0x0f;

/// Device control (3F6h/376h on write).
const CONTROL_NIEN: u8 = 0x02;
const CONTROL_SRST: u8 = 0x04;
/// Reads of the LBA48 registers return the previous (high order) bytes.
const CONTROL_HOB: u8 = 0x80;

/// ATAPI interrupt reason (the sector count register).
const REASON_COMMAND_OR_DATA: u8 = 0x01;
const REASON_TO_HOST: u8 = 0x02;

/// What the guest reads from the data port with nothing to transfer, and from a channel without
/// the selected device: a floating bus.
const FLOATING_BUS: u32 = 0xffff_ffff;

/// Which ATA protocol the DRQ blocks belong to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Transfer {
    None,
    /// Data in, read from the disk a block at a time.
    AtaRead,
    /// Data out, written to the disk at each full block.
    AtaWrite,
    /// The 12 command bytes of a PACKET command.
    Packet,
    /// Packet data in, read from the CD a block at a time.
    AtapiRead,
    /// Packet data in, all of it in `buffer` already (INQUIRY, TOC, ...).
    AtapiBuffered,
    /// IDENTIFY data in.
    Identify,
}

enum Media {
    Disk,
    Cdrom,
}

/// One device: its storage and what its commands left behind.
struct IdeDrive {
    disk: Disk,
    media: Media,
    /// Among the disks, or among the CD-ROMs.
    index: usize,
    /// READ/WRITE MULTIPLE's block size (SET MULTIPLE; 0 refuses them). Reset makes it the
    /// largest, as QEMU does: some BIOSes and drivers use READ MULTIPLE without setting it.
    multiple_sectors: u16,
    /// The last packet command's sense data: key, additional sense code.
    sense: (u8, u8),
}

impl IdeDrive {
    fn sectors(&mut self) -> u64 {
        let bytes = match self.media {
            Media::Disk => ATA_SECTOR_BYTES,
            Media::Cdrom => CD_SECTOR_BYTES,
        };
        self.disk.backend.len() / bytes as u64
    }

    fn is_atapi(&self) -> bool {
        matches!(self.media, Media::Cdrom)
    }
}

/// A channel's task file and its transfer in progress. The registers are shared by the two
/// devices on the cable, as on hardware; only the selected one acts on a command.
struct Channel {
    drives: [Option<IdeDrive>; 2],
    error: u8,
    features: u8,
    /// Each register holds the last two bytes written, for LBA48: `[current, previous]`.
    sector_count: [u8; 2],
    lba_low: [u8; 2],
    lba_mid: [u8; 2],
    lba_high: [u8; 2],
    device: u8,
    status: u8,
    control: u8,
    /// INTRQ of the channel. Reading the status register drops it.
    interrupt_pending: bool,
    /// The line level as last driven, so a change is reported once.
    line_high: bool,
    transfer: Transfer,
    /// The device `transfer` belongs to. The guest may select the other one in the middle of it, or
    /// one that is not there; the data register is then that device's, which has nothing to move.
    transfer_device: usize,
    buffer: Vec<u8>,
    position: usize,
    /// Of an ATA or ATAPI read or write: the next sector, and how many are left after the block
    /// in `buffer`.
    next_sector: u64,
    sectors_left: u64,
    /// Sectors per DRQ block of the ATA transfer.
    block_sectors: u64,
    /// The ATAPI byte count limit of the transfer, and the bytes of the READ still to go.
    byte_limit: usize,
    bytes_left: usize,
    /// Bytes of a sector read for an ATAPI block that the block did not take.
    carry: Vec<u8>,
}

impl Channel {
    fn new(drives: [Option<IdeDrive>; 2]) -> Self {
        let mut channel = Channel {
            drives,
            error: 0,
            features: 0,
            sector_count: [0; 2],
            lba_low: [0; 2],
            lba_mid: [0; 2],
            lba_high: [0; 2],
            device: DEVICE_OBSOLETE_ONES,
            status: 0,
            control: 0,
            interrupt_pending: false,
            line_high: false,
            transfer: Transfer::None,
            transfer_device: 0,
            buffer: Vec::new(),
            position: 0,
            next_sector: 0,
            sectors_left: 0,
            block_sectors: 1,
            byte_limit: 0,
            bytes_left: 0,
            carry: Vec::new(),
        };
        channel.reset();
        channel
    }

    fn has_drives(&self) -> bool {
        self.drives.iter().any(Option::is_some)
    }

    fn selected(&self) -> usize {
        usize::from(self.device & DEVICE_SELECT_SLAVE != 0)
    }

    fn drive(&mut self) -> Option<&mut IdeDrive> {
        let selected = self.selected();
        self.drives[selected].as_mut()
    }

    /// Power-on and soft reset: device 0 selected, each device's signature in the task file
    /// (the selected one's is what the guest reads), the transfer dropped.
    fn reset(&mut self) {
        self.device = DEVICE_OBSOLETE_ONES;
        self.end_transfer();
        self.interrupt_pending = false;
        self.set_signature();
        self.multiple_reset();
    }

    fn multiple_reset(&mut self) {
        for drive in self.drives.iter_mut().flatten() {
            drive.multiple_sectors = MAX_MULTIPLE_SECTORS;
            drive.sense = (0, 0);
        }
    }

    /// The task file after a reset or diagnostic: which kind of device answers, and that it
    /// passed.
    fn set_signature(&mut self) {
        self.error = DIAGNOSTIC_PASSED;
        self.sector_count = [1, 0];
        self.lba_low = [1, 0];
        let atapi = self.drive().map(|drive| drive.is_atapi());
        let (mid, high) = if atapi == Some(true) {
            ATAPI_SIGNATURE
        } else {
            (0, 0)
        };
        self.lba_mid = [mid, 0];
        self.lba_high = [high, 0];
        self.status = match atapi {
            // A packet device leaves DRDY clear until it is given a command (ATA/ATAPI-6 9.12).
            Some(true) => 0,
            Some(false) => STATUS_DRDY | STATUS_DSC,
            None => 0,
        };
    }

    fn end_transfer(&mut self) {
        self.transfer = Transfer::None;
        self.buffer.clear();
        self.position = 0;
        self.sectors_left = 0;
        self.bytes_left = 0;
        self.carry.clear();
    }

    fn raise(&mut self) {
        self.interrupt_pending = true;
    }

    fn line(&self) -> bool {
        self.interrupt_pending && self.control & CONTROL_NIEN == 0
    }

    fn read_register(&mut self, offset: u16) -> u8 {
        let hob = usize::from(self.control & CONTROL_HOB != 0);
        // A channel with only device 1 has nobody answering for device 0 (and the other way
        // round): the registers read zero, which is how drivers see the device is not there.
        if self.drive().is_none() {
            return 0;
        }
        match offset {
            REG_ERROR_FEATURES => self.error,
            REG_SECTOR_COUNT => self.sector_count[hob],
            REG_LBA_LOW => self.lba_low[hob],
            REG_LBA_MID => self.lba_mid[hob],
            REG_LBA_HIGH => self.lba_high[hob],
            REG_DEVICE => self.device,
            REG_STATUS_COMMAND => {
                self.interrupt_pending = false;
                self.status
            }
            _ => 0,
        }
    }

    fn write_register(&mut self, offset: u16, value: u8) {
        // Writing any register clears HOB (ATA/ATAPI-6 7.9).
        self.control &= !CONTROL_HOB;
        match offset {
            REG_ERROR_FEATURES => self.features = value,
            REG_SECTOR_COUNT => self.sector_count = [value, self.sector_count[0]],
            REG_LBA_LOW => self.lba_low = [value, self.lba_low[0]],
            REG_LBA_MID => self.lba_mid = [value, self.lba_mid[0]],
            REG_LBA_HIGH => self.lba_high = [value, self.lba_high[0]],
            REG_DEVICE => self.device = value | DEVICE_OBSOLETE_ONES,
            REG_STATUS_COMMAND => self.command(value),
            _ => {}
        }
    }

    fn write_control(&mut self, value: u8) {
        let was_resetting = self.control & CONTROL_SRST != 0;
        self.control = value;
        // The reset happens when SRST goes back to zero; both devices take it.
        if was_resetting && value & CONTROL_SRST == 0 {
            self.reset();
        }
    }

    fn alternate_status(&mut self) -> u8 {
        if self.drive().is_none() {
            return 0;
        }
        self.status
    }

    fn lba28(&self) -> u64 {
        ((self.device & DEVICE_HEAD_MASK) as u64) << 24
            | (self.lba_high[0] as u64) << 16
            | (self.lba_mid[0] as u64) << 8
            | self.lba_low[0] as u64
    }

    fn lba48(&self) -> u64 {
        (self.lba_high[1] as u64) << 40
            | (self.lba_mid[1] as u64) << 32
            | (self.lba_low[1] as u64) << 24
            | (self.lba_high[0] as u64) << 16
            | (self.lba_mid[0] as u64) << 8
            | self.lba_low[0] as u64
    }

    /// The sector a 28-bit command names, in LBA or CHS (the IDENTIFY geometry) form.
    fn command_sector(&self) -> u64 {
        if self.device & DEVICE_LBA != 0 {
            return self.lba28();
        }
        let cylinder = (self.lba_high[0] as u64) << 8 | self.lba_mid[0] as u64;
        let head = (self.device & DEVICE_HEAD_MASK) as u64;
        let sector = self.lba_low[0] as u64;
        (cylinder * CHS_HEADS + head) * CHS_SECTORS_PER_TRACK + sector.saturating_sub(1)
    }

    fn count28(&self) -> u32 {
        match self.sector_count[0] {
            0 => LBA28_FULL_COUNT,
            count => count as u32,
        }
    }

    fn count48(&self) -> u32 {
        match (self.sector_count[1] as u32) << 8 | self.sector_count[0] as u32 {
            0 => LBA48_FULL_COUNT,
            count => count,
        }
    }

    fn abort(&mut self) {
        self.end_transfer();
        self.error = ERROR_ABRT;
        self.status = STATUS_DRDY | STATUS_ERR;
        self.raise();
    }

    fn complete(&mut self) {
        self.end_transfer();
        self.error = 0;
        self.status = STATUS_DRDY | STATUS_DSC;
        self.raise();
    }

    fn command(&mut self, command: u8) {
        let Some(drive) = self.drive() else {
            return;
        };
        let atapi = drive.is_atapi();
        // A new command ends whatever transfer the last one left.
        self.end_transfer();
        self.transfer_device = self.selected();
        if atapi {
            self.atapi_ata_command(command);
            return;
        }
        match command {
            CMD_IDENTIFY => {
                let drive = self.drive().unwrap();
                let data = identify_disk(
                    drive.sectors(),
                    drive.multiple_sectors,
                    drive.index,
                    Link::Parallel,
                );
                self.start_buffered(Transfer::Identify, data);
            }
            CMD_READ_SECTORS | CMD_READ_SECTORS_NO_RETRY => {
                let (sector, count) = (self.command_sector(), self.count28());
                self.start_read(sector, count, 1);
            }
            CMD_READ_SECTORS_EXT => self.start_read(self.lba48(), self.count48(), 1),
            CMD_READ_MULTIPLE | CMD_READ_MULTIPLE_EXT => {
                let multiple = self.drive().unwrap().multiple_sectors;
                if multiple == 0 {
                    return self.abort();
                }
                let (sector, count) = if command == CMD_READ_MULTIPLE {
                    (self.command_sector(), self.count28())
                } else {
                    (self.lba48(), self.count48())
                };
                self.start_read(sector, count, multiple as u64);
            }
            CMD_WRITE_SECTORS | CMD_WRITE_SECTORS_NO_RETRY => {
                let (sector, count) = (self.command_sector(), self.count28());
                self.start_write(sector, count, 1);
            }
            CMD_WRITE_SECTORS_EXT => self.start_write(self.lba48(), self.count48(), 1),
            CMD_WRITE_MULTIPLE | CMD_WRITE_MULTIPLE_EXT => {
                let multiple = self.drive().unwrap().multiple_sectors;
                if multiple == 0 {
                    return self.abort();
                }
                let (sector, count) = if command == CMD_WRITE_MULTIPLE {
                    (self.command_sector(), self.count28())
                } else {
                    (self.lba48(), self.count48())
                };
                self.start_write(sector, count, multiple as u64);
            }
            CMD_READ_VERIFY | CMD_READ_VERIFY_NO_RETRY | CMD_READ_VERIFY_EXT => {
                let (sector, count) = if command == CMD_READ_VERIFY_EXT {
                    (self.lba48(), self.count48())
                } else {
                    (self.command_sector(), self.count28())
                };
                if sector + count as u64 > self.drive().unwrap().sectors() {
                    return self.abort();
                }
                self.complete();
            }
            CMD_SET_MULTIPLE => {
                let count = self.sector_count[0] as u16;
                if count > MAX_MULTIPLE_SECTORS || !count.is_power_of_two() && count != 0 {
                    return self.abort();
                }
                self.drive().unwrap().multiple_sectors = count;
                self.complete();
            }
            CMD_FLUSH_CACHE | CMD_FLUSH_CACHE_EXT => {
                if self.drive().unwrap().disk.backend.flush().is_err() {
                    return self.abort();
                }
                self.complete();
            }
            CMD_CHECK_POWER_MODE => {
                self.complete();
                self.sector_count[0] = POWER_MODE_ACTIVE;
            }
            CMD_EXECUTE_DIAGNOSTIC => {
                self.set_signature();
                self.raise();
            }
            CMD_SET_FEATURES if self.features == FEATURE_DISABLE_WRITE_CACHE => self.abort(),
            CMD_RECALIBRATE_FIRST..=CMD_RECALIBRATE_LAST
            | CMD_SEEK
            | CMD_INITIALIZE_DEVICE_PARAMETERS
            | CMD_SET_FEATURES
            | CMD_STANDBY_IMMEDIATE
            | CMD_IDLE_IMMEDIATE
            | CMD_STANDBY
            | CMD_IDLE => self.complete(),
            // NOP and everything unknown abort (NOP always does, ATA/ATAPI-6 8.21).
            _ => self.abort(),
        }
    }

    /// The ATA commands a packet device takes. IDENTIFY DEVICE aborts with the signature in
    /// place: that is how drivers find out it is a packet device.
    fn atapi_ata_command(&mut self, command: u8) {
        match command {
            CMD_IDENTIFY_PACKET => {
                let data = identify_packet_device(self.drive().unwrap().index, Link::Parallel);
                self.start_buffered(Transfer::Identify, data);
            }
            CMD_PACKET => {
                self.byte_limit = match (self.lba_high[0] as usize) << 8 | self.lba_mid[0] as usize
                {
                    // 0 is taken as the largest even count (QEMU does the same).
                    0 => 0xfffe,
                    limit => limit & !1,
                };
                self.transfer = Transfer::Packet;
                self.buffer = vec![0; PACKET_BYTES];
                self.position = 0;
                self.sector_count[0] = REASON_COMMAND_OR_DATA;
                self.status = STATUS_DRDY | STATUS_DRQ;
            }
            CMD_DEVICE_RESET => {
                self.set_signature();
                self.drive().unwrap().sense = (0, 0);
            }
            CMD_EXECUTE_DIAGNOSTIC => {
                self.set_signature();
                self.raise();
            }
            CMD_CHECK_POWER_MODE => {
                self.complete();
                self.sector_count[0] = POWER_MODE_ACTIVE;
            }
            CMD_SET_FEATURES | CMD_IDLE_IMMEDIATE | CMD_STANDBY_IMMEDIATE => self.complete(),
            CMD_NOP => self.abort(),
            _ => {
                self.abort();
                let (mid, high) = ATAPI_SIGNATURE;
                self.lba_mid[0] = mid;
                self.lba_high[0] = high;
                self.sector_count[0] = 1;
                self.lba_low[0] = 1;
            }
        }
    }

    fn start_buffered(&mut self, transfer: Transfer, data: Vec<u8>) {
        self.transfer = transfer;
        self.buffer = data;
        self.position = 0;
        self.error = 0;
        self.status = STATUS_DRDY | STATUS_DSC | STATUS_DRQ;
        self.raise();
    }

    fn start_read(&mut self, sector: u64, count: u32, block_sectors: u64) {
        let capacity = self.drive().unwrap().sectors();
        if sector
            .checked_add(count as u64)
            .is_none_or(|end| end > capacity)
        {
            return self.abort();
        }
        self.transfer = Transfer::AtaRead;
        self.next_sector = sector;
        self.sectors_left = count as u64;
        self.block_sectors = block_sectors;
        self.next_ata_read_block();
    }

    /// Loads the next DRQ block of an ATA read and interrupts, or ends the command.
    fn next_ata_read_block(&mut self) {
        if self.sectors_left == 0 {
            self.end_transfer();
            self.status = STATUS_DRDY | STATUS_DSC;
            return;
        }
        let sectors = self.sectors_left.min(self.block_sectors);
        let mut data = vec![0; sectors as usize * ATA_SECTOR_BYTES];
        let offset = self.next_sector * ATA_SECTOR_BYTES as u64;
        if self
            .drive()
            .unwrap()
            .disk
            .backend
            .read_at(offset, &mut data)
            .is_err()
        {
            return self.abort();
        }
        self.next_sector += sectors;
        self.sectors_left -= sectors;
        self.buffer = data;
        self.position = 0;
        self.error = 0;
        self.status = STATUS_DRDY | STATUS_DSC | STATUS_DRQ;
        self.raise();
    }

    fn start_write(&mut self, sector: u64, count: u32, block_sectors: u64) {
        let drive = self.drive().unwrap();
        let capacity = drive.sectors();
        let read_only = drive.disk.backend.read_only();
        if read_only
            || sector
                .checked_add(count as u64)
                .is_none_or(|end| end > capacity)
        {
            return self.abort();
        }
        self.transfer = Transfer::AtaWrite;
        self.next_sector = sector;
        self.sectors_left = count as u64;
        self.block_sectors = block_sectors;
        self.expect_write_block();
        // The first block is asked for without an interrupt (PIO data-out, ATA/ATAPI-6 9.8).
        self.interrupt_pending = false;
    }

    fn expect_write_block(&mut self) {
        let sectors = self.sectors_left.min(self.block_sectors);
        self.buffer = vec![0; sectors as usize * ATA_SECTOR_BYTES];
        self.position = 0;
        self.status = STATUS_DRDY | STATUS_DSC | STATUS_DRQ;
        self.raise();
    }

    fn finish_write_block(&mut self) {
        let offset = self.next_sector * ATA_SECTOR_BYTES as u64;
        let sectors = (self.buffer.len() / ATA_SECTOR_BYTES) as u64;
        let buffer = core::mem::take(&mut self.buffer);
        if self
            .drive()
            .unwrap()
            .disk
            .backend
            .write_at(offset, &buffer)
            .is_err()
        {
            return self.abort();
        }
        self.next_sector += sectors;
        self.sectors_left -= sectors;
        if self.sectors_left == 0 {
            self.complete();
        } else {
            self.expect_write_block();
        }
    }

    fn read_data(&mut self, bytes: usize) -> u32 {
        if !matches!(
            self.transfer,
            Transfer::AtaRead | Transfer::AtapiRead | Transfer::AtapiBuffered | Transfer::Identify
        ) || self.selected() != self.transfer_device
        {
            return FLOATING_BUS;
        }
        let mut value = 0u32;
        for index in 0..bytes {
            let byte = self.buffer.get(self.position).copied().unwrap_or(0);
            value |= (byte as u32) << (8 * index);
            self.position += 1;
        }
        if self.position >= self.buffer.len() {
            match self.transfer {
                Transfer::AtaRead => self.next_ata_read_block(),
                Transfer::AtapiRead => self.next_atapi_read_block(),
                Transfer::AtapiBuffered => self.next_atapi_read_block(),
                _ => {
                    self.end_transfer();
                    self.status = STATUS_DRDY | STATUS_DSC;
                }
            }
        }
        value
    }

    fn write_data(&mut self, bytes: usize, value: u32) {
        if !matches!(self.transfer, Transfer::AtaWrite | Transfer::Packet)
            || self.selected() != self.transfer_device
        {
            return;
        }
        for index in 0..bytes {
            if let Some(byte) = self.buffer.get_mut(self.position) {
                *byte = (value >> (8 * index)) as u8;
            }
            self.position += 1;
        }
        if self.position >= self.buffer.len() {
            match self.transfer {
                Transfer::AtaWrite => self.finish_write_block(),
                _ => {
                    let packet: [u8; PACKET_BYTES] =
                        self.buffer[..PACKET_BYTES].try_into().unwrap();
                    self.packet(&packet);
                }
            }
        }
    }

    /// The packet command is done: the status phase, with an interrupt.
    fn atapi_complete(&mut self) {
        self.end_transfer();
        self.error = 0;
        self.sector_count[0] = REASON_TO_HOST | REASON_COMMAND_OR_DATA;
        self.status = STATUS_DRDY | STATUS_DSC;
        self.drive().unwrap().sense = (0, 0);
        self.raise();
    }

    /// CHECK CONDITION: the sense goes to REQUEST SENSE, its key into the error register.
    fn atapi_error(&mut self, key: u8, additional: u8) {
        self.end_transfer();
        self.drive().unwrap().sense = (key, additional);
        self.error = key << ERROR_SENSE_KEY_SHIFT | ERROR_ABRT;
        self.sector_count[0] = REASON_TO_HOST | REASON_COMMAND_OR_DATA;
        self.status = STATUS_DRDY | STATUS_ERR;
        self.raise();
    }

    /// Data in for a packet command whose whole answer is in hand, cut to the allocation length.
    fn atapi_reply(&mut self, mut data: Vec<u8>, allocation: usize) {
        data.truncate(allocation);
        if data.is_empty() {
            return self.atapi_complete();
        }
        self.transfer = Transfer::AtapiBuffered;
        self.bytes_left = data.len();
        self.carry = data;
        self.next_atapi_block_from_carry();
    }

    /// Moves the next DRQ block of a buffered reply out of `carry`.
    fn next_atapi_block_from_carry(&mut self) {
        let size = self.bytes_left.min(self.byte_limit.max(2));
        self.buffer = self.carry.drain(..size.min(self.carry.len())).collect();
        self.bytes_left -= size;
        self.position = 0;
        self.data_in_phase(size);
    }

    /// Announces a DRQ block of `size` bytes to the host: byte count, reason, interrupt.
    fn data_in_phase(&mut self, size: usize) {
        self.lba_mid[0] = size as u8;
        self.lba_high[0] = (size >> 8) as u8;
        self.sector_count[0] = REASON_TO_HOST;
        self.error = 0;
        self.status = STATUS_DRDY | STATUS_DSC | STATUS_DRQ;
        self.raise();
    }

    fn start_atapi_read(&mut self, lba: u64, sectors: u64) {
        let capacity = self.drive().unwrap().sectors();
        if lba.checked_add(sectors).is_none_or(|end| end > capacity) {
            return self.atapi_error(SENSE_ILLEGAL_REQUEST, ASC_LBA_OUT_OF_RANGE);
        }
        if sectors == 0 {
            return self.atapi_complete();
        }
        self.transfer = Transfer::AtapiRead;
        self.next_sector = lba;
        self.bytes_left = sectors as usize * CD_SECTOR_BYTES;
        self.carry.clear();
        self.next_atapi_read_block();
    }

    /// The next DRQ block of a READ: whole sectors when the limit allows, else pieces of one.
    fn next_atapi_read_block(&mut self) {
        if self.transfer == Transfer::AtapiBuffered {
            return if self.bytes_left == 0 {
                self.atapi_complete()
            } else {
                self.next_atapi_block_from_carry()
            };
        }
        if self.bytes_left == 0 {
            return self.atapi_complete();
        }
        let limit = if self.byte_limit >= CD_SECTOR_BYTES {
            self.byte_limit / CD_SECTOR_BYTES * CD_SECTOR_BYTES
        } else {
            self.byte_limit.max(2)
        };
        let size = self.bytes_left.min(limit);
        let mut block = Vec::with_capacity(size);
        let from_carry = size.min(self.carry.len());
        block.extend(self.carry.drain(..from_carry));
        while block.len() < size {
            let missing = size - block.len();
            let whole = missing / CD_SECTOR_BYTES;
            let sectors = whole.max(1);
            let mut data = vec![0; sectors * CD_SECTOR_BYTES];
            let offset = self.next_sector * CD_SECTOR_BYTES as u64;
            if self
                .drive()
                .unwrap()
                .disk
                .backend
                .read_at(offset, &mut data)
                .is_err()
            {
                return self.atapi_error(SENSE_NOT_READY, ASC_MEDIUM_NOT_PRESENT);
            }
            self.next_sector += sectors as u64;
            let take = missing.min(data.len());
            block.extend_from_slice(&data[..take]);
            self.carry.extend_from_slice(&data[take..]);
        }
        self.bytes_left -= size;
        self.buffer = block;
        self.position = 0;
        self.data_in_phase(size);
    }

    fn packet(&mut self, packet: &[u8; PACKET_BYTES]) {
        let drive = self.drive().unwrap();
        let (capacity, sense) = (drive.sectors(), drive.sense);
        match packet_command(packet, capacity, sense) {
            PacketOutcome::Done => self.atapi_complete(),
            PacketOutcome::Reply { data, allocation } => self.atapi_reply(data, allocation),
            PacketOutcome::Read { lba, sectors } => self.start_atapi_read(lba, sectors),
            PacketOutcome::Check { key, additional } => self.atapi_error(key, additional),
        }
    }
}

/// Where a disk or CD-ROM sits: channel 0 (primary) or 1, device 0 (master) or 1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct IdePosition {
    pub channel: usize,
    pub device: usize,
}

/// The positions disks and CD-ROMs take: the first disk primary master, the first CD-ROM
/// secondary master (where Windows setup and most BIOSes expect them), the rest in the free
/// positions in order. `None` for any past the fourth.
pub(crate) fn positions(disks: usize, cdroms: usize) -> (Vec<IdePosition>, Vec<IdePosition>) {
    let all =
        [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(channel, device)| IdePosition { channel, device });
    let mut free: Vec<IdePosition> = all.to_vec();
    let mut take = |preferred: IdePosition| {
        let at = free
            .iter()
            .position(|position| *position == preferred)
            .unwrap_or(0);
        (!free.is_empty()).then(|| free.remove(at))
    };
    let mut disk_positions = Vec::new();
    let mut cdrom_positions = Vec::new();
    if disks > 0 {
        disk_positions.extend(take(all[0]));
    }
    if cdroms > 0 {
        cdrom_positions.extend(take(all[1]));
    }
    for _ in 1..disks {
        disk_positions.extend(take(all[0]));
    }
    for _ in 1..cdroms {
        cdrom_positions.extend(take(all[0]));
    }
    (disk_positions, cdrom_positions)
}

/// The controller's two channels.
pub(crate) struct Ide {
    channels: [Channel; 2],
}

impl Ide {
    /// At most four devices: those past the fourth are dropped (`MachineConfig` refuses them).
    pub fn new(disks: Vec<Disk>, cdroms: Vec<Disk>) -> Self {
        let (disk_positions, cdrom_positions) = positions(disks.len(), cdroms.len());
        let mut drives: [[Option<IdeDrive>; 2]; 2] = Default::default();
        let attached = disks
            .into_iter()
            .zip(disk_positions)
            .enumerate()
            .map(|(index, (disk, position))| (disk, Media::Disk, index, position))
            .chain(
                cdroms
                    .into_iter()
                    .zip(cdrom_positions)
                    .enumerate()
                    .map(|(index, (disk, position))| (disk, Media::Cdrom, index, position)),
            );
        for (disk, media, index, position) in attached {
            drives[position.channel][position.device] = Some(IdeDrive {
                disk,
                media,
                index,
                multiple_sectors: MAX_MULTIPLE_SECTORS,
                sense: (0, 0),
            });
        }
        let [primary, secondary] = drives;
        Ide {
            channels: [Channel::new(primary), Channel::new(secondary)],
        }
    }

    /// The channel and register a port is, for ports of a channel with a device on it. A
    /// channel without devices is not decoded, so its ports float (all ones) as on hardware.
    fn decode(&self, port: u16) -> Option<(usize, Option<u16>)> {
        let (channel, register) = match port {
            PRIMARY_COMMAND_BASE..PRIMARY_COMMAND_END => (0, Some(port - PRIMARY_COMMAND_BASE)),
            PRIMARY_CONTROL => (0, None),
            SECONDARY_COMMAND_BASE..SECONDARY_COMMAND_END => {
                (1, Some(port - SECONDARY_COMMAND_BASE))
            }
            SECONDARY_CONTROL => (1, None),
            _ => return None,
        };
        self.channels[channel]
            .has_drives()
            .then_some((channel, register))
    }

    pub fn decodes(&self, port: u16) -> bool {
        self.decode(port).is_some()
    }

    /// `size` is 1, 2 or 4; only the data register is wider than a byte.
    pub fn read(&mut self, port: u16, size: u8) -> u32 {
        let Some((channel, register)) = self.decode(port) else {
            return FLOATING_BUS;
        };
        let channel = &mut self.channels[channel];
        match register {
            Some(REG_DATA) => channel.read_data(size as usize),
            Some(register) => channel.read_register(register) as u32,
            None => channel.alternate_status() as u32,
        }
    }

    pub fn write(&mut self, port: u16, size: u8, value: u32) {
        let Some((channel, register)) = self.decode(port) else {
            return;
        };
        let channel = &mut self.channels[channel];
        match register {
            Some(REG_DATA) => channel.write_data(size as usize, value),
            Some(register) => channel.write_register(register, value as u8),
            None => channel.write_control(value as u8),
        }
    }

    /// The channels' IRQ lines whose level changed since the last call, with the new level.
    pub fn take_irqs(&mut self) -> Vec<(u8, bool)> {
        let mut changes = Vec::new();
        for (channel, irq) in self.channels.iter_mut().zip(CHANNEL_IRQS) {
            let line = channel.line();
            if line != channel.line_high {
                channel.line_high = line;
                changes.push((irq, line));
            }
        }
        changes
    }

    fn drives(&self) -> impl Iterator<Item = &IdeDrive> {
        self.channels
            .iter()
            .flat_map(|channel| channel.drives.iter().flatten())
    }

    fn drives_mut(&mut self) -> impl Iterator<Item = &mut IdeDrive> {
        self.channels
            .iter_mut()
            .flat_map(|channel| channel.drives.iter_mut().flatten())
    }

    pub fn disk_count(&self) -> usize {
        self.drives().filter(|drive| !drive.is_atapi()).count()
    }

    pub fn cdrom_count(&self) -> usize {
        self.drives().filter(|drive| drive.is_atapi()).count()
    }

    /// The `index`-th disk or CD-ROM in the order they were given to `new`.
    #[cfg(not(freestanding))]
    pub fn backend(
        &mut self,
        cdrom: bool,
        index: usize,
    ) -> Option<&mut dyn crate::disk::BlockBackend> {
        let (disk_positions, cdrom_positions) = positions(self.disk_count(), self.cdrom_count());
        let position = *if cdrom {
            cdrom_positions.get(index)?
        } else {
            disk_positions.get(index)?
        };
        let drive = self.channels[position.channel].drives[position.device].as_mut()?;
        Some(drive.disk.backend.as_mut())
    }

    pub fn flush_storage(&mut self) -> Result<(), String> {
        for drive in self.drives_mut() {
            drive
                .disk
                .backend
                .flush()
                .map_err(|error| format!("flushing an IDE disk: {error}"))?;
        }
        Ok(())
    }

    /// The disks and the CD-ROMs, each in the order they were given to `new`.
    pub fn into_disks(self) -> (Vec<Disk>, Vec<Disk>) {
        let (disk_positions, cdrom_positions) = positions(self.disk_count(), self.cdrom_count());
        let [primary, secondary] = self.channels;
        let mut drives = [primary.drives, secondary.drives];
        let mut take = |positions: Vec<IdePosition>| -> Vec<Disk> {
            positions
                .into_iter()
                .filter_map(|position| drives[position.channel][position.device].take())
                .map(|drive| drive.disk)
                .collect()
        };
        let disks = take(disk_positions);
        let cdroms = take(cdrom_positions);
        (disks, cdroms)
    }
}

/// The PCI face of the controller, at 00:14.1: a PIIX3 IDE function (82371SB) in compatibility
/// mode, so it has no BARs and uses IRQ 14 and 15 rather than an interrupt pin.
pub(crate) struct PciConfig {
    command: u16,
    /// IDETIM (40h-43h), SIDETIM (44h) and the rest of the timing block up to 4Fh, kept for
    /// drivers that program timings and read them back.
    timing: [u8; TIMING_BYTES],
}

pub(crate) const PCI_DEVFN: u8 = super::fch::SMBUS_DEVFN | 1;
const VENDOR_INTEL: u16 = 0x8086;
const DEVICE_PIIX3_IDE: u16 = 0x7010;
const CLASS_STORAGE: u8 = 0x01;
const SUBCLASS_IDE: u8 = 0x01;
/// Both channels fixed in compatibility mode, no bus master.
const PROGRAMMING_INTERFACE_COMPATIBILITY: u8 = 0x00;
const CFG_VENDOR_ID: usize = 0x00;
const CFG_DEVICE_ID: usize = 0x02;
const CFG_COMMAND: usize = 0x04;
const CFG_PROGRAMMING_INTERFACE: usize = 0x09;
const CFG_SUBCLASS: usize = 0x0a;
const CFG_CLASS: usize = 0x0b;
const CFG_TIMING: usize = 0x40;
const TIMING_BYTES: usize = 0x10;
const CFG_TIMING_END: usize = CFG_TIMING + TIMING_BYTES;
const COMMAND_IO_SPACE: u16 = 1 << 0;
/// IDETIM's decode enable: intelide.sys takes a channel without it as switched off, and a
/// PIIX3 has it clear at reset (the BIOS sets it, as SeaBIOS does on QEMU).
const IDETIM_DECODE_ENABLE: u16 = 0x8000;

impl PciConfig {
    pub fn new() -> Self {
        let mut timing = [0; TIMING_BYTES];
        timing[0..2].copy_from_slice(&IDETIM_DECODE_ENABLE.to_le_bytes());
        timing[2..4].copy_from_slice(&IDETIM_DECODE_ENABLE.to_le_bytes());
        PciConfig {
            command: COMMAND_IO_SPACE,
            timing,
        }
    }

    pub fn config(&self) -> [u8; 256] {
        let mut config = [0u8; 256];
        config[CFG_VENDOR_ID..CFG_VENDOR_ID + 2].copy_from_slice(&VENDOR_INTEL.to_le_bytes());
        config[CFG_DEVICE_ID..CFG_DEVICE_ID + 2].copy_from_slice(&DEVICE_PIIX3_IDE.to_le_bytes());
        config[CFG_COMMAND..CFG_COMMAND + 2].copy_from_slice(&self.command.to_le_bytes());
        config[CFG_PROGRAMMING_INTERFACE] = PROGRAMMING_INTERFACE_COMPATIBILITY;
        config[CFG_SUBCLASS] = SUBCLASS_IDE;
        config[CFG_CLASS] = CLASS_STORAGE;
        config[CFG_TIMING..CFG_TIMING + TIMING_BYTES].copy_from_slice(&self.timing);
        config
    }

    /// Byte-wise: the command register's low byte and the timing block are writable.
    pub fn write(&mut self, register: usize, bytes: usize, value: u32) {
        for index in 0..bytes {
            let byte = (value >> (8 * index)) as u8;
            match register + index {
                CFG_COMMAND => self.command = (self.command & 0xff00) | byte as u16,
                at @ CFG_TIMING..CFG_TIMING_END => self.timing[at - CFG_TIMING] = byte,
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests;
