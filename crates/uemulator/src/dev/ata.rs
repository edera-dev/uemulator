//! The ATA and ATAPI command sets the IDE (`ide.rs`) and AHCI (`ahci.rs`) controllers share:
//! IDENTIFY data, the opcodes, and the packet commands of a CD/DVD drive as a function from a
//! packet to its outcome. How the bytes move (PIO DRQ blocks, PRDTs) is each controller's.
//!
//! ATA/ATAPI-6 (T13 1410D) for IDENTIFY, MMC-2 and MMC-5 for the packet commands; QEMU's
//! `hw/ide/atapi.c` where those leave a choice.

#[cfg(freestanding)]
use crate::prelude::*;

pub(crate) const STATUS_ERR: u8 = 0x01;
pub(crate) const STATUS_BUSY: u8 = 0x80;
pub(crate) const STATUS_DRQ: u8 = 0x08;
/// Device seek complete; obsolete since ATA-4 but drivers of the era wait for it.
pub(crate) const STATUS_DSC: u8 = 0x10;
pub(crate) const STATUS_DRDY: u8 = 0x40;

pub(crate) const ERROR_ABRT: u8 = 0x04;
/// What EXECUTE DEVICE DIAGNOSTIC and reset leave in the error register: device 0 passed.
pub(crate) const DIAGNOSTIC_PASSED: u8 = 0x01;
pub(crate) const ERROR_SENSE_KEY_SHIFT: u32 = 4;

/// The signatures reset and EXECUTE DEVICE DIAGNOSTIC leave in LBA mid and high: how drivers
/// tell a packet device from a disk (ATA/ATAPI-6 9.12).
pub(crate) const ATAPI_SIGNATURE: (u8, u8) = (0x14, 0xeb);

pub(crate) const ATA_SECTOR_BYTES: usize = 512;
pub(crate) const CD_SECTOR_BYTES: usize = 2048;
pub(crate) const PACKET_BYTES: usize = 12;

/// The most sectors READ/WRITE MULTIPLE moves per DRQ block (IDENTIFY word 47).
pub(crate) const MAX_MULTIPLE_SECTORS: u16 = 16;

/// The sector count register's 0: 256 sectors in LBA28, 65536 in LBA48.
pub(crate) const LBA28_FULL_COUNT: u32 = 256;
pub(crate) const LBA48_FULL_COUNT: u32 = 65536;
pub(crate) const LBA28_MAX_SECTORS: u64 = 0x0fff_ffff;
/// IDENTIFY's CHS translation, as BIOSes and QEMU give it for disks past 504 MiB.
pub(crate) const CHS_HEADS: u64 = 16;
pub(crate) const CHS_SECTORS_PER_TRACK: u64 = 63;
pub(crate) const CHS_MAX_CYLINDERS: u64 = 16383;

pub(crate) const CMD_DEVICE_RESET: u8 = 0x08;
pub(crate) const CMD_RECALIBRATE_FIRST: u8 = 0x10;
pub(crate) const CMD_RECALIBRATE_LAST: u8 = 0x1f;
pub(crate) const CMD_READ_SECTORS: u8 = 0x20;
pub(crate) const CMD_READ_DMA_EXT: u8 = 0x25;
pub(crate) const CMD_WRITE_DMA_EXT: u8 = 0x35;
pub(crate) const CMD_READ_DMA: u8 = 0xc8;
pub(crate) const CMD_WRITE_DMA: u8 = 0xca;
pub(crate) const CMD_READ_SECTORS_NO_RETRY: u8 = 0x21;
pub(crate) const CMD_READ_SECTORS_EXT: u8 = 0x24;
pub(crate) const CMD_READ_MULTIPLE_EXT: u8 = 0x29;
pub(crate) const CMD_WRITE_SECTORS: u8 = 0x30;
pub(crate) const CMD_WRITE_SECTORS_NO_RETRY: u8 = 0x31;
pub(crate) const CMD_WRITE_SECTORS_EXT: u8 = 0x34;
pub(crate) const CMD_WRITE_MULTIPLE_EXT: u8 = 0x39;
pub(crate) const CMD_READ_VERIFY: u8 = 0x40;
pub(crate) const CMD_READ_VERIFY_NO_RETRY: u8 = 0x41;
pub(crate) const CMD_READ_VERIFY_EXT: u8 = 0x42;
pub(crate) const CMD_SEEK: u8 = 0x70;
pub(crate) const CMD_EXECUTE_DIAGNOSTIC: u8 = 0x90;
pub(crate) const CMD_INITIALIZE_DEVICE_PARAMETERS: u8 = 0x91;
pub(crate) const CMD_PACKET: u8 = 0xa0;
pub(crate) const CMD_IDENTIFY_PACKET: u8 = 0xa1;
pub(crate) const CMD_READ_MULTIPLE: u8 = 0xc4;
pub(crate) const CMD_WRITE_MULTIPLE: u8 = 0xc5;
pub(crate) const CMD_SET_MULTIPLE: u8 = 0xc6;
pub(crate) const CMD_STANDBY_IMMEDIATE: u8 = 0xe0;
pub(crate) const CMD_IDLE_IMMEDIATE: u8 = 0xe1;
pub(crate) const CMD_STANDBY: u8 = 0xe2;
pub(crate) const CMD_IDLE: u8 = 0xe3;
pub(crate) const CMD_CHECK_POWER_MODE: u8 = 0xe5;
pub(crate) const CMD_FLUSH_CACHE: u8 = 0xe7;
pub(crate) const CMD_IDENTIFY: u8 = 0xec;
pub(crate) const CMD_FLUSH_CACHE_EXT: u8 = 0xea;
pub(crate) const CMD_SET_FEATURES: u8 = 0xef;
/// SET FEATURES: disable the write cache. Aborted, for writes go on needing a flush, as IDENTIFY
/// keeps saying; a guest that was told otherwise would stop sending them.
pub(crate) const FEATURE_DISABLE_WRITE_CACHE: u8 = 0x82;
pub(crate) const CMD_NOP: u8 = 0x00;

/// CHECK POWER MODE's answer in the sector count: active or idle.
pub(crate) const POWER_MODE_ACTIVE: u8 = 0xff;

pub(crate) const SCSI_TEST_UNIT_READY: u8 = 0x00;
pub(crate) const SCSI_REQUEST_SENSE: u8 = 0x03;
pub(crate) const SCSI_INQUIRY: u8 = 0x12;
pub(crate) const SCSI_MODE_SENSE_6: u8 = 0x1a;
pub(crate) const SCSI_START_STOP_UNIT: u8 = 0x1b;
pub(crate) const SCSI_PREVENT_ALLOW_REMOVAL: u8 = 0x1e;
pub(crate) const SCSI_READ_CAPACITY: u8 = 0x25;
pub(crate) const SCSI_READ_10: u8 = 0x28;
pub(crate) const SCSI_SEEK_10: u8 = 0x2b;
pub(crate) const SCSI_VERIFY_10: u8 = 0x2f;
pub(crate) const SCSI_READ_TOC: u8 = 0x43;
pub(crate) const SCSI_GET_CONFIGURATION: u8 = 0x46;
pub(crate) const SCSI_GET_EVENT_STATUS: u8 = 0x4a;
pub(crate) const SCSI_READ_DISC_INFORMATION: u8 = 0x51;
pub(crate) const SCSI_MODE_SENSE_10: u8 = 0x5a;
pub(crate) const SCSI_READ_12: u8 = 0xa8;
pub(crate) const SCSI_SET_CD_SPEED: u8 = 0xbb;
pub(crate) const SCSI_MECHANISM_STATUS: u8 = 0xbd;
pub(crate) const SCSI_READ_CD: u8 = 0xbe;

pub(crate) const SENSE_NOT_READY: u8 = 0x02;
pub(crate) const SENSE_ILLEGAL_REQUEST: u8 = 0x05;
pub(crate) const ASC_INVALID_OPCODE: u8 = 0x20;
pub(crate) const ASC_LBA_OUT_OF_RANGE: u8 = 0x21;
pub(crate) const ASC_INVALID_FIELD: u8 = 0x24;
pub(crate) const ASC_MEDIUM_NOT_PRESENT: u8 = 0x3a;
pub(crate) const ASC_INCOMPATIBLE_FORMAT: u8 = 0x30;
/// Fixed-format sense data, current error.
pub(crate) const SENSE_RESPONSE_CODE: u8 = 0x70;
pub(crate) const SENSE_DATA_BYTES: usize = 18;

pub(crate) const MODE_PAGE_ERROR_RECOVERY: u8 = 0x01;
pub(crate) const MODE_PAGE_CAPABILITIES: u8 = 0x2a;
pub(crate) const MODE_PAGE_ALL: u8 = 0x3f;
pub(crate) const MODE_PAGE_CODE_MASK: u8 = 0x3f;
/// READ CD's expected sector type field and its user-data-only flag byte.
pub(crate) const READ_CD_SECTOR_TYPE_MASK: u8 = 0x1c;
pub(crate) const READ_CD_SECTOR_TYPE_ANY: u8 = 0x00;
pub(crate) const READ_CD_SECTOR_TYPE_MODE1: u8 = 0x08;
pub(crate) const READ_CD_USER_DATA: u8 = 0x10;
pub(crate) const READ_CD_FLAGS_MASK: u8 = 0xf8;
/// GET EVENT STATUS NOTIFICATION: only polled requests, only the media class.
pub(crate) const EVENT_POLLED: u8 = 0x01;
pub(crate) const EVENT_CLASS_MEDIA: u8 = 0x10;
pub(crate) const EVENT_CLASS_MEDIA_NUMBER: u8 = 0x04;
pub(crate) const MEDIA_STATUS_PRESENT: u8 = 0x02;
/// TOC track descriptor control: a data track, recorded uninterrupted. ADR 1 in the high nibble.
pub(crate) const TOC_ADR_CONTROL_DATA: u8 = 0x14;
pub(crate) const TOC_LEAD_OUT_TRACK: u8 = 0xaa;
pub(crate) const TOC_FORMAT_TOC: u8 = 0;
pub(crate) const TOC_FORMAT_SESSION: u8 = 1;
pub(crate) const TOC_MSF: u8 = 0x02;
/// MSF addresses count from the 2 seconds of pre-gap before LBA 0.
pub(crate) const MSF_FRAMES_PER_SECOND: u32 = 75;
pub(crate) const MSF_PREGAP_FRAMES: u32 = 150;
pub(crate) const MMC_PROFILE_CD_ROM: u16 = 0x0008;

const SCSI_READ_DVD_STRUCTURE: u8 = 0xad;
/// 80 minutes of 75 frames a second, each a 2048-byte sector.
const CD_MAX_SECTORS: u64 = 80 * 60 * MSF_FRAMES_PER_SECOND as u64;
const MMC_PROFILE_DVD_ROM: u16 = 0x0010;
const FEATURE_PROFILE_LIST: u16 = 0x0000;
const FEATURE_CORE: u16 = 0x0001;
const FEATURE_CURRENT: u8 = 0x01;
const FEATURE_PERSISTENT: u8 = 0x02;
const FEATURE_CORE_VERSION: u8 = 1 << 2;
const PHYSICAL_INTERFACE_ATAPI: u32 = 2;
const DVD_STRUCTURE_HEADER_BYTES: usize = 4;
const DVD_STRUCTURE_BYTES: usize = 2048;
const DVD_FORMAT_PHYSICAL: u8 = 0x00;
const DVD_FORMAT_COPYRIGHT: u8 = 0x01;
const DVD_FORMAT_LIST: u8 = 0xff;
const DVD_STRUCTURE_READABLE: u8 = 0x40;
/// Book type DVD-ROM, version 1; no maximum rate; one layer, read-only (layer type 1).
const DVD_BOOK_DVD_ROM: u8 = 0x01;
const DVD_MAX_RATE_UNSPECIFIED: u8 = 0x0f;
const DVD_ONE_READ_ONLY_LAYER: u8 = 0x01;
const DVD_FIRST_DATA_SECTOR: u32 = 0x0003_0000;

fn put_string(words: &mut [u16], text: &str) {
    // ATA strings are byte-swapped within each word and padded with spaces.
    let mut bytes = text
        .as_bytes()
        .iter()
        .copied()
        .chain(core::iter::repeat(b' '));
    for word in words {
        let high = bytes.next().unwrap();
        let low = bytes.next().unwrap();
        *word = (high as u16) << 8 | low as u16;
    }
}

fn words_to_bytes(words: &[u16; 256]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Which cable a device is on: what IDENTIFY says about DMA and the link.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Link {
    /// The PIIX IDE controller: PIO only, as its programming interface says.
    Parallel,
    /// An AHCI port: DMA (every transfer goes through the PRDT anyway) and a 3 Gb/s link, but
    /// no NCQ (word 76 bit 8), so drivers never send FPDMA commands.
    Serial,
}

/// Serial numbers, which udev's `/dev/disk/by-id` and Windows tell two drives of a model apart by.
/// Disks take the odd numbers and CD-ROMs the even ones, so that the first of each keeps the number
/// it had when all shared one: installed guests refer to their disk by it.
fn disk_serial(index: usize) -> String {
    format!("UEMU{:016}", 2 * index + 1)
}

fn cdrom_serial(index: usize) -> String {
    format!("UEMU{:016}", 2 * index + 2)
}

/// IDENTIFY DEVICE (ATA/ATAPI-6 8.15) of a disk of `sectors` 512-byte sectors: LBA48, PIO modes
/// up to 4, READ/WRITE MULTIPLE up to `MAX_MULTIPLE_SECTORS` (`multiple_sectors` the current
/// setting), and on a serial link multiword DMA 2 and UDMA 6. `index` counts the disks of the
/// controller, for the serial number.
pub(crate) fn identify_disk(
    sectors: u64,
    multiple_sectors: u16,
    index: usize,
    link: Link,
) -> Vec<u8> {
    let cylinders = (sectors / (CHS_HEADS * CHS_SECTORS_PER_TRACK)).clamp(1, CHS_MAX_CYLINDERS);
    let chs_sectors = cylinders * CHS_HEADS * CHS_SECTORS_PER_TRACK;
    let lba28 = sectors.min(LBA28_MAX_SECTORS) as u32;
    let mut words = [0u16; 256];
    words[0] = 0x0040; // fixed device
    words[1] = cylinders as u16;
    words[3] = CHS_HEADS as u16;
    words[6] = CHS_SECTORS_PER_TRACK as u16;
    put_string(&mut words[10..20], &disk_serial(index));
    put_string(&mut words[23..27], "1.0");
    put_string(&mut words[27..47], "uemulator ATA disk");
    words[47] = 0x8000 | MAX_MULTIPLE_SECTORS;
    words[49] = 1 << 9; // LBA
    words[50] = 0x4000;
    words[51] = 0x0200; // PIO timing mode 2, for drivers that read the obsolete word
    words[53] = 0x0003; // words 54-58 and 64-70 are valid
    words[54] = cylinders as u16;
    words[55] = CHS_HEADS as u16;
    words[56] = CHS_SECTORS_PER_TRACK as u16;
    words[57] = chs_sectors as u16;
    words[58] = (chs_sectors >> 16) as u16;
    if multiple_sectors != 0 {
        words[59] = 0x0100 | multiple_sectors;
    }
    words[60] = lba28 as u16;
    words[61] = (lba28 >> 16) as u16;
    words[64] = 0x0003; // PIO modes 3 and 4
    words[65] = 120;
    words[66] = 120;
    words[67] = 120;
    words[68] = 120;
    words[80] = 0x007e; // ATA-1 through ATA-6
    words[82] = 1 << 14 | 1 << 5; // NOP, write cache
    words[83] = 1 << 14 | 1 << 13 | 1 << 12 | 1 << 10; // FLUSH CACHE (EXT), LBA48
    words[84] = 1 << 14;
    words[85] = words[82];
    words[86] = words[83] & !(1 << 14);
    words[87] = words[84];
    words[100] = sectors as u16;
    words[101] = (sectors >> 16) as u16;
    words[102] = (sectors >> 32) as u16;
    words[103] = (sectors >> 48) as u16;
    if link == Link::Serial {
        serial_link_words(&mut words);
    }
    words_to_bytes(&words)
}

/// DMA and SATA capabilities (ATA8-ACS 7.16): DMA supported (word 49 bit 8), word 88 valid
/// (word 53 bit 2), multiword DMA 0-2 with 2 selected, UDMA 0-6 with 6 selected, SATA Gen1 and
/// Gen2 (word 76).
fn serial_link_words(words: &mut [u16; 256]) {
    const DMA_SUPPORTED: u16 = 1 << 8;
    const WORD_88_VALID: u16 = 1 << 2;
    const MULTIWORD_DMA_2: u16 = 0x0407;
    const UDMA_6: u16 = 0x407f;
    const SATA_GEN1_GEN2: u16 = 0x0006;
    words[49] |= DMA_SUPPORTED;
    words[53] |= WORD_88_VALID;
    words[63] = MULTIWORD_DMA_2;
    words[88] = UDMA_6;
    words[76] = SATA_GEN1_GEN2;
}

/// IDENTIFY PACKET DEVICE: a removable CD/DVD drive taking 12-byte packets, PIO only on a
/// parallel link.
pub(crate) fn identify_packet_device(index: usize, link: Link) -> Vec<u8> {
    let mut words = [0u16; 256];
    // ATAPI, CD-ROM, removable, DRQ within 50 us of PACKET (QEMU's value), 12-byte packets.
    words[0] = 0x85c0;
    put_string(&mut words[10..20], &cdrom_serial(index));
    put_string(&mut words[23..27], "1.0");
    put_string(&mut words[27..47], "uemulator ATAPI CD-ROM");
    words[49] = 1 << 9; // LBA
    words[53] = 0x0002; // words 64-70 are valid
    words[64] = 0x0003;
    words[65] = 120;
    words[66] = 120;
    words[67] = 120;
    words[68] = 120;
    words[80] = 0x001e; // ATA-1 through ATA-4
    words[82] = 1 << 14 | 1 << 4; // NOP, PACKET
    words[83] = 1 << 14;
    words[84] = 1 << 14;
    words[85] = words[82];
    words[87] = 1 << 14;
    if link == Link::Serial {
        serial_link_words(&mut words);
    }
    words_to_bytes(&words)
}

fn inquiry_data() -> Vec<u8> {
    const CD_ROM_DEVICE: u8 = 0x05;
    const REMOVABLE: u8 = 0x80;
    /// ATAPI devices report version 0 and response data format 2, as QEMU's does.
    const RESPONSE_DATA_FORMAT: u8 = 0x21;
    let mut data = vec![
        CD_ROM_DEVICE,
        REMOVABLE,
        0,
        RESPONSE_DATA_FORMAT,
        31,
        0,
        0,
        0,
    ];
    data.extend_from_slice(b"UEMU    ");
    data.extend_from_slice(b"DVD-ROM         ");
    data.extend_from_slice(b"1.0 ");
    data
}

fn msf(lba: u32) -> [u8; 4] {
    let frames = lba + MSF_PREGAP_FRAMES;
    let minutes = frames / (60 * MSF_FRAMES_PER_SECOND);
    let seconds = frames / MSF_FRAMES_PER_SECOND % 60;
    [
        0,
        minutes as u8,
        seconds as u8,
        (frames % MSF_FRAMES_PER_SECOND) as u8,
    ]
}

fn address(lba: u32, msf_form: bool) -> [u8; 4] {
    if msf_form {
        msf(lba)
    } else {
        lba.to_be_bytes()
    }
}

/// READ TOC format 0: one data track from LBA 0, then the lead-out at the end of the image.
fn toc(capacity: u64, msf_form: bool) -> Vec<u8> {
    let capacity = capacity.min(u32::MAX as u64) as u32;
    let mut data = vec![0, 0, 1, 1];
    for (track, start) in [(1, 0), (TOC_LEAD_OUT_TRACK, capacity)] {
        data.extend_from_slice(&[0, TOC_ADR_CONTROL_DATA, track, 0]);
        data.extend_from_slice(&address(start, msf_form));
    }
    let length = (data.len() - 2) as u16;
    data[..2].copy_from_slice(&length.to_be_bytes());
    data
}

/// READ TOC format 1: one complete session whose first track starts at LBA 0.
fn session_info(msf_form: bool) -> Vec<u8> {
    let mut data = vec![0, 10, 1, 1, 0, TOC_ADR_CONTROL_DATA, 1, 0];
    data.extend_from_slice(&address(0, msf_form));
    data
}

/// The mode pages MODE SENSE returns for `page`; `None` for one the drive does not have.
fn mode_pages(page: u8) -> Option<Vec<u8>> {
    let error_recovery = [MODE_PAGE_ERROR_RECOVERY, 6, 0, 5, 0, 0, 0, 0];
    // The CD capabilities page (MMC-2 5.5.10): reads CD-ROM mode 1 and 2, ejects, 706 KB/s
    // (4x), 512 KiB of buffer.
    let capabilities = [
        MODE_PAGE_CAPABILITIES,
        0x12,
        // CD-R, CD-RW and DVD-ROM read.
        0x0b,
        0,
        0x71,
        0x60,
        0x29,
        0,
        0x02,
        0xc2,
        0,
        2,
        2,
        0,
        0x02,
        0xc2,
        0,
        0,
        0,
        0,
    ];
    match page {
        MODE_PAGE_ERROR_RECOVERY => Some(error_recovery.to_vec()),
        MODE_PAGE_CAPABILITIES => Some(capabilities.to_vec()),
        MODE_PAGE_ALL => Some([&error_recovery[..], &capabilities[..]].concat()),
        _ => None,
    }
}

/// What a packet command asks of the controller.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PacketOutcome {
    /// Done, nothing to transfer.
    Done,
    /// Data in, all in hand, cut to `allocation` bytes.
    Reply { data: Vec<u8>, allocation: usize },
    /// Data in from the medium: `sectors` 2048-byte sectors from `lba`, already checked to lie
    /// on the disc.
    Read { lba: u64, sectors: u64 },
    /// CHECK CONDITION with this sense key and additional sense code, for REQUEST SENSE.
    Check { key: u8, additional: u8 },
}

/// A packet command to a drive whose disc has `capacity` 2048-byte sectors and whose last
/// command left `sense`. A disc past a CD's size is a DVD (`is_dvd`), whose profile and
/// structures a driver checks before it reads past 700 MB.
pub(crate) fn packet_command(
    packet: &[u8; PACKET_BYTES],
    capacity: u64,
    sense: (u8, u8),
) -> PacketOutcome {
    let be16 = |at: usize| u16::from_be_bytes([packet[at], packet[at + 1]]) as usize;
    let be32 = |at: usize| {
        u32::from_be_bytes([packet[at], packet[at + 1], packet[at + 2], packet[at + 3]])
    };
    let reply = |data: Vec<u8>, allocation: usize| PacketOutcome::Reply { data, allocation };
    let check = |key: u8, additional: u8| PacketOutcome::Check { key, additional };
    let read = |lba: u64, sectors: u64| {
        if lba.checked_add(sectors).is_none_or(|end| end > capacity) {
            check(SENSE_ILLEGAL_REQUEST, ASC_LBA_OUT_OF_RANGE)
        } else if sectors == 0 {
            PacketOutcome::Done
        } else {
            PacketOutcome::Read { lba, sectors }
        }
    };
    match packet[0] {
        SCSI_TEST_UNIT_READY
        | SCSI_START_STOP_UNIT
        | SCSI_PREVENT_ALLOW_REMOVAL
        | SCSI_SEEK_10
        | SCSI_VERIFY_10
        | SCSI_SET_CD_SPEED => PacketOutcome::Done,
        SCSI_REQUEST_SENSE => {
            let (key, additional) = sense;
            let mut data = vec![0; SENSE_DATA_BYTES];
            data[0] = SENSE_RESPONSE_CODE;
            data[2] = key;
            data[7] = (SENSE_DATA_BYTES - 8) as u8;
            data[12] = additional;
            reply(data, packet[4] as usize)
        }
        SCSI_INQUIRY => reply(inquiry_data(), packet[4] as usize),
        SCSI_READ_CAPACITY => {
            let last = capacity.saturating_sub(1).min(u32::MAX as u64) as u32;
            let mut data = last.to_be_bytes().to_vec();
            data.extend_from_slice(&(CD_SECTOR_BYTES as u32).to_be_bytes());
            // READ CAPACITY has no allocation length.
            reply(data, usize::MAX)
        }
        SCSI_READ_10 => read(be32(2) as u64, be16(7) as u64),
        SCSI_READ_12 => read(be32(2) as u64, be32(6) as u64),
        SCSI_READ_CD => {
            let sectors = (packet[6] as u64) << 16 | be16(7) as u64;
            let sector_type = packet[1] & READ_CD_SECTOR_TYPE_MASK;
            let flags = packet[9] & READ_CD_FLAGS_MASK;
            if sectors == 0 || flags == 0 {
                return PacketOutcome::Done;
            }
            // Only the 2048 user bytes of mode 1 sectors: what an ISO image holds.
            if !matches!(
                sector_type,
                READ_CD_SECTOR_TYPE_ANY | READ_CD_SECTOR_TYPE_MODE1
            ) || flags != READ_CD_USER_DATA
            {
                return check(SENSE_ILLEGAL_REQUEST, ASC_INCOMPATIBLE_FORMAT);
            }
            read(be32(2) as u64, sectors)
        }
        SCSI_READ_TOC => {
            let msf = packet[1] & TOC_MSF != 0;
            let format = packet[9] >> 6 | packet[2] & 0x0f;
            let data = match format {
                TOC_FORMAT_TOC => toc(capacity, msf),
                TOC_FORMAT_SESSION => session_info(msf),
                _ => return check(SENSE_ILLEGAL_REQUEST, ASC_INVALID_FIELD),
            };
            reply(data, be16(7))
        }
        SCSI_MODE_SENSE_6 | SCSI_MODE_SENSE_10 => {
            let page = packet[2] & MODE_PAGE_CODE_MASK;
            let Some(pages) = mode_pages(page) else {
                return check(SENSE_ILLEGAL_REQUEST, ASC_INVALID_FIELD);
            };
            if packet[0] == SCSI_MODE_SENSE_6 {
                let mut data = vec![(pages.len() + 3) as u8, 0, 0, 0];
                data.extend_from_slice(&pages);
                reply(data, packet[4] as usize)
            } else {
                let mut data = ((pages.len() + 6) as u16).to_be_bytes().to_vec();
                data.extend_from_slice(&[0; 6]);
                data.extend_from_slice(&pages);
                reply(data, be16(7))
            }
        }
        SCSI_GET_CONFIGURATION => reply(configuration(capacity), be16(7)),
        SCSI_READ_DVD_STRUCTURE => match dvd_structure(packet[7], capacity) {
            Ok(data) => reply(data, be16(8)),
            Err(additional) => check(SENSE_ILLEGAL_REQUEST, additional),
        },
        SCSI_GET_EVENT_STATUS => {
            if packet[1] & EVENT_POLLED == 0 {
                return check(SENSE_ILLEGAL_REQUEST, ASC_INVALID_FIELD);
            }
            let data = vec![
                0,
                6,
                EVENT_CLASS_MEDIA_NUMBER,
                EVENT_CLASS_MEDIA,
                0,
                MEDIA_STATUS_PRESENT,
                0,
                0,
            ];
            reply(data, be16(7))
        }
        SCSI_READ_DISC_INFORMATION => {
            // A finalized single-session disc with one track.
            let mut data = vec![0; 34];
            data[1] = 32;
            data[2] = 0x0e;
            data[3] = 1;
            data[4] = 1;
            data[5] = 1;
            data[6] = 1;
            reply(data, be16(7))
        }
        SCSI_MECHANISM_STATUS => reply(vec![0; 8], be16(8)),
        _ => check(SENSE_ILLEGAL_REQUEST, ASC_INVALID_OPCODE),
    }
}

/// Whether a disc of `capacity` 2048-byte sectors is a DVD: past the 80 minutes of a CD
/// (QEMU's `media_is_dvd`).
fn is_dvd(capacity: u64) -> bool {
    capacity > CD_MAX_SECTORS
}

/// GET CONFIGURATION (MMC-5 6.6): the header with the current profile, the profile list (DVD-ROM
/// and CD-ROM, the disc's one current) and the core feature. Drivers decide from the current
/// profile whether the disc is a DVD.
fn configuration(capacity: u64) -> Vec<u8> {
    let dvd = is_dvd(capacity);
    let current = if dvd {
        MMC_PROFILE_DVD_ROM
    } else {
        MMC_PROFILE_CD_ROM
    };
    let mut data = vec![0; 8];
    data[6..8].copy_from_slice(&current.to_be_bytes());
    data.extend_from_slice(&FEATURE_PROFILE_LIST.to_be_bytes());
    data.extend_from_slice(&[FEATURE_PERSISTENT | FEATURE_CURRENT, 8]);
    for (profile, is_current) in [(MMC_PROFILE_DVD_ROM, dvd), (MMC_PROFILE_CD_ROM, !dvd)] {
        data.extend_from_slice(&profile.to_be_bytes());
        data.extend_from_slice(&[is_current as u8, 0]);
    }
    data.extend_from_slice(&FEATURE_CORE.to_be_bytes());
    data.extend_from_slice(&[
        FEATURE_CORE_VERSION | FEATURE_PERSISTENT | FEATURE_CURRENT,
        8,
    ]);
    data.extend_from_slice(&PHYSICAL_INTERFACE_ATAPI.to_be_bytes());
    data.extend_from_slice(&[0; 4]);
    let length = (data.len() - 4) as u32;
    data[..4].copy_from_slice(&length.to_be_bytes());
    data
}

/// READ DVD STRUCTURE (MMC-5 6.22) for a DVD: physical format (one read-only layer, data from
/// sector 30000h as on pressed discs), copyright (no CSS) and the format list. A CD has none.
fn dvd_structure(format: u8, capacity: u64) -> Result<Vec<u8>, u8> {
    if !is_dvd(capacity) {
        return Err(ASC_INCOMPATIBLE_FORMAT);
    }
    let last = capacity.saturating_sub(1).min(u32::MAX as u64) as u32;
    let mut data = vec![0; DVD_STRUCTURE_HEADER_BYTES];
    match format {
        DVD_FORMAT_PHYSICAL => {
            let mut physical = vec![0; DVD_STRUCTURE_BYTES];
            physical[0] = DVD_BOOK_DVD_ROM;
            physical[1] = DVD_MAX_RATE_UNSPECIFIED;
            physical[2] = DVD_ONE_READ_ONLY_LAYER;
            physical[4..8].copy_from_slice(&DVD_FIRST_DATA_SECTOR.to_be_bytes());
            physical[8..12].copy_from_slice(&(DVD_FIRST_DATA_SECTOR + last).to_be_bytes());
            data.extend_from_slice(&physical);
        }
        DVD_FORMAT_COPYRIGHT => data.extend_from_slice(&[0; 4]),
        DVD_FORMAT_LIST => {
            for structure in [DVD_FORMAT_PHYSICAL, DVD_FORMAT_COPYRIGHT] {
                // Readable, not writable; the length of the structure without its header.
                let length = if structure == DVD_FORMAT_PHYSICAL {
                    DVD_STRUCTURE_BYTES
                } else {
                    4
                };
                data.extend_from_slice(&[structure, DVD_STRUCTURE_READABLE]);
                data.extend_from_slice(&(length as u16 + 2).to_be_bytes());
            }
        }
        _ => return Err(ASC_INVALID_FIELD),
    }
    let length = (data.len() - 2) as u16;
    data[..2].copy_from_slice(&length.to_be_bytes());
    Ok(data)
}

#[cfg(test)]
mod tests;
