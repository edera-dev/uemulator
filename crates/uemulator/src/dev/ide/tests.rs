use super::*;

const DISK_SECTORS: usize = 64;
const CD_SECTORS: usize = 8;

/// A disk whose every byte says which sector it is in, and where in it.
fn patterned(sectors: usize, sector_bytes: usize) -> Disk {
    let data = (0..sectors * sector_bytes)
        .map(|at| (at / sector_bytes) as u8 ^ (at % 251) as u8)
        .collect();
    Disk::memory(data)
}

fn expected(sector_bytes: usize, from: usize, bytes: usize) -> Vec<u8> {
    (from..from + bytes)
        .map(|at| (at / sector_bytes) as u8 ^ (at % 251) as u8)
        .collect()
}

fn disk_and_cd() -> Ide {
    Ide::new(
        vec![patterned(DISK_SECTORS, ATA_SECTOR_BYTES)],
        vec![patterned(CD_SECTORS, CD_SECTOR_BYTES)],
    )
}

fn port(base: u16, register: u16) -> u16 {
    base + register
}

fn read_bytes(ide: &mut Ide, base: u16, bytes: usize) -> Vec<u8> {
    (0..bytes / 2)
        .flat_map(|_| (ide.read(base, 2) as u16).to_le_bytes())
        .collect()
}

fn status(ide: &mut Ide, base: u16) -> u8 {
    ide.read(port(base, REG_STATUS_COMMAND), 1) as u8
}

fn send_packet(ide: &mut Ide, base: u16, byte_limit: u16, packet: [u8; PACKET_BYTES]) {
    ide.write(port(base, REG_LBA_MID), 1, byte_limit as u32 & 0xff);
    ide.write(port(base, REG_LBA_HIGH), 1, byte_limit as u32 >> 8);
    ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_PACKET as u32);
    assert_eq!(status(ide, base) & STATUS_DRQ, STATUS_DRQ);
    assert_eq!(
        ide.read(port(base, REG_SECTOR_COUNT), 1) as u8,
        REASON_COMMAND_OR_DATA
    );
    for pair in packet.as_chunks::<2>().0 {
        ide.write(base, 2, u16::from_le_bytes(*pair) as u32);
    }
}

fn byte_count(ide: &mut Ide, base: u16) -> usize {
    (ide.read(port(base, REG_LBA_HIGH), 1) as usize) << 8
        | ide.read(port(base, REG_LBA_MID), 1) as usize
}

#[test]
fn reset_leaves_each_kind_of_device_its_signature() {
    let mut ide = disk_and_cd();
    let primary = PRIMARY_COMMAND_BASE;
    let secondary = SECONDARY_COMMAND_BASE;
    assert_eq!(status(&mut ide, primary), STATUS_DRDY | STATUS_DSC);
    assert_eq!(ide.read(port(primary, REG_LBA_MID), 1), 0);
    assert_eq!(ide.read(port(primary, REG_LBA_HIGH), 1), 0);
    assert_eq!(status(&mut ide, secondary), 0);
    assert_eq!(ide.read(port(secondary, REG_LBA_MID), 1), 0x14);
    assert_eq!(ide.read(port(secondary, REG_LBA_HIGH), 1), 0xeb);
    assert_eq!(ide.read(port(secondary, REG_ERROR_FEATURES), 1), 1);
}

#[test]
fn an_absent_device_reads_zero_and_an_empty_channel_floats() {
    let mut ide = Ide::new(vec![patterned(DISK_SECTORS, ATA_SECTOR_BYTES)], Vec::new());
    ide.write(port(PRIMARY_COMMAND_BASE, REG_DEVICE), 1, 0xb0);
    assert_eq!(status(&mut ide, PRIMARY_COMMAND_BASE), 0);
    assert_eq!(ide.read(PRIMARY_CONTROL, 1), 0);
    assert!(!ide.decodes(SECONDARY_COMMAND_BASE + REG_STATUS_COMMAND));
    assert!(!ide.decodes(SECONDARY_CONTROL));
    assert_eq!(
        ide.read(port(SECONDARY_COMMAND_BASE, REG_STATUS_COMMAND), 1),
        FLOATING_BUS
    );
}

#[test]
fn identify_describes_the_disk_and_interrupts() {
    let mut ide = disk_and_cd();
    let base = PRIMARY_COMMAND_BASE;
    ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_IDENTIFY as u32);
    assert_eq!(ide.take_irqs(), vec![(IRQ_PRIMARY, true)]);
    // The alternate status leaves the interrupt pending; the status register takes it.
    assert_eq!(ide.read(PRIMARY_CONTROL, 1) as u8 & STATUS_DRQ, STATUS_DRQ);
    assert_eq!(ide.take_irqs(), vec![]);
    assert_eq!(status(&mut ide, base) & STATUS_DRQ, STATUS_DRQ);
    assert_eq!(ide.take_irqs(), vec![(IRQ_PRIMARY, false)]);
    let data = read_bytes(&mut ide, base, 512);
    let word = |index: usize| u16::from_le_bytes([data[2 * index], data[2 * index + 1]]);
    assert_eq!(word(0), 0x0040);
    assert_eq!(word(60) as usize | (word(61) as usize) << 16, DISK_SECTORS);
    assert_eq!(word(100) as usize, DISK_SECTORS);
    assert_eq!(word(83) & 1 << 10, 1 << 10, "LBA48");
    // ATA strings swap the bytes of each word: "uemu" is stored "euum".
    assert_eq!(&data[54..58], b"euum");
    assert_eq!(status(&mut ide, base), STATUS_DRDY | STATUS_DSC);
}

#[test]
fn read_sectors_moves_each_sector_in_its_own_block() {
    let mut ide = disk_and_cd();
    let base = PRIMARY_COMMAND_BASE;
    ide.write(port(base, REG_SECTOR_COUNT), 1, 2);
    ide.write(port(base, REG_LBA_LOW), 1, 5);
    ide.write(port(base, REG_LBA_MID), 1, 0);
    ide.write(port(base, REG_LBA_HIGH), 1, 0);
    ide.write(port(base, REG_DEVICE), 1, 0xe0);
    ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_READ_SECTORS as u32);
    for sector in 5..7 {
        assert_eq!(ide.take_irqs(), vec![(IRQ_PRIMARY, true)]);
        assert_eq!(status(&mut ide, base) & STATUS_DRQ, STATUS_DRQ);
        assert_eq!(ide.take_irqs(), vec![(IRQ_PRIMARY, false)]);
        let data = read_bytes(&mut ide, base, ATA_SECTOR_BYTES);
        assert_eq!(
            data,
            expected(
                ATA_SECTOR_BYTES,
                sector * ATA_SECTOR_BYTES,
                ATA_SECTOR_BYTES
            )
        );
    }
    // No interrupt after the last block of a read.
    assert_eq!(ide.take_irqs(), vec![]);
    assert_eq!(status(&mut ide, base), STATUS_DRDY | STATUS_DSC);
}

#[test]
fn chs_addresses_use_the_identify_geometry() {
    let mut ide = Ide::new(
        vec![patterned(
            (CHS_HEADS * CHS_SECTORS_PER_TRACK) as usize + 2,
            ATA_SECTOR_BYTES,
        )],
        Vec::new(),
    );
    let base = PRIMARY_COMMAND_BASE;
    // Cylinder 1, head 0, sector 2 (sectors count from 1) is LBA 16 * 63 + 1.
    ide.write(port(base, REG_SECTOR_COUNT), 1, 1);
    ide.write(port(base, REG_LBA_LOW), 1, 2);
    ide.write(port(base, REG_LBA_MID), 1, 1);
    ide.write(port(base, REG_LBA_HIGH), 1, 0);
    ide.write(port(base, REG_DEVICE), 1, 0xa0);
    ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_READ_SECTORS as u32);
    let lba = (CHS_HEADS * CHS_SECTORS_PER_TRACK) as usize + 1;
    assert_eq!(
        read_bytes(&mut ide, base, ATA_SECTOR_BYTES),
        expected(ATA_SECTOR_BYTES, lba * ATA_SECTOR_BYTES, ATA_SECTOR_BYTES)
    );
}

#[test]
fn turning_the_write_cache_off_is_refused_and_other_features_are_set() {
    const SET_TRANSFER_MODE: u8 = 0x03;
    let mut ide = disk_and_cd();
    let base = PRIMARY_COMMAND_BASE;
    for (feature, refused) in [
        (FEATURE_DISABLE_WRITE_CACHE, true),
        (SET_TRANSFER_MODE, false),
    ] {
        ide.write(port(base, REG_ERROR_FEATURES), 1, feature as u32);
        ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_SET_FEATURES as u32);
        assert_eq!(status(&mut ide, base) & STATUS_ERR != 0, refused);
    }
}

#[test]
fn read_multiple_ext_moves_blocks_of_the_multiple_count_through_32_bit_reads() {
    let mut ide = disk_and_cd();
    let base = PRIMARY_COMMAND_BASE;
    ide.write(port(base, REG_SECTOR_COUNT), 1, 2);
    ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_SET_MULTIPLE as u32);
    assert_eq!(status(&mut ide, base) & STATUS_ERR, 0);
    // High bytes first, then the low ones: 3 sectors from LBA 0x10.
    for (register, high, low) in [
        (REG_SECTOR_COUNT, 0, 3),
        (REG_LBA_LOW, 0, 0x10),
        (REG_LBA_MID, 0, 0),
        (REG_LBA_HIGH, 0, 0),
    ] {
        ide.write(port(base, register), 1, high);
        ide.write(port(base, register), 1, low);
    }
    ide.write(port(base, REG_DEVICE), 1, 0x40);
    ide.write(
        port(base, REG_STATUS_COMMAND),
        1,
        CMD_READ_MULTIPLE_EXT as u32,
    );
    let mut data = Vec::new();
    for block_sectors in [2, 1] {
        assert_eq!(ide.take_irqs(), vec![(IRQ_PRIMARY, true)]);
        status(&mut ide, base);
        ide.take_irqs();
        for _ in 0..block_sectors * ATA_SECTOR_BYTES / 4 {
            data.extend_from_slice(&ide.read(base, 4).to_le_bytes());
        }
    }
    assert_eq!(
        data,
        expected(
            ATA_SECTOR_BYTES,
            0x10 * ATA_SECTOR_BYTES,
            3 * ATA_SECTOR_BYTES
        )
    );
}

#[test]
fn write_sectors_reach_the_disk_and_interrupt_after_each_block() {
    let mut ide = disk_and_cd();
    let base = PRIMARY_COMMAND_BASE;
    ide.write(port(base, REG_SECTOR_COUNT), 1, 2);
    ide.write(port(base, REG_LBA_LOW), 1, 3);
    ide.write(port(base, REG_LBA_MID), 1, 0);
    ide.write(port(base, REG_LBA_HIGH), 1, 0);
    ide.write(port(base, REG_DEVICE), 1, 0xe0);
    ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_WRITE_SECTORS as u32);
    // The first block is asked for without an interrupt.
    assert_eq!(ide.take_irqs(), vec![]);
    for block in 0..2u16 {
        assert_eq!(status(&mut ide, base) & STATUS_DRQ, STATUS_DRQ);
        for word in 0..(ATA_SECTOR_BYTES / 2) as u16 {
            ide.write(base, 2, (block << 12 | word) as u32);
        }
        assert_eq!(ide.take_irqs(), vec![(IRQ_PRIMARY, true)]);
        status(&mut ide, base);
        ide.take_irqs();
    }
    assert_eq!(status(&mut ide, base), STATUS_DRDY | STATUS_DSC);
    let mut written = vec![0; 2 * ATA_SECTOR_BYTES];
    ide.backend(false, 0)
        .unwrap()
        .read_at(3 * ATA_SECTOR_BYTES as u64, &mut written)
        .unwrap();
    assert_eq!(&written[..2], &[0, 0]);
    assert_eq!(
        &written[ATA_SECTOR_BYTES..ATA_SECTOR_BYTES + 4],
        &[0, 0x10, 1, 0x10]
    );
}

#[test]
fn a_read_past_the_end_aborts() {
    let mut ide = disk_and_cd();
    let base = PRIMARY_COMMAND_BASE;
    ide.write(port(base, REG_SECTOR_COUNT), 1, 2);
    ide.write(port(base, REG_LBA_LOW), 1, DISK_SECTORS as u32 - 1);
    ide.write(port(base, REG_DEVICE), 1, 0xe0);
    ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_READ_SECTORS as u32);
    assert_eq!(status(&mut ide, base), STATUS_DRDY | STATUS_ERR);
    assert_eq!(
        ide.read(port(base, REG_ERROR_FEATURES), 1) as u8,
        ERROR_ABRT
    );
}

#[test]
fn identify_device_on_a_cd_aborts_with_the_packet_signature() {
    let mut ide = disk_and_cd();
    let base = SECONDARY_COMMAND_BASE;
    ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_IDENTIFY as u32);
    assert_eq!(status(&mut ide, base) & STATUS_ERR, STATUS_ERR);
    assert_eq!(ide.read(port(base, REG_LBA_MID), 1), 0x14);
    assert_eq!(ide.read(port(base, REG_LBA_HIGH), 1), 0xeb);
    ide.write(
        port(base, REG_STATUS_COMMAND),
        1,
        CMD_IDENTIFY_PACKET as u32,
    );
    let data = read_bytes(&mut ide, base, 512);
    assert_eq!(u16::from_le_bytes([data[0], data[1]]), 0x85c0);
}

#[test]
fn a_packet_read_comes_in_blocks_of_the_byte_count_limit() {
    let mut ide = disk_and_cd();
    let base = SECONDARY_COMMAND_BASE;
    let mut packet = [0u8; PACKET_BYTES];
    packet[0] = SCSI_READ_10;
    packet[5] = 2; // LBA 2
    packet[8] = 3; // 3 sectors
    send_packet(&mut ide, base, CD_SECTOR_BYTES as u16 * 2, packet);
    let mut data = Vec::new();
    for block_bytes in [2 * CD_SECTOR_BYTES, CD_SECTOR_BYTES] {
        assert_eq!(ide.take_irqs(), vec![(IRQ_SECONDARY, true)]);
        assert_eq!(status(&mut ide, base) & STATUS_DRQ, STATUS_DRQ);
        ide.take_irqs();
        assert_eq!(
            ide.read(port(base, REG_SECTOR_COUNT), 1) as u8,
            REASON_TO_HOST
        );
        assert_eq!(byte_count(&mut ide, base), block_bytes);
        data.extend(read_bytes(&mut ide, base, block_bytes));
    }
    assert_eq!(
        data,
        expected(CD_SECTOR_BYTES, 2 * CD_SECTOR_BYTES, 3 * CD_SECTOR_BYTES)
    );
    // The status phase interrupts too.
    assert_eq!(ide.take_irqs(), vec![(IRQ_SECONDARY, true)]);
    assert_eq!(status(&mut ide, base), STATUS_DRDY | STATUS_DSC);
    assert_eq!(
        ide.read(port(base, REG_SECTOR_COUNT), 1) as u8,
        REASON_TO_HOST | REASON_COMMAND_OR_DATA
    );
}

#[test]
fn a_byte_count_limit_below_a_sector_splits_sectors() {
    let mut ide = disk_and_cd();
    let base = SECONDARY_COMMAND_BASE;
    let mut packet = [0u8; PACKET_BYTES];
    packet[0] = SCSI_READ_10;
    packet[8] = 1;
    send_packet(&mut ide, base, 1536, packet);
    let mut data = Vec::new();
    for block_bytes in [1536, 512] {
        status(&mut ide, base);
        assert_eq!(byte_count(&mut ide, base), block_bytes);
        data.extend(read_bytes(&mut ide, base, block_bytes));
    }
    assert_eq!(data, expected(CD_SECTOR_BYTES, 0, CD_SECTOR_BYTES));
    assert_eq!(status(&mut ide, base), STATUS_DRDY | STATUS_DSC);
}

#[test]
fn an_unknown_packet_command_is_a_check_condition_with_sense() {
    let mut ide = disk_and_cd();
    let base = SECONDARY_COMMAND_BASE;
    let mut packet = [0u8; PACKET_BYTES];
    packet[0] = 0xff;
    send_packet(&mut ide, base, 0xfffe, packet);
    assert_eq!(status(&mut ide, base), STATUS_DRDY | STATUS_ERR);
    assert_eq!(
        ide.read(port(base, REG_ERROR_FEATURES), 1) as u8,
        SENSE_ILLEGAL_REQUEST << 4 | ERROR_ABRT
    );
    let mut packet = [0u8; PACKET_BYTES];
    packet[0] = SCSI_REQUEST_SENSE;
    packet[4] = SENSE_DATA_BYTES as u8;
    send_packet(&mut ide, base, 0xfffe, packet);
    status(&mut ide, base);
    assert_eq!(byte_count(&mut ide, base), SENSE_DATA_BYTES);
    let sense = read_bytes(&mut ide, base, SENSE_DATA_BYTES);
    assert_eq!(
        (sense[0], sense[2], sense[12]),
        (
            SENSE_RESPONSE_CODE,
            SENSE_ILLEGAL_REQUEST,
            ASC_INVALID_OPCODE
        )
    );
}

#[test]
fn read_capacity_and_toc_describe_the_image() {
    let mut ide = disk_and_cd();
    let base = SECONDARY_COMMAND_BASE;
    let mut packet = [0u8; PACKET_BYTES];
    packet[0] = SCSI_READ_CAPACITY;
    send_packet(&mut ide, base, 0xfffe, packet);
    status(&mut ide, base);
    let capacity = read_bytes(&mut ide, base, 8);
    assert_eq!(capacity, [0, 0, 0, CD_SECTORS as u8 - 1, 0, 0, 8, 0]);

    let mut packet = [0u8; PACKET_BYTES];
    packet[0] = SCSI_READ_TOC;
    packet[8] = 0xff;
    send_packet(&mut ide, base, 0xfffe, packet);
    status(&mut ide, base);
    assert_eq!(byte_count(&mut ide, base), 20);
    let toc = read_bytes(&mut ide, base, 20);
    assert_eq!(&toc[..4], &[0, 18, 1, 1]);
    assert_eq!(
        &toc[12..20],
        &[
            0,
            TOC_ADR_CONTROL_DATA,
            TOC_LEAD_OUT_TRACK,
            0,
            0,
            0,
            0,
            CD_SECTORS as u8
        ]
    );
}

#[test]
fn soft_reset_restores_the_signature_and_nien_masks_the_line() {
    let mut ide = disk_and_cd();
    let base = PRIMARY_COMMAND_BASE;
    ide.write(PRIMARY_CONTROL, 1, CONTROL_NIEN as u32);
    ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_IDENTIFY as u32);
    assert_eq!(ide.take_irqs(), vec![]);
    ide.write(PRIMARY_CONTROL, 1, 0);
    assert_eq!(ide.take_irqs(), vec![(IRQ_PRIMARY, true)]);
    ide.write(PRIMARY_CONTROL, 1, CONTROL_SRST as u32);
    ide.write(PRIMARY_CONTROL, 1, 0);
    assert_eq!(ide.take_irqs(), vec![(IRQ_PRIMARY, false)]);
    assert_eq!(status(&mut ide, base), STATUS_DRDY | STATUS_DSC);
    assert_eq!(ide.read(base, 2), FLOATING_BUS, "the IDENTIFY data is gone");
}

#[test]
fn positions_put_the_first_disk_and_cd_on_the_masters() {
    let position = |channel, device| IdePosition { channel, device };
    assert_eq!(
        positions(1, 1),
        (vec![position(0, 0)], vec![position(1, 0)])
    );
    assert_eq!(
        positions(2, 1),
        (vec![position(0, 0), position(0, 1)], vec![position(1, 0)])
    );
    assert_eq!(
        positions(0, 2),
        (vec![], vec![position(1, 0), position(0, 0)])
    );
    assert_eq!(positions(5, 0).0.len(), 4);
}

#[test]
fn backends_and_into_disks_keep_the_given_order() {
    let ide = Ide::new(
        vec![Disk::memory(vec![1; 512]), Disk::memory(vec![2; 512])],
        vec![Disk::memory(vec![3; 2048])],
    );
    let (disks, cdroms) = ide.into_disks();
    let first = |mut disk: Disk| {
        let mut byte = [0];
        disk.backend.read_at(0, &mut byte).unwrap();
        byte[0]
    };
    assert_eq!(disks.into_iter().map(first).collect::<Vec<_>>(), vec![1, 2]);
    assert_eq!(cdroms.into_iter().map(first).collect::<Vec<_>>(), vec![3]);
}

#[test]
fn the_pci_function_keeps_its_timing_registers() {
    let mut config = PciConfig::new();
    let space = config.config();
    assert_eq!(&space[..4], &[0x86, 0x80, 0x10, 0x70]);
    assert_eq!((space[0x0b], space[0x0a], space[0x09]), (1, 1, 0));
    assert_eq!(&space[0x40..0x44], &[0, 0x80, 0, 0x80]);
    config.write(0x40, 4, 0xa307_a307);
    assert_eq!(&config.config()[0x40..0x44], &[0x07, 0xa3, 0x07, 0xa3]);
    config.write(0x00, 4, 0);
    assert_eq!(&config.config()[..2], &[0x86, 0x80]);
}

fn write_sector_bytes(ide: &mut Ide, base: u16, byte: u8) {
    for _ in 0..ATA_SECTOR_BYTES / 2 {
        ide.write(base, 2, u16::from_le_bytes([byte; 2]) as u32);
    }
}

#[test]
fn data_written_after_the_other_device_is_selected_reaches_no_disk() {
    const MASTER: u32 = 0xe0;
    const SLAVE: u32 = 0xf0;
    let base = PRIMARY_COMMAND_BASE;
    // One disk: the slave is absent. Three: the master and the slave of the primary channel
    // are both disks (`positions`).
    for disks in [1, 3] {
        let images = (0..disks).map(|_| patterned(DISK_SECTORS, ATA_SECTOR_BYTES));
        let mut ide = Ide::new(images.collect(), Vec::new());
        ide.write(port(base, REG_DEVICE), 1, MASTER);
        ide.write(port(base, REG_SECTOR_COUNT), 1, 1);
        ide.write(port(base, REG_LBA_LOW), 1, 3);
        ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_WRITE_SECTORS as u32);
        ide.write(port(base, REG_DEVICE), 1, SLAVE);
        write_sector_bytes(&mut ide, base, 0xee);
        assert_eq!(ide.read(base, 2), FLOATING_BUS);
        // The master still waits for its sector.
        ide.write(port(base, REG_DEVICE), 1, MASTER);
        assert_eq!(status(&mut ide, base) & STATUS_DRQ, STATUS_DRQ);
        write_sector_bytes(&mut ide, base, 0xdd);
        assert_eq!(status(&mut ide, base), STATUS_DRDY | STATUS_DSC);
        let offset = 3 * ATA_SECTOR_BYTES;
        for (index, mut disk) in ide.into_disks().0.into_iter().enumerate() {
            let mut sector = vec![0; ATA_SECTOR_BYTES];
            disk.backend.read_at(offset as u64, &mut sector).unwrap();
            let want = if index == 0 {
                vec![0xdd; ATA_SECTOR_BYTES]
            } else {
                expected(ATA_SECTOR_BYTES, offset, ATA_SECTOR_BYTES)
            };
            assert!(sector == want, "disk {index} of {disks}");
        }
    }
}

#[test]
fn a_packet_sent_to_an_absent_device_is_ignored() {
    let mut ide = disk_and_cd();
    let base = SECONDARY_COMMAND_BASE;
    ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_PACKET as u32);
    ide.write(port(base, REG_DEVICE), 1, 0xb0);
    for _ in 0..PACKET_BYTES / 2 {
        ide.write(base, 2, 0);
    }
    assert_eq!(ide.read(base, 2), FLOATING_BUS);
}

#[test]
fn every_device_has_a_serial_number_of_its_own() {
    /// IDENTIFY words 10-19.
    const SERIAL: core::ops::Range<usize> = 20..40;
    let image = |sector_bytes| patterned(8, sector_bytes);
    let mut ide = Ide::new(
        vec![image(ATA_SECTOR_BYTES), image(ATA_SECTOR_BYTES)],
        vec![image(CD_SECTOR_BYTES), image(CD_SECTOR_BYTES)],
    );
    let mut serials = Vec::new();
    for base in [PRIMARY_COMMAND_BASE, SECONDARY_COMMAND_BASE] {
        for device in [0xe0, 0xf0] {
            ide.write(port(base, REG_DEVICE), 1, device);
            ide.write(port(base, REG_STATUS_COMMAND), 1, CMD_IDENTIFY as u32);
            if status(&mut ide, base) & STATUS_DRQ == 0 {
                ide.write(
                    port(base, REG_STATUS_COMMAND),
                    1,
                    CMD_IDENTIFY_PACKET as u32,
                );
            }
            serials.push(read_bytes(&mut ide, base, ATA_SECTOR_BYTES)[SERIAL].to_vec());
        }
    }
    serials.sort();
    serials.dedup();
    assert_eq!(serials.len(), 4);
}
