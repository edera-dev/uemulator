use super::*;

const CD_CAPACITY: u64 = 1000;
/// A 4.7 GB single-layer DVD's worth of sectors.
const DVD_CAPACITY: u64 = 2_295_104;

fn packet(opcode: u8) -> [u8; PACKET_BYTES] {
    let mut packet = [0u8; PACKET_BYTES];
    packet[0] = opcode;
    packet
}

fn word(data: &[u8], index: usize) -> u16 {
    u16::from_le_bytes([data[2 * index], data[2 * index + 1]])
}

#[test]
fn reads_are_checked_against_the_disc() {
    let mut read = packet(SCSI_READ_10);
    read[2..6].copy_from_slice(&(CD_CAPACITY as u32 - 1).to_be_bytes());
    read[7..9].copy_from_slice(&1u16.to_be_bytes());
    assert_eq!(
        packet_command(&read, CD_CAPACITY, (0, 0)),
        PacketOutcome::Read {
            lba: CD_CAPACITY - 1,
            sectors: 1
        }
    );
    read[7..9].copy_from_slice(&2u16.to_be_bytes());
    assert_eq!(
        packet_command(&read, CD_CAPACITY, (0, 0)),
        PacketOutcome::Check {
            key: SENSE_ILLEGAL_REQUEST,
            additional: ASC_LBA_OUT_OF_RANGE
        }
    );
    read[7..9].copy_from_slice(&0u16.to_be_bytes());
    assert_eq!(
        packet_command(&read, CD_CAPACITY, (0, 0)),
        PacketOutcome::Done
    );
}

#[test]
fn request_sense_returns_what_the_last_command_left() {
    let mut sense = packet(SCSI_REQUEST_SENSE);
    sense[4] = SENSE_DATA_BYTES as u8;
    let PacketOutcome::Reply { data, allocation } = packet_command(
        &sense,
        CD_CAPACITY,
        (SENSE_ILLEGAL_REQUEST, ASC_INVALID_FIELD),
    ) else {
        panic!("REQUEST SENSE replies");
    };
    assert_eq!(allocation, SENSE_DATA_BYTES);
    assert_eq!(
        (data[2], data[12]),
        (SENSE_ILLEGAL_REQUEST, ASC_INVALID_FIELD)
    );
}

#[test]
fn a_disc_past_a_cds_size_is_a_dvd_in_its_profile_and_structures() {
    let mut configuration = packet(SCSI_GET_CONFIGURATION);
    configuration[7..9].copy_from_slice(&u16::MAX.to_be_bytes());
    let current = |capacity: u64| match packet_command(&configuration, capacity, (0, 0)) {
        PacketOutcome::Reply { data, .. } => u16::from_be_bytes([data[6], data[7]]),
        outcome => panic!("GET CONFIGURATION gave {outcome:?}"),
    };
    assert_eq!(current(CD_CAPACITY), MMC_PROFILE_CD_ROM);
    assert_eq!(current(DVD_CAPACITY), MMC_PROFILE_DVD_ROM);

    let mut structure = packet(SCSI_READ_DVD_STRUCTURE);
    structure[7] = DVD_FORMAT_PHYSICAL;
    structure[8..10].copy_from_slice(&u16::MAX.to_be_bytes());
    assert_eq!(
        packet_command(&structure, CD_CAPACITY, (0, 0)),
        PacketOutcome::Check {
            key: SENSE_ILLEGAL_REQUEST,
            additional: ASC_INCOMPATIBLE_FORMAT
        }
    );
    let PacketOutcome::Reply { data, .. } = packet_command(&structure, DVD_CAPACITY, (0, 0)) else {
        panic!("a DVD has a physical format structure");
    };
    assert_eq!(data.len(), DVD_STRUCTURE_HEADER_BYTES + DVD_STRUCTURE_BYTES);
    assert_eq!(
        u16::from_be_bytes([data[0], data[1]]) as usize,
        data.len() - 2
    );
    let end = u32::from_be_bytes(data[12..16].try_into().unwrap());
    assert_eq!(end, DVD_FIRST_DATA_SECTOR + DVD_CAPACITY as u32 - 1);
}

#[test]
fn identify_offers_dma_and_a_sata_link_only_on_a_serial_link() {
    const DMA_SUPPORTED: u16 = 1 << 8;
    const NCQ: u16 = 1 << 8;
    let parallel = identify_disk(1 << 20, MAX_MULTIPLE_SECTORS, 0, Link::Parallel);
    let serial = identify_disk(1 << 20, MAX_MULTIPLE_SECTORS, 0, Link::Serial);
    assert_eq!(word(&parallel, 49) & DMA_SUPPORTED, 0);
    assert_eq!(word(&parallel, 76), 0);
    assert_ne!(word(&serial, 49) & DMA_SUPPORTED, 0);
    assert_eq!(word(&serial, 76) & NCQ, 0, "no NCQ, so no FPDMA commands");
    assert_ne!(word(&serial, 76), 0);
    assert_eq!(
        word(&serial, 100) as u64 | (word(&serial, 101) as u64) << 16,
        1 << 20
    );
    let packet_device = identify_packet_device(0, Link::Serial);
    assert_ne!(word(&packet_device, 49) & DMA_SUPPORTED, 0);
}
