use super::*;
use crate::dev::guestmem::test_mem;

const RAM_BYTES: usize = 1 << 20;
const COMMAND_LIST: u64 = 0x1000;
const RECEIVED_FIS: u64 = 0x2000;
const TABLES: u64 = 0x4000;
const TABLE_BYTES: u64 = 0x200;
const DATA: u64 = 0x1_0000;
const DISK_SECTORS: u64 = 128;
const CD_SECTORS: u64 = 4;
const DISK_PORT: usize = 0;
const CD_PORT: usize = 1;
const EMPTY_PORT: usize = 2;
/// A command FIS is five dwords.
const COMMAND_FIS_DWORDS: u32 = 5;

fn patterned(bytes: usize, seed: u8) -> Vec<u8> {
    (0..bytes)
        .map(|index| (index as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}

struct Rig {
    ram: Vec<u8>,
    ahci: Ahci,
}

impl Rig {
    fn new() -> Rig {
        let disk = Disk::memory(patterned(DISK_SECTORS as usize * ATA_SECTOR_BYTES, 1));
        let cd = Disk::memory(patterned(CD_SECTORS as usize * CD_SECTOR_BYTES, 7));
        Rig {
            ram: vec![0; RAM_BYTES],
            ahci: Ahci::new(vec![disk], vec![cd]),
        }
    }

    fn read(&self, offset: u64) -> u32 {
        self.ahci.mmio_read(offset)
    }

    fn write(&mut self, offset: u64, value: u32) {
        let mut mem = test_mem(&mut self.ram);
        self.ahci.mmio_write(offset, value, &mut mem);
    }

    fn port(index: usize, register: u64) -> u64 {
        PORT_REGISTERS + index as u64 * PORT_STRIDE + register
    }

    fn read_port(&self, index: usize, register: u64) -> u32 {
        self.read(Rig::port(index, register))
    }

    fn write_port(&mut self, index: usize, register: u64, value: u32) {
        self.write(Rig::port(index, register), value);
    }

    /// A port's lists in RAM, receiving FISes, started: what a driver does before its first
    /// command.
    fn start(&mut self, index: usize) {
        let offset = index as u64 * 0x100;
        self.write_port(index, PORT_CLB, (COMMAND_LIST + 4 * offset) as u32);
        self.write_port(index, PORT_FB, (RECEIVED_FIS + offset) as u32);
        self.write_port(index, PORT_CMD, CMD_FIS_RECEIVE);
        self.write_port(index, PORT_CMD, CMD_FIS_RECEIVE | CMD_START);
    }

    fn put(&mut self, at: u64, bytes: &[u8]) {
        self.ram[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
    }

    fn get(&self, at: u64, length: usize) -> &[u8] {
        &self.ram[at as usize..at as usize + length]
    }

    fn u32_at(&self, at: u64) -> u32 {
        u32::from_le_bytes(self.get(at, 4).try_into().unwrap())
    }

    /// Writes slot `slot`'s header and table: the command FIS, the packet if any, and a PRD per
    /// (address, bytes) in `prds`. Does not issue it.
    fn prepare(
        &mut self,
        index: usize,
        slot: usize,
        fis: [u8; 20],
        packet: Option<[u8; PACKET_BYTES]>,
        prds: &[(u64, u32)],
    ) {
        let list = COMMAND_LIST + 4 * index as u64 * 0x100;
        let table = TABLES + (index * COMMAND_SLOTS + slot) as u64 * TABLE_BYTES;
        let atapi = if packet.is_some() { HEADER_ATAPI } else { 0 };
        let header = COMMAND_FIS_DWORDS | atapi | (prds.len() as u32) << HEADER_PRDT_LENGTH_SHIFT;
        let at = list + slot as u64 * HEADER_BYTES;
        self.put(at, &header.to_le_bytes());
        self.put(at + HEADER_BYTE_COUNT, &0xdead_beefu32.to_le_bytes());
        self.put(at + HEADER_TABLE, &(table as u32).to_le_bytes());
        self.put(at + HEADER_TABLE + 4, &0u32.to_le_bytes());
        self.put(table, &fis);
        if let Some(packet) = packet {
            self.put(table + TABLE_ATAPI_COMMAND, &packet);
        }
        for (number, (address, bytes)) in prds.iter().enumerate() {
            let entry = table + TABLE_PRDT + number as u64 * PRD_BYTES;
            self.put(entry, &(*address as u32).to_le_bytes());
            self.put(entry + 4, &((address >> 32) as u32).to_le_bytes());
            self.put(entry + 12, &(bytes - 1).to_le_bytes());
        }
    }

    fn issue(&mut self, index: usize, slot: usize) {
        self.write_port(index, PORT_CI, 1 << slot);
    }

    fn byte_count(&self, index: usize, slot: usize) -> u32 {
        self.u32_at(
            COMMAND_LIST
                + 4 * index as u64 * 0x100
                + slot as u64 * HEADER_BYTES
                + HEADER_BYTE_COUNT,
        )
    }

    fn received(&self, index: usize, at: u64) -> &[u8] {
        self.get(RECEIVED_FIS + index as u64 * 0x100 + at, 20)
    }
}

fn command_fis(command: u8, lba: u64, count: u16) -> [u8; 20] {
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

fn control_fis(control: u8) -> [u8; 20] {
    let mut fis = [0u8; 20];
    fis[0] = FIS_REGISTER_HOST_TO_DEVICE;
    fis[15] = control;
    fis
}

fn packet(opcode: u8) -> [u8; PACKET_BYTES] {
    let mut packet = [0u8; PACKET_BYTES];
    packet[0] = opcode;
    packet
}

#[test]
fn the_hba_reports_six_ports_32_slots_and_64_bit_addressing_and_resets() {
    let mut rig = Rig::new();
    let capabilities = rig.read(REG_CAP);
    assert_eq!(capabilities & 0x1f, PORTS as u32 - 1);
    assert_eq!(capabilities >> 8 & 0x1f, COMMAND_SLOTS as u32 - 1);
    assert_ne!(capabilities & CAP_64_BIT, 0);
    assert_eq!(rig.read(REG_PI), 0x3f);
    assert_eq!(rig.read(REG_VS), VERSION);
    assert_eq!(rig.read(REG_GHC), GHC_AHCI_ENABLE);
    rig.write(REG_GHC, GHC_INTERRUPT_ENABLE);
    rig.start(DISK_PORT);
    rig.write(REG_GHC, GHC_RESET);
    assert_eq!(
        rig.read(REG_GHC),
        GHC_AHCI_ENABLE,
        "interrupts off, reset done"
    );
    assert_eq!(rig.read_port(DISK_PORT, PORT_CMD) & CMD_START, 0);
    assert_eq!(rig.read_port(DISK_PORT, PORT_CLB), 0);
}

#[test]
fn ports_report_their_devices_and_a_comreset_brings_the_signature_back() {
    let mut rig = Rig::new();
    assert_eq!(rig.read_port(DISK_PORT, PORT_SSTS), SSTS_PRESENT);
    assert_eq!(rig.read_port(DISK_PORT, PORT_SIG), SIGNATURE_DISK);
    assert_eq!(rig.read_port(CD_PORT, PORT_SIG), 0xeb14_0101);
    assert_eq!(rig.read_port(EMPTY_PORT, PORT_SSTS), 0);
    assert_eq!(rig.read_port(EMPTY_PORT, PORT_SIG), SIGNATURE_EMPTY);
    rig.start(CD_PORT);
    rig.write_port(CD_PORT, PORT_SCTL, SCTL_DETECTION_RESET);
    assert_eq!(rig.read_port(CD_PORT, PORT_SSTS), 0);
    rig.write_port(CD_PORT, PORT_SCTL, 0);
    assert_eq!(rig.read_port(CD_PORT, PORT_SSTS), SSTS_PRESENT);
    assert_eq!(
        rig.read_port(CD_PORT, PORT_TFD) & (STATUS_BUSY | STATUS_DRQ) as u32,
        0
    );
    let fis = rig.received(CD_PORT, RECEIVED_REGISTER);
    assert_eq!(
        (fis[0], fis[5], fis[6]),
        (FIS_REGISTER_DEVICE_TO_HOST, 0x14, 0xeb)
    );
    assert_ne!(rig.read_port(CD_PORT, PORT_IS) & INTERRUPT_REGISTER_FIS, 0);
}

#[test]
fn identify_lands_in_the_prds_and_ends_with_a_pio_setup_fis() {
    let mut rig = Rig::new();
    rig.start(DISK_PORT);
    rig.prepare(
        DISK_PORT,
        3,
        command_fis(CMD_IDENTIFY, 0, 0),
        None,
        &[(DATA, 256), (DATA + 0x1000, 256)],
    );
    rig.issue(DISK_PORT, 3);
    assert_eq!(rig.read_port(DISK_PORT, PORT_CI), 0);
    assert_eq!(rig.byte_count(DISK_PORT, 3), 512);
    let expected = identify_disk(DISK_SECTORS, MAX_MULTIPLE_SECTORS, 0, Link::Serial);
    assert_eq!(rig.get(DATA, 256), &expected[..256]);
    assert_eq!(rig.get(DATA + 0x1000, 256), &expected[256..]);
    let fis = rig.received(DISK_PORT, RECEIVED_PIO_SETUP);
    assert_eq!((fis[0], fis[15]), (FIS_PIO_SETUP, STATUS_DRDY | STATUS_DSC));
    assert_ne!(
        rig.read_port(DISK_PORT, PORT_IS) & INTERRUPT_PIO_SETUP_FIS,
        0
    );
    assert_eq!(
        rig.read_port(DISK_PORT, PORT_TFD) & 0xff,
        (STATUS_DRDY | STATUS_DSC) as u32
    );
}

#[test]
fn dma_writes_and_reads_scatter_over_several_prds() {
    let mut rig = Rig::new();
    rig.start(DISK_PORT);
    // 9 sectors over PRDs of 2 KiB, 1 KiB and 1.5 KiB, from sector 5.
    let payload = patterned(9 * ATA_SECTOR_BYTES, 99);
    let prds = [(DATA, 2048), (DATA + 0x4000, 1024), (DATA + 0x8000, 1536)];
    let mut offset = 0;
    for (address, bytes) in prds {
        rig.put(address, &payload[offset..offset + bytes as usize]);
        offset += bytes as usize;
    }
    rig.prepare(
        DISK_PORT,
        0,
        command_fis(CMD_WRITE_DMA_EXT, 5, 9),
        None,
        &prds,
    );
    rig.issue(DISK_PORT, 0);
    assert_eq!(rig.byte_count(DISK_PORT, 0), payload.len() as u32);
    let mut on_disk = vec![0; payload.len()];
    let drive = rig.ahci.ports[DISK_PORT].drive.as_mut().unwrap();
    drive
        .disk
        .disk()
        .backend
        .read_at(5 * ATA_SECTOR_BYTES as u64, &mut on_disk)
        .unwrap();
    assert_eq!(on_disk, payload);

    let back = [(DATA + 0x2_0000, 4096), (DATA + 0x3_0000, 512)];
    rig.prepare(
        DISK_PORT,
        1,
        command_fis(CMD_READ_DMA_EXT, 5, 9),
        None,
        &back,
    );
    rig.issue(DISK_PORT, 1);
    assert_eq!(rig.byte_count(DISK_PORT, 1), payload.len() as u32);
    assert_eq!(rig.get(DATA + 0x2_0000, 4096), &payload[..4096]);
    assert_eq!(rig.get(DATA + 0x3_0000, 512), &payload[4096..]);
    assert_eq!(
        rig.received(DISK_PORT, RECEIVED_REGISTER)[0],
        FIS_REGISTER_DEVICE_TO_HOST
    );
    assert_ne!(
        rig.read_port(DISK_PORT, PORT_IS) & INTERRUPT_REGISTER_FIS,
        0
    );
}

#[test]
fn turning_the_write_cache_off_is_refused_and_other_features_are_set() {
    const SET_TRANSFER_MODE: u8 = 0x03;
    for (feature, refused) in [
        (FEATURE_DISABLE_WRITE_CACHE, true),
        (SET_TRANSFER_MODE, false),
    ] {
        let mut rig = Rig::new();
        rig.start(DISK_PORT);
        let mut fis = command_fis(CMD_SET_FEATURES, 0, 0);
        fis[3] = feature;
        rig.prepare(DISK_PORT, 0, fis, None, &[]);
        rig.issue(DISK_PORT, 0);
        let status = rig.read_port(DISK_PORT, PORT_TFD);
        assert_eq!(status & STATUS_ERR as u32 != 0, refused);
    }
}

#[test]
fn a_read_past_the_disk_fails_and_halts_the_port_until_it_is_stopped() {
    let mut rig = Rig::new();
    rig.start(DISK_PORT);
    rig.prepare(
        DISK_PORT,
        0,
        command_fis(CMD_READ_DMA_EXT, DISK_SECTORS - 1, 2),
        None,
        &[(DATA, 1024)],
    );
    rig.issue(DISK_PORT, 0);
    assert_ne!(
        rig.read_port(DISK_PORT, PORT_IS) & INTERRUPT_TASK_FILE_ERROR,
        0
    );
    assert_eq!(
        rig.read_port(DISK_PORT, PORT_CI),
        1,
        "the failed command stays issued"
    );
    assert_ne!(rig.read_port(DISK_PORT, PORT_TFD) & STATUS_ERR as u32, 0);
    rig.prepare(
        DISK_PORT,
        1,
        command_fis(CMD_FLUSH_CACHE_EXT, 0, 0),
        None,
        &[],
    );
    rig.issue(DISK_PORT, 1);
    assert_eq!(
        rig.read_port(DISK_PORT, PORT_CI),
        0b11,
        "nothing runs on a halted port"
    );
    rig.write_port(DISK_PORT, PORT_CMD, CMD_FIS_RECEIVE);
    assert_eq!(
        rig.read_port(DISK_PORT, PORT_CI),
        0,
        "stopping drops the issued commands"
    );
    assert_eq!(rig.read_port(DISK_PORT, PORT_CMD) & CMD_LIST_RUNNING, 0);
    rig.write_port(DISK_PORT, PORT_CMD, CMD_FIS_RECEIVE | CMD_START);
    rig.issue(DISK_PORT, 1);
    assert_eq!(rig.read_port(DISK_PORT, PORT_CI), 0);
}

#[test]
fn atapi_packets_come_from_the_command_table() {
    let mut rig = Rig::new();
    rig.start(CD_PORT);
    let mut inquiry = packet(SCSI_INQUIRY);
    inquiry[4] = 36;
    rig.prepare(
        CD_PORT,
        0,
        command_fis(CMD_PACKET, 0, 0),
        Some(inquiry),
        &[(DATA, 256)],
    );
    rig.issue(CD_PORT, 0);
    assert_eq!(rig.byte_count(CD_PORT, 0), 36);
    assert_eq!(rig.get(DATA, 1)[0], 0x05, "a CD-ROM device");

    let mut read = packet(SCSI_READ_10);
    read[2..6].copy_from_slice(&1u32.to_be_bytes());
    read[7..9].copy_from_slice(&2u16.to_be_bytes());
    rig.prepare(
        CD_PORT,
        1,
        command_fis(CMD_PACKET, 0, 0),
        Some(read),
        &[(DATA + 0x1_0000, 4096)],
    );
    rig.issue(CD_PORT, 1);
    assert_eq!(rig.byte_count(CD_PORT, 1), 4096);
    let image = patterned(CD_SECTORS as usize * CD_SECTOR_BYTES, 7);
    assert_eq!(rig.get(DATA + 0x1_0000, 4096), &image[2048..6144]);
}

#[test]
fn a_check_condition_is_a_task_file_error_and_request_sense_explains_it() {
    let mut rig = Rig::new();
    rig.start(CD_PORT);
    rig.prepare(
        CD_PORT,
        0,
        command_fis(CMD_PACKET, 0, 0),
        Some(packet(0xff)),
        &[],
    );
    rig.issue(CD_PORT, 0);
    assert_ne!(
        rig.read_port(CD_PORT, PORT_IS) & INTERRUPT_TASK_FILE_ERROR,
        0
    );
    let task_file = rig.read_port(CD_PORT, PORT_TFD);
    assert_eq!(
        task_file >> 8 & 0xff,
        (SENSE_ILLEGAL_REQUEST << 4 | ERROR_ABRT) as u32
    );
    rig.write_port(CD_PORT, PORT_CMD, CMD_FIS_RECEIVE);
    rig.write_port(CD_PORT, PORT_IS, u32::MAX);
    rig.write_port(CD_PORT, PORT_CMD, CMD_FIS_RECEIVE | CMD_START);
    let mut sense = packet(SCSI_REQUEST_SENSE);
    sense[4] = SENSE_DATA_BYTES as u8;
    rig.prepare(
        CD_PORT,
        1,
        command_fis(CMD_PACKET, 0, 0),
        Some(sense),
        &[(DATA, 64)],
    );
    rig.issue(CD_PORT, 1);
    assert_eq!(rig.read_port(CD_PORT, PORT_CI), 0);
    assert_eq!(
        (rig.get(DATA, 13)[2], rig.get(DATA, 13)[12]),
        (SENSE_ILLEGAL_REQUEST, 0x20)
    );
}

#[test]
fn identify_device_on_the_cd_aborts_with_the_packet_signature() {
    let mut rig = Rig::new();
    rig.start(CD_PORT);
    rig.prepare(
        CD_PORT,
        0,
        command_fis(CMD_IDENTIFY, 0, 0),
        None,
        &[(DATA, 512)],
    );
    rig.issue(CD_PORT, 0);
    let fis = rig.received(CD_PORT, RECEIVED_REGISTER);
    assert_eq!((fis[5], fis[6]), (0x14, 0xeb));
    rig.write_port(CD_PORT, PORT_CMD, CMD_FIS_RECEIVE);
    rig.write_port(CD_PORT, PORT_CMD, CMD_FIS_RECEIVE | CMD_START);
    rig.prepare(
        CD_PORT,
        0,
        command_fis(CMD_IDENTIFY_PACKET, 0, 0),
        None,
        &[(DATA, 512)],
    );
    rig.issue(CD_PORT, 0);
    assert_eq!(rig.byte_count(CD_PORT, 0), 512);
    assert_eq!(
        rig.get(DATA, 2),
        &identify_packet_device(0, Link::Serial)[..2]
    );
}

#[test]
fn a_soft_reset_through_control_fises_returns_the_signature() {
    let mut rig = Rig::new();
    rig.start(DISK_PORT);
    rig.prepare(DISK_PORT, 0, control_fis(CONTROL_SOFT_RESET), None, &[]);
    rig.issue(DISK_PORT, 0);
    assert_eq!(rig.read_port(DISK_PORT, PORT_CI), 0);
    rig.write_port(DISK_PORT, PORT_IS, u32::MAX);
    rig.prepare(DISK_PORT, 1, control_fis(0), None, &[]);
    rig.issue(DISK_PORT, 1);
    assert_eq!(rig.read_port(DISK_PORT, PORT_CI), 0);
    let fis = rig.received(DISK_PORT, RECEIVED_REGISTER);
    assert_eq!(
        (fis[12], fis[4]),
        (1, 1),
        "the disk signature's count and LBA low"
    );
    assert_ne!(
        rig.read_port(DISK_PORT, PORT_IS) & INTERRUPT_REGISTER_FIS,
        0
    );
}

#[test]
fn intx_follows_the_enabled_port_interrupts_and_the_global_enable() {
    let mut rig = Rig::new();
    rig.start(DISK_PORT);
    rig.prepare(DISK_PORT, 0, command_fis(CMD_FLUSH_CACHE, 0, 0), None, &[]);
    rig.issue(DISK_PORT, 0);
    assert!(!rig.ahci.interrupt_asserted(), "PxIE and GHC.IE are off");
    rig.write_port(DISK_PORT, PORT_IE, INTERRUPT_REGISTER_FIS);
    assert!(!rig.ahci.interrupt_asserted());
    rig.write(REG_GHC, GHC_INTERRUPT_ENABLE);
    assert!(rig.ahci.interrupt_asserted());
    assert_eq!(rig.read(REG_IS), 1 << DISK_PORT);
    rig.write(REG_IS, 1 << DISK_PORT);
    assert!(rig.ahci.interrupt_asserted(), "PxIS still holds it");
    rig.write_port(DISK_PORT, PORT_IS, INTERRUPT_REGISTER_FIS);
    rig.write(REG_IS, 1 << DISK_PORT);
    assert!(!rig.ahci.interrupt_asserted());
}

#[test]
fn issued_commands_wait_for_the_port_to_start() {
    let mut rig = Rig::new();
    rig.write_port(DISK_PORT, PORT_CLB, COMMAND_LIST as u32);
    rig.write_port(DISK_PORT, PORT_FB, RECEIVED_FIS as u32);
    rig.prepare(DISK_PORT, 0, command_fis(CMD_FLUSH_CACHE, 0, 0), None, &[]);
    rig.issue(DISK_PORT, 0);
    assert_eq!(
        rig.read_port(DISK_PORT, PORT_CI),
        0,
        "PxCI ignores writes while stopped"
    );
}

fn worker_rig() -> (
    Rig,
    std::sync::mpsc::Sender<()>,
    std::sync::Arc<std::sync::Mutex<Vec<DiskOperation>>>,
) {
    let (disk, gate, log) = crate::dev::disk_port::tests::gated_disk(64 * ATA_SECTOR_BYTES);
    let mut rig = Rig {
        ram: vec![0; RAM_BYTES],
        ahci: Ahci::new(vec![disk], Vec::new()),
    };
    rig.ahci.set_disk_notifier(Some(std::sync::Arc::new(|| {})));
    rig.start(DISK_PORT);
    rig.write_port(DISK_PORT, PORT_IE, INTERRUPT_REGISTER_FIS);
    rig.write(REG_GHC, GHC_INTERRUPT_ENABLE);
    (rig, gate, log)
}

#[test]
#[cfg_attr(target_os = "wasi", ignore = "needs threads")]
fn a_flush_on_the_worker_keeps_the_port_busy_and_the_commands_behind_it_wait() {
    let (mut rig, gate, log) = worker_rig();
    rig.prepare(
        DISK_PORT,
        0,
        command_fis(CMD_FLUSH_CACHE_EXT, 0, 0),
        None,
        &[],
    );
    rig.prepare(
        DISK_PORT,
        1,
        command_fis(CMD_READ_DMA_EXT, 0, 1),
        None,
        &[(DATA, ATA_SECTOR_BYTES as u32)],
    );
    rig.issue(DISK_PORT, 0);
    rig.issue(DISK_PORT, 1);
    rig.ahci.complete_flushes(&mut test_mem(&mut rig.ram));
    assert_eq!(rig.read_port(DISK_PORT, PORT_CI), 0b11);
    assert_ne!(rig.read_port(DISK_PORT, PORT_TFD) & STATUS_BUSY as u32, 0);
    assert!(!rig.ahci.interrupt_asserted());
    assert!(log.lock().unwrap().is_empty());
    gate.send(()).unwrap();
    // Ending the worker waits for it, as the end of a run does.
    rig.ahci.set_disk_notifier(None);
    rig.ahci.complete_flushes(&mut test_mem(&mut rig.ram));
    assert_eq!(rig.read_port(DISK_PORT, PORT_CI), 0);
    assert_eq!(rig.read_port(DISK_PORT, PORT_TFD) & STATUS_BUSY as u32, 0);
    assert!(rig.ahci.interrupt_asserted());
    assert_eq!(
        *log.lock().unwrap(),
        [DiskOperation::Flush, DiskOperation::Read]
    );
}

#[test]
#[cfg_attr(target_os = "wasi", ignore = "needs threads")]
fn stopping_the_port_or_resetting_the_controller_forgets_a_flush_on_the_worker() {
    for reset in [false, true] {
        let (mut rig, gate, log) = worker_rig();
        rig.prepare(
            DISK_PORT,
            0,
            command_fis(CMD_FLUSH_CACHE_EXT, 0, 0),
            None,
            &[],
        );
        rig.issue(DISK_PORT, 0);
        gate.send(()).unwrap();
        if reset {
            rig.write(REG_GHC, GHC_RESET);
        } else {
            rig.write_port(DISK_PORT, PORT_CMD, CMD_FIS_RECEIVE);
        }
        assert_eq!(
            log.lock().unwrap().len(),
            1,
            "it ran before the write returned"
        );
        rig.ahci.complete_flushes(&mut test_mem(&mut rig.ram));
        assert_eq!(rig.read_port(DISK_PORT, PORT_IS), 0);
        assert_eq!(rig.read_port(DISK_PORT, PORT_CI), 0);
    }
}

/// More than one chunk each way through the kept transfer buffer, then a short read, which must
/// not see what the buffer held.
#[test]
fn a_transfer_longer_than_the_buffer_moves_whole_and_a_short_one_after_it_is_exact() {
    const SECTORS: usize = (2 * CHUNK_BYTES + CHUNK_BYTES / 2) / ATA_SECTOR_BYTES;
    const BYTES: usize = SECTORS * ATA_SECTOR_BYTES;
    const BACK: u64 = DATA + BYTES as u64 + 512;
    let mut rig = Rig {
        ram: vec![0; 2 * BYTES + (1 << 20)],
        ahci: Ahci::new(vec![Disk::memory(vec![0xee; BYTES + 512])], Vec::new()),
    };
    rig.start(DISK_PORT);
    // Not repeating at the chunk's size, so a chunk in the wrong place shows.
    let payload: Vec<u8> = (0..BYTES).map(|index| (index % 251) as u8).collect();
    rig.put(DATA, &payload);
    for (slot, command, address) in [(0, CMD_WRITE_DMA_EXT, DATA), (1, CMD_READ_DMA_EXT, BACK)] {
        rig.prepare(
            DISK_PORT,
            slot,
            command_fis(command, 0, SECTORS as u16),
            None,
            &[(address, BYTES as u32)],
        );
        rig.issue(DISK_PORT, slot);
        assert_eq!(rig.byte_count(DISK_PORT, slot), BYTES as u32);
    }
    assert!(rig.get(BACK, BYTES) == payload);
    rig.prepare(
        DISK_PORT,
        2,
        command_fis(CMD_READ_DMA_EXT, SECTORS as u64, 1),
        None,
        &[(BACK, ATA_SECTOR_BYTES as u32)],
    );
    rig.issue(DISK_PORT, 2);
    assert_eq!(rig.get(BACK, 512), [0xee; 512]);
    assert_eq!(rig.get(BACK + 512, 16), &payload[512..528]);
}

#[test]
fn every_device_has_a_serial_number_of_its_own() {
    /// IDENTIFY words 10-19.
    const SERIAL: core::ops::Range<usize> = 20..40;
    let image = || Disk::memory(vec![0; 16 * CD_SECTOR_BYTES]);
    let mut rig = Rig::new();
    rig.ahci = Ahci::new(vec![image(), image()], vec![image(), image()]);
    let mut serials = Vec::new();
    for port in 0..4 {
        let command = if port < 2 {
            CMD_IDENTIFY
        } else {
            CMD_IDENTIFY_PACKET
        };
        rig.start(port);
        rig.prepare(port, 0, command_fis(command, 0, 0), None, &[(DATA, 512)]);
        rig.issue(port, 0);
        serials.push(rig.get(DATA, 512)[SERIAL].to_vec());
    }
    serials.sort();
    serials.dedup();
    assert_eq!(serials.len(), 4);
}

#[test]
fn a_prd_that_shrinks_under_its_transfer_takes_no_more_data() {
    const PRDT: usize = 0x100;
    let mut ram = vec![0u8; 0x4000];
    let put_prd = |ram: &mut [u8], index: usize, address: u64, bytes: u32| {
        let at = PRDT + index * PRD_BYTES as usize;
        ram[at..at + 8].copy_from_slice(&address.to_le_bytes());
        ram[at + 12..at + 16].copy_from_slice(&(bytes - 1).to_le_bytes());
    };
    put_prd(&mut ram, 0, 0x1000, 1024);
    put_prd(&mut ram, 1, 0x2000, 512);
    let mut transfer = Transfer::new(Prdt {
        base: PRDT as u64,
        entries: 2,
    });
    assert_eq!(transfer.scatter(&[1; 512], &mut test_mem(&mut ram)), 512);
    put_prd(&mut ram, 0, 0x1000, 100);
    assert_eq!(transfer.scatter(&[2; 512], &mut test_mem(&mut ram)), 512);
    assert_eq!(ram[0x1200..0x1400], [0; 512], "past the entry's end");
    assert_eq!(ram[0x2000..0x2200], [2; 512]);
}
