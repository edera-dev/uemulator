use super::*;
use crate::dev::guestmem::test_mem;
use crate::disk::BlockBackend;

const RAM_BYTES: usize = 1 << 20;
const ADMIN_SQ: u64 = 0x1_0000;
const ADMIN_CQ: u64 = 0x1_1000;
const IO_SQ: u64 = 0x1_2000;
const IO_CQ: u64 = 0x1_3000;
const DATA: u64 = 0x2_0000;
const PRP_LIST: u64 = 0x4_0000;
const ADMIN_ENTRIES: u16 = 64;
const IO_ENTRIES: u16 = 8;
const DISK_BLOCKS: u64 = 256;
const IO_QUEUE: usize = 1;

/// A driver's view: where each queue's next submission goes and which completion comes next.
struct Rig {
    ram: Vec<u8>,
    nvme: Nvme,
    submission_tail: [u16; 2],
    completion_head: [u16; 2],
    phase: [bool; 2],
    next_command_id: u16,
}

struct Completion {
    result: u32,
    status: Status,
    command_id: u16,
}

#[derive(Default)]
struct Command {
    opcode: u8,
    namespace: u32,
    prp1: u64,
    prp2: u64,
    cdw: [u32; 6],
}

impl Rig {
    fn new() -> Rig {
        Rig::with_disk(Disk::memory(vec![0; (DISK_BLOCKS * LBA_BYTES) as usize]))
    }

    fn with_disk(disk: Disk) -> Rig {
        Rig {
            ram: vec![0; RAM_BYTES],
            nvme: Nvme::new(disk, 7),
            submission_tail: [0; 2],
            completion_head: [0; 2],
            phase: [true; 2],
            next_command_id: 1,
        }
    }

    fn read(&self, offset: u64, size: u8) -> u64 {
        self.nvme.mmio_read(offset, size)
    }

    fn write(&mut self, offset: u64, size: u8, value: u64) {
        let mut mem = test_mem(&mut self.ram);
        self.nvme.mmio_write(offset, size, value, &mut mem);
    }

    fn enabled() -> Rig {
        let mut rig = Rig::new();
        rig.enable();
        rig
    }

    fn enable(&mut self) {
        let sizes = (ADMIN_ENTRIES as u64 - 1) | (ADMIN_ENTRIES as u64 - 1) << 16;
        self.write(REG_AQA, 4, sizes);
        self.write(REG_ASQ, 8, ADMIN_SQ);
        self.write(REG_ACQ, 8, ADMIN_CQ);
        self.write(REG_CC, 4, CC_ENABLE as u64 | 6 << 16 | 4 << 20);
    }

    fn complete_disk_jobs(&mut self) {
        let mut mem = test_mem(&mut self.ram);
        self.nvme.complete_disk_jobs(&mut mem);
    }

    fn with_io_queues() -> Rig {
        Rig::with_io_queues_on(Disk::memory(vec![0; (DISK_BLOCKS * LBA_BYTES) as usize]))
    }

    fn with_io_queues_on(disk: Disk) -> Rig {
        let mut rig = Rig::with_disk(disk);
        rig.enable();
        let size = (IO_ENTRIES as u32 - 1) << 16;
        let created = rig.admin(Command {
            opcode: ADMIN_CREATE_CQ,
            prp1: IO_CQ,
            cdw: [
                IO_QUEUE as u32 | size,
                CREATE_CONTIGUOUS | CREATE_CQ_INTERRUPTS | 1 << 16,
                0,
                0,
                0,
                0,
            ],
            ..Command::default()
        });
        assert_eq!(created.status, Status::SUCCESS);
        let created = rig.admin(Command {
            opcode: ADMIN_CREATE_SQ,
            prp1: IO_SQ,
            cdw: [
                IO_QUEUE as u32 | size,
                CREATE_CONTIGUOUS | (IO_QUEUE as u32) << 16,
                0,
                0,
                0,
                0,
            ],
            ..Command::default()
        });
        assert_eq!(created.status, Status::SUCCESS);
        rig
    }

    fn queue_layout(queue: usize) -> (u64, u64, u16) {
        match queue {
            ADMIN_QUEUE => (ADMIN_SQ, ADMIN_CQ, ADMIN_ENTRIES),
            _ => (IO_SQ, IO_CQ, IO_ENTRIES),
        }
    }

    /// Puts the command at the queue's tail and rings its doorbell, without looking for the
    /// completion.
    fn submit(&mut self, queue: usize, command: &Command) -> u16 {
        let (submission, _, entries) = Rig::queue_layout(queue);
        let command_id = self.next_command_id;
        self.next_command_id += 1;
        let mut entry = [0u8; 64];
        let cdw0 = command.opcode as u32 | (command_id as u32) << CDW0_COMMAND_ID_SHIFT;
        entry[0..4].copy_from_slice(&cdw0.to_le_bytes());
        entry[SQE_NSID..SQE_NSID + 4].copy_from_slice(&command.namespace.to_le_bytes());
        entry[SQE_PRP1..SQE_PRP1 + 8].copy_from_slice(&command.prp1.to_le_bytes());
        entry[SQE_PRP2..SQE_PRP2 + 8].copy_from_slice(&command.prp2.to_le_bytes());
        for (index, value) in command.cdw.iter().enumerate() {
            let at = SQE_CDW10 + 4 * index;
            entry[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        let at = (submission + self.submission_tail[queue] as u64 * SQ_ENTRY_BYTES) as usize;
        self.ram[at..at + 64].copy_from_slice(&entry);
        self.submission_tail[queue] = (self.submission_tail[queue] + 1) % entries;
        let tail = self.submission_tail[queue] as u64;
        self.write(DOORBELLS + 2 * queue as u64 * DOORBELL_STRIDE, 4, tail);
        command_id
    }

    /// The next completion on the queue's completion queue, if its phase says it is new.
    fn completion(&mut self, queue: usize) -> Option<Completion> {
        let (_, completion, entries) = Rig::queue_layout(queue);
        let at = (completion + self.completion_head[queue] as u64 * CQ_ENTRY_BYTES) as usize;
        let last = u32::from_le_bytes(self.ram[at + 12..at + 16].try_into().unwrap());
        if (last & CQE_PHASE != 0) != self.phase[queue] {
            return None;
        }
        let result = u32::from_le_bytes(self.ram[at..at + 4].try_into().unwrap());
        self.completion_head[queue] = (self.completion_head[queue] + 1) % entries;
        if self.completion_head[queue] == 0 {
            self.phase[queue] = !self.phase[queue];
        }
        Some(Completion {
            result,
            status: Status((last >> CQE_STATUS_SHIFT) as u16),
            command_id: last as u16,
        })
    }

    fn consume(&mut self, queue: usize) {
        let head = self.completion_head[queue] as u64;
        self.write(
            DOORBELLS + (2 * queue as u64 + 1) * DOORBELL_STRIDE,
            4,
            head,
        );
    }

    fn run(&mut self, queue: usize, command: Command) -> Completion {
        let command_id = self.submit(queue, &command);
        let completion = self.completion(queue).expect("the command completed");
        assert_eq!(completion.command_id, command_id);
        self.consume(queue);
        completion
    }

    fn admin(&mut self, command: Command) -> Completion {
        self.run(ADMIN_QUEUE, command)
    }

    fn io(&mut self, opcode: u8, first: u64, blocks: u32, prp1: u64, prp2: u64) -> Status {
        self.run(
            IO_QUEUE,
            Command {
                opcode,
                namespace: NAMESPACE_ID,
                prp1,
                prp2,
                cdw: [first as u32, (first >> 32) as u32, blocks - 1, 0, 0, 0],
            },
        )
        .status
    }

    fn bytes(&self, at: u64, length: usize) -> &[u8] {
        &self.ram[at as usize..at as usize + length]
    }
}

#[test]
fn enabling_with_page_aligned_admin_queues_sets_ready_and_a_reset_clears_it() {
    let mut rig = Rig::new();
    assert_eq!(rig.read(REG_VS, 4), VERSION as u64);
    let capabilities = rig.read(REG_CAP, 8);
    assert_eq!(capabilities & 0xffff, MAX_QUEUE_ENTRIES as u64 - 1);
    assert_ne!(capabilities & CAP_NVM_COMMAND_SET, 0);
    assert_eq!(rig.read(REG_CAP + 4, 4), capabilities >> 32);
    rig.enable();
    assert_eq!(rig.read(REG_CSTS, 4), CSTS_READY as u64);
    rig.write(REG_CC, 4, 0);
    assert_eq!(rig.read(REG_CSTS, 4), 0);
    assert!(rig.nvme.submission_queues.iter().all(Option::is_none));

    let mut unaligned = Rig::new();
    unaligned.write(REG_ASQ, 8, ADMIN_SQ + 8);
    unaligned.write(REG_ACQ, 8, ADMIN_CQ);
    unaligned.write(REG_CC, 4, CC_ENABLE as u64);
    assert_eq!(unaligned.read(REG_CSTS, 4), CSTS_FATAL as u64);
}

#[test]
fn identify_reports_the_controller_and_a_namespace_of_the_disks_size() {
    let mut rig = Rig::enabled();
    let controller = rig.admin(Command {
        opcode: ADMIN_IDENTIFY,
        prp1: DATA,
        cdw: [IDENTIFY_CONTROLLER, 0, 0, 0, 0, 0],
        ..Command::default()
    });
    assert_eq!(controller.status, Status::SUCCESS);
    let data = rig.bytes(DATA, 4096).to_vec();
    assert_eq!(&data[24..43], b"uemulator NVMe disk");
    assert_eq!(&data[4..16], b"UEMU00000007");
    assert_eq!(
        u32::from_le_bytes(data[80..84].try_into().unwrap()),
        VERSION
    );
    assert_eq!(u32::from_le_bytes(data[516..520].try_into().unwrap()), 1);
    assert_eq!(data[512], 0x66);

    rig.admin(Command {
        opcode: ADMIN_IDENTIFY,
        namespace: NAMESPACE_ID,
        prp1: DATA,
        cdw: [IDENTIFY_NAMESPACE, 0, 0, 0, 0, 0],
        ..Command::default()
    });
    let data = rig.bytes(DATA, 4096).to_vec();
    assert_eq!(
        u64::from_le_bytes(data[0..8].try_into().unwrap()),
        DISK_BLOCKS
    );
    assert_eq!(data[128 + 2], LBA_BYTES_SHIFT as u8, "LBADS of format 0");

    let missing = rig.admin(Command {
        opcode: ADMIN_IDENTIFY,
        namespace: 2,
        prp1: DATA,
        cdw: [IDENTIFY_NAMESPACE, 0, 0, 0, 0, 0],
        ..Command::default()
    });
    assert_eq!(missing.status, Status::INVALID_NAMESPACE);
    rig.admin(Command {
        opcode: ADMIN_IDENTIFY,
        prp1: DATA,
        cdw: [IDENTIFY_ACTIVE_NAMESPACES, 0, 0, 0, 0, 0],
        ..Command::default()
    });
    assert_eq!(rig.bytes(DATA, 8), &[1, 0, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn a_write_then_a_read_through_a_prp_list_round_trips_the_disk() {
    let mut rig = Rig::with_io_queues();
    // 16 KiB from an offset into the first page: PRP1's partial page, then a list of four.
    const BLOCKS: u32 = 32;
    let bytes = BLOCKS as usize * LBA_BYTES as usize;
    let start = DATA + 0x200;
    let pages = [0x5_0000u64, 0x6_0000, 0x7_0000, 0x8_0000];
    for (index, page) in pages.iter().enumerate() {
        let at = (PRP_LIST + 8 * index as u64) as usize;
        rig.ram[at..at + 8].copy_from_slice(&page.to_le_bytes());
    }
    let pattern: Vec<u8> = (0..bytes).map(|index| (index * 7 + 3) as u8).collect();
    let first_bytes = 4096 - 0x200;
    rig.ram[start as usize..start as usize + first_bytes].copy_from_slice(&pattern[..first_bytes]);
    let mut done_bytes = first_bytes;
    for page in pages {
        let length = (bytes - done_bytes).min(4096);
        rig.ram[page as usize..page as usize + length]
            .copy_from_slice(&pattern[done_bytes..done_bytes + length]);
        done_bytes += length;
    }
    assert_eq!(
        rig.io(IO_WRITE, 10, BLOCKS, start, PRP_LIST),
        Status::SUCCESS
    );
    let mut on_disk = vec![0; bytes];
    rig.nvme
        .disk
        .disk()
        .backend
        .read_at(10 * LBA_BYTES, &mut on_disk)
        .unwrap();
    assert_eq!(on_disk, pattern);

    for page in pages {
        rig.ram[page as usize..page as usize + 4096].fill(0);
    }
    rig.ram[start as usize..start as usize + first_bytes].fill(0);
    assert_eq!(
        rig.io(IO_READ, 10, BLOCKS, start, PRP_LIST),
        Status::SUCCESS
    );
    assert_eq!(rig.bytes(start, first_bytes), &pattern[..first_bytes]);
    assert_eq!(rig.bytes(pages[3], 0x200), &pattern[bytes - 0x200..]);
}

#[test]
fn two_pages_use_prp2_directly_and_a_misaligned_prp2_is_refused() {
    let mut rig = Rig::with_io_queues();
    rig.nvme
        .disk
        .disk()
        .backend
        .write_at(0, &[0xab; 8192])
        .unwrap();
    assert_eq!(rig.io(IO_READ, 0, 16, DATA, DATA + 0x3000), Status::SUCCESS);
    assert!(
        rig.bytes(DATA + 0x3000, 4096)
            .iter()
            .all(|&byte| byte == 0xab)
    );
    assert_eq!(
        rig.io(IO_READ, 0, 16, DATA, DATA + 0x3008),
        Status::PRP_OFFSET_INVALID
    );
}

#[test]
fn bad_io_commands_fail_with_their_statuses() {
    let mut rig = Rig::with_io_queues();
    assert_eq!(
        rig.io(IO_READ, DISK_BLOCKS - 1, 2, DATA, 0),
        Status::LBA_OUT_OF_RANGE
    );
    assert_eq!(rig.io(0x7f, 0, 1, DATA, 0), Status::INVALID_OPCODE);
    let wrong_namespace = rig.run(
        IO_QUEUE,
        Command {
            opcode: IO_READ,
            namespace: 2,
            prp1: DATA,
            ..Command::default()
        },
    );
    assert_eq!(wrong_namespace.status, Status::INVALID_NAMESPACE);
    assert_eq!(rig.io(IO_FLUSH, 0, 1, 0, 0), Status::SUCCESS);
    assert_eq!(rig.io(IO_FLUSH, u64::MAX, 1, 0, 0), Status::SUCCESS);
    assert_eq!(
        rig.io(IO_DATASET_MANAGEMENT, 0, 1, DATA, 0),
        Status::SUCCESS
    );
}

#[test]
fn write_zeroes_clears_the_blocks() {
    let mut rig = Rig::with_io_queues();
    rig.nvme
        .disk
        .disk()
        .backend
        .write_at(0, &[0xff; 2048])
        .unwrap();
    assert_eq!(rig.io(IO_WRITE_ZEROES, 1, 2, 0, 0), Status::SUCCESS);
    let mut back = [0u8; 2048];
    rig.nvme.disk.disk().backend.read_at(0, &mut back).unwrap();
    assert!(back[..512].iter().all(|&byte| byte == 0xff));
    assert!(back[512..1536].iter().all(|&byte| byte == 0));
    assert!(back[1536..].iter().all(|&byte| byte == 0xff));
}

struct ReadOnly(Vec<u8>);

impl BlockBackend for ReadOnly {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> crate::disk::io::Result<()> {
        buf.copy_from_slice(&self.0[offset as usize..offset as usize + buf.len()]);
        Ok(())
    }
    fn write_at(&mut self, _: u64, _: &[u8]) -> crate::disk::io::Result<()> {
        panic!("a read-only disk is never written");
    }
    fn flush(&mut self) -> crate::disk::io::Result<()> {
        Ok(())
    }
    fn read_only(&self) -> bool {
        true
    }
}

#[test]
fn a_read_only_disk_refuses_writes_as_write_protected() {
    let mut rig = Rig::with_disk(Disk::from_backend(ReadOnly(vec![0; 4096])));
    rig.enable();
    let size = (IO_ENTRIES as u32 - 1) << 16;
    rig.admin(Command {
        opcode: ADMIN_CREATE_CQ,
        prp1: IO_CQ,
        cdw: [1 | size, CREATE_CONTIGUOUS, 0, 0, 0, 0],
        ..Command::default()
    });
    rig.admin(Command {
        opcode: ADMIN_CREATE_SQ,
        prp1: IO_SQ,
        cdw: [1 | size, CREATE_CONTIGUOUS | 1 << 16, 0, 0, 0, 0],
        ..Command::default()
    });
    assert_eq!(
        rig.io(IO_WRITE, 0, 1, DATA, 0),
        Status::NAMESPACE_WRITE_PROTECTED
    );
    assert_eq!(rig.io(IO_READ, 0, 1, DATA, 0), Status::SUCCESS);
}

#[test]
fn queue_management_checks_ids_sizes_vectors_and_references() {
    let mut rig = Rig::enabled();
    let create_sq = |id: u32, completion: u32| Command {
        opcode: ADMIN_CREATE_SQ,
        prp1: IO_SQ,
        cdw: [
            id | 7 << 16,
            CREATE_CONTIGUOUS | completion << 16,
            0,
            0,
            0,
            0,
        ],
        ..Command::default()
    };
    let create_cq = |id: u32, entries: u32, vector: u32| Command {
        opcode: ADMIN_CREATE_CQ,
        prp1: IO_CQ,
        cdw: [
            id | (entries - 1) << 16,
            CREATE_CONTIGUOUS | vector << 16,
            0,
            0,
            0,
            0,
        ],
        ..Command::default()
    };
    assert_eq!(
        rig.admin(create_sq(1, 1)).status,
        Status::COMPLETION_QUEUE_INVALID
    );
    assert_eq!(
        rig.admin(create_cq(0, 8, 0)).status,
        Status::INVALID_QUEUE_ID
    );
    assert_eq!(
        rig.admin(create_cq(1, 1, 0)).status,
        Status::INVALID_QUEUE_SIZE
    );
    assert_eq!(
        rig.admin(create_cq(1, MAX_QUEUE_ENTRIES + 1, 0)).status,
        Status::INVALID_QUEUE_SIZE
    );
    assert_eq!(
        rig.admin(create_cq(1, 8, MSIX_VECTORS as u32)).status,
        Status::INVALID_INTERRUPT_VECTOR
    );
    assert_eq!(rig.admin(create_cq(1, 8, 1)).status, Status::SUCCESS);
    assert_eq!(
        rig.admin(create_cq(1, 8, 1)).status,
        Status::INVALID_QUEUE_ID
    );
    assert_eq!(rig.admin(create_sq(1, 1)).status, Status::SUCCESS);
    let delete = |opcode: u8, id: u32| Command {
        opcode,
        cdw: [id, 0, 0, 0, 0, 0],
        ..Command::default()
    };
    assert_eq!(
        rig.admin(delete(ADMIN_DELETE_CQ, 1)).status,
        Status::INVALID_QUEUE_DELETION
    );
    assert_eq!(
        rig.admin(delete(ADMIN_DELETE_SQ, 1)).status,
        Status::SUCCESS
    );
    assert_eq!(
        rig.admin(delete(ADMIN_DELETE_CQ, 1)).status,
        Status::SUCCESS
    );
    assert_eq!(
        rig.admin(delete(ADMIN_DELETE_SQ, 1)).status,
        Status::INVALID_QUEUE_ID
    );
}

#[test]
fn features_store_what_is_set_and_grant_at_most_the_queues_there_are() {
    let mut rig = Rig::enabled();
    let set = |feature: u32, value: u32| Command {
        opcode: ADMIN_SET_FEATURES,
        cdw: [feature, value, 0, 0, 0, 0],
        ..Command::default()
    };
    let get = |feature: u32, select: u32| Command {
        opcode: ADMIN_GET_FEATURES,
        cdw: [feature | select << FEATURE_SELECT_SHIFT, 0, 0, 0, 0, 0],
        ..Command::default()
    };
    let granted = rig.admin(set(FEATURE_NUMBER_OF_QUEUES, 63 | 63 << 16));
    let most = MAX_IO_QUEUES as u32 - 1;
    assert_eq!(granted.result, most | most << 16);
    assert_eq!(
        rig.admin(set(FEATURE_NUMBER_OF_QUEUES, 1 | 2 << 16)).result,
        1 | 2 << 16
    );
    assert_eq!(
        rig.admin(get(FEATURE_NUMBER_OF_QUEUES, 0)).result,
        1 | 2 << 16
    );
    rig.admin(set(FEATURE_VOLATILE_WRITE_CACHE, 0));
    assert_eq!(rig.admin(get(FEATURE_VOLATILE_WRITE_CACHE, 0)).result, 0);
    assert_eq!(
        rig.admin(get(FEATURE_VOLATILE_WRITE_CACHE, FEATURE_SELECT_DEFAULT))
            .result,
        1
    );
    assert_eq!(
        rig.admin(get(FEATURE_ARBITRATION, FEATURE_SELECT_CAPABILITIES))
            .result,
        FEATURE_CHANGEABLE
    );
    assert_eq!(rig.admin(set(0x7e, 0)).status, Status::INVALID_FIELD);
    assert_eq!(
        rig.admin(set(FEATURE_ARBITRATION | FEATURE_SAVE, 0)).status,
        Status::FEATURE_NOT_SAVEABLE
    );
}

#[test]
fn log_pages_cover_health_errors_and_firmware_and_refuse_others() {
    let mut rig = Rig::enabled();
    let log = |page: u32, dwords: u32| Command {
        opcode: ADMIN_GET_LOG_PAGE,
        prp1: DATA,
        cdw: [page | (dwords - 1) << 16, 0, 0, 0, 0, 0],
        ..Command::default()
    };
    assert_eq!(rig.admin(log(LOG_HEALTH, 128)).status, Status::SUCCESS);
    assert_eq!(rig.bytes(DATA + 3, 1), &[100], "available spare");
    assert_eq!(rig.admin(log(LOG_FIRMWARE, 128)).status, Status::SUCCESS);
    assert_eq!(rig.bytes(DATA, 1), &[1]);
    assert_eq!(rig.bytes(DATA + 8, 3), b"1.0");
    assert_eq!(rig.admin(log(LOG_ERROR, 16)).status, Status::SUCCESS);
    assert_eq!(rig.admin(log(0x42, 16)).status, Status::INVALID_LOG_PAGE);
}

#[test]
fn an_async_event_request_is_held_while_later_commands_complete() {
    let mut rig = Rig::enabled();
    rig.submit(
        ADMIN_QUEUE,
        &Command {
            opcode: ADMIN_ASYNC_EVENT_REQUEST,
            ..Command::default()
        },
    );
    assert!(rig.completion(ADMIN_QUEUE).is_none());
    let abort = rig.admin(Command {
        opcode: ADMIN_ABORT,
        ..Command::default()
    });
    assert_eq!((abort.status, abort.result), (Status::SUCCESS, 1));
}

#[test]
fn intx_stays_up_until_the_driver_consumes_the_completion_unless_masked() {
    let mut rig = Rig::enabled();
    let command = Command {
        opcode: ADMIN_ABORT,
        ..Command::default()
    };
    rig.submit(ADMIN_QUEUE, &command);
    assert!(rig.nvme.intx_asserted());
    rig.completion(ADMIN_QUEUE).unwrap();
    rig.consume(ADMIN_QUEUE);
    assert!(!rig.nvme.intx_asserted());
    rig.write(REG_INTMS, 4, 1);
    rig.submit(ADMIN_QUEUE, &command);
    assert!(!rig.nvme.intx_asserted(), "vector 0 masked");
    rig.write(REG_INTMC, 4, 1);
    assert!(rig.nvme.intx_asserted());
}

#[test]
fn with_msix_a_completion_sends_its_queues_vector_and_intx_stays_down() {
    let mut rig = Rig::with_io_queues();
    let entry = MSIX_TABLE + msix::ENTRY_BYTES;
    rig.write(entry + msix::ENTRY_ADDRESS_LOW, 4, 0xfee0_0000);
    rig.write(entry + msix::ENTRY_DATA, 4, 0x51);
    rig.write(entry + msix::ENTRY_CONTROL, 4, 0);
    rig.nvme.set_msix_control(msix::CONTROL_ENABLE);
    assert_eq!(rig.io(IO_FLUSH, 0, 1, 0, 0), Status::SUCCESS);
    assert_eq!(rig.nvme.take_messages(), vec![(0xfee0_0000, 0x51)]);
    assert!(!rig.nvme.intx_asserted());
    // Vector 0 is still masked: the admin completion waits as a pending bit.
    rig.admin(Command {
        opcode: ADMIN_ABORT,
        ..Command::default()
    });
    assert!(rig.nvme.take_messages().is_empty());
    assert_eq!(rig.read(MSIX_PENDING, 4), 1);
}

#[test]
fn a_full_completion_queue_holds_submissions_until_the_driver_frees_an_entry() {
    let mut rig = Rig::with_io_queues();
    let flush = Command {
        opcode: IO_FLUSH,
        namespace: NAMESPACE_ID,
        ..Command::default()
    };
    // A queue of 8 holds 7 completions; the eighth command waits in the submission queue.
    for _ in 0..IO_ENTRIES {
        rig.submit(IO_QUEUE, &flush);
    }
    for _ in 0..IO_ENTRIES - 1 {
        assert_eq!(rig.completion(IO_QUEUE).unwrap().status, Status::SUCCESS);
    }
    assert!(rig.completion(IO_QUEUE).is_none());
    rig.consume(IO_QUEUE);
    assert_eq!(rig.completion(IO_QUEUE).unwrap().status, Status::SUCCESS);
}

#[test]
fn a_shutdown_notification_flushes_and_reports_complete() {
    let mut rig = Rig::enabled();
    let configuration = rig.read(REG_CC, 4);
    rig.write(REG_CC, 4, configuration | 1 << CC_SHUTDOWN_SHIFT);
    assert_eq!(
        rig.read(REG_CSTS, 4),
        (CSTS_READY | CSTS_SHUTDOWN_COMPLETE) as u64
    );
}

#[test]
fn doorbells_before_ready_or_past_the_queue_are_ignored() {
    let mut rig = Rig::new();
    rig.write(DOORBELLS, 4, 1);
    rig.enable();
    rig.write(DOORBELLS, 4, ADMIN_ENTRIES as u64);
    assert_eq!(rig.nvme.submission_queues[ADMIN_QUEUE].unwrap().tail, 0);
}

#[test]
#[cfg_attr(target_os = "wasi", ignore = "needs threads")]
fn a_flush_on_the_worker_completes_after_the_disk_flushed_and_in_submission_order() {
    let (disk, gate, _log) = crate::dev::disk_port::tests::gated_disk(64 * LBA_BYTES as usize);
    let mut rig = Rig::with_io_queues_on(disk);
    rig.nvme
        .disk_port()
        .set_notifier(Some(std::sync::Arc::new(|| {})));
    let flush = rig.submit(IO_QUEUE, &flush_command());
    let read = rig.submit(
        IO_QUEUE,
        &Command {
            opcode: IO_READ,
            namespace: NAMESPACE_ID,
            prp1: 0x2_0000,
            ..Command::default()
        },
    );
    assert!(rig.completion(IO_QUEUE).is_none());
    gate.send(()).unwrap();
    rig.nvme.disk_port().settle();
    rig.complete_disk_jobs();
    for command_id in [flush, read] {
        let completion = rig.completion(IO_QUEUE).expect("completed");
        assert_eq!(completion.command_id, command_id);
        assert_eq!(completion.status, Status::SUCCESS);
    }
    assert!(rig.completion(IO_QUEUE).is_none());
}

#[test]
fn a_vcpu_that_runs_its_own_reads_gets_them_completed_afterwards() {
    let mut rig = Rig::with_io_queues_on(Disk::memory(vec![0x5a; 64 * LBA_BYTES as usize]));
    let caller = std::sync::Arc::new(crate::dev::disk_port::DoorbellCaller::default());
    let port = rig.nvme.disk_port();
    port.set_notifier(Some(std::sync::Arc::new(|| {})));
    port.set_doorbell_caller(caller.clone());
    port.have_been_slow();
    caller.set_runs_jobs(true);
    let command = Command {
        opcode: IO_READ,
        namespace: NAMESPACE_ID,
        prp1: 0x2_0000,
        ..Command::default()
    };
    let read = rig.submit(IO_QUEUE, &command);
    assert!(rig.completion(IO_QUEUE).is_none());
    let run = rig.nvme.disk_port().take_caller_jobs().unwrap();
    run();
    assert_eq!(rig.ram[0x2_0000], 0);
    rig.complete_disk_jobs();
    let completion = rig.completion(IO_QUEUE).expect("completed");
    assert_eq!(completion.command_id, read);
    assert_eq!(completion.status, Status::SUCCESS);
    assert_eq!(
        rig.ram[0x2_0000..][..LBA_BYTES as usize],
        [0x5a; LBA_BYTES as usize]
    );
}

#[test]
fn a_disk_error_off_the_lock_is_the_commands_status() {
    for (opcode, error) in [
        (IO_READ, Status::UNRECOVERED_READ_ERROR),
        (IO_WRITE, Status::WRITE_FAULT),
    ] {
        let mut rig = Rig::with_io_queues_on(Disk::from_backend(
            crate::dev::disk_port::tests::FailsOnce {
                panics: false,
                failed: false,
            },
        ));
        let caller = std::sync::Arc::new(crate::dev::disk_port::DoorbellCaller::default());
        let port = rig.nvme.disk_port();
        port.set_notifier(Some(std::sync::Arc::new(|| {})));
        port.set_doorbell_caller(caller.clone());
        port.have_been_slow();
        caller.set_runs_jobs(true);
        for status in [error, Status::SUCCESS] {
            let command = Command {
                opcode,
                namespace: NAMESPACE_ID,
                prp1: 0x2_0000,
                ..Command::default()
            };
            let command_id = rig.submit(IO_QUEUE, &command);
            rig.nvme.disk_port().take_caller_jobs().unwrap()();
            rig.complete_disk_jobs();
            let completion = rig.completion(IO_QUEUE).expect("completed");
            assert_eq!(completion.command_id, command_id);
            assert_eq!(completion.status, status);
        }
    }
}

#[test]
#[cfg_attr(target_os = "wasi", ignore = "needs threads")]
fn a_controller_reset_forgets_the_commands_on_the_worker() {
    let (disk, gate, log) = crate::dev::disk_port::tests::gated_disk(64 * LBA_BYTES as usize);
    let mut rig = Rig::with_io_queues_on(disk);
    rig.nvme
        .disk_port()
        .set_notifier(Some(std::sync::Arc::new(|| {})));
    rig.submit(IO_QUEUE, &flush_command());
    gate.send(()).unwrap();
    rig.write(REG_CC, 4, 0);
    assert_eq!(log.lock().unwrap().len(), 1, "the reset waited for it");
    let after_reset = rig.ram.clone();
    rig.complete_disk_jobs();
    assert!(rig.ram == after_reset);
}

#[test]
#[cfg_attr(target_os = "wasi", ignore = "needs threads")]
fn a_finished_command_waits_for_room_in_a_full_completion_queue() {
    let (disk, gate, _log) = crate::dev::disk_port::tests::gated_disk(64 * LBA_BYTES as usize);
    let mut rig = Rig::with_io_queues_on(disk);
    // Everything goes to the worker behind the first flush, more than the queue can hold.
    rig.nvme
        .disk_port()
        .set_notifier(Some(std::sync::Arc::new(|| {})));
    let room = IO_ENTRIES as usize - 1;
    let submitted: Vec<u16> = (0..=room)
        .map(|_| rig.submit(IO_QUEUE, &flush_command()))
        .collect();
    for _ in &submitted {
        gate.send(()).unwrap();
    }
    rig.nvme.disk_port().settle();
    rig.complete_disk_jobs();
    assert!(rig.nvme.disk.has_finished(), "one is left over");
    for &command_id in &submitted[..room] {
        assert_eq!(rig.completion(IO_QUEUE).unwrap().command_id, command_id);
    }
    assert!(rig.completion(IO_QUEUE).is_none());
    // The head doorbell makes room and brings the last one.
    rig.consume(IO_QUEUE);
    assert_eq!(
        rig.completion(IO_QUEUE).unwrap().command_id,
        submitted[room]
    );
    assert!(!rig.nvme.disk.has_finished());
}

fn write_command(flags: u32) -> Command {
    Command {
        opcode: IO_WRITE,
        namespace: NAMESPACE_ID,
        prp1: DATA,
        cdw: [0, 0, flags, 0, 0, 0],
        ..Command::default()
    }
}

#[test]
fn a_write_with_force_unit_access_or_no_write_cache_flushes_before_it_completes() {
    let (disk, gate, log) = crate::dev::disk_port::tests::gated_disk(64 * LBA_BYTES as usize);
    let mut rig = Rig::with_io_queues_on(disk);
    for _ in 0..3 {
        gate.send(()).unwrap();
    }
    let write_then_flush = [DiskOperation::Write, DiskOperation::Flush];
    rig.run(IO_QUEUE, write_command(0));
    assert_eq!(*log.lock().unwrap(), [DiskOperation::Write]);
    log.lock().unwrap().clear();
    let write = rig.run(IO_QUEUE, write_command(FORCE_UNIT_ACCESS));
    assert_eq!(write.status, Status::SUCCESS);
    assert_eq!(*log.lock().unwrap(), write_then_flush);
    log.lock().unwrap().clear();
    let zeroes = Command {
        opcode: IO_WRITE_ZEROES,
        ..write_command(FORCE_UNIT_ACCESS)
    };
    rig.run(IO_QUEUE, zeroes);
    assert_eq!(*log.lock().unwrap(), write_then_flush);
    log.lock().unwrap().clear();
    rig.admin(Command {
        opcode: ADMIN_SET_FEATURES,
        cdw: [FEATURE_VOLATILE_WRITE_CACHE, 0, 0, 0, 0, 0],
        ..Command::default()
    });
    rig.run(IO_QUEUE, write_command(0));
    assert_eq!(*log.lock().unwrap(), write_then_flush);
}

#[test]
#[cfg_attr(target_os = "wasi", ignore = "needs threads")]
fn a_write_with_force_unit_access_does_its_flush_on_the_worker() {
    let (disk, gate, log) = crate::dev::disk_port::tests::gated_disk(64 * LBA_BYTES as usize);
    let mut rig = Rig::with_io_queues_on(disk);
    rig.nvme
        .disk_port()
        .set_notifier(Some(std::sync::Arc::new(|| {})));
    let write = rig.submit(IO_QUEUE, &write_command(FORCE_UNIT_ACCESS));
    assert!(rig.completion(IO_QUEUE).is_none());
    gate.send(()).unwrap();
    rig.nvme.disk_port().settle();
    rig.complete_disk_jobs();
    let completion = rig.completion(IO_QUEUE).expect("completed");
    assert_eq!(completion.command_id, write);
    assert_eq!(completion.status, Status::SUCCESS);
    assert_eq!(
        *log.lock().unwrap(),
        [DiskOperation::Write, DiskOperation::Flush]
    );
}

#[test]
#[cfg_attr(target_os = "wasi", ignore = "needs threads")]
fn a_recreated_submission_queue_gets_no_completion_of_its_predecessors_commands() {
    let (disk, gate, _log) = crate::dev::disk_port::tests::gated_disk(64 * LBA_BYTES as usize);
    let mut rig = Rig::with_io_queues_on(disk);
    rig.nvme
        .disk_port()
        .set_notifier(Some(std::sync::Arc::new(|| {})));
    // One command more than the completion queue has room for.
    for _ in 0..IO_ENTRIES {
        rig.submit(IO_QUEUE, &flush_command());
        gate.send(()).unwrap();
    }
    rig.nvme.disk_port().settle();
    rig.complete_disk_jobs();
    // Neither admin completion is acknowledged in between: that doorbell would look for finished
    // jobs while the queue is gone, and drop this one.
    let delete = Command {
        opcode: ADMIN_DELETE_SQ,
        cdw: [IO_QUEUE as u32, 0, 0, 0, 0, 0],
        ..Command::default()
    };
    let create = Command {
        opcode: ADMIN_CREATE_SQ,
        prp1: IO_SQ,
        cdw: [
            IO_QUEUE as u32 | (IO_ENTRIES as u32 - 1) << 16,
            CREATE_CONTIGUOUS | (IO_QUEUE as u32) << 16,
            0,
            0,
            0,
            0,
        ],
        ..Command::default()
    };
    for command in [delete, create] {
        rig.submit(ADMIN_QUEUE, &command);
        let completion = rig.completion(ADMIN_QUEUE).expect("the command completed");
        assert_eq!(completion.status, Status::SUCCESS);
    }
    for _ in 0..IO_ENTRIES - 1 {
        assert!(rig.completion(IO_QUEUE).is_some());
    }
    rig.consume(IO_QUEUE);
    assert!(rig.completion(IO_QUEUE).is_none());
}

fn flush_command() -> Command {
    Command {
        opcode: IO_FLUSH,
        namespace: NAMESPACE_ID,
        ..Command::default()
    }
}

#[test]
fn a_prp_list_joins_adjacent_pages_and_follows_its_chain_entry() {
    let mut ram = vec![0u8; 1 << 20];
    let mut put = |at: u64, pointer: u64| {
        ram[at as usize..at as usize + 8].copy_from_slice(&pointer.to_le_bytes())
    };
    // The list starts two entries before its page's end: one page, then the next list page.
    const LIST: u64 = 0x2000 - 2 * PRP_BYTES;
    const NEXT_LIST: u64 = 0x5000;
    put(LIST, 0x1_1000);
    put(LIST + PRP_BYTES, NEXT_LIST);
    for (index, page) in [0x1_2000u64, 0x1_3000, 0x3_0000].iter().enumerate() {
        put(NEXT_LIST + index as u64 * PRP_BYTES, *page);
    }
    let mem = test_mem(&mut ram);
    let segments = prp_segments(&mem, 0x1_0000, LIST, 4 * PAGE_BYTES + 512).ok();
    assert_eq!(segments, Some(vec![(0x1_0000, 4 * 4096), (0x3_0000, 512)]));
    // Exactly as many pages as the rest of the page has entries: the last one is data.
    let segments = prp_segments(&mem, 0x1_0000, LIST, 3 * PAGE_BYTES).ok();
    assert_eq!(
        segments,
        Some(vec![(0x1_0000, 2 * 4096), (NEXT_LIST, 4096)])
    );
    // Pages at the very top of the address space do not wrap around into page 0.
    let mut ram = vec![0u8; 0x3000];
    ram[0x1000..0x1008].copy_from_slice(&(u64::MAX - 4095).to_le_bytes());
    let mem = test_mem(&mut ram);
    let segments = prp_segments(&mem, 0x2000, 0x1000, 3 * PAGE_BYTES).ok();
    assert_eq!(
        segments,
        Some(vec![(0x2000, 4096), (u64::MAX - 4095, 4096), (0, 4096)])
    );
}

#[test]
fn a_short_command_after_a_long_one_moves_only_its_own_bytes() {
    let mut rig = Rig::with_io_queues();
    rig.ram[DATA as usize..DATA as usize + 8192].fill(0x11);
    assert_eq!(rig.io(IO_WRITE, 0, 16, DATA, DATA + 4096), Status::SUCCESS);
    rig.ram[DATA as usize..DATA as usize + 512].fill(0x22);
    assert_eq!(rig.io(IO_WRITE, 4, 1, DATA, 0), Status::SUCCESS);
    assert_eq!(rig.io(IO_WRITE_ZEROES, 5, 1, 0, 0), Status::SUCCESS);
    rig.ram[DATA as usize..DATA as usize + 8192].fill(0x33);
    assert_eq!(rig.io(IO_READ, 3, 4, DATA, 0), Status::SUCCESS);
    let sectors: Vec<u8> = rig.bytes(DATA, 2560).iter().copied().step_by(512).collect();
    assert_eq!(sectors, [0x11, 0x22, 0, 0x11, 0x33]);
}
