//! An NVMe controller with one namespace on one disk (NVM Express Base 1.4), what the modern
//! base's disks hang off (`docs/plans/44-windows-11.md`): Windows' inbox `stornvme`, Linux's
//! `nvme` and the UEFI firmware drive it. The PCI function around it is `nvme/function.rs`.
//!
//! Commands run when their submission queue's doorbell is written, on the vCPU that wrote it, as
//! virtio-blk's requests run at the kick: there is nothing in flight between doorbells, which is
//! why Abort never finds a command and a snapshot holds no command state.

use crate::disk::Disk;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;

use super::disk_port::{DiskJob, DiskOperation, DiskPort};
use super::guestmem::GuestMem;
use super::msix::{self, MsixEntry};

pub(crate) mod function;
mod identify;

/// The one namespace, NSID 1.
const NAMESPACE_ID: u32 = 1;
/// 512-byte LBAs: what every disk image here is cut in, and what BIOS-era partitioning expects.
const LBA_BYTES_SHIFT: u32 = 9;
const LBA_BYTES: u64 = 1 << LBA_BYTES_SHIFT;
/// NVMe 1.4.0.
const VERSION: u32 = 0x0001_0400;
/// The memory page size the controller supports, which CC.MPS must select: 4 KiB only
/// (CAP.MPSMIN = CAP.MPSMAX = 0). PRPs are cut at these boundaries.
const PAGE_BYTES: u64 = 4096;
/// I/O queue pairs. Windows and Linux ask for one per CPU and take what Set Features grants.
pub(crate) const MAX_IO_QUEUES: usize = 16;
/// Entries per queue the controller allows (CAP.MQES is this less one).
const MAX_QUEUE_ENTRIES: u32 = 1024;
/// MDTS as a power of two of pages: 2^7 * 4 KiB = 512 KiB a command, which bounds the host
/// buffer one command needs and the PRP list walk.
const MDTS_PAGES_SHIFT: u8 = 7;
/// One entry of a PRP list.
const PRP_BYTES: u64 = 8;
const MAX_TRANSFER_BYTES: u64 = PAGE_BYTES << MDTS_PAGES_SHIFT;

/// BAR0: the registers, then the doorbells, then the MSI-X table and its pending bits.
pub(crate) const BAR_BYTES: u64 = 0x4000;
const DOORBELLS: u64 = 0x1000;
/// CAP.DSTRD = 0: doorbells 4 bytes apart, a submission tail then a completion head per queue.
const DOORBELL_STRIDE: u64 = 4;
pub(crate) const MSIX_TABLE: u64 = 0x2000;
pub(crate) const MSIX_PENDING: u64 = 0x3000;
/// One vector for the admin queue and one per I/O queue.
pub(crate) const MSIX_VECTORS: usize = MAX_IO_QUEUES + 1;

const REG_CAP: u64 = 0x00;
const REG_VS: u64 = 0x08;
const REG_INTMS: u64 = 0x0c;
const REG_INTMC: u64 = 0x10;
const REG_CC: u64 = 0x14;
const REG_CSTS: u64 = 0x1c;
const REG_AQA: u64 = 0x24;
const REG_ASQ: u64 = 0x28;
const REG_ACQ: u64 = 0x30;

/// CAP: MQES in bits 15:0, CQR (contiguous queues required) bit 16, TO (in 500 ms units) bits
/// 31:24, CSS bit 37 (the NVM command set). Everything here completes at once, so the timeout
/// only matters to a driver that never sees RDY: 10 s.
const CAP_CONTIGUOUS_QUEUES: u64 = 1 << 16;
const CAP_TIMEOUT_SHIFT: u32 = 24;
const CAP_TIMEOUT_HALF_SECONDS: u64 = 20;
const CAP_NVM_COMMAND_SET: u64 = 1 << 37;
const CAPABILITIES: u64 = (MAX_QUEUE_ENTRIES as u64 - 1)
    | CAP_CONTIGUOUS_QUEUES
    | CAP_TIMEOUT_HALF_SECONDS << CAP_TIMEOUT_SHIFT
    | CAP_NVM_COMMAND_SET;

const CC_ENABLE: u32 = 1;
const CC_SHUTDOWN_SHIFT: u32 = 14;
const CC_SHUTDOWN_MASK: u32 = 3 << CC_SHUTDOWN_SHIFT;
/// EN, CSS, MPS, AMS, SHN, IOSQES, IOCQES: everything the driver may set.
const CC_WRITABLE: u32 = 0x00ff_fff1;
const CSTS_READY: u32 = 1;
const CSTS_FATAL: u32 = 1 << 1;
const CSTS_SHUTDOWN_COMPLETE: u32 = 2 << 2;
const AQA_SIZE_MASK: u32 = 0xfff;
const AQA_COMPLETION_SHIFT: u32 = 16;

const SQ_ENTRY_BYTES: u64 = 64;
const CQ_ENTRY_BYTES: u64 = 16;
const ADMIN_QUEUE: usize = 0;

/// Submission queue entry: CDW0 (opcode, PSDT, CID), NSID, then PRP1, PRP2 and CDW10-15.
const SQE_NSID: usize = 4;
const SQE_PRP1: usize = 24;
const SQE_PRP2: usize = 32;
const SQE_CDW10: usize = 40;
const CDW0_PSDT_SHIFT: u32 = 14;
const CDW0_PSDT_MASK: u32 = 3;
const CDW0_COMMAND_ID_SHIFT: u32 = 16;
/// Completion DW3: the command ID in 15:0, the phase in bit 16, the status above.
const CQE_PHASE: u32 = 1 << 16;
const CQE_STATUS_SHIFT: u32 = 17;
const CQE_SQ_ID_SHIFT: u32 = 16;

const ADMIN_DELETE_SQ: u8 = 0x00;
const ADMIN_CREATE_SQ: u8 = 0x01;
const ADMIN_GET_LOG_PAGE: u8 = 0x02;
const ADMIN_DELETE_CQ: u8 = 0x04;
const ADMIN_CREATE_CQ: u8 = 0x05;
const ADMIN_IDENTIFY: u8 = 0x06;
const ADMIN_ABORT: u8 = 0x08;
const ADMIN_SET_FEATURES: u8 = 0x09;
const ADMIN_GET_FEATURES: u8 = 0x0a;
const ADMIN_ASYNC_EVENT_REQUEST: u8 = 0x0c;

const IO_FLUSH: u8 = 0x00;
const IO_WRITE: u8 = 0x01;
const IO_READ: u8 = 0x02;
const IO_WRITE_ZEROES: u8 = 0x08;
const IO_DATASET_MANAGEMENT: u8 = 0x09;

const IDENTIFY_NAMESPACE: u32 = 0x00;
const IDENTIFY_CONTROLLER: u32 = 0x01;
const IDENTIFY_ACTIVE_NAMESPACES: u32 = 0x02;
const IDENTIFY_NAMESPACE_DESCRIPTORS: u32 = 0x03;
const NSID_BROADCAST: u32 = u32::MAX;

const LOG_ERROR: u32 = 0x01;
const LOG_HEALTH: u32 = 0x02;
const LOG_FIRMWARE: u32 = 0x03;
const ERROR_LOG_ENTRY_BYTES: usize = 64;

const FEATURE_ARBITRATION: u32 = 0x01;
const FEATURE_POWER_MANAGEMENT: u32 = 0x02;
const FEATURE_TEMPERATURE_THRESHOLD: u32 = 0x04;
const FEATURE_ERROR_RECOVERY: u32 = 0x05;
const FEATURE_VOLATILE_WRITE_CACHE: u32 = 0x06;
const WRITE_CACHE_ENABLE: u32 = 1;
const FEATURE_NUMBER_OF_QUEUES: u32 = 0x07;
const FEATURE_INTERRUPT_COALESCING: u32 = 0x08;
const FEATURE_INTERRUPT_VECTOR: u32 = 0x09;
const FEATURE_WRITE_ATOMICITY: u32 = 0x0a;
const FEATURE_ASYNC_EVENTS: u32 = 0x0b;
/// Set Features CDW10 bit 31: save across power cycles, which nothing here can.
const FEATURE_SAVE: u32 = 1 << 31;
const FEATURE_SELECT_SHIFT: u32 = 8;
const FEATURE_SELECT_DEFAULT: u32 = 1;
const FEATURE_SELECT_SAVED: u32 = 2;
const FEATURE_SELECT_CAPABILITIES: u32 = 3;
/// What SEL 3 reports for every feature here: changeable (bit 2), not saveable or per namespace.
const FEATURE_CHANGEABLE: u32 = 1 << 2;
const DEFAULT_TEMPERATURE_THRESHOLD: u32 = 343;

/// Create I/O CQ CDW11: physically contiguous (bit 0), interrupts enabled (bit 1), vector 31:16.
const CREATE_CONTIGUOUS: u32 = 1;
const CREATE_CQ_INTERRUPTS: u32 = 1 << 1;
const CREATE_UPPER_SHIFT: u32 = 16;
/// Write Zeroes and Dataset Management bound the work they do with the same limit as a read.
const NLB_MASK: u32 = 0xffff;
/// CDW12 of a write: Force Unit Access, the data is durable before the command completes. Linux
/// writes a journal's commit block this way and sends no flush after it.
const FORCE_UNIT_ACCESS: u32 = 1 << 30;

/// Status: SC in 7:0, SCT in 10:8, DNR in bit 14 (do not retry: none of these would change).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Status(u16);

const SCT_COMMAND_SPECIFIC: u16 = 1 << 8;
const SCT_MEDIA: u16 = 2 << 8;
const DO_NOT_RETRY: u16 = 1 << 14;

impl Status {
    const SUCCESS: Status = Status(0);
    const INVALID_OPCODE: Status = Status(0x01 | DO_NOT_RETRY);
    const INVALID_FIELD: Status = Status(0x02 | DO_NOT_RETRY);
    const DATA_TRANSFER_ERROR: Status = Status(0x04);
    const INVALID_NAMESPACE: Status = Status(0x0b | DO_NOT_RETRY);
    const PRP_OFFSET_INVALID: Status = Status(0x13 | DO_NOT_RETRY);
    const NAMESPACE_WRITE_PROTECTED: Status = Status(0x20 | DO_NOT_RETRY);
    const LBA_OUT_OF_RANGE: Status = Status(0x80 | DO_NOT_RETRY);
    const COMPLETION_QUEUE_INVALID: Status = Status(SCT_COMMAND_SPECIFIC | DO_NOT_RETRY);
    const INVALID_QUEUE_ID: Status = Status(SCT_COMMAND_SPECIFIC | 0x01 | DO_NOT_RETRY);
    const INVALID_QUEUE_SIZE: Status = Status(SCT_COMMAND_SPECIFIC | 0x02 | DO_NOT_RETRY);
    const INVALID_INTERRUPT_VECTOR: Status = Status(SCT_COMMAND_SPECIFIC | 0x08 | DO_NOT_RETRY);
    const INVALID_LOG_PAGE: Status = Status(SCT_COMMAND_SPECIFIC | 0x09 | DO_NOT_RETRY);
    const INVALID_QUEUE_DELETION: Status = Status(SCT_COMMAND_SPECIFIC | 0x0c | DO_NOT_RETRY);
    const FEATURE_NOT_SAVEABLE: Status = Status(SCT_COMMAND_SPECIFIC | 0x0d | DO_NOT_RETRY);
    const WRITE_FAULT: Status = Status(SCT_MEDIA | 0x80);
    const UNRECOVERED_READ_ERROR: Status = Status(SCT_MEDIA | 0x81);
}

#[derive(Clone, Copy, Snapshot)]
#[snapshot(new)]
struct SubmissionQueue {
    base: u64,
    entries: u16,
    head: u16,
    tail: u16,
    completion_queue: u16,
}

#[derive(Clone, Copy, Snapshot)]
#[snapshot(new)]
struct CompletionQueue {
    base: u64,
    entries: u16,
    /// What the driver last wrote to the head doorbell: entries before it are consumed.
    head: u16,
    tail: u16,
    /// The phase tag the next entry is posted with; it flips at every wrap.
    phase: bool,
    interrupts: bool,
    vector: u16,
}

impl CompletionQueue {
    fn full(&self) -> bool {
        (self.tail + 1) % self.entries == self.head
    }

    fn has_unconsumed(&self) -> bool {
        self.head != self.tail
    }
}

/// The values Set Features stored, which Get Features returns. All of them only describe the
/// guest's wishes: arbitration, power states and coalescing change nothing when every command
/// completes at its doorbell.
#[derive(Clone, Copy, Snapshot)]
struct Features {
    arbitration: u32,
    power_management: u32,
    temperature_threshold: u32,
    error_recovery: u32,
    volatile_write_cache: u32,
    queue_counts: u32,
    interrupt_coalescing: u32,
    interrupt_vector: u32,
    write_atomicity: u32,
    async_events: u32,
}

impl Features {
    const DEFAULT: Features = Features {
        arbitration: 0,
        power_management: 0,
        temperature_threshold: DEFAULT_TEMPERATURE_THRESHOLD,
        error_recovery: 0,
        volatile_write_cache: WRITE_CACHE_ENABLE,
        queue_counts: (MAX_IO_QUEUES as u32 - 1) | (MAX_IO_QUEUES as u32 - 1) << 16,
        interrupt_coalescing: 0,
        interrupt_vector: 0,
        write_atomicity: 0,
        async_events: 0,
    };

    fn slot(&mut self, feature: u32) -> Option<&mut u32> {
        Some(match feature {
            FEATURE_ARBITRATION => &mut self.arbitration,
            FEATURE_POWER_MANAGEMENT => &mut self.power_management,
            FEATURE_TEMPERATURE_THRESHOLD => &mut self.temperature_threshold,
            FEATURE_ERROR_RECOVERY => &mut self.error_recovery,
            FEATURE_VOLATILE_WRITE_CACHE => &mut self.volatile_write_cache,
            FEATURE_NUMBER_OF_QUEUES => &mut self.queue_counts,
            FEATURE_INTERRUPT_COALESCING => &mut self.interrupt_coalescing,
            FEATURE_INTERRUPT_VECTOR => &mut self.interrupt_vector,
            FEATURE_WRITE_ATOMICITY => &mut self.write_atomicity,
            FEATURE_ASYNC_EVENTS => &mut self.async_events,
            _ => return None,
        })
    }
}

/// One command's outcome: `None` holds it (an Asynchronous Event Request, which completes only
/// when an event happens, and none ever does).
type Outcome = Option<(Status, u32)>;

fn done(status: Status) -> Outcome {
    Some((status, 0))
}

/// A command the disk's worker runs: where it came from, and where its data goes.
pub(crate) struct QueuedCommand {
    submission_queue: usize,
    command_id: u32,
    operation: DiskOperation,
    segments: Vec<(u64, usize)>,
}

#[derive(Snapshot)]
pub(crate) struct Nvme {
    #[snapshot(skip)]
    disk: DiskPort<QueuedCommand>,
    /// The controller's index on the machine: its serial number, NQN and namespace GUID.
    serial: u32,
    controller_configuration: u32,
    controller_status: u32,
    admin_queue_attributes: u32,
    admin_submission_queue: u64,
    admin_completion_queue: u64,
    /// INTMS/INTMC: a bit per vector masks its INTx assertion (only without MSI-X).
    interrupt_mask: u32,
    /// By queue ID; the admin pair is 0.
    submission_queues: Vec<Option<SubmissionQueue>>,
    completion_queues: Vec<Option<CompletionQueue>>,
    features: Features,
    msix_control: u16,
    msix_table: Vec<MsixEntry>,
    messages: Vec<(u64, u32)>,
    /// Data of the command being served, kept between commands so a read does not allocate.
    #[snapshot(skip)]
    scratch: Vec<u8>,
}

impl Nvme {
    pub fn new(disk: Disk, serial: u32) -> Self {
        Nvme {
            disk: DiskPort::new(disk),
            serial,
            controller_configuration: 0,
            controller_status: 0,
            admin_queue_attributes: 0,
            admin_submission_queue: 0,
            admin_completion_queue: 0,
            interrupt_mask: 0,
            submission_queues: vec![None; MAX_IO_QUEUES + 1],
            completion_queues: vec![None; MAX_IO_QUEUES + 1],
            features: Features::DEFAULT,
            msix_control: 0,
            msix_table: vec![MsixEntry::RESET; MSIX_VECTORS],
            messages: Vec::new(),
            scratch: Vec::new(),
        }
    }

    pub fn into_disk(self) -> Option<Disk> {
        self.disk.into_disk()
    }

    pub fn disk_port(&mut self) -> &mut DiskPort<QueuedCommand> {
        &mut self.disk
    }

    fn write_cache_enabled(&self) -> bool {
        self.features.volatile_write_cache & WRITE_CACHE_ENABLE != 0
    }

    fn blocks(&self) -> u64 {
        self.disk.capacity() / LBA_BYTES
    }

    pub fn msix_control(&self) -> u16 {
        self.msix_control
    }

    pub fn set_msix_control(&mut self, control: u16) {
        self.msix_control = control & msix::CONTROL_WRITABLE;
        msix::flush_pending(self.msix_control, &mut self.msix_table, &mut self.messages);
    }

    pub fn take_messages(&mut self) -> Vec<(u64, u32)> {
        core::mem::take(&mut self.messages)
    }

    /// Whether INTx is up: without MSI-X, while a completion queue with interrupts on holds
    /// entries the driver has not consumed and its vector is not masked by INTMS.
    pub fn intx_asserted(&self) -> bool {
        !msix::enabled(self.msix_control)
            && self.completion_queues.iter().flatten().any(|queue| {
                queue.interrupts
                    && queue.has_unconsumed()
                    && self.interrupt_mask & 1 << queue.vector.min(31) == 0
            })
    }

    fn register(&self, offset: u64) -> u32 {
        match offset {
            REG_CAP => CAPABILITIES as u32,
            o if o == REG_CAP + 4 => (CAPABILITIES >> 32) as u32,
            REG_VS => VERSION,
            REG_INTMS | REG_INTMC => self.interrupt_mask,
            REG_CC => self.controller_configuration,
            REG_CSTS => self.controller_status,
            REG_AQA => self.admin_queue_attributes,
            REG_ASQ => self.admin_submission_queue as u32,
            o if o == REG_ASQ + 4 => (self.admin_submission_queue >> 32) as u32,
            REG_ACQ => self.admin_completion_queue as u32,
            o if o == REG_ACQ + 4 => (self.admin_completion_queue >> 32) as u32,
            _ => 0,
        }
    }

    pub fn mmio_read(&self, offset: u64, size: u8) -> u64 {
        match offset {
            o if (MSIX_TABLE..MSIX_PENDING).contains(&o) => {
                msix::read_table(&self.msix_table, o - MSIX_TABLE, size) as u64
            }
            o if (MSIX_PENDING..BAR_BYTES).contains(&o) => {
                msix::read_pending(&self.msix_table, o - MSIX_PENDING, size) as u64
            }
            // Registers are read as dwords or qwords; doorbells read as zero.
            o if o < DOORBELLS => {
                let low = self.register(o & !3) as u64;
                match size {
                    8 => low | (self.register((o & !3) + 4) as u64) << 32,
                    _ => low >> (8 * (o & 3)) & mask(size),
                }
            }
            _ => 0,
        }
    }

    /// Whether `offset` is in the MSI-X table or pending bits, which take a qword as two dwords;
    /// the controller's own registers take it whole.
    pub fn is_msix(offset: u64) -> bool {
        (MSIX_TABLE..BAR_BYTES).contains(&offset)
    }

    /// Whether a write at `offset` is a doorbell: `mmio_write` runs the commands and posts their
    /// completions before it returns, leaving nothing for the device thread.
    pub fn is_doorbell(offset: u64) -> bool {
        (DOORBELLS..MSIX_TABLE).contains(&offset)
    }

    pub fn mmio_write(&mut self, offset: u64, size: u8, value: u64, mem: &mut GuestMem) {
        match offset {
            o if (MSIX_TABLE..MSIX_PENDING).contains(&o) => {
                if msix::write_table(&mut self.msix_table, o - MSIX_TABLE, size, value as u32) {
                    msix::flush_pending(
                        self.msix_control,
                        &mut self.msix_table,
                        &mut self.messages,
                    );
                }
            }
            o if (DOORBELLS..MSIX_TABLE).contains(&o) => {
                self.doorbell(o - DOORBELLS, value as u32, mem)
            }
            o if o < DOORBELLS && size == 8 => {
                self.write_register(o, value as u32, mem);
                self.write_register(o + 4, (value >> 32) as u32, mem);
            }
            o if o < DOORBELLS => self.write_register(o, value as u32, mem),
            _ => {}
        }
    }

    fn write_register(&mut self, offset: u64, value: u32, mem: &mut GuestMem) {
        match offset {
            REG_INTMS => self.interrupt_mask |= value,
            REG_INTMC => self.interrupt_mask &= !value,
            REG_CC => self.write_configuration(value, mem),
            REG_AQA => {
                self.admin_queue_attributes =
                    value & (AQA_SIZE_MASK | AQA_SIZE_MASK << AQA_COMPLETION_SHIFT)
            }
            REG_ASQ => self.admin_submission_queue = set_low(self.admin_submission_queue, value),
            o if o == REG_ASQ + 4 => {
                self.admin_submission_queue = set_high(self.admin_submission_queue, value)
            }
            REG_ACQ => self.admin_completion_queue = set_low(self.admin_completion_queue, value),
            o if o == REG_ACQ + 4 => {
                self.admin_completion_queue = set_high(self.admin_completion_queue, value)
            }
            _ => {}
        }
    }

    fn write_configuration(&mut self, value: u32, _mem: &mut GuestMem) {
        let was_enabled = self.controller_configuration & CC_ENABLE != 0;
        self.controller_configuration = value & CC_WRITABLE;
        let enabled = value & CC_ENABLE != 0;
        if was_enabled && !enabled {
            self.reset();
            return;
        }
        if !was_enabled && enabled {
            self.enable();
        }
        if enabled && value & CC_SHUTDOWN_MASK != 0 {
            // A flush failure has nowhere to go: the driver only waits for SHST.
            self.disk.settle();
            let _ = self.disk.disk().backend.flush();
            self.controller_status |= CSTS_SHUTDOWN_COMPLETE;
        }
    }

    /// CC.EN 0 to 1: the admin queues from AQA, ASQ and ACQ. Queues that are not page aligned
    /// are a fatal status the driver sees instead of RDY.
    fn enable(&mut self) {
        let aligned = |base: u64| base != 0 && base.is_multiple_of(PAGE_BYTES);
        if !aligned(self.admin_submission_queue) || !aligned(self.admin_completion_queue) {
            self.controller_status |= CSTS_FATAL;
            return;
        }
        let submission_entries = (self.admin_queue_attributes & AQA_SIZE_MASK) as u16 + 1;
        let completion_entries =
            (self.admin_queue_attributes >> AQA_COMPLETION_SHIFT & AQA_SIZE_MASK) as u16 + 1;
        self.submission_queues[ADMIN_QUEUE] = Some(SubmissionQueue {
            base: self.admin_submission_queue,
            entries: submission_entries,
            head: 0,
            tail: 0,
            completion_queue: ADMIN_QUEUE as u16,
        });
        self.completion_queues[ADMIN_QUEUE] = Some(CompletionQueue {
            base: self.admin_completion_queue,
            entries: completion_entries,
            head: 0,
            tail: 0,
            phase: true,
            interrupts: true,
            vector: 0,
        });
        self.controller_status = CSTS_READY;
    }

    /// CC.EN 1 to 0, a controller reset: every queue goes, features return to their defaults.
    /// The admin queue registers and the MSI-X table belong to the driver and stay.
    fn reset(&mut self) {
        self.disk.abandon();
        self.submission_queues.fill(None);
        self.completion_queues.fill(None);
        self.features = Features::DEFAULT;
        self.controller_status = 0;
        self.interrupt_mask = 0;
    }

    fn doorbell(&mut self, offset: u64, value: u32, mem: &mut GuestMem) {
        let index = (offset / DOORBELL_STRIDE) as usize;
        let queue = index / 2;
        if self.controller_status & CSTS_READY == 0 || queue > MAX_IO_QUEUES {
            return;
        }
        if index.is_multiple_of(2) {
            let Some(submission) = &mut self.submission_queues[queue] else {
                return;
            };
            // A tail past the queue is an invalid doorbell write, which the spec reports as an
            // asynchronous event; it is ignored here.
            if value >= submission.entries as u32 {
                return;
            }
            submission.tail = value as u16;
            self.process(queue, mem);
        } else {
            let Some(completion) = &mut self.completion_queues[queue] else {
                return;
            };
            if value >= completion.entries as u32 {
                return;
            }
            completion.head = value as u16;
            self.complete_disk_jobs(mem);
            // Room in this completion queue may let a submission queue that stopped for want
            // of it go on.
            for submission in 0..=MAX_IO_QUEUES {
                if self.submission_queues[submission]
                    .is_some_and(|queue_state| queue_state.completion_queue as usize == queue)
                {
                    self.process(submission, mem);
                }
            }
        }
    }

    /// Posts the completions of the commands the disk's worker has run. One whose completion queue
    /// is full waits for the driver to make room (its head doorbell comes back here); one whose
    /// queue is gone has nobody to tell.
    pub fn complete_disk_jobs(&mut self, mem: &mut GuestMem) {
        let mut signalled = [false; MAX_IO_QUEUES + 1];
        while let Some(job) = self.disk.take_finished() {
            let queue = job.request.submission_queue;
            let Some(submission) = self.submission_queues[queue] else {
                continue;
            };
            let completion_index = submission.completion_queue as usize;
            match self.completion_queues[completion_index] {
                Some(completion) if completion.full() => {
                    self.disk.untake(job);
                    break;
                }
                Some(_) => {}
                None => continue,
            }
            let status = match (job.request.operation, job.succeeded) {
                (DiskOperation::Read, true) => scatter(mem, &job.request.segments, &job.data),
                (DiskOperation::Read, false) => Status::UNRECOVERED_READ_ERROR,
                (_, true) => Status::SUCCESS,
                (_, false) => Status::WRITE_FAULT,
            };
            self.post(
                completion_index,
                queue,
                submission.head,
                job.request.command_id,
                status,
                0,
                mem,
            );
            signalled[completion_index] = true;
        }
        self.signal(&signalled);
    }

    /// Runs every command between the queue's head and tail, posting each completion, and stops
    /// early when the completion queue is full. Then signals the completion queues it posted to.
    fn process(&mut self, queue: usize, mem: &mut GuestMem) {
        let mut signalled = [false; MAX_IO_QUEUES + 1];
        while let Some(submission) = self.submission_queues[queue] {
            let completion_index = submission.completion_queue as usize;
            let Some(completion) = self.completion_queues[completion_index] else {
                break;
            };
            if submission.head == submission.tail || completion.full() {
                break;
            }
            let mut entry = [0u8; SQ_ENTRY_BYTES as usize];
            let at = submission.base + submission.head as u64 * SQ_ENTRY_BYTES;
            let fetched = mem.read(at, &mut entry);
            let head = (submission.head + 1) % submission.entries;
            if let Some(state) = &mut self.submission_queues[queue] {
                state.head = head;
            }
            let outcome = if !fetched {
                done(Status::DATA_TRANSFER_ERROR)
            } else if queue == ADMIN_QUEUE {
                self.admin(&entry, mem)
            } else {
                self.io(&entry, queue, mem)
            };
            let Some((status, result)) = outcome else {
                continue;
            };
            let command_id = dword(&entry, 0) >> CDW0_COMMAND_ID_SHIFT;
            // Deleting the queue this command came from leaves no queue to complete it on.
            if self.completion_queues[completion_index].is_none() {
                continue;
            }
            self.post(
                completion_index,
                queue,
                head,
                command_id,
                status,
                result,
                mem,
            );
            signalled[completion_index] = true;
        }
        self.signal(&signalled);
    }

    /// Interrupts for the completion queues that were posted to.
    fn signal(&mut self, posted: &[bool; MAX_IO_QUEUES + 1]) {
        for (index, posted) in posted.iter().enumerate() {
            if !posted {
                continue;
            }
            if let Some(completion) = self.completion_queues[index]
                && completion.interrupts
                && msix::enabled(self.msix_control)
            {
                msix::signal(
                    self.msix_control,
                    &mut self.msix_table,
                    completion.vector as usize,
                    &mut self.messages,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn post(
        &mut self,
        completion_index: usize,
        submission_queue: usize,
        submission_head: u16,
        command_id: u32,
        status: Status,
        result: u32,
        mem: &mut GuestMem,
    ) {
        let Some(completion) = &mut self.completion_queues[completion_index] else {
            return;
        };
        let at = completion.base + completion.tail as u64 * CQ_ENTRY_BYTES;
        let mut entry = [0u8; CQ_ENTRY_BYTES as usize];
        entry[0..4].copy_from_slice(&result.to_le_bytes());
        let queue_word = submission_head as u32 | (submission_queue as u32) << CQE_SQ_ID_SHIFT;
        entry[8..12].copy_from_slice(&queue_word.to_le_bytes());
        // The phase tag is how the driver sees a new entry, so the dword holding it is written
        // after the rest of the entry.
        mem.write(at, &entry[..12]);
        let phase = if completion.phase { CQE_PHASE } else { 0 };
        let last = command_id | phase | (status.0 as u32) << CQE_STATUS_SHIFT;
        mem.write(at + 12, &last.to_le_bytes());
        completion.tail = (completion.tail + 1) % completion.entries;
        if completion.tail == 0 {
            completion.phase = !completion.phase;
        }
    }

    fn admin(&mut self, entry: &[u8], mem: &mut GuestMem) -> Outcome {
        if (dword(entry, 0) >> CDW0_PSDT_SHIFT) & CDW0_PSDT_MASK != 0 {
            return done(Status::INVALID_FIELD);
        }
        let cdw10 = dword(entry, SQE_CDW10);
        let cdw11 = dword(entry, SQE_CDW10 + 4);
        match entry[0] {
            ADMIN_IDENTIFY => self.identify(entry, cdw10, mem),
            ADMIN_CREATE_CQ => done(self.create_completion_queue(entry, cdw10, cdw11)),
            ADMIN_CREATE_SQ => done(self.create_submission_queue(entry, cdw10, cdw11)),
            ADMIN_DELETE_SQ => {
                // Commands of the queue still on the worker complete before the deletion does.
                self.disk.settle();
                self.complete_disk_jobs(mem);
                done(self.delete_submission_queue(cdw10))
            }
            ADMIN_DELETE_CQ => done(self.delete_completion_queue(cdw10)),
            ADMIN_GET_LOG_PAGE => self.get_log_page(entry, cdw10, cdw11, mem),
            ADMIN_SET_FEATURES => self.set_features(cdw10, cdw11),
            ADMIN_GET_FEATURES => self.get_features(cdw10),
            // Bit 0 of the result set: the command was not aborted.
            ADMIN_ABORT => Some((Status::SUCCESS, 1)),
            ADMIN_ASYNC_EVENT_REQUEST => None,
            _ => done(Status::INVALID_OPCODE),
        }
    }

    fn identify(&mut self, entry: &[u8], cdw10: u32, mem: &mut GuestMem) -> Outcome {
        let namespace = dword(entry, SQE_NSID);
        let data = match cdw10 & 0xff {
            IDENTIFY_CONTROLLER => identify::controller(self.serial, self.write_cache_enabled()),
            IDENTIFY_NAMESPACE if namespace == NAMESPACE_ID => {
                identify::namespace(self.serial, self.blocks())
            }
            // The broadcast NSID asks for what all namespaces share; with one, that is it.
            IDENTIFY_NAMESPACE if namespace == NSID_BROADCAST => {
                identify::namespace(self.serial, self.blocks())
            }
            IDENTIFY_NAMESPACE => return done(Status::INVALID_NAMESPACE),
            IDENTIFY_ACTIVE_NAMESPACES => identify::active_namespaces(namespace),
            IDENTIFY_NAMESPACE_DESCRIPTORS if namespace == NAMESPACE_ID => {
                identify::namespace_descriptors(self.serial)
            }
            IDENTIFY_NAMESPACE_DESCRIPTORS => return done(Status::INVALID_NAMESPACE),
            _ => return done(Status::INVALID_FIELD),
        };
        done(copy_to_guest(entry, &data, mem))
    }

    fn create_completion_queue(&mut self, entry: &[u8], cdw10: u32, cdw11: u32) -> Status {
        let id = (cdw10 & 0xffff) as usize;
        let entries = (cdw10 >> CREATE_UPPER_SHIFT) + 1;
        let vector = (cdw11 >> CREATE_UPPER_SHIFT) as usize;
        let base = qword(entry, SQE_PRP1);
        if id == ADMIN_QUEUE || id > MAX_IO_QUEUES || self.completion_queues[id].is_some() {
            return Status::INVALID_QUEUE_ID;
        }
        if !(2..=MAX_QUEUE_ENTRIES).contains(&entries) {
            return Status::INVALID_QUEUE_SIZE;
        }
        if vector >= MSIX_VECTORS {
            return Status::INVALID_INTERRUPT_VECTOR;
        }
        if cdw11 & CREATE_CONTIGUOUS == 0 || base == 0 || !base.is_multiple_of(PAGE_BYTES) {
            return Status::INVALID_FIELD;
        }
        self.completion_queues[id] = Some(CompletionQueue {
            base,
            entries: entries as u16,
            head: 0,
            tail: 0,
            phase: true,
            interrupts: cdw11 & CREATE_CQ_INTERRUPTS != 0,
            vector: vector as u16,
        });
        Status::SUCCESS
    }

    fn create_submission_queue(&mut self, entry: &[u8], cdw10: u32, cdw11: u32) -> Status {
        let id = (cdw10 & 0xffff) as usize;
        let entries = (cdw10 >> CREATE_UPPER_SHIFT) + 1;
        let completion = (cdw11 >> CREATE_UPPER_SHIFT) as usize;
        let base = qword(entry, SQE_PRP1);
        if id == ADMIN_QUEUE || id > MAX_IO_QUEUES || self.submission_queues[id].is_some() {
            return Status::INVALID_QUEUE_ID;
        }
        if completion == ADMIN_QUEUE
            || completion > MAX_IO_QUEUES
            || self.completion_queues[completion].is_none()
        {
            return Status::COMPLETION_QUEUE_INVALID;
        }
        if !(2..=MAX_QUEUE_ENTRIES).contains(&entries) {
            return Status::INVALID_QUEUE_SIZE;
        }
        if cdw11 & CREATE_CONTIGUOUS == 0 || base == 0 || !base.is_multiple_of(PAGE_BYTES) {
            return Status::INVALID_FIELD;
        }
        self.submission_queues[id] = Some(SubmissionQueue {
            base,
            entries: entries as u16,
            head: 0,
            tail: 0,
            completion_queue: completion as u16,
        });
        Status::SUCCESS
    }

    fn delete_submission_queue(&mut self, cdw10: u32) -> Status {
        let id = (cdw10 & 0xffff) as usize;
        if id == ADMIN_QUEUE || id > MAX_IO_QUEUES || self.submission_queues[id].is_none() {
            return Status::INVALID_QUEUE_ID;
        }
        self.submission_queues[id] = None;
        // Those a full completion queue still held back: the next queue of this ID must not get
        // the completion of a command it never had.
        self.disk
            .forget_finished(|command| command.submission_queue == id);
        Status::SUCCESS
    }

    fn delete_completion_queue(&mut self, cdw10: u32) -> Status {
        let id = (cdw10 & 0xffff) as usize;
        if id == ADMIN_QUEUE || id > MAX_IO_QUEUES || self.completion_queues[id].is_none() {
            return Status::INVALID_QUEUE_ID;
        }
        let in_use = self
            .submission_queues
            .iter()
            .flatten()
            .any(|queue| queue.completion_queue as usize == id);
        if in_use {
            return Status::INVALID_QUEUE_DELETION;
        }
        self.completion_queues[id] = None;
        Status::SUCCESS
    }

    fn get_log_page(
        &mut self,
        entry: &[u8],
        cdw10: u32,
        cdw11: u32,
        mem: &mut GuestMem,
    ) -> Outcome {
        // NUMD is 0-based dwords: NUMDL in CDW10 31:16, NUMDU in CDW11 15:0.
        let dwords = ((cdw10 >> 16) as u64 | ((cdw11 & 0xffff) as u64) << 16) + 1;
        let offset = qword(entry, SQE_CDW10 + 8);
        let page = match cdw10 & 0xff {
            LOG_ERROR => vec![0; ERROR_LOG_ENTRY_BYTES],
            LOG_HEALTH => identify::health_log(),
            LOG_FIRMWARE => identify::firmware_log(),
            _ => return done(Status::INVALID_LOG_PAGE),
        };
        let length = dwords * 4;
        if length > MAX_TRANSFER_BYTES || !offset.is_multiple_of(4) {
            return done(Status::INVALID_FIELD);
        }
        // Past the end of the page reads as zeros.
        let mut data = vec![0u8; length as usize];
        if let Some(rest) = page.get(offset.min(page.len() as u64) as usize..) {
            let count = rest.len().min(data.len());
            data[..count].copy_from_slice(&rest[..count]);
        }
        done(copy_to_guest(entry, &data, mem))
    }

    fn set_features(&mut self, cdw10: u32, cdw11: u32) -> Outcome {
        if cdw10 & FEATURE_SAVE != 0 {
            return done(Status::FEATURE_NOT_SAVEABLE);
        }
        let feature = cdw10 & 0xff;
        let value = match feature {
            FEATURE_NUMBER_OF_QUEUES => identify::queue_counts(cdw11),
            _ => cdw11,
        };
        let Some(slot) = self.features.slot(feature) else {
            return done(Status::INVALID_FIELD);
        };
        *slot = value;
        Some((Status::SUCCESS, value))
    }

    fn get_features(&mut self, cdw10: u32) -> Outcome {
        let feature = cdw10 & 0xff;
        let select = (cdw10 >> FEATURE_SELECT_SHIFT) & 7;
        let mut defaults = Features::DEFAULT;
        let value = match select {
            FEATURE_SELECT_CAPABILITIES => {
                return match defaults.slot(feature) {
                    Some(_) => Some((Status::SUCCESS, FEATURE_CHANGEABLE)),
                    None => done(Status::INVALID_FIELD),
                };
            }
            FEATURE_SELECT_DEFAULT | FEATURE_SELECT_SAVED => defaults.slot(feature).copied(),
            _ => self.features.slot(feature).copied(),
        };
        match value {
            Some(value) => Some((Status::SUCCESS, value)),
            None => done(Status::INVALID_FIELD),
        }
    }

    /// `None` when the disk's worker has the command and will complete it.
    fn io(&mut self, entry: &[u8], queue: usize, mem: &mut GuestMem) -> Outcome {
        if (dword(entry, 0) >> CDW0_PSDT_SHIFT) & CDW0_PSDT_MASK != 0 {
            return done(Status::INVALID_FIELD);
        }
        if dword(entry, SQE_NSID) != NAMESPACE_ID {
            return done(Status::INVALID_NAMESPACE);
        }
        let first = qword(entry, SQE_CDW10);
        let count = (dword(entry, SQE_CDW10 + 8) & NLB_MASK) as u64 + 1;
        let in_range = first
            .checked_add(count)
            .is_some_and(|end| end <= self.blocks());
        let bytes = count * LBA_BYTES;
        let (operation, segments) = match entry[0] {
            IO_FLUSH => (DiskOperation::Flush, Vec::new()),
            IO_READ | IO_WRITE | IO_WRITE_ZEROES if !in_range => {
                return done(Status::LBA_OUT_OF_RANGE);
            }
            IO_WRITE | IO_WRITE_ZEROES if self.disk.read_only() => {
                return done(Status::NAMESPACE_WRITE_PROTECTED);
            }
            IO_READ | IO_WRITE => {
                if bytes > MAX_TRANSFER_BYTES {
                    return done(Status::INVALID_FIELD);
                }
                let list = prp_segments(mem, qword(entry, SQE_PRP1), qword(entry, SQE_PRP2), bytes);
                match (entry[0], list) {
                    (_, Err(status)) => return done(status),
                    (IO_READ, Ok(segments)) => (DiskOperation::Read, segments),
                    (_, Ok(segments)) => (DiskOperation::Write, segments),
                }
            }
            IO_WRITE_ZEROES => (DiskOperation::Write, Vec::new()),
            // Deallocation is a hint; the blocks keep their data, as Identify allows (DLFEAT 0).
            IO_DATASET_MANAGEMENT => return done(Status::SUCCESS),
            _ => return done(Status::INVALID_OPCODE),
        };
        // A flush has no block address: those dwords are reserved, and nothing checked them.
        let (offset, length) = match operation {
            DiskOperation::Flush => (0, 0),
            _ => (first * LBA_BYTES, bytes as usize),
        };
        // With the write cache turned off the driver sends no flushes: every write is durable.
        let durable =
            dword(entry, SQE_CDW10 + 8) & FORCE_UNIT_ACCESS != 0 || !self.write_cache_enabled();
        let operation = match operation {
            DiskOperation::Write if durable => DiskOperation::DurableWrite,
            operation => operation,
        };
        let on_worker = self.disk.wants_worker(operation, length);
        let mut buffer = if on_worker {
            vec![0; length]
        } else {
            core::mem::take(&mut self.scratch)
        };
        // Grown, never shrunk. What it held before is left in it.
        if buffer.len() < length {
            buffer.resize(length, 0);
        }
        let data = &mut buffer[..length];
        if entry[0] == IO_WRITE_ZEROES {
            data.fill(0);
        } else if operation.is_write() && !gather(mem, &segments, data) {
            self.keep_scratch(buffer);
            return done(Status::DATA_TRANSFER_ERROR);
        }
        if on_worker {
            let command = QueuedCommand {
                submission_queue: queue,
                command_id: dword(entry, 0) >> CDW0_COMMAND_ID_SHIFT,
                operation,
                segments,
            };
            self.disk
                .submit(DiskJob::new(operation, offset, buffer, command));
            return None;
        }
        let result = operation.run(self.disk.disk().backend.as_mut(), offset, data);
        let status = match (operation, result) {
            (DiskOperation::Read, Ok(())) => scatter(mem, &segments, data),
            (DiskOperation::Read, Err(_)) => Status::UNRECOVERED_READ_ERROR,
            (_, Ok(())) => Status::SUCCESS,
            (_, Err(_)) => Status::WRITE_FAULT,
        };
        self.keep_scratch(buffer);
        done(status)
    }

    /// Takes the buffer of a command served in place back for the next one, unless Write Zeroes,
    /// which MDTS does not bound, made it up to 32 MiB.
    fn keep_scratch(&mut self, buffer: Vec<u8>) {
        if buffer.len() as u64 <= MAX_TRANSFER_BYTES {
            self.scratch = buffer;
        }
    }
}

fn scatter(mem: &mut GuestMem, segments: &[(u64, usize)], data: &[u8]) -> Status {
    let mut done_bytes = 0;
    for &(address, length) in segments {
        if !mem.write(address, &data[done_bytes..done_bytes + length]) {
            return Status::DATA_TRANSFER_ERROR;
        }
        done_bytes += length;
    }
    Status::SUCCESS
}

fn gather(mem: &GuestMem, segments: &[(u64, usize)], data: &mut [u8]) -> bool {
    let mut done_bytes = 0;
    segments.iter().all(|&(address, length)| {
        let piece = &mut data[done_bytes..done_bytes + length];
        done_bytes += length;
        mem.read(address, piece)
    })
}

fn mask(size: u8) -> u64 {
    match size {
        8 => u64::MAX,
        size => (1u64 << (8 * size as u32)) - 1,
    }
}

fn set_low(register: u64, value: u32) -> u64 {
    (register & !0xffff_ffff) | value as u64
}

fn set_high(register: u64, value: u32) -> u64 {
    (register & 0xffff_ffff) | (value as u64) << 32
}

fn dword(entry: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(entry[at..at + 4].try_into().unwrap())
}

fn qword(entry: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(entry[at..at + 8].try_into().unwrap())
}

/// Writes `data` through the command's PRPs.
fn copy_to_guest(entry: &[u8], data: &[u8], mem: &mut GuestMem) -> Status {
    let segments = match prp_segments(
        mem,
        qword(entry, SQE_PRP1),
        qword(entry, SQE_PRP2),
        data.len() as u64,
    ) {
        Ok(segments) => segments,
        Err(status) => return status,
    };
    let mut offset = 0;
    for (address, length) in segments {
        if !mem.write(address, &data[offset..offset + length]) {
            return Status::DATA_TRANSFER_ERROR;
        }
        offset += length;
    }
    Status::SUCCESS
}

/// The guest memory a transfer of `length` bytes covers (NVMe 1.4, 4.3): PRP1 up to its page's
/// end, then PRP2 as the second page, or as a PRP list when more than two pages are needed. A
/// list's last entry chains to the next list page while more than that page's worth remains.
/// Every entry but PRP1 must be page aligned. `length` is at most `MAX_TRANSFER_BYTES`, which
/// bounds the walk.
fn prp_segments(
    mem: &GuestMem,
    prp1: u64,
    prp2: u64,
    length: u64,
) -> Result<Vec<(u64, usize)>, Status> {
    let mut segments = Vec::new();
    let first = length.min(PAGE_BYTES - prp1 % PAGE_BYTES);
    segments.push((prp1, first as usize));
    let mut remaining = length - first;
    if remaining == 0 {
        return Ok(segments);
    }
    if remaining <= PAGE_BYTES {
        if !prp2.is_multiple_of(PAGE_BYTES) {
            return Err(Status::PRP_OFFSET_INVALID);
        }
        segments.push((prp2, remaining as usize));
        return Ok(segments);
    }
    if !prp2.is_multiple_of(PRP_BYTES) {
        return Err(Status::PRP_OFFSET_INVALID);
    }
    let mut list = prp2;
    while remaining > 0 {
        // The rest of the list's page, or as many entries as the transfer still needs.
        let room = (PAGE_BYTES - list % PAGE_BYTES) / PRP_BYTES;
        let entries = remaining.div_ceil(PAGE_BYTES).min(room);
        let mut page = [0u8; PAGE_BYTES as usize];
        let page = &mut page[..(entries * PRP_BYTES) as usize];
        if !mem.read(list, page) {
            return Err(Status::DATA_TRANSFER_ERROR);
        }
        for index in 0..entries {
            let pointer = qword(page, (index * PRP_BYTES) as usize);
            if !pointer.is_multiple_of(PAGE_BYTES) {
                return Err(Status::PRP_OFFSET_INVALID);
            }
            if index == room - 1 && remaining > PAGE_BYTES {
                list = pointer;
                break;
            }
            let length = remaining.min(PAGE_BYTES);
            match segments.last_mut() {
                // Large folios and buffers in huge pages come as runs of adjacent pages.
                Some((address, bytes)) if address.checked_add(*bytes as u64) == Some(pointer) => {
                    *bytes += length as usize
                }
                _ => segments.push((pointer, length as usize)),
            }
            remaining -= length;
            if remaining == 0 {
                break;
            }
        }
    }
    Ok(segments)
}

#[cfg(test)]
mod tests;
