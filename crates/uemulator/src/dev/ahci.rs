//! An AHCI 1.3 SATA controller with six ports, each empty, an ATA disk or an ATAPI CD/DVD drive:
//! how the modern base's install disc reaches Windows' inbox `storahci` (NVMe has no optical
//! drives), and what `--disk-bus sata` puts disks on (`docs/plans/44-windows-11.md`). The PCI
//! function around it is `ahci/function.rs`; the ATA and ATAPI command sets are `ata.rs`, shared
//! with the IDE controller.
//!
//! A command runs when the driver sets its bit in PxCI with the port started, on the vCPU that
//! wrote it, as NVMe's run at the doorbell: nothing but a flush is in flight between register
//! writes, so commands complete in slot order and a snapshot holds no command state. With a
//! thread per vCPU a flush runs on the disk's worker (`disk_port.rs`), its port busy and its bit
//! in PxCI set until `complete_flushes`. No NCQ (IDENTIFY does
//! not offer it), no port multipliers, no staggered spin-up, INTx only.
//!
//! Registers and structures follow AHCI 1.3.1; which FIS a command's result lands in follows the
//! SATA protocols (PIO data-in ends with the PIO Setup FIS, everything else with a Register FIS),
//! which is where Linux's `ahci` reads a command's result.

use crate::disk::Disk;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;

use super::ata::*;
use super::disk_port::{DiskJob, DiskOperation, DiskPort, JobNotifier};
use super::guestmem::GuestMem;

pub(crate) mod function;

pub(crate) const PORTS: usize = 6;
/// The register block: the generic host control, then 80h per port from 100h. A page, though
/// 100h + 6 * 80h would do, as hardware has.
pub(crate) const BAR_BYTES: u64 = 0x1000;
const PORT_REGISTERS: u64 = 0x100;
const PORT_STRIDE: u64 = 0x80;

const REG_CAP: u64 = 0x00;
const REG_GHC: u64 = 0x04;
const REG_IS: u64 = 0x08;
const REG_PI: u64 = 0x0c;
const REG_VS: u64 = 0x10;
/// AHCI 1.3.
const VERSION: u32 = 0x0001_0300;
/// CAP: NP (ports less one) in 4:0, NCS (command slots less one) in 12:8, SAM (AHCI only, so
/// GHC.AE reads as one) bit 18, ISS (3 Gb/s) in 23:20, SCLO (command list override) bit 24, S64A
/// bit 31: the modern base's RAM goes past 4 GiB, and every address field has its upper half.
const COMMAND_SLOTS: usize = 32;
const CAP_AHCI_ONLY: u32 = 1 << 18;
const CAP_SPEED_GEN2: u32 = 2 << 20;
const CAP_COMMAND_LIST_OVERRIDE: u32 = 1 << 24;
const CAP_64_BIT: u32 = 1 << 31;
const CAPABILITIES: u32 = (PORTS as u32 - 1)
    | (COMMAND_SLOTS as u32 - 1) << 8
    | CAP_AHCI_ONLY
    | CAP_SPEED_GEN2
    | CAP_COMMAND_LIST_OVERRIDE
    | CAP_64_BIT;
const GHC_RESET: u32 = 1;
const GHC_INTERRUPT_ENABLE: u32 = 1 << 1;
const GHC_AHCI_ENABLE: u32 = 1 << 31;
const PORTS_IMPLEMENTED: u32 = (1 << PORTS) - 1;

const PORT_CLB: u64 = 0x00;
const PORT_CLBU: u64 = 0x04;
const PORT_FB: u64 = 0x08;
const PORT_FBU: u64 = 0x0c;
const PORT_IS: u64 = 0x10;
const PORT_IE: u64 = 0x14;
const PORT_CMD: u64 = 0x18;
const PORT_TFD: u64 = 0x20;
const PORT_SIG: u64 = 0x24;
const PORT_SSTS: u64 = 0x28;
const PORT_SCTL: u64 = 0x2c;
const PORT_SERR: u64 = 0x30;
const PORT_CI: u64 = 0x38;

/// PxIS bits: a Register FIS, a PIO Setup FIS, a descriptor with its I bit done, a task file
/// error. The others never happen here.
const INTERRUPT_REGISTER_FIS: u32 = 1;
const INTERRUPT_PIO_SETUP_FIS: u32 = 1 << 1;
const INTERRUPT_DESCRIPTOR: u32 = 1 << 5;
const INTERRUPT_TASK_FILE_ERROR: u32 = 1 << 30;
const PORT_IE_WRITABLE: u32 = 0xfdc0_007f;

/// PxCMD: ST, SUD and POD (spun up and powered, read-only without staggered spin-up and cold
/// presence detection), CLO, FRE, FR and CR (which follow FRE and ST at once: nothing here takes
/// time to stop), ATAPI and the link power bits the driver may set.
const CMD_START: u32 = 1;
const CMD_SPIN_UP: u32 = 1 << 1;
const CMD_POWER_ON: u32 = 1 << 2;
const CMD_COMMAND_LIST_OVERRIDE: u32 = 1 << 3;
const CMD_FIS_RECEIVE: u32 = 1 << 4;
const CMD_CURRENT_SLOT_SHIFT: u32 = 8;
const CMD_FIS_RUNNING: u32 = 1 << 14;
const CMD_LIST_RUNNING: u32 = 1 << 15;
const CMD_WRITABLE: u32 = CMD_START | CMD_FIS_RECEIVE | 0x0f00_0000 | 0xf000_0000;
/// ICC reads back as idle once the "transition" completes, which is at once.
const CMD_INTERFACE_COMMUNICATION: u32 = 0xf000_0000;

/// PxSSTS with a device: DET 3 (present, link up), SPD 1, IPM 1 (active).
const SSTS_PRESENT: u32 = 0x113;
const SCTL_DETECTION_MASK: u32 = 0xf;
const SCTL_DETECTION_RESET: u32 = 1;
/// PxSIG: what the device's signature Register FIS says it is (ATA8-ACS 4.3).
const SIGNATURE_DISK: u32 = 0x0000_0101;
const SIGNATURE_EMPTY: u32 = 0xffff_ffff;

/// Command header (32 bytes per slot): DW0 with CFL (FIS length in dwords) 4:0, A (ATAPI) bit 5,
/// W bit 6, PRDTL 31:16; DW1 the PRD byte count the HBA writes back; DW2-3 the table's address.
const HEADER_BYTES: u64 = 32;
const HEADER_ATAPI: u32 = 1 << 5;
const HEADER_PRDT_LENGTH_SHIFT: u32 = 16;
const HEADER_BYTE_COUNT: u64 = 4;
const HEADER_TABLE: u64 = 8;
/// Command table: the command FIS, the ATAPI command at 40h, the PRDT at 80h, 16 bytes a PRD
/// (address, upper address, reserved, then DBC 21:0 as the byte count less one).
const TABLE_COMMAND_FIS_BYTES: usize = 64;
const TABLE_ATAPI_COMMAND: u64 = 0x40;
const TABLE_PRDT: u64 = 0x80;
const PRD_BYTES: u64 = 16;
const PRD_BYTE_COUNT_MASK: u32 = 0x003f_ffff;
const PRD_INTERRUPT: u32 = 1 << 31;
/// The received FIS area (256 bytes): the PIO Setup FIS at 20h, the Register FIS at 40h.
const RECEIVED_PIO_SETUP: u64 = 0x20;
const RECEIVED_REGISTER: u64 = 0x40;

const FIS_REGISTER_HOST_TO_DEVICE: u8 = 0x27;
const FIS_REGISTER_DEVICE_TO_HOST: u8 = 0x34;
const FIS_PIO_SETUP: u8 = 0x5f;
const FIS_COMMAND: u8 = 0x80;
const FIS_INTERRUPT: u8 = 0x40;
const FIS_TO_HOST: u8 = 0x20;
const CONTROL_SOFT_RESET: u8 = 0x04;
const DEVICE_LBA: u8 = 0x40;

/// Data moves between the disk and the PRDT through a buffer of this size, so a PRDT that
/// describes gigabytes never makes the host allocate them. Linux's largest request is about this.
const CHUNK_BYTES: usize = 1 << 20;

/// What a device holds: its storage and what its commands left behind.
#[derive(Snapshot)]
struct AhciDrive {
    #[snapshot(skip)]
    disk: DiskPort<()>,
    atapi: bool,
    /// Among the disks, or among the CD/DVD drives.
    #[snapshot(skip)]
    index: usize,
    /// READ/WRITE MULTIPLE's block size; it only matters to IDENTIFY word 59 here.
    multiple_sectors: u16,
    /// The last packet command's sense: key, additional sense code.
    sense: (u8, u8),
    /// The transfer buffer, kept between commands and grown to the largest piece so far.
    #[snapshot(skip)]
    scratch: Vec<u8>,
}

impl AhciDrive {
    /// The first `size` bytes of the transfer buffer, with whatever it last held, and the disk.
    fn buffer(&mut self, size: usize) -> (&mut [u8], &DiskPort<()>) {
        if self.scratch.len() < size {
            self.scratch.resize(size, 0);
        }
        (&mut self.scratch[..size], &self.disk)
    }

    /// Reads `left` bytes at `offset` of the disk into the PRDT. False when the disk fails.
    fn read_to_guest(
        &mut self,
        mut offset: u64,
        mut left: usize,
        transfer: &mut Transfer,
        mem: &mut GuestMem,
    ) -> bool {
        while left > 0 {
            let size = left.min(CHUNK_BYTES);
            let (buffer, disk) = self.buffer(size);
            if disk.disk().backend.read_at(offset, buffer).is_err() {
                return false;
            }
            // A PRDT shorter than the command: the rest is never sent.
            if transfer.scatter(buffer, mem) < size {
                break;
            }
            offset += size as u64;
            left -= size;
        }
        true
    }

    fn sectors(&self) -> u64 {
        let bytes = if self.atapi {
            CD_SECTOR_BYTES
        } else {
            ATA_SECTOR_BYTES
        };
        self.disk.capacity() / bytes as u64
    }

    fn signature(&self) -> u32 {
        let (mid, high) = ATAPI_SIGNATURE;
        if self.atapi {
            (high as u32) << 24 | (mid as u32) << 16 | SIGNATURE_DISK
        } else {
            SIGNATURE_DISK
        }
    }
}

#[derive(Snapshot)]
struct Port {
    drive: Option<AhciDrive>,
    command_list: u64,
    fis_base: u64,
    interrupt_status: u32,
    interrupt_enable: u32,
    command: u32,
    task_file: u32,
    signature: u32,
    status: u32,
    control: u32,
    error: u32,
    commands_issued: u32,
    /// A command failed: the HBA fetches nothing more until the driver stops the port
    /// (AHCI 1.3.1 6.2.2.1).
    halted: bool,
    /// The slot whose flush the disk's worker has: the port runs nothing else until it is back.
    /// Never set in a snapshot, which is taken with the disks settled.
    #[snapshot(skip)]
    flushing: Option<usize>,
    /// Soft reset asserted by a control FIS, until one clears it.
    in_soft_reset: bool,
}

/// The task file a command leaves: status, error, and the registers its Register FIS returns.
#[derive(Clone, Copy, Default)]
struct TaskFile {
    status: u8,
    error: u8,
    count: u16,
    lba: u64,
    device: u8,
}

impl TaskFile {
    fn ok() -> TaskFile {
        TaskFile {
            status: STATUS_DRDY | STATUS_DSC,
            ..TaskFile::default()
        }
    }

    fn abort() -> TaskFile {
        TaskFile {
            status: STATUS_DRDY | STATUS_ERR,
            error: ERROR_ABRT,
            ..TaskFile::default()
        }
    }

    /// The signature a device returns after a reset: the PxSIG bytes in count and LBA.
    fn signature(signature: u32) -> TaskFile {
        TaskFile {
            status: if signature == SIGNATURE_DISK {
                STATUS_DRDY | STATUS_DSC
            } else {
                0
            },
            error: DIAGNOSTIC_PASSED,
            count: signature as u8 as u16,
            lba: (signature >> 8) as u64,
            device: 0,
        }
    }
}

/// How a command ends: which FIS carries its result, and whether it failed.
enum Ending {
    Register(TaskFile),
    PioSetup(TaskFile),
    /// No FIS: a control FIS asserting soft reset.
    Silent,
    /// The disk's worker has it.
    Pending,
}

impl Port {
    fn new(drive: Option<AhciDrive>) -> Port {
        let mut port = Port {
            drive,
            command_list: 0,
            fis_base: 0,
            interrupt_status: 0,
            interrupt_enable: 0,
            command: CMD_SPIN_UP | CMD_POWER_ON,
            task_file: 0,
            signature: SIGNATURE_EMPTY,
            status: 0,
            control: 0,
            error: 0,
            commands_issued: 0,
            halted: false,
            flushing: None,
            in_soft_reset: false,
        };
        port.link_up();
        port
    }

    /// What the end of a COMRESET leaves: the link up and the device's signature in PxSIG and
    /// PxTFD, or nothing on an empty port.
    fn link_up(&mut self) {
        let Some(drive) = &self.drive else {
            self.status = 0;
            self.signature = SIGNATURE_EMPTY;
            self.task_file = 0x7f;
            return;
        };
        self.status = SSTS_PRESENT;
        self.signature = drive.signature();
        let result = TaskFile::signature(self.signature);
        self.task_file = result.status as u32 | (result.error as u32) << 8;
        if let Some(drive) = &mut self.drive {
            drive.sense = (0, 0);
        }
    }

    fn started(&self) -> bool {
        self.command & CMD_START != 0
    }

    fn read(&self, offset: u64) -> u32 {
        match offset {
            PORT_CLB => self.command_list as u32,
            PORT_CLBU => (self.command_list >> 32) as u32,
            PORT_FB => self.fis_base as u32,
            PORT_FBU => (self.fis_base >> 32) as u32,
            PORT_IS => self.interrupt_status,
            PORT_IE => self.interrupt_enable,
            PORT_CMD => {
                let mut command = self.command;
                if command & CMD_START != 0 {
                    command |= CMD_LIST_RUNNING;
                }
                if command & CMD_FIS_RECEIVE != 0 {
                    command |= CMD_FIS_RUNNING;
                }
                command
            }
            PORT_TFD => self.task_file,
            PORT_SIG => self.signature,
            PORT_SSTS => self.status,
            PORT_SCTL => self.control,
            PORT_SERR => self.error,
            PORT_CI => self.commands_issued,
            _ => 0,
        }
    }

    fn write(&mut self, offset: u64, value: u32, mem: &mut GuestMem) {
        match offset {
            // 1 KiB and 256-byte alignment: the low bits are reserved.
            PORT_CLB => {
                self.command_list = (self.command_list & !0xffff_ffff) | (value & !0x3ff) as u64
            }
            PORT_CLBU => {
                self.command_list = (self.command_list & 0xffff_ffff) | (value as u64) << 32
            }
            PORT_FB => self.fis_base = (self.fis_base & !0xffff_ffff) | (value & !0xff) as u64,
            PORT_FBU => self.fis_base = (self.fis_base & 0xffff_ffff) | (value as u64) << 32,
            PORT_IS => self.interrupt_status &= !value,
            PORT_IE => self.interrupt_enable = value & PORT_IE_WRITABLE,
            PORT_CMD => self.write_command(value, mem),
            PORT_SCTL => {
                let was_resetting = self.control & SCTL_DETECTION_MASK == SCTL_DETECTION_RESET;
                self.control = value;
                if value & SCTL_DETECTION_MASK == SCTL_DETECTION_RESET {
                    // COMRESET asserted: the link drops until it is released.
                    self.status = 0;
                    self.task_file = (STATUS_BUSY as u32) | 0x7f;
                } else if was_resetting {
                    self.link_up();
                    self.post_signature(mem);
                }
            }
            PORT_SERR => self.error &= !value,
            PORT_CI if self.started() => {
                self.commands_issued |= value;
                self.run(mem);
            }
            _ => {}
        }
    }

    fn write_command(&mut self, value: u32, mem: &mut GuestMem) {
        let was_started = self.started();
        self.command = (self.command & !CMD_WRITABLE) | (value & CMD_WRITABLE);
        self.command &= !CMD_INTERFACE_COMMUNICATION;
        if value & CMD_COMMAND_LIST_OVERRIDE != 0 {
            // Clears BSY and DRQ so a port whose device hangs can be started again.
            self.task_file &= !((STATUS_BUSY | STATUS_DRQ) as u32);
        }
        if was_started && !self.started() {
            // Stopping the port drops every issued command (AHCI 1.3.1 3.3.14).
            self.abandon_flush();
            self.commands_issued = 0;
            self.halted = false;
            self.command &= !(0x1f << CMD_CURRENT_SLOT_SHIFT);
        }
        if !was_started && self.started() {
            self.run(mem);
        }
    }

    /// The signature Register FIS a device sends at the end of a reset.
    fn post_signature(&mut self, mem: &mut GuestMem) {
        if self.drive.is_some() {
            let result = TaskFile::signature(self.signature);
            self.post_register(result, mem);
            self.interrupt_status |= INTERRUPT_REGISTER_FIS;
        }
    }

    /// Runs every issued command, lowest slot first, until none is left or one fails.
    fn run(&mut self, mem: &mut GuestMem) {
        while !self.halted && self.flushing.is_none() && self.commands_issued != 0 && self.started()
        {
            let slot = self.commands_issued.trailing_zeros() as usize;
            self.command = (self.command & !(0x1f << CMD_CURRENT_SLOT_SHIFT))
                | (slot as u32) << CMD_CURRENT_SLOT_SHIFT;
            let failed = self.execute(slot, mem);
            if self.flushing.is_none() {
                self.complete(slot, failed);
            }
        }
    }

    /// Takes a command that has run off PxCI, or halts the port on its error.
    fn complete(&mut self, slot: usize, failed: bool) {
        if failed {
            self.halted = true;
            self.interrupt_status |= INTERRUPT_TASK_FILE_ERROR;
        } else {
            self.commands_issued &= !(1 << slot);
        }
    }

    /// Ends the flush the disk's worker has run, if it has, and goes on with the commands that
    /// waited behind it.
    fn complete_flush(&mut self, mem: &mut GuestMem) {
        if self.flushing.is_none() {
            return;
        }
        let finished = self
            .drive
            .as_mut()
            .and_then(|drive| drive.disk.take_finished());
        let (Some(job), Some(slot)) = (finished, self.flushing) else {
            return;
        };
        self.flushing = None;
        let result = if job.succeeded {
            TaskFile::ok()
        } else {
            TaskFile::abort()
        };
        let failed = self.end(Ending::Register(result), 0, mem);
        self.complete(slot, failed);
        self.run(mem);
    }

    /// The driver drops the commands it issued: the flush runs to its end, and nobody hears.
    fn abandon_flush(&mut self) {
        if self.flushing.take().is_some()
            && let Some(drive) = &mut self.drive
        {
            drive.disk.abandon();
        }
    }

    /// One command slot. True when it failed with an error in the task file.
    fn execute(&mut self, slot: usize, mem: &mut GuestMem) -> bool {
        let header_at = self.command_list + slot as u64 * HEADER_BYTES;
        let (Some(header), Some(table_low), Some(table_high)) = (
            mem.try_read_u32(header_at),
            mem.try_read_u32(header_at + HEADER_TABLE),
            mem.try_read_u32(header_at + HEADER_TABLE + 4),
        ) else {
            return self.fail(TaskFile::abort(), mem);
        };
        let table = (table_low & !0x7f) as u64 | (table_high as u64) << 32;
        let mut fis = [0u8; TABLE_COMMAND_FIS_BYTES];
        if !mem.read(table, &mut fis) || fis[0] != FIS_REGISTER_HOST_TO_DEVICE {
            return self.fail(TaskFile::abort(), mem);
        }
        let prdt = Prdt {
            base: table + TABLE_PRDT,
            entries: (header >> HEADER_PRDT_LENGTH_SHIFT) as usize,
        };
        let mut packet = [0u8; PACKET_BYTES];
        if header & HEADER_ATAPI != 0 && !mem.read(table + TABLE_ATAPI_COMMAND, &mut packet) {
            return self.fail(TaskFile::abort(), mem);
        }
        let (ending, moved, interrupt) = if fis[1] & FIS_COMMAND == 0 {
            (self.control_fis(fis[15]), 0, false)
        } else {
            let mut transfer = Transfer::new(prdt);
            let ending = self.ata_command(&fis, &packet, &mut transfer, mem);
            (ending, transfer.moved, transfer.interrupt)
        };
        mem.write_u32(header_at + HEADER_BYTE_COUNT, moved as u32);
        if interrupt {
            self.interrupt_status |= INTERRUPT_DESCRIPTOR;
        }
        if matches!(ending, Ending::Pending) {
            self.flushing = Some(slot);
            self.task_file |= STATUS_BUSY as u32;
        }
        self.end(ending, moved, mem)
    }

    /// What a command leaves in the port and the received FIS area. True when it failed.
    fn end(&mut self, ending: Ending, moved: usize, mem: &mut GuestMem) -> bool {
        match ending {
            Ending::Silent | Ending::Pending => false,
            Ending::Register(result) | Ending::PioSetup(result)
                if result.status & STATUS_ERR != 0 =>
            {
                self.fail(result, mem)
            }
            Ending::Register(result) => {
                self.finish(result);
                self.post_register(result, mem);
                self.interrupt_status |= INTERRUPT_REGISTER_FIS;
                false
            }
            Ending::PioSetup(result) => {
                self.finish(result);
                self.post_pio_setup(result, moved, mem);
                self.interrupt_status |= INTERRUPT_PIO_SETUP_FIS;
                false
            }
        }
    }

    fn finish(&mut self, result: TaskFile) {
        self.task_file = result.status as u32 | (result.error as u32) << 8;
    }

    fn fail(&mut self, result: TaskFile, mem: &mut GuestMem) -> bool {
        self.finish(result);
        self.post_register(result, mem);
        self.interrupt_status |= INTERRUPT_REGISTER_FIS;
        true
    }

    /// A Register FIS with C clear: device control. Asserting SRST holds the device in reset;
    /// clearing it ends the reset with the signature, as on a parallel cable.
    fn control_fis(&mut self, control: u8) -> Ending {
        if control & CONTROL_SOFT_RESET != 0 {
            self.in_soft_reset = true;
            return Ending::Silent;
        }
        if !core::mem::take(&mut self.in_soft_reset) {
            return Ending::Silent;
        }
        self.link_up();
        Ending::Register(TaskFile::signature(self.signature))
    }

    fn received_fis_enabled(&self) -> bool {
        self.command & CMD_FIS_RECEIVE != 0 && self.fis_base != 0
    }

    fn post_register(&self, result: TaskFile, mem: &mut GuestMem) {
        if !self.received_fis_enabled() {
            return;
        }
        let mut fis = [0u8; 20];
        fis[0] = FIS_REGISTER_DEVICE_TO_HOST;
        fis[1] = FIS_INTERRUPT;
        fis[2] = result.status;
        fis[3] = result.error;
        put_lba(&mut fis, result.lba);
        fis[7] = result.device;
        fis[12..14].copy_from_slice(&result.count.to_le_bytes());
        mem.write(self.fis_base + RECEIVED_REGISTER, &fis);
    }

    fn post_pio_setup(&self, result: TaskFile, moved: usize, mem: &mut GuestMem) {
        if !self.received_fis_enabled() {
            return;
        }
        let mut fis = [0u8; 20];
        fis[0] = FIS_PIO_SETUP;
        fis[1] = FIS_INTERRUPT | FIS_TO_HOST;
        // The status while data moves is DRQ; the one the command ends with is E_Status.
        fis[2] = STATUS_DRDY | STATUS_DRQ;
        fis[3] = result.error;
        put_lba(&mut fis, result.lba);
        fis[7] = result.device;
        fis[12..14].copy_from_slice(&result.count.to_le_bytes());
        fis[15] = result.status;
        fis[16..18].copy_from_slice(&(moved.min(u16::MAX as usize) as u16).to_le_bytes());
        mem.write(self.fis_base + RECEIVED_PIO_SETUP, &fis);
    }

    fn ata_command(
        &mut self,
        fis: &[u8; TABLE_COMMAND_FIS_BYTES],
        packet: &[u8; PACKET_BYTES],
        transfer: &mut Transfer,
        mem: &mut GuestMem,
    ) -> Ending {
        let Some(drive) = &mut self.drive else {
            return Ending::Register(TaskFile::abort());
        };
        let command = fis[2];
        let lba28 = (fis[4] as u64 | (fis[5] as u64) << 8 | (fis[6] as u64) << 16)
            | ((fis[7] & 0x0f) as u64) << 24;
        let lba48 = fis[4] as u64
            | (fis[5] as u64) << 8
            | (fis[6] as u64) << 16
            | (fis[8] as u64) << 24
            | (fis[9] as u64) << 32
            | (fis[10] as u64) << 40;
        let count28 = match fis[12] {
            0 => LBA28_FULL_COUNT,
            count => count as u32,
        };
        let count48 = match u16::from_le_bytes([fis[12], fis[13]]) {
            0 => LBA48_FULL_COUNT,
            count => count as u32,
        };
        if drive.atapi {
            return atapi_command(drive, command, packet, transfer, mem);
        }
        match command {
            CMD_IDENTIFY => {
                let data = identify_disk(
                    drive.sectors(),
                    drive.multiple_sectors,
                    drive.index,
                    Link::Serial,
                );
                transfer.scatter(&data, mem);
                Ending::PioSetup(TaskFile::ok())
            }
            CMD_READ_DMA | CMD_READ_SECTORS | CMD_READ_SECTORS_NO_RETRY | CMD_READ_MULTIPLE => {
                disk_read(drive, lba28, count28, transfer, mem)
            }
            CMD_READ_DMA_EXT | CMD_READ_SECTORS_EXT | CMD_READ_MULTIPLE_EXT => {
                disk_read(drive, lba48, count48, transfer, mem)
            }
            CMD_WRITE_DMA | CMD_WRITE_SECTORS | CMD_WRITE_SECTORS_NO_RETRY | CMD_WRITE_MULTIPLE => {
                disk_write(drive, lba28, count28, transfer, mem)
            }
            CMD_WRITE_DMA_EXT | CMD_WRITE_SECTORS_EXT | CMD_WRITE_MULTIPLE_EXT => {
                disk_write(drive, lba48, count48, transfer, mem)
            }
            CMD_READ_VERIFY | CMD_READ_VERIFY_NO_RETRY | CMD_READ_VERIFY_EXT => {
                let (sector, count) = if command == CMD_READ_VERIFY_EXT {
                    (lba48, count48)
                } else {
                    (lba28, count28)
                };
                if sector + count as u64 > drive.sectors() {
                    return Ending::Register(TaskFile::abort());
                }
                Ending::Register(TaskFile::ok())
            }
            CMD_SET_MULTIPLE => {
                let count = fis[12] as u16;
                if count > MAX_MULTIPLE_SECTORS || !count.is_power_of_two() && count != 0 {
                    return Ending::Register(TaskFile::abort());
                }
                drive.multiple_sectors = count;
                Ending::Register(TaskFile::ok())
            }
            CMD_FLUSH_CACHE | CMD_FLUSH_CACHE_EXT => {
                if drive.disk.wants_worker(DiskOperation::Flush, 0) {
                    let job = DiskJob::new(DiskOperation::Flush, 0, Vec::new(), ());
                    drive.disk.submit(job);
                    return Ending::Pending;
                }
                let flushed = drive.disk.disk().backend.flush();
                match flushed {
                    Ok(()) => Ending::Register(TaskFile::ok()),
                    Err(_) => Ending::Register(TaskFile::abort()),
                }
            }
            CMD_CHECK_POWER_MODE => Ending::Register(TaskFile {
                count: POWER_MODE_ACTIVE as u16,
                ..TaskFile::ok()
            }),
            CMD_EXECUTE_DIAGNOSTIC => Ending::Register(TaskFile::signature(drive.signature())),
            CMD_SET_FEATURES if fis[3] == FEATURE_DISABLE_WRITE_CACHE => {
                Ending::Register(TaskFile::abort())
            }
            CMD_RECALIBRATE_FIRST..=CMD_RECALIBRATE_LAST
            | CMD_SEEK
            | CMD_INITIALIZE_DEVICE_PARAMETERS
            | CMD_SET_FEATURES
            | CMD_STANDBY_IMMEDIATE
            | CMD_IDLE_IMMEDIATE
            | CMD_STANDBY
            | CMD_IDLE => Ending::Register(TaskFile::ok()),
            _ => Ending::Register(TaskFile::abort()),
        }
    }
}

/// The ATA commands a packet device takes; IDENTIFY DEVICE aborts with the packet signature in
/// place, which is how drivers tell a packet device from a disk.
fn atapi_command(
    drive: &mut AhciDrive,
    command: u8,
    packet: &[u8; PACKET_BYTES],
    transfer: &mut Transfer,
    mem: &mut GuestMem,
) -> Ending {
    match command {
        CMD_IDENTIFY_PACKET => {
            transfer.scatter(&identify_packet_device(drive.index, Link::Serial), mem);
            Ending::PioSetup(TaskFile::ok())
        }
        CMD_PACKET => packet_ending(drive, packet, transfer, mem),
        CMD_DEVICE_RESET | CMD_EXECUTE_DIAGNOSTIC => {
            drive.sense = (0, 0);
            Ending::Register(TaskFile::signature(drive.signature()))
        }
        CMD_CHECK_POWER_MODE => Ending::Register(TaskFile {
            count: POWER_MODE_ACTIVE as u16,
            ..TaskFile::ok()
        }),
        CMD_SET_FEATURES | CMD_IDLE_IMMEDIATE | CMD_STANDBY_IMMEDIATE => {
            Ending::Register(TaskFile::ok())
        }
        _ => {
            let signature = TaskFile::signature(drive.signature());
            Ending::Register(TaskFile {
                count: signature.count,
                lba: signature.lba,
                ..TaskFile::abort()
            })
        }
    }
}

/// A PACKET command: the outcome `ata::packet_command` gives, carried out through the PRDT. The
/// Register FIS's count is the interrupt reason: I/O and C/D set, the status phase.
fn packet_ending(
    drive: &mut AhciDrive,
    packet: &[u8; PACKET_BYTES],
    transfer: &mut Transfer,
    mem: &mut GuestMem,
) -> Ending {
    const REASON_STATUS_PHASE: u16 = 0x03;
    let done = TaskFile {
        count: REASON_STATUS_PHASE,
        ..TaskFile::ok()
    };
    let check = |drive: &mut AhciDrive, key: u8, additional: u8| {
        drive.sense = (key, additional);
        Ending::Register(TaskFile {
            status: STATUS_DRDY | STATUS_ERR,
            error: key << ERROR_SENSE_KEY_SHIFT | ERROR_ABRT,
            count: REASON_STATUS_PHASE,
            ..TaskFile::default()
        })
    };
    match packet_command(packet, drive.sectors(), drive.sense) {
        PacketOutcome::Done => {}
        PacketOutcome::Reply {
            mut data,
            allocation,
        } => {
            data.truncate(allocation);
            transfer.scatter(&data, mem);
        }
        PacketOutcome::Read { lba, sectors } => {
            let offset = lba * CD_SECTOR_BYTES as u64;
            if !drive.read_to_guest(offset, sectors as usize * CD_SECTOR_BYTES, transfer, mem) {
                return check(drive, SENSE_NOT_READY, ASC_MEDIUM_NOT_PRESENT);
            }
        }
        PacketOutcome::Check { key, additional } => return check(drive, key, additional),
    }
    drive.sense = (0, 0);
    Ending::Register(done)
}

fn disk_read(
    drive: &mut AhciDrive,
    sector: u64,
    count: u32,
    transfer: &mut Transfer,
    mem: &mut GuestMem,
) -> Ending {
    if sector
        .checked_add(count as u64)
        .is_none_or(|end| end > drive.sectors())
    {
        return Ending::Register(TaskFile::abort());
    }
    let bytes = count as usize * ATA_SECTOR_BYTES;
    if !drive.read_to_guest(sector * ATA_SECTOR_BYTES as u64, bytes, transfer, mem) {
        return Ending::Register(TaskFile::abort());
    }
    Ending::Register(TaskFile::ok())
}

fn disk_write(
    drive: &mut AhciDrive,
    sector: u64,
    count: u32,
    transfer: &mut Transfer,
    mem: &mut GuestMem,
) -> Ending {
    if drive.disk.read_only()
        || sector
            .checked_add(count as u64)
            .is_none_or(|end| end > drive.sectors())
    {
        return Ending::Register(TaskFile::abort());
    }
    let mut offset = sector * ATA_SECTOR_BYTES as u64;
    let mut left = count as usize * ATA_SECTOR_BYTES;
    while left > 0 {
        let size = left.min(CHUNK_BYTES);
        let (buffer, disk) = drive.buffer(size);
        let got = transfer.gather(buffer, mem);
        // A PRDT shorter than the command: the rest is never sent.
        if got == 0 {
            break;
        }
        if disk
            .disk()
            .backend
            .write_at(offset, &buffer[..got])
            .is_err()
        {
            return Ending::Register(TaskFile::abort());
        }
        offset += got as u64;
        left -= got;
    }
    Ending::Register(TaskFile::ok())
}

fn put_lba(fis: &mut [u8; 20], lba: u64) {
    fis[4] = lba as u8;
    fis[5] = (lba >> 8) as u8;
    fis[6] = (lba >> 16) as u8;
    fis[7] = DEVICE_LBA;
    fis[8] = (lba >> 24) as u8;
    fis[9] = (lba >> 32) as u8;
    fis[10] = (lba >> 40) as u8;
}

/// The PRDT of one command, read an entry at a time as the transfer reaches it.
struct Prdt {
    base: u64,
    entries: usize,
}

impl Prdt {
    /// Entry `index`: its address, its byte count, and whether it asks for an interrupt.
    fn entry(&self, index: usize, mem: &GuestMem) -> Option<(u64, usize, bool)> {
        if index >= self.entries {
            return None;
        }
        let at = self.base + index as u64 * PRD_BYTES;
        let mut entry = [0u8; PRD_BYTES as usize];
        if !mem.read(at, &mut entry) {
            return None;
        }
        let address = u64::from_le_bytes(entry[..8].try_into().unwrap());
        let control = u32::from_le_bytes(entry[12..].try_into().unwrap());
        Some((
            address,
            (control & PRD_BYTE_COUNT_MASK) as usize + 1,
            control & PRD_INTERRUPT != 0,
        ))
    }
}

/// A transfer's position in its PRDT: the entry it is in and how far into it, and the bytes
/// moved so far.
struct Transfer {
    prdt: Prdt,
    index: usize,
    offset: usize,
    moved: usize,
    interrupt: bool,
}

impl Transfer {
    fn new(prdt: Prdt) -> Transfer {
        Transfer {
            prdt,
            index: 0,
            offset: 0,
            moved: 0,
            interrupt: false,
        }
    }

    /// Where the next byte goes and how much room its entry has left.
    fn current(&self, mem: &GuestMem) -> Option<(u64, usize)> {
        let (address, length, _) = self.prdt.entry(self.index, mem)?;
        // The transfer's own data may have rewritten the entry it is in: one that is now shorter
        // than what went into it is full.
        let room = length.saturating_sub(self.offset);
        Some((address.wrapping_add(self.offset as u64), room))
    }

    fn advance(&mut self, size: usize, room: usize, mem: &GuestMem) {
        self.moved += size;
        if size < room {
            self.offset += size;
            return;
        }
        if self
            .prdt
            .entry(self.index, mem)
            .is_some_and(|(_, _, interrupt)| interrupt)
        {
            self.interrupt = true;
        }
        self.index += 1;
        self.offset = 0;
    }

    /// Scatters `data` into the PRDT from where the transfer stands; what does not fit is
    /// dropped. Returns the bytes written.
    fn scatter(&mut self, mut data: &[u8], mem: &mut GuestMem) -> usize {
        let start = self.moved;
        while !data.is_empty() {
            let Some((address, room)) = self.current(mem) else {
                break;
            };
            let size = room.min(data.len());
            if !mem.write(address, &data[..size]) {
                break;
            }
            self.advance(size, room, mem);
            data = &data[size..];
        }
        self.moved - start
    }

    /// Gathers up to `buffer.len()` bytes from the PRDT. Returns how many it found.
    fn gather(&mut self, buffer: &mut [u8], mem: &GuestMem) -> usize {
        let mut filled = 0;
        while filled < buffer.len() {
            let Some((address, room)) = self.current(mem) else {
                break;
            };
            let size = room.min(buffer.len() - filled);
            if !mem.read(address, &mut buffer[filled..filled + size]) {
                break;
            }
            self.advance(size, room, mem);
            filled += size;
        }
        filled
    }
}

#[derive(Snapshot)]
pub(crate) struct Ahci {
    host_control: u32,
    interrupt_status: u32,
    ports: Vec<Port>,
}

impl Ahci {
    /// The disks on the first ports, then the CD/DVD drives; at most `PORTS` between them.
    pub fn new(disks: Vec<Disk>, cdroms: Vec<Disk>) -> Self {
        let mut drives: Vec<Option<AhciDrive>> = disks
            .into_iter()
            .enumerate()
            .map(|(index, disk)| (disk, index, false))
            .chain(
                cdroms
                    .into_iter()
                    .enumerate()
                    .map(|(index, disk)| (disk, index, true)),
            )
            .map(|(disk, index, atapi)| {
                Some(AhciDrive {
                    disk: DiskPort::new(disk),
                    atapi,
                    index,
                    multiple_sectors: MAX_MULTIPLE_SECTORS,
                    sense: (0, 0),
                    scratch: Vec::new(),
                })
            })
            .collect();
        drives.resize_with(PORTS, || None);
        Ahci {
            host_control: GHC_AHCI_ENABLE,
            interrupt_status: 0,
            ports: drives.into_iter().map(Port::new).collect(),
        }
    }

    /// GHC.HR: every port back to how power-on left it, the devices kept.
    fn reset(&mut self) {
        self.host_control = GHC_AHCI_ENABLE;
        self.interrupt_status = 0;
        for port in &mut self.ports {
            port.abandon_flush();
            *port = Port::new(port.drive.take());
        }
    }

    fn update_interrupts(&mut self) {
        for (index, port) in self.ports.iter().enumerate() {
            if port.interrupt_status & port.interrupt_enable != 0 {
                self.interrupt_status |= 1 << index;
            }
        }
    }

    /// The INTx level: interrupts on, and a port with an enabled interrupt pending.
    pub fn interrupt_asserted(&self) -> bool {
        self.host_control & GHC_INTERRUPT_ENABLE != 0 && self.interrupt_status != 0
    }

    pub fn mmio_read(&self, offset: u64) -> u32 {
        match offset {
            REG_CAP => CAPABILITIES,
            REG_GHC => self.host_control,
            REG_IS => self.interrupt_status,
            REG_PI => PORTS_IMPLEMENTED,
            REG_VS => VERSION,
            o if o >= PORT_REGISTERS => {
                let index = ((o - PORT_REGISTERS) / PORT_STRIDE) as usize;
                self.ports
                    .get(index)
                    .map_or(0, |port| port.read((o - PORT_REGISTERS) % PORT_STRIDE))
            }
            _ => 0,
        }
    }

    pub fn mmio_write(&mut self, offset: u64, value: u32, mem: &mut GuestMem) {
        match offset {
            REG_GHC if value & GHC_RESET != 0 => self.reset(),
            REG_GHC => {
                self.host_control = GHC_AHCI_ENABLE | (value & GHC_INTERRUPT_ENABLE);
            }
            REG_IS => self.interrupt_status &= !value,
            o if o >= PORT_REGISTERS => {
                let index = ((o - PORT_REGISTERS) / PORT_STRIDE) as usize;
                if let Some(port) = self.ports.get_mut(index) {
                    port.write((o - PORT_REGISTERS) % PORT_STRIDE, value, mem);
                }
            }
            _ => {}
        }
        self.update_interrupts();
    }

    /// See `disk_port.rs`: with a notifier, flushes run on the disks' workers.
    pub fn set_disk_notifier(&mut self, notifier: Option<JobNotifier>) {
        for drive in self.ports.iter_mut().filter_map(|port| port.drive.as_mut()) {
            drive.disk.set_notifier(notifier.clone());
        }
    }

    /// Completes the flushes the disks' workers have run.
    pub fn complete_flushes(&mut self, mem: &mut GuestMem) {
        for port in &mut self.ports {
            port.complete_flush(mem);
        }
        self.update_interrupts();
    }

    fn drives(&self, atapi: bool) -> impl Iterator<Item = &AhciDrive> {
        self.ports
            .iter()
            .filter_map(|port| port.drive.as_ref())
            .filter(move |drive| drive.atapi == atapi)
    }

    pub fn disk_count(&self) -> usize {
        self.drives(false).count()
    }

    pub fn cdrom_count(&self) -> usize {
        self.drives(true).count()
    }

    /// The disks' storage in port order, for the BIOS.
    #[cfg(not(freestanding))]
    pub fn disk_backends(&mut self) -> impl Iterator<Item = &mut dyn crate::disk::BlockBackend> {
        self.ports
            .iter_mut()
            .filter_map(|port| port.drive.as_mut())
            .filter(|drive| !drive.atapi)
            .filter_map(|drive| drive.disk.backend_mut())
    }

    /// The `index`-th disk's or CD's storage, for the BIOS.
    #[cfg(not(freestanding))]
    pub fn backend(
        &mut self,
        atapi: bool,
        index: usize,
    ) -> Option<&mut dyn crate::disk::BlockBackend> {
        self.ports
            .iter_mut()
            .filter_map(|port| port.drive.as_mut())
            .filter(|drive| drive.atapi == atapi)
            .nth(index)
            .and_then(|drive| drive.disk.backend_mut())
    }

    pub fn flush_storage(&mut self) -> Result<(), String> {
        for drive in self.ports.iter_mut().filter_map(|port| port.drive.as_mut()) {
            if !drive.atapi {
                drive
                    .disk
                    .disk()
                    .backend
                    .flush()
                    .map_err(|error| format!("SATA disk: {error}"))?;
            }
        }
        Ok(())
    }

    /// The disks and the CDs, each in port order.
    pub fn into_disks(self) -> (Vec<Disk>, Vec<Disk>) {
        let (mut disks, mut cdroms) = (Vec::new(), Vec::new());
        for drive in self.ports.into_iter().filter_map(|port| port.drive) {
            let list = if drive.atapi { &mut cdroms } else { &mut disks };
            list.extend(drive.disk.into_disk());
        }
        (disks, cdroms)
    }
}

#[cfg(test)]
mod tests;
