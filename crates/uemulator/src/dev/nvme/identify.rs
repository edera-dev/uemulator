//! The Identify data structures (NVM Express Base 1.4, 5.15.2) and the log pages, built from
//! the disk's size. Offsets are the spec's byte offsets into each 4 KiB or 512-byte structure.

#[cfg(freestanding)]
use crate::prelude::*;

use super::{LBA_BYTES_SHIFT, MAX_IO_QUEUES, MDTS_PAGES_SHIFT, NAMESPACE_ID, VERSION};

pub(super) const IDENTIFY_BYTES: usize = 4096;
pub(super) const LOG_PAGE_BYTES: usize = 512;

/// The PCI IDs the controller also reports in Identify (VID, SSVID).
pub(super) const PCI_VENDOR: u16 = 0x1b36;

const CONTROLLER_VENDOR: usize = 0;
const CONTROLLER_SUBSYSTEM_VENDOR: usize = 2;
const CONTROLLER_SERIAL: usize = 4;
const SERIAL_BYTES: usize = 20;
const CONTROLLER_MODEL: usize = 24;
const MODEL_BYTES: usize = 40;
const CONTROLLER_FIRMWARE: usize = 64;
const FIRMWARE_BYTES: usize = 8;
const CONTROLLER_ARBITRATION_BURST: usize = 72;
const CONTROLLER_MDTS: usize = 77;
const CONTROLLER_ID: usize = 78;
const CONTROLLER_VERSION: usize = 80;
/// Optional asynchronous events: namespace attribute notices, which this controller never sends
/// (one namespace, never changed), so zero.
const CONTROLLER_ABORT_LIMIT: usize = 258;
const CONTROLLER_ASYNC_EVENT_LIMIT: usize = 259;
const CONTROLLER_FIRMWARE_UPDATES: usize = 260;
const CONTROLLER_ERROR_LOG_ENTRIES: usize = 262;
const CONTROLLER_WARNING_TEMPERATURE: usize = 266;
const CONTROLLER_CRITICAL_TEMPERATURE: usize = 268;
const CONTROLLER_SQ_ENTRY_SIZE: usize = 512;
const CONTROLLER_CQ_ENTRY_SIZE: usize = 513;
const CONTROLLER_MAX_COMMANDS: usize = 514;
const CONTROLLER_NAMESPACES: usize = 516;
const CONTROLLER_OPTIONAL_COMMANDS: usize = 520;
const CONTROLLER_VOLATILE_WRITE_CACHE: usize = 525;
const CONTROLLER_SUBSYSTEM_NQN: usize = 768;
const SUBSYSTEM_NQN_BYTES: usize = 256;
const CONTROLLER_POWER_STATE_0: usize = 2048;

/// 2^6 = 64-byte submission and 2^4 = 16-byte completion entries, required and maximum alike.
const SQ_ENTRY_SIZES: u8 = 0x66;
const CQ_ENTRY_SIZES: u8 = 0x44;
/// ONCS: Dataset Management (bit 2) and Write Zeroes (bit 3).
const OPTIONAL_DATASET_MANAGEMENT: u16 = 1 << 2;
const OPTIONAL_WRITE_ZEROES: u16 = 1 << 3;
/// FRMW: one firmware slot, read-only (bit 0); no activation without reset.
const FIRMWARE_ONE_READ_ONLY_SLOT: u8 = 1 << 1 | 1;
/// Kelvin: what QEMU reports, 70 and 100 degrees Celsius. Windows reads them for its storage
/// health view.
const WARNING_TEMPERATURE_KELVIN: u16 = 343;
const CRITICAL_TEMPERATURE_KELVIN: u16 = 373;
const COMPOSITE_TEMPERATURE_KELVIN: u16 = 308;
/// Power state 0's maximum power in centiwatts (PSD byte 0-1): 25 W, a desktop SSD's figure.
const POWER_STATE_0_CENTIWATTS: u16 = 2500;
const ABORT_LIMIT: u8 = 3;
const ASYNC_EVENT_LIMIT: u8 = 3;
const RECOMMENDED_ARBITRATION_BURST: u8 = 6;

const NAMESPACE_SIZE: usize = 0;
const NAMESPACE_CAPACITY: usize = 8;
const NAMESPACE_UTILIZATION: usize = 16;
const NAMESPACE_GUID: usize = 104;
const NAMESPACE_LBA_FORMAT_0: usize = 128;
/// LBA format: LBADS (log2 of the data size) in bits 23:16.
const LBA_FORMAT_DATA_SIZE_SHIFT: u32 = 16;

/// Namespace identification descriptor types (Figure 116): NGUID is 16 bytes.
const DESCRIPTOR_NGUID: u8 = 2;
const NGUID_BYTES: u8 = 16;

const SMART_TEMPERATURE: usize = 1;
const SMART_AVAILABLE_SPARE: usize = 3;
const SMART_SPARE_THRESHOLD: usize = 4;
const FULL_SPARE_PERCENT: u8 = 100;
const SPARE_THRESHOLD_PERCENT: u8 = 10;
const FIRMWARE_ACTIVE_SLOT: usize = 0;
const FIRMWARE_SLOT_1: usize = 8;

const MODEL: &[u8] = b"uemulator NVMe disk";
const FIRMWARE_REVISION: &[u8] = b"1.0";

fn put_text(data: &mut [u8], at: usize, width: usize, text: &[u8]) {
    // ASCII, left-justified, padded with spaces (not NULs) as the spec requires.
    let field = &mut data[at..at + width];
    field.fill(b' ');
    field[..text.len()].copy_from_slice(text);
}

fn put_u16(data: &mut [u8], at: usize, value: u16) {
    data[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(data: &mut [u8], at: usize, value: u32) {
    data[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(data: &mut [u8], at: usize, value: u64) {
    data[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

/// The serial number, the subsystem NQN and the namespace GUID all come from `serial`, the
/// controller's index on the machine, so two disks never look like one path to the same
/// namespace (Linux merges controllers whose NQN and namespace IDs match).
pub(super) fn controller(serial: u32, volatile_write_cache: bool) -> Vec<u8> {
    let mut data = vec![0; IDENTIFY_BYTES];
    put_u16(&mut data, CONTROLLER_VENDOR, PCI_VENDOR);
    put_u16(&mut data, CONTROLLER_SUBSYSTEM_VENDOR, PCI_VENDOR);
    let serial_text = format!("UEMU{serial:08}");
    put_text(
        &mut data,
        CONTROLLER_SERIAL,
        SERIAL_BYTES,
        serial_text.as_bytes(),
    );
    put_text(&mut data, CONTROLLER_MODEL, MODEL_BYTES, MODEL);
    put_text(
        &mut data,
        CONTROLLER_FIRMWARE,
        FIRMWARE_BYTES,
        FIRMWARE_REVISION,
    );
    data[CONTROLLER_ARBITRATION_BURST] = RECOMMENDED_ARBITRATION_BURST;
    data[CONTROLLER_MDTS] = MDTS_PAGES_SHIFT;
    put_u16(&mut data, CONTROLLER_ID, 0);
    put_u32(&mut data, CONTROLLER_VERSION, VERSION);
    data[CONTROLLER_ABORT_LIMIT] = ABORT_LIMIT - 1;
    data[CONTROLLER_ASYNC_EVENT_LIMIT] = ASYNC_EVENT_LIMIT - 1;
    data[CONTROLLER_FIRMWARE_UPDATES] = FIRMWARE_ONE_READ_ONLY_SLOT;
    data[CONTROLLER_ERROR_LOG_ENTRIES] = 0;
    put_u16(
        &mut data,
        CONTROLLER_WARNING_TEMPERATURE,
        WARNING_TEMPERATURE_KELVIN,
    );
    put_u16(
        &mut data,
        CONTROLLER_CRITICAL_TEMPERATURE,
        CRITICAL_TEMPERATURE_KELVIN,
    );
    data[CONTROLLER_SQ_ENTRY_SIZE] = SQ_ENTRY_SIZES;
    data[CONTROLLER_CQ_ENTRY_SIZE] = CQ_ENTRY_SIZES;
    put_u16(&mut data, CONTROLLER_MAX_COMMANDS, 0);
    put_u32(&mut data, CONTROLLER_NAMESPACES, NAMESPACE_ID);
    put_u16(
        &mut data,
        CONTROLLER_OPTIONAL_COMMANDS,
        OPTIONAL_DATASET_MANAGEMENT | OPTIONAL_WRITE_ZEROES,
    );
    data[CONTROLLER_VOLATILE_WRITE_CACHE] = volatile_write_cache as u8;
    let nqn = format!("nqn.2026-12.dev.uemulator:nvme:{serial_text}");
    data[CONTROLLER_SUBSYSTEM_NQN..CONTROLLER_SUBSYSTEM_NQN + nqn.len()]
        .copy_from_slice(nqn.as_bytes());
    debug_assert!(nqn.len() < SUBSYSTEM_NQN_BYTES);
    put_u16(
        &mut data,
        CONTROLLER_POWER_STATE_0,
        POWER_STATE_0_CENTIWATTS,
    );
    data
}

pub(super) fn namespace_guid(serial: u32) -> [u8; 16] {
    let mut guid = *b"uemulator-ns\0\0\0\0";
    guid[12..].copy_from_slice(&serial.to_be_bytes());
    guid
}

pub(super) fn namespace(serial: u32, blocks: u64) -> Vec<u8> {
    let mut data = vec![0; IDENTIFY_BYTES];
    put_u64(&mut data, NAMESPACE_SIZE, blocks);
    put_u64(&mut data, NAMESPACE_CAPACITY, blocks);
    put_u64(&mut data, NAMESPACE_UTILIZATION, blocks);
    data[NAMESPACE_GUID..NAMESPACE_GUID + 16].copy_from_slice(&namespace_guid(serial));
    // The EUI-64 at 120 stays zero ("not supported"): a real one starts with an IEEE OUI, which nothing here
    // owns. The NGUID alone identifies the namespace.
    // One LBA format (NLBAF 0, FLBAS 0): 512-byte blocks, no metadata.
    put_u32(
        &mut data,
        NAMESPACE_LBA_FORMAT_0,
        LBA_BYTES_SHIFT << LBA_FORMAT_DATA_SIZE_SHIFT,
    );
    data
}

/// The active namespace IDs above `after`, as a zero-terminated list of dwords.
pub(super) fn active_namespaces(after: u32) -> Vec<u8> {
    let mut data = vec![0; IDENTIFY_BYTES];
    if after < NAMESPACE_ID {
        put_u32(&mut data, 0, NAMESPACE_ID);
    }
    data
}

pub(super) fn namespace_descriptors(serial: u32) -> Vec<u8> {
    let mut data = vec![0; IDENTIFY_BYTES];
    data[0] = DESCRIPTOR_NGUID;
    data[1] = NGUID_BYTES;
    data[4..20].copy_from_slice(&namespace_guid(serial));
    data
}

/// SMART / Health Information (log 02h): no warnings, full spare, the temperature in Kelvin.
pub(super) fn health_log() -> Vec<u8> {
    let mut data = vec![0; LOG_PAGE_BYTES];
    put_u16(&mut data, SMART_TEMPERATURE, COMPOSITE_TEMPERATURE_KELVIN);
    data[SMART_AVAILABLE_SPARE] = FULL_SPARE_PERCENT;
    data[SMART_SPARE_THRESHOLD] = SPARE_THRESHOLD_PERCENT;
    data
}

/// Firmware Slot Information (log 03h): slot 1 active, holding `FIRMWARE_REVISION`.
pub(super) fn firmware_log() -> Vec<u8> {
    let mut data = vec![0; LOG_PAGE_BYTES];
    data[FIRMWARE_ACTIVE_SLOT] = 1;
    put_text(
        &mut data,
        FIRMWARE_SLOT_1,
        FIRMWARE_BYTES,
        FIRMWARE_REVISION,
    );
    data
}

/// Number of Queues as Get/Set Features reports it: both counts 0-based, at most `MAX_IO_QUEUES`.
pub(super) fn queue_counts(requested: u32) -> u32 {
    let granted = |count: u32| count.min(MAX_IO_QUEUES as u32 - 1);
    granted(requested & 0xffff) | granted(requested >> 16) << 16
}
