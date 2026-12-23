use super::disk_port::{CallerJobs, DoorbellCaller, JobNotifier};
use super::guestmem::GuestMem;
use super::msix::{self, MsixEntry};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::snapshot::Snapshot;
use crate::sync::Arc;

/// Largest queue size offered. Must be a power of two: `push_used` and `pop` index the
/// rings with `index % size` while the 16-bit indices wrap at 65536.
pub(crate) const QUEUE_MAX: u16 = 256;

/// Virtio device types (`VIRTIO_ID_*`); the PCI device id is `0x1040 + type`.
pub(crate) const DEVICE_TYPE_NET: u16 = 1;
pub(crate) const DEVICE_TYPE_BLOCK: u16 = 2;
pub(crate) const DEVICE_TYPE_CONSOLE: u16 = 3;
pub(crate) const DEVICE_TYPE_RNG: u16 = 4;
pub(crate) const DEVICE_TYPE_GPU: u16 = 16;
pub(crate) const DEVICE_TYPE_INPUT: u16 = 18;

/// Feature bit 32. We only implement modern (virtio 1.x) split queues, so the driver must accept it.
const VIRTIO_F_VERSION_1: u64 = 1 << 32;

/// Feature bit 33: addresses in the virtqueues are device addresses, to be mapped through the
/// DMA API (the IOMMU), not guest physical ones. Offered only when an IOMMU translates this
/// function's DMA: without it a Linux driver hands the device bare physical addresses, which the
/// IOMMU's page tables do not map, and every transfer faults.
const VIRTIO_F_ACCESS_PLATFORM: u64 = 1 << 33;

/// Feature bit 28: a chain may end in one descriptor whose buffer is a table of further
/// descriptors (virtio 1.x 2.7.5.3). Offered on every device; Linux then puts a multi-segment
/// request in one ring slot instead of one slot per segment.
const VIRTIO_RING_F_INDIRECT_DESC: u64 = 1 << 28;

/// Feature bit 29: the driver asks for interrupts with `used_event` (after the available ring)
/// instead of the `NO_INTERRUPT` flag, and the device asks for kicks with `avail_event` (after
/// the used ring) (virtio 1.x 2.7.7, 2.7.10).
const VIRTIO_RING_F_EVENT_IDX: u64 = 1 << 29;

/// Ring features every device offers, since the queue code implements them for all of them.
const RING_FEATURES: u64 = VIRTIO_RING_F_INDIRECT_DESC | VIRTIO_RING_F_EVENT_IDX;

/// Device status bits (virtio "device status field"). ACKNOWLEDGE (1) and DRIVER (2) are not
/// checked, the driver sets them and we just store them.
const STATUS_DRIVER_OK: u8 = 4;
const STATUS_FEATURES_OK: u8 = 8;
/// Set by the device, never by the driver, once it hit an unrecoverable error (a malformed
/// virtqueue); only a reset clears it.
const STATUS_DEVICE_NEEDS_RESET: u8 = 0x40;
const STATUS_FAILED: u8 = 0x80;

/// ISR status bits; reading the ISR register returns and clears them.
const ISR_QUEUE_INTERRUPT: u8 = 1;
const ISR_CONFIG_CHANGE: u8 = 2;

/// BAR0 layout, one 4 KiB region per capability. `pci.rs` advertises these offsets in the
/// virtio vendor capabilities, so the two files must agree.
pub(crate) const COMMON_CFG_OFFSET: u64 = 0x0000;
pub(crate) const ISR_OFFSET: u64 = 0x1000;
pub(crate) const DEVICE_CFG_OFFSET: u64 = 0x2000;
pub(crate) const NOTIFY_OFFSET: u64 = 0x3000;
/// MSI-X table and pending bit array, also in BAR0 (the PCI capability points here).
pub(crate) const MSIX_TABLE_OFFSET: u64 = 0x4000;
pub(crate) const MSIX_PBA_OFFSET: u64 = 0x5000;
pub(crate) const REGION_SIZE: u64 = 0x1000;
pub(crate) use super::msix::{
    CONTROL_ENABLE as MSIX_CONTROL_ENABLE, CONTROL_FUNCTION_MASK as MSIX_CONTROL_FUNCTION_MASK,
};
/// Notify address of queue N is `NOTIFY_OFFSET + N * NOTIFY_OFF_MULTIPLIER`; the multiplier is
/// advertised in the notify capability and `queue_notify_off` reads back as the queue index.
pub(crate) const NOTIFY_OFF_MULTIPLIER: u32 = 4;

/// Common configuration structure field offsets (`struct virtio_pci_common_cfg`).
const COMMON_DEVICE_FEATURE_SELECT: u64 = 0x00;
const COMMON_DEVICE_FEATURE: u64 = 0x04;
const COMMON_DRIVER_FEATURE_SELECT: u64 = 0x08;
const COMMON_DRIVER_FEATURE: u64 = 0x0c;
const COMMON_MSIX_CONFIG: u64 = 0x10;
const COMMON_NUM_QUEUES: u64 = 0x12;
const COMMON_DEVICE_STATUS: u64 = 0x14;
const COMMON_CONFIG_GENERATION: u64 = 0x15;
const COMMON_QUEUE_SELECT: u64 = 0x16;
const COMMON_QUEUE_SIZE: u64 = 0x18;
const COMMON_QUEUE_MSIX_VECTOR: u64 = 0x1a;
const COMMON_QUEUE_ENABLE: u64 = 0x1c;
const COMMON_QUEUE_NOTIFY_OFF: u64 = 0x1e;
const COMMON_QUEUE_DESC: u64 = 0x20;
const COMMON_QUEUE_DRIVER: u64 = 0x28;
const COMMON_QUEUE_DEVICE: u64 = 0x30;
/// The 64-bit queue address registers are accessed as two 32-bit halves; the high one is at +4.
const QUEUE_ADDR_HIGH_HALF: u64 = 4;

/// (offset, width in bytes) of every readable common config field, used to find which field a
/// read of any size/alignment falls into.
const COMMON_FIELDS: [(u64, u64); 16] = [
    (COMMON_DEVICE_FEATURE_SELECT, 4),
    (COMMON_DEVICE_FEATURE, 4),
    (COMMON_DRIVER_FEATURE_SELECT, 4),
    (COMMON_DRIVER_FEATURE, 4),
    (COMMON_MSIX_CONFIG, 2),
    (COMMON_NUM_QUEUES, 2),
    (COMMON_DEVICE_STATUS, 1),
    (COMMON_CONFIG_GENERATION, 1),
    (COMMON_QUEUE_SELECT, 2),
    (COMMON_QUEUE_SIZE, 2),
    (COMMON_QUEUE_MSIX_VECTOR, 2),
    (COMMON_QUEUE_ENABLE, 2),
    (COMMON_QUEUE_NOTIFY_OFF, 2),
    (COMMON_QUEUE_DESC, 8),
    (COMMON_QUEUE_DRIVER, 8),
    (COMMON_QUEUE_DEVICE, 8),
];

/// `VIRTIO_MSI_NO_VECTOR`: what msix_config and queue_msix_vector hold until the driver assigns a
/// table entry, and the answer to an assignment the device refuses.
const MSI_NO_VECTOR: u16 = 0xffff;

/// Split virtqueue layout (descriptor table, available ring, used ring). Descriptor is 16 bytes:
/// addr u64, len u32, flags u16, next u16.
const DESC_SIZE: u64 = 16;
const DESC_ADDR: u64 = 0;
const DESC_LEN: u64 = 8;
const DESC_FLAGS: u64 = 12;
const DESC_NEXT: u64 = 14;
pub(crate) const DESC_F_NEXT: u16 = 1;
/// Buffer is device-writable (otherwise device-readable).
pub(crate) const DESC_F_WRITE: u16 = 2;
const DESC_F_INDIRECT: u16 = 4;
/// Most descriptors one indirect table may hold. Bounds the host allocation for a table the
/// guest sizes; QEMU's limit (`VIRTQUEUE_MAX_SIZE`). Linux sizes a table by the request's
/// segments, not by the queue size, so this must stay above virtio-blk's `SEG_MAX` + 2.
const INDIRECT_MAX_ENTRIES: u64 = 1024;
/// Available ring: flags u16, idx u16, ring[size] of u16 head indices, used_event u16. Used ring:
/// flags u16, idx u16, ring[size] of {id u32, len u32}, avail_event u16. Without event idx only
/// the available ring's `NO_INTERRUPT` flag is honored; with it only `used_event` is. The used
/// ring's flags are never written: `avail_event` is how this device asks for kicks.
const AVAIL_FLAGS: u64 = 0;
const AVAIL_F_NO_INTERRUPT: u16 = 1;
const AVAIL_IDX: u64 = 2;
const AVAIL_RING: u64 = 4;
const AVAIL_ENTRY_SIZE: u64 = 2;
const USED_IDX: u64 = 2;
const USED_RING: u64 = 4;
const USED_ENTRY_SIZE: u64 = 8;
const USED_ENTRY_LEN: u64 = 4;
/// Ring bytes outside the per-slot entries: flags, idx and the trailing event index.
const RING_FIXED_BYTES: u64 = 6;

/// Split-virtqueue state the driver programs through the common config registers.
#[derive(Clone, Default, Snapshot)]
pub(crate) struct Queue {
    /// Starts at `QUEUE_MAX`; the driver may only shrink it to another power of two.
    pub size: u16,
    pub enabled: bool,
    /// Guest physical addresses of the descriptor table, available ring and used ring.
    pub desc: u64,
    pub avail: u64,
    pub used: u64,
    /// Free-running count of available entries consumed; compared against the ring's `idx`.
    pub last_avail: u16,
    /// Free-running count of entries published in the used ring. Kept here, not read back from
    /// the ring's `idx`: a guest that puts the used ring on top of the available one would make
    /// every completion publish another chain, and a device that works until the ring is empty
    /// would never come back.
    pub next_used: u16,
    /// The driver broke the virtqueue rules (overrun of the available ring, a descriptor loop,
    /// an index or address outside the queue or RAM). The queue yields nothing more until the
    /// device is reset; `Transport` turns this into DEVICE_NEEDS_RESET.
    pub broken: bool,
    /// A completion was published since the transport last looked and the driver did not
    /// suppress interrupts for it.
    pub interrupt_due: bool,
    /// `VIRTIO_RING_F_INDIRECT_DESC` was negotiated; without it an indirect descriptor breaks
    /// the queue.
    pub indirect_desc: bool,
    /// `VIRTIO_RING_F_EVENT_IDX` was negotiated. Saved with the queue: a restored queue that
    /// forgot it would stop writing `avail_event`, and the guest would stop kicking.
    pub event_idx: bool,
}

/// One 16-byte descriptor, from the queue's table or from an indirect one.
struct Descriptor {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

impl Descriptor {
    fn read(mem: &GuestMem, at: u64) -> Option<Descriptor> {
        let mut bytes = [0u8; DESC_SIZE as usize];
        if !mem.read(at, &mut bytes) {
            return None;
        }
        let field = |offset: u64, width: usize| {
            let start = offset as usize;
            let mut value = [0u8; 8];
            value[..width].copy_from_slice(&bytes[start..start + width]);
            u64::from_le_bytes(value)
        };
        Some(Descriptor {
            addr: field(DESC_ADDR, 8),
            len: field(DESC_LEN, 4) as u32,
            flags: field(DESC_FLAGS, 2) as u16,
            next: field(DESC_NEXT, 2) as u16,
        })
    }

    /// The buffer as a segment; None if it is not wholly in RAM.
    fn segment(&self, mem: &GuestMem) -> Option<Segment> {
        mem.contains(self.addr, self.len as u64).then_some(Segment {
            addr: self.addr,
            len: self.len,
            device_writable: self.flags & DESC_F_WRITE != 0,
        })
    }
}

/// `vring_need_event` (virtio 1.x 2.7.10): the other side asked to be told once index `event`
/// was passed, and moving the index from `old` to `new` passed it. Everything wraps at 65536.
fn need_event(event: u16, new: u16, old: u16) -> bool {
    new.wrapping_sub(event).wrapping_sub(1) < new.wrapping_sub(old)
}

pub(crate) struct Segment {
    pub addr: u64,
    pub len: u32,
    pub device_writable: bool,
}

/// One descriptor chain popped from the available ring.
pub(crate) struct Chain {
    /// Index of the first descriptor; this is the id reported back in the used ring.
    pub head: u16,
    pub segs: Vec<Segment>,
}

impl Chain {
    /// Concatenates the device-readable segments, truncated to `limit` bytes.
    pub fn read_all(&self, mem: &GuestMem, limit: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for seg in self.segs.iter().filter(|seg| !seg.device_writable) {
            let n = (seg.len as usize).min(limit.saturating_sub(out.len()));
            let at = out.len();
            out.resize(at + n, 0);
            if !mem.read(seg.addr, &mut out[at..]) {
                out.truncate(at);
                break;
            }
        }
        out
    }

    /// Fills `out` with the device-readable bytes from `offset` on (counted across segments) and
    /// returns how many there were, at most `out.len()`.
    pub fn read_from(&self, mem: &GuestMem, mut offset: usize, out: &mut [u8]) -> usize {
        let mut done = 0;
        for seg in self.segs.iter().filter(|seg| !seg.device_writable) {
            let len = seg.len as usize;
            if offset >= len {
                offset -= len;
                continue;
            }
            let n = (len - offset).min(out.len() - done);
            if !mem.read(seg.addr + offset as u64, &mut out[done..done + n]) {
                return done;
            }
            done += n;
            offset = 0;
            if done == out.len() {
                break;
            }
        }
        done
    }

    /// Total bytes in device-readable segments.
    pub fn readable(&self) -> usize {
        self.segs
            .iter()
            .filter(|seg| !seg.device_writable)
            .map(|seg| seg.len as usize)
            .sum()
    }

    /// Passes the device-readable bytes to `sink` in pieces of at most `chunk` bytes, so a
    /// huge guest buffer never needs a matching host allocation.
    pub fn read_chunks(&self, mem: &GuestMem, chunk: usize, mut sink: impl FnMut(&[u8])) {
        let mut buf = vec![0u8; chunk.min(self.readable()).max(1)];
        for seg in self.segs.iter().filter(|seg| !seg.device_writable) {
            let mut done = 0usize;
            while done < seg.len as usize {
                let n = (seg.len as usize - done).min(buf.len());
                if !mem.read(seg.addr + done as u64, &mut buf[..n]) {
                    return;
                }
                sink(&buf[..n]);
                done += n;
            }
        }
    }

    /// Total bytes in device-writable segments.
    pub fn writable(&self) -> usize {
        self.segs
            .iter()
            .filter(|seg| seg.device_writable)
            .map(|seg| seg.len as usize)
            .sum()
    }

    /// Writes `data` into the device-writable segments starting `offset` bytes in, spilling
    /// across segments. Returns the number of bytes that fit.
    pub fn write_at(&self, mem: &mut GuestMem, mut offset: usize, mut data: &[u8]) -> usize {
        let mut done = 0;
        for seg in self.segs.iter().filter(|seg| seg.device_writable) {
            let len = seg.len as usize;
            if offset >= len {
                offset -= len;
                continue;
            }
            let n = (len - offset).min(data.len());
            let wrote = mem.write_prefix(seg.addr + offset as u64, &data[..n]);
            done += wrote;
            if wrote != n {
                break;
            }
            data = &data[n..];
            offset = 0;
            if data.is_empty() {
                break;
            }
        }
        done
    }
}

impl Queue {
    /// False until the driver has enabled the queue and programmed all three ring addresses,
    /// so a stray kick on a half-configured queue does nothing.
    pub fn ready(&self) -> bool {
        self.enabled && self.size > 0 && self.desc != 0 && self.avail != 0 && self.used != 0
    }

    /// The three rings must lie wholly in RAM, otherwise every later access would silently read
    /// zeros or drop writes.
    fn rings_in_ram(&self, mem: &GuestMem) -> bool {
        let size = self.size as u64;
        mem.contains(self.desc, DESC_SIZE * size)
            && mem.contains(self.avail, RING_FIXED_BYTES + AVAIL_ENTRY_SIZE * size)
            && mem.contains(self.used, RING_FIXED_BYTES + USED_ENTRY_SIZE * size)
    }

    /// `used_event` trails the available ring, `avail_event` the used ring.
    fn used_event_addr(&self) -> u64 {
        self.avail + AVAIL_RING + AVAIL_ENTRY_SIZE * self.size as u64
    }

    fn avail_event_addr(&self) -> u64 {
        self.used + USED_RING + USED_ENTRY_SIZE * self.size as u64
    }

    /// Takes the next available chain. A malformed queue (available index further ahead than
    /// the ring is long, head or `next` index out of range, descriptor loop, a malformed or
    /// unnegotiated indirect table, buffer outside RAM) is not worked around: the queue is
    /// marked `broken` and yields nothing from then on.
    ///
    /// Known limit: devices pop until the ring is empty, and nothing bounds how long a guest can
    /// keep it from being empty. One whose DMA rewrites its own descriptors and available index,
    /// or whose other vCPUs keep posting, keeps the kicking vCPU in the device that long.
    pub fn pop(&mut self, mem: &mut GuestMem) -> Option<Chain> {
        if !self.ready() || self.broken {
            return None;
        }
        if !self.rings_in_ram(mem) {
            self.broken = true;
            return None;
        }
        if self.event_idx {
            // Ask for a kick as soon as the driver publishes the entry after the ones consumed.
            // Written before `idx` is read, and `write` fences: a driver that publishes after
            // that read sees this value and kicks, one that published before it is seen here.
            // Never writing it would leave 0 there and Linux would all but stop kicking. A
            // device that stops before the ring is empty (or rewinds) leaves it behind; those
            // queues are all serviced by `poll` too.
            mem.write_u16(self.avail_event_addr(), self.last_avail);
        }
        let Some(avail_idx) = mem.try_read_u16(self.avail + AVAIL_IDX) else {
            self.broken = true;
            return None;
        };
        let pending = avail_idx.wrapping_sub(self.last_avail);
        if pending == 0 {
            return None;
        }
        // The driver can never have more than `size` entries outstanding; anything else is a
        // stale or hostile index and would otherwise make the device chew through garbage.
        if pending > self.size {
            self.broken = true;
            return None;
        }
        let slot = (self.last_avail % self.size) as u64;
        let Some(head) = mem.try_read_u16(self.avail + AVAIL_RING + AVAIL_ENTRY_SIZE * slot) else {
            self.broken = true;
            return None;
        };
        let Some(segs) = self.walk_chain(mem, head) else {
            self.broken = true;
            return None;
        };
        self.last_avail = self.last_avail.wrapping_add(1);
        Some(Chain { head, segs })
    }

    /// Gathers the segments of the chain starting at `head`; None if it is malformed. The chain
    /// is zero or more descriptors of the queue's table and, with indirect descriptors, possibly
    /// one last descriptor pointing at a table (the device requirement of 2.7.5.3.2).
    fn walk_chain(&self, mem: &GuestMem, head: u16) -> Option<Vec<Segment>> {
        let mut segs = Vec::new();
        let mut current = head;
        // A valid chain visits each descriptor at most once, so `size` steps without reaching
        // the end of the chain means a loop.
        for _ in 0..self.size {
            if current >= self.size {
                return None;
            }
            let descriptor = Descriptor::read(mem, self.desc + DESC_SIZE * current as u64)?;
            if descriptor.flags & DESC_F_INDIRECT != 0 {
                // The driver may not set NEXT with INDIRECT, so the table ends the chain.
                if !self.indirect_desc || descriptor.flags & DESC_F_NEXT != 0 {
                    return None;
                }
                walk_indirect_table(mem, &descriptor, &mut segs)?;
                return Some(segs);
            }
            segs.push(descriptor.segment(mem)?);
            if descriptor.flags & DESC_F_NEXT == 0 {
                return Some(segs);
            }
            current = descriptor.next;
        }
        None
    }

    /// Hands every chain popped since `last_avail` had the value `mark` back to the driver as
    /// still available, so a device can take several chains and change its mind.
    pub fn rewind_to(&mut self, mark: u16) {
        self.last_avail = mark;
    }

    /// Completes the chain headed at `head`; `len` is the number of bytes the device wrote
    /// into its writable segments. The used `idx` is published last, after the entry.
    pub fn push_used(&mut self, mem: &mut GuestMem, head: u16, len: u32) {
        self.push_used_all(mem, &[(head, len)]);
    }

    /// Completes several chains, as (head, length written) in order, behind a single update of
    /// the used `idx`. A driver that reads one entry as the start of a group (virtio-net's
    /// merged receive buffers) may look at the ring at any time from another vCPU, and must never
    /// find the first entry published without the rest.
    pub fn push_used_all(&mut self, mem: &mut GuestMem, entries: &[(u16, u32)]) {
        if entries.is_empty() {
            return;
        }
        // The driver may move the rings after the last `pop` (a fenced GPU command completes
        // later); the address sums below must not overflow, so check them again.
        if !self.rings_in_ram(mem) {
            self.broken = true;
            return;
        }
        let used_idx = self.next_used;
        let mut next = used_idx;
        for &(head, len) in entries {
            let entry = self.used + USED_RING + USED_ENTRY_SIZE * (next % self.size) as u64;
            mem.write_u32(entry, head as u32);
            mem.write_u32(entry + USED_ENTRY_LEN, len);
            next = next.wrapping_add(1);
        }
        self.next_used = next;
        mem.write_u16(self.used + USED_IDX, next);
        // Read after publishing `idx` (the write fences), as the spec orders it: the driver may
        // change its mind concurrently and we must see the value that applies to this
        // completion. With event idx the flag means nothing (2.7.7.2: the device must ignore
        // it); `used_event` asks for an interrupt once the used index passes it.
        let wanted = if self.event_idx {
            need_event(mem.read_u16(self.used_event_addr()), next, used_idx)
        } else {
            mem.read_u16(self.avail + AVAIL_FLAGS) & AVAIL_F_NO_INTERRUPT == 0
        };
        self.interrupt_due |= wanted;
    }
}

/// Appends the segments of the indirect table `table` points at (2.7.5.3). Its `next` fields
/// index the table, the chain starts at entry 0, and a table may not point at another table.
/// The WRITE flag of the pointing descriptor means nothing and is ignored.
fn walk_indirect_table(mem: &GuestMem, table: &Descriptor, segs: &mut Vec<Segment>) -> Option<()> {
    let bytes = table.len as u64;
    let entries = bytes / DESC_SIZE;
    if bytes == 0 || !bytes.is_multiple_of(DESC_SIZE) || entries > INDIRECT_MAX_ENTRIES {
        return None;
    }
    if !mem.contains(table.addr, bytes) {
        return None;
    }
    let mut current = 0u64;
    // As in the queue's own table: more steps than entries means a loop.
    for _ in 0..entries {
        if current >= entries {
            return None;
        }
        let descriptor = Descriptor::read(mem, table.addr + DESC_SIZE * current)?;
        if descriptor.flags & DESC_F_INDIRECT != 0 {
            return None;
        }
        segs.push(descriptor.segment(mem)?);
        if descriptor.flags & DESC_F_NEXT == 0 {
            return Some(());
        }
        current = descriptor.next as u64;
    }
    None
}

/// A virtio device model behind a PCI `Transport`. `kick` and `poll` return true when buffers
/// were completed; the device tests check it, but the transport interrupts for what the queues
/// published (`Queue::interrupt_due`), so a device that answers wrong still interrupts.
/// `Snapshot` is a supertrait so a `Box<dyn VirtioDev>` saves the device behind it; each device
/// derives it and skips its host side (its disk, its frame queues, its console handle).
pub(crate) trait VirtioDev: Send + Snapshot {
    /// Virtio device type (1 net, 2 block, 3 console, 4 entropy, 16 GPU, 18 input). PCI device id
    /// is `0x1040 + id`.
    fn device_type(&self) -> u16;
    /// Device-specific feature bits; the transport adds `VIRTIO_F_VERSION_1`.
    fn features(&self) -> u64;
    fn num_queues(&self) -> usize;
    /// Byte `off` of the device-specific config space; out-of-range reads should return 0.
    fn config_read(&self, off: usize) -> u8;
    fn config_write(&mut self, _off: usize, _v: u8) {}
    /// Driver wrote to the notify register of queue `q`.
    fn kick(&mut self, q: usize, queues: &mut [Queue], mem: &mut GuestMem) -> bool;
    /// Called every device tick (not only on kicks) for host-initiated work such as receive data.
    fn poll(&mut self, _queues: &mut [Queue], _mem: &mut GuestMem) -> bool {
        false
    }
    /// Whether `kick` finishes everything a doorbell asks for, so that nobody has to `poll` the
    /// device soon after one. A device whose `poll` moves host data into the buffers a doorbell
    /// just posted (a NIC, a console) must say false.
    fn kick_leaves_nothing_to_poll(&self) -> bool {
        false
    }
    /// True once per device config change; the transport bumps `config_gen` and raises the ISR bit.
    fn config_event(&mut self) -> bool {
        false
    }
    fn reset(&mut self) {}
    /// The driver's feature set once FEATURES_OK is accepted (and again each time the driver
    /// rewrites the status with FEATURES_OK set). A reset undoes it.
    fn features_negotiated(&mut self, _features: u64) {}
    /// Gives the backing disk back when the device is torn down for a machine reboot, so the
    /// next incarnation of the device can serve the same image. Only virtio-blk has one.
    fn into_disk(self: Box<Self>) -> Option<crate::disk::Disk> {
        None
    }
    /// The storage behind a virtio-blk device, for the BIOS's INT 13h, which reads and writes it
    /// without a virtqueue.
    #[cfg(not(freestanding))]
    fn block_backend(&mut self) -> Option<&mut dyn crate::disk::BlockBackend> {
        None
    }
    /// Makes everything the guest wrote durable before a snapshot is taken, so the snapshot and
    /// the disk agree (`docs/plans/29-snapshots.md`, "I/O consistency"). Only virtio-blk has
    /// storage.
    fn flush_storage(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Where a disk's slow requests may run (`DiskPort::set_notifier`). Only virtio-blk has one.
    fn set_disk_notifier(&mut self, _notifier: Option<JobNotifier>) {}
    /// The three `DiskPort` functions a doorbell's vCPU runs its disk requests through. Only
    /// virtio-blk has them.
    fn set_doorbell_caller(&mut self, _caller: Arc<DoorbellCaller>) {}
    fn take_caller_jobs(&mut self) -> Option<CallerJobs> {
        None
    }
    fn has_finished_disk_jobs(&mut self) -> bool {
        false
    }
    /// Why the device's state cannot go into a snapshot, if it cannot: state that lives outside
    /// the emulator (a 3D renderer's contexts).
    fn snapshot_blocker(&self) -> Option<&'static str> {
        None
    }
    /// The device's state was just restored from a snapshot: give the host side (the screen)
    /// what the guest had shown, which the new machine's handles have never seen.
    fn restored(&mut self) {}
}

/// virtio-pci modern transport for one device: decodes accesses to BAR0 and owns the common
/// config state (feature negotiation, status, queue setup).
#[derive(Snapshot)]
pub(crate) struct Transport {
    pub dev: Box<dyn VirtioDev>,
    pub queues: Vec<Queue>,
    pub status: u8,
    pub isr: u8,
    /// Bumped on every config change so a driver reading config in pieces can detect tearing.
    pub config_gen: u8,
    driver_feature_select: u32,
    device_feature_select: u32,
    driver_features: u64,
    queue_select: u16,
    /// MSI-X message control as the guest wrote it (enable and function mask only).
    msix_control: u16,
    msix_table: Vec<MsixEntry>,
    /// Table entry the configuration-change interrupt uses, and one per queue.
    config_vector: u16,
    queue_vectors: Vec<u16>,
    /// Messages sent since `take_messages`: (address, data).
    messages: Vec<(u64, u32)>,
    /// Offer `VIRTIO_F_ACCESS_PLATFORM` (the function sits behind the IOMMU).
    behind_iommu: bool,
    /// Queues the driver kicked whose work waits for the device thread's next `poll`, one bit
    /// per queue (`defer_kicks`). Saved: a snapshot taken between the doorbell and the tick
    /// must not lose the kick, or the guest waits for a completion that never comes.
    deferred_kicks: u64,
    /// Kicks run on the device thread (`poll`) instead of on the vCPU that rang the doorbell
    /// (`MachineConfig::device_work_on_device_thread`). Host configuration, not guest state.
    #[snapshot(skip)]
    pub defer_kicks: bool,
}

/// `deferred_kicks` has one bit per queue; no device has more queues than this.
const MAX_DEFERRED_QUEUES: usize = u64::BITS as usize;

impl Transport {
    pub fn new(dev: Box<dyn VirtioDev>) -> Self {
        let queue_count = dev.num_queues();
        Transport {
            dev,
            queues: vec![
                Queue {
                    size: QUEUE_MAX,
                    ..Default::default()
                };
                queue_count
            ],
            status: 0,
            isr: 0,
            config_gen: 0,
            driver_feature_select: 0,
            device_feature_select: 0,
            driver_features: 0,
            queue_select: 0,
            msix_control: 0,
            msix_table: vec![MsixEntry::RESET; queue_count + 1],
            config_vector: MSI_NO_VECTOR,
            queue_vectors: vec![MSI_NO_VECTOR; queue_count],
            messages: Vec::new(),
            behind_iommu: false,
            deferred_kicks: 0,
            defer_kicks: false,
        }
    }

    /// The state was just restored from a snapshot, perhaps one from before the device had this
    /// many queues (a virtio disk had one, whatever the vCPUs). The driver in it knows only the
    /// ones it found then; the rest are there, disabled, for the next one.
    pub fn restored(&mut self) {
        let queue_count = self.dev.num_queues();
        if self.queues.len() < queue_count {
            let unused = Queue {
                size: QUEUE_MAX,
                ..Default::default()
            };
            self.queues.resize(queue_count, unused);
            self.queue_vectors.resize(queue_count, MSI_NO_VECTOR);
            self.msix_table.resize(queue_count + 1, MsixEntry::RESET);
        }
        self.dev.restored();
    }

    /// Marks the function as behind an IOMMU, which makes it offer `VIRTIO_F_ACCESS_PLATFORM`.
    pub fn set_behind_iommu(&mut self, behind: bool) {
        self.behind_iommu = behind;
    }

    /// Entries in the MSI-X table: one for configuration changes and one per queue.
    pub fn msix_vectors(&self) -> usize {
        self.msix_table.len()
    }

    pub fn msix_control(&self) -> u16 {
        self.msix_control
    }

    /// The guest wrote the capability's message control. Enabling or unmasking the function
    /// delivers what fired in the meantime.
    pub fn set_msix_control(&mut self, control: u16) {
        self.msix_control = control & msix::CONTROL_WRITABLE;
        self.flush_pending_vectors();
    }

    fn msix_active(&self) -> bool {
        msix::enabled(self.msix_control)
    }

    fn signal_vector(&mut self, vector: u16) {
        msix::signal(
            self.msix_control,
            &mut self.msix_table,
            vector as usize,
            &mut self.messages,
        );
    }

    fn flush_pending_vectors(&mut self) {
        msix::flush_pending(self.msix_control, &mut self.msix_table, &mut self.messages);
    }

    /// MSI messages the device sent since the last call.
    pub fn take_messages(&mut self) -> Vec<(u64, u32)> {
        core::mem::take(&mut self.messages)
    }

    fn msix_read(&self, offset: u64, size: u8) -> u32 {
        let region = offset & !(REGION_SIZE - 1);
        let in_region = offset & (REGION_SIZE - 1);
        if region == MSIX_PBA_OFFSET {
            msix::read_pending(&self.msix_table, in_region, size)
        } else {
            msix::read_table(&self.msix_table, in_region, size)
        }
    }

    fn msix_write(&mut self, offset: u64, size: u8, value: u32) {
        let region = offset & !(REGION_SIZE - 1);
        let in_region = offset & (REGION_SIZE - 1);
        if region == MSIX_TABLE_OFFSET
            && msix::write_table(&mut self.msix_table, in_region, size, value)
        {
            self.flush_pending_vectors();
        }
    }

    /// Devices do no work (no kicks, no polling, no interrupts) until the driver reaches
    /// DRIVER_OK, and none again once FAILED or DEVICE_NEEDS_RESET is set.
    pub fn driver_ok(&self) -> bool {
        self.status & STATUS_DRIVER_OK != 0
            && self.status & (STATUS_FAILED | STATUS_DEVICE_NEEDS_RESET) == 0
    }

    /// Device reset, triggered by writing 0 to the status register. `config_gen` survives.
    fn reset(&mut self) {
        for queue in &mut self.queues {
            *queue = Queue {
                size: QUEUE_MAX,
                ..Default::default()
            };
        }
        self.status = 0;
        self.isr = 0;
        self.deferred_kicks = 0;
        self.driver_feature_select = 0;
        self.device_feature_select = 0;
        self.driver_features = 0;
        self.queue_select = 0;
        // The vector assignments are virtio state (the table and message control are PCI state
        // and survive a device reset).
        self.config_vector = MSI_NO_VECTOR;
        self.queue_vectors.fill(MSI_NO_VECTOR);
        self.dev.reset();
    }

    fn dev_features(&self) -> u64 {
        let access_platform = if self.behind_iommu {
            VIRTIO_F_ACCESS_PLATFORM
        } else {
            0
        };
        self.dev.features() | VIRTIO_F_VERSION_1 | RING_FEATURES | access_platform
    }

    /// Sets ISR bits and returns true only on the 0 -> nonzero transition. The PIC line is
    /// edge triggered, so the caller must raise the IRQ only on that edge; a read of the ISR
    /// register clears it and re-arms the next edge.
    fn set_isr(&mut self, bit: u8) -> bool {
        let edge = self.isr == 0;
        self.isr |= bit;
        edge
    }

    /// Called after every device callback that may have touched the queues. A queue interrupts
    /// when a completion it published was not suppressed (`interrupt_due`, set only by a push),
    /// whatever the device answered: with event idx the driver asks for one completion's
    /// interrupt only once, and a dropped one is never made up by the next completion. A queue
    /// found broken puts the device into DEVICE_NEEDS_RESET and notifies the driver with a
    /// configuration change, as the spec requires.
    fn finish_device_call(&mut self) -> bool {
        let mut due_queues = Vec::new();
        for (index, queue) in self.queues.iter_mut().enumerate() {
            if core::mem::take(&mut queue.interrupt_due) {
                due_queues.push(index);
            }
        }
        let mut raise = false;
        for index in due_queues {
            raise |= self.queue_interrupt(index);
        }
        if self.status & STATUS_DEVICE_NEEDS_RESET == 0 && self.queues.iter().any(|q| q.broken) {
            self.status |= STATUS_DEVICE_NEEDS_RESET;
            raise |= self.config_interrupt();
        }
        raise
    }

    /// With MSI-X on, an interrupt is the queue's vector (none assigned: none sent) and the ISR
    /// stays out of it; otherwise it is the INTx edge. Returns true for that edge.
    fn queue_interrupt(&mut self, queue: usize) -> bool {
        if self.msix_active() {
            self.signal_vector(self.queue_vectors[queue]);
            false
        } else {
            self.set_isr(ISR_QUEUE_INTERRUPT)
        }
    }

    fn config_interrupt(&mut self) -> bool {
        if self.msix_active() {
            self.signal_vector(self.config_vector);
            false
        } else {
            self.set_isr(ISR_CONFIG_CHANGE)
        }
    }

    pub fn poll(&mut self, mem: &mut GuestMem) -> bool {
        if !self.driver_ok() {
            self.deferred_kicks = 0;
            return false;
        }
        let mut kicks = core::mem::take(&mut self.deferred_kicks);
        while kicks != 0 {
            let queue = kicks.trailing_zeros() as usize;
            kicks &= kicks - 1;
            self.dev.kick(queue, &mut self.queues, mem);
        }
        self.dev.poll(&mut self.queues, mem);
        let mut raise = self.finish_device_call();
        if self.dev.config_event() {
            self.config_gen = self.config_gen.wrapping_add(1);
            raise |= self.config_interrupt();
        }
        raise
    }

    /// `off` is relative to BAR0.
    pub fn mmio_read(&mut self, off: u64, size: u8) -> u32 {
        let in_region = off & (REGION_SIZE - 1);
        match off & !(REGION_SIZE - 1) {
            COMMON_CFG_OFFSET => self.common_read(in_region, size),
            ISR_OFFSET => {
                let v = self.isr;
                self.isr = 0;
                v as u32
            }
            DEVICE_CFG_OFFSET => (0..size as usize).fold(0u32, |v, k| {
                v | (self.dev.config_read(in_region as usize + k) as u32) << (8 * k)
            }),
            MSIX_TABLE_OFFSET | MSIX_PBA_OFFSET => self.msix_read(off, size),
            _ => 0,
        }
    }

    /// Returns true if the guest should get an interrupt as a result of the write.
    pub fn mmio_write(&mut self, off: u64, size: u8, val: u32, mem: &mut GuestMem) -> bool {
        let in_region = off & (REGION_SIZE - 1);
        match off & !(REGION_SIZE - 1) {
            COMMON_CFG_OFFSET => self.common_write(in_region, size, val),
            DEVICE_CFG_OFFSET => {
                for k in 0..size as usize {
                    self.dev
                        .config_write(in_region as usize + k, (val >> (8 * k)) as u8);
                }
            }
            MSIX_TABLE_OFFSET => self.msix_write(off, size, val),
            NOTIFY_OFFSET => {
                // The queue is identified by the address, the written value is ignored.
                let queue = (in_region / NOTIFY_OFF_MULTIPLIER as u64) as usize;
                if queue < self.queues.len() && self.driver_ok() {
                    if self.defer_kicks && queue < MAX_DEFERRED_QUEUES {
                        self.deferred_kicks |= 1 << queue;
                        return false;
                    }
                    self.dev.kick(queue, &mut self.queues, mem);
                    return self.finish_device_call();
                }
            }
            _ => {}
        }
        false
    }

    /// Whether the write at `off` is a doorbell `mmio_write` serves completely, leaving nothing
    /// for the device thread.
    pub fn serves_doorbell_inline(&self, off: u64) -> bool {
        !self.defer_kicks
            && off & !(REGION_SIZE - 1) == NOTIFY_OFFSET
            && self.dev.kick_leaves_nothing_to_poll()
    }

    /// A vector assignment sticks only if the table has that entry; the driver reads the field
    /// back to find out.
    fn checked_vector(&self, vector: u16) -> u16 {
        if (vector as usize) < self.msix_table.len() {
            vector
        } else {
            MSI_NO_VECTOR
        }
    }

    /// Queue picked by `queue_select`, if it exists.
    fn selected_queue(&mut self) -> Option<&mut Queue> {
        self.queues.get_mut(self.queue_select as usize)
    }

    fn common_read(&mut self, off: u64, size: u8) -> u32 {
        let Some((base, _)) = COMMON_FIELDS
            .iter()
            .copied()
            .find(|&(start, width)| off >= start && off < start + width)
        else {
            return 0;
        };
        let value: u64 = match base {
            COMMON_DEVICE_FEATURE_SELECT => self.device_feature_select as u64,
            // Selectors 2 and 3 are the extended (bits 64-127) words newer kernels probe; they
            // must read as zero, not alias onto 0/1 (aliasing cleared VERSION_1 in the driver).
            COMMON_DEVICE_FEATURE => match self.device_feature_select {
                0 | 1 => (self.dev_features() >> (32 * self.device_feature_select)) as u32 as u64,
                _ => 0,
            },
            COMMON_DRIVER_FEATURE_SELECT => self.driver_feature_select as u64,
            COMMON_DRIVER_FEATURE => match self.driver_feature_select {
                0 | 1 => (self.driver_features >> (32 * self.driver_feature_select)) as u32 as u64,
                _ => 0,
            },
            COMMON_MSIX_CONFIG => self.config_vector as u64,
            COMMON_QUEUE_MSIX_VECTOR => self
                .queue_vectors
                .get(self.queue_select as usize)
                .copied()
                .unwrap_or(MSI_NO_VECTOR) as u64,
            COMMON_NUM_QUEUES => self.queues.len() as u64,
            COMMON_DEVICE_STATUS => self.status as u64,
            COMMON_CONFIG_GENERATION => self.config_gen as u64,
            COMMON_QUEUE_SELECT => self.queue_select as u64,
            // Size 0 for a nonexistent queue; Linux treats that as "no such queue".
            COMMON_QUEUE_SIZE => self.selected_queue().map_or(0, |q| q.size) as u64,
            COMMON_QUEUE_ENABLE => self.selected_queue().map_or(0, |q| q.enabled as u64),
            COMMON_QUEUE_NOTIFY_OFF => self.queue_select as u64,
            COMMON_QUEUE_DESC => self.selected_queue().map_or(0, |q| q.desc),
            COMMON_QUEUE_DRIVER => self.selected_queue().map_or(0, |q| q.avail),
            COMMON_QUEUE_DEVICE => self.selected_queue().map_or(0, |q| q.used),
            _ => return 0,
        };
        let byte_shift = 8 * (off - base);
        let mask = if size >= 4 {
            u32::MAX
        } else {
            (1u32 << (8 * size)) - 1
        };
        ((value >> byte_shift) as u32) & mask
    }

    /// Writes must match a register's exact offset and width; anything else is ignored.
    fn common_write(&mut self, off: u64, size: u8, val: u32) {
        match (off, size) {
            (COMMON_DEVICE_FEATURE_SELECT, 4) => self.device_feature_select = val,
            (COMMON_DRIVER_FEATURE_SELECT, 4) => self.driver_feature_select = val,
            (COMMON_DRIVER_FEATURE, 4) if self.driver_feature_select < 2 => {
                let shift = 32 * self.driver_feature_select;
                self.driver_features =
                    (self.driver_features & !(0xffff_ffffu64 << shift)) | (val as u64) << shift;
            }
            (COMMON_DEVICE_STATUS, 1) => {
                let status = val as u8;
                if status == 0 {
                    self.reset();
                } else {
                    // The driver cannot set or clear NEEDS_RESET; only the device and a reset can.
                    let mut accepted = (status & !STATUS_DEVICE_NEEDS_RESET)
                        | (self.status & STATUS_DEVICE_NEEDS_RESET);
                    if accepted & STATUS_FEATURES_OK != 0 {
                        // Refuse by not latching FEATURES_OK; the driver re-reads the status to find out.
                        let wanted = self.driver_features;
                        if wanted & VIRTIO_F_VERSION_1 == 0 || wanted & !self.dev_features() != 0 {
                            accepted &= !STATUS_FEATURES_OK;
                        } else {
                            for queue in &mut self.queues {
                                queue.indirect_desc = wanted & VIRTIO_RING_F_INDIRECT_DESC != 0;
                                queue.event_idx = wanted & VIRTIO_RING_F_EVENT_IDX != 0;
                            }
                            self.dev.features_negotiated(wanted);
                        }
                    }
                    self.status = accepted;
                }
            }
            (COMMON_QUEUE_SELECT, 2) => self.queue_select = val as u16,
            (COMMON_MSIX_CONFIG, 2) => self.config_vector = self.checked_vector(val as u16),
            (COMMON_QUEUE_MSIX_VECTOR, 2) => {
                let vector = self.checked_vector(val as u16);
                if let Some(slot) = self.queue_vectors.get_mut(self.queue_select as usize) {
                    *slot = vector;
                }
            }
            (COMMON_QUEUE_SIZE, 2) => {
                let size = val as u16;
                if let Some(queue) = self.selected_queue()
                    && size.is_power_of_two()
                    && size <= QUEUE_MAX
                {
                    queue.size = size;
                }
            }
            (COMMON_QUEUE_ENABLE, 2) => {
                if let Some(queue) = self.selected_queue() {
                    queue.enabled = val & 1 != 0;
                    queue.last_avail = 0;
                    queue.next_used = 0;
                }
            }
            (_, 4)
                if matches!(
                    off & !QUEUE_ADDR_HIGH_HALF,
                    COMMON_QUEUE_DESC | COMMON_QUEUE_DRIVER | COMMON_QUEUE_DEVICE
                ) =>
            {
                let high_half = off & QUEUE_ADDR_HIGH_HALF != 0;
                let which = off & !QUEUE_ADDR_HIGH_HALF;
                if let Some(queue) = self.selected_queue() {
                    let addr = match which {
                        COMMON_QUEUE_DESC => &mut queue.desc,
                        COMMON_QUEUE_DRIVER => &mut queue.avail,
                        _ => &mut queue.used,
                    };
                    *addr = if high_half {
                        (*addr & 0xffff_ffff) | (val as u64) << 32
                    } else {
                        (*addr & !0xffff_ffff) | val as u64
                    };
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
pub(crate) mod testutil {
    use super::*;

    /// Identity-map test DMA except for one present page which the device may only write.
    /// The rings remain readable, so a payload fault happens after `Queue::pop` validates it.
    pub fn iommu_deny_read(ram: &mut [u8], denied_page: u64) -> super::super::iommu::Iommu {
        use super::super::iommu::Iommu;
        const PAGE: usize = 4096;
        const REQUESTER: usize = 0x18;
        const DEVICE_TABLE: usize = 0x4000;
        const PAGE_TABLE: usize = 0x7000;
        const PRESENT: u64 = 1;
        const READ: u64 = 1 << 61;
        const WRITE: u64 = 1 << 62;
        assert!(ram.len() <= PAGE * 512);
        assert_ne!(denied_page as usize, DEVICE_TABLE);
        assert_ne!(denied_page as usize, PAGE_TABLE);
        for page in (0..ram.len()).step_by(PAGE) {
            let permissions = if page as u64 == denied_page {
                WRITE
            } else {
                READ | WRITE
            };
            let entry = page as u64 | PRESENT | permissions;
            ram[PAGE_TABLE + page / PAGE * 8..PAGE_TABLE + page / PAGE * 8 + 8]
                .copy_from_slice(&entry.to_le_bytes());
        }
        let dte = PRESENT | 1 << 1 | 1 << 9 | PAGE_TABLE as u64 | READ | WRITE;
        let at = DEVICE_TABLE + REQUESTER * 32;
        ram[at..at + 8].copy_from_slice(&dte.to_le_bytes());
        let mut iommu = Iommu::new();
        let mut mem = super::super::guestmem::test_mem(ram);
        iommu.mmio_write(0, 8, DEVICE_TABLE as u64, &mut mem);
        iommu.mmio_write(0x18, 8, 1, &mut mem);
        iommu
    }

    pub fn setup_queue(ram: &mut [u8], desc: u64, avail: u64, used: u64, size: u16) -> Queue {
        let _ = ram;
        Queue {
            size,
            enabled: true,
            desc,
            avail,
            used,
            ..Default::default()
        }
    }

    pub fn put_desc(ram: &mut [u8], desc: u64, i: u16, addr: u64, len: u32, flags: u16, next: u16) {
        let d = (desc + DESC_SIZE * i as u64) as usize;
        ram[d..d + 8].copy_from_slice(&addr.to_le_bytes());
        ram[d + 8..d + 12].copy_from_slice(&len.to_le_bytes());
        ram[d + 12..d + 14].copy_from_slice(&flags.to_le_bytes());
        ram[d + 14..d + 16].copy_from_slice(&next.to_le_bytes());
    }

    pub fn post(ram: &mut [u8], avail: u64, size: u16, head: u16) {
        let a = avail as usize;
        let idx = u16::from_le_bytes([ram[a + 2], ram[a + 3]]);
        let slot = (idx % size) as usize;
        ram[a + 4 + 2 * slot..a + 6 + 2 * slot].copy_from_slice(&head.to_le_bytes());
        ram[a + 2..a + 4].copy_from_slice(&idx.wrapping_add(1).to_le_bytes());
    }

    pub fn used_idx(ram: &[u8], used: u64) -> u16 {
        let u = used as usize;
        u16::from_le_bytes([ram[u + 2], ram[u + 3]])
    }

    /// (id, len) of used-ring slot `slot`.
    pub fn used_entry(ram: &[u8], used: u64, slot: usize) -> (u32, u32) {
        let at = used as usize + USED_RING as usize + USED_ENTRY_SIZE as usize * slot;
        (
            u32::from_le_bytes(ram[at..at + 4].try_into().unwrap()),
            u32::from_le_bytes(ram[at + 4..at + 8].try_into().unwrap()),
        )
    }

    /// Overwrites the available ring's free-running `idx` without queueing a head.
    pub fn set_avail_idx(ram: &mut [u8], avail: u64, idx: u16) {
        let at = avail as usize + AVAIL_IDX as usize;
        ram[at..at + 2].copy_from_slice(&idx.to_le_bytes());
    }

    pub fn set_avail_flags(ram: &mut [u8], avail: u64, flags: u16) {
        let at = avail as usize;
        ram[at..at + 2].copy_from_slice(&flags.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::*;
    use super::*;
    use crate::dev::guestmem::test_mem;
    use crate::dev::msix::{
        ENTRY_ADDRESS_HIGH as MSIX_ENTRY_ADDRESS_HIGH, ENTRY_ADDRESS_LOW as MSIX_ENTRY_ADDRESS_LOW,
        ENTRY_BYTES as MSIX_ENTRY_SIZE, ENTRY_CONTROL as MSIX_ENTRY_CONTROL,
        ENTRY_DATA as MSIX_ENTRY_DATA,
    };
    use crate::dev::vblk::VirtioBlk;
    use crate::disk::Disk;
    use std::sync::{Arc, Mutex};

    const STATUS_ACKNOWLEDGE: u8 = 1;
    const STATUS_DRIVER: u8 = 2;
    const STATUS_DEVICE_NEEDS_RESET: u8 = 0x40;
    const RING_F_NO_INTERRUPT: u16 = 1;

    const RAM_BYTES: usize = 0x2_0000;
    const QUEUE_SIZE: u16 = 8;
    const DESC0: u64 = 0x1000;
    const AVAIL0: u64 = 0x2000;
    const USED0: u64 = 0x3000;
    const DESC1: u64 = 0x4000;
    const AVAIL1: u64 = 0x5000;
    const USED1: u64 = 0x6000;
    const BUF_A: u64 = 0x8000;
    const BUF_B: u64 = 0x9000;

    /// A popped chain: head index and its (address, length, device-writable) segments.
    type PoppedChain = (u16, Vec<(u64, u32, bool)>);

    /// What the probe device saw and how it should answer; shared with the test through an `Arc`.
    #[derive(Default)]
    struct Probe {
        features: u64,
        queue_count: usize,
        config: [u8; 16],
        config_writes: Vec<(usize, u8)>,
        kicks: Vec<usize>,
        resets: u32,
        /// Heads and segment lists of every chain the device popped.
        popped: Vec<PoppedChain>,
        poll_pops_queue: Option<usize>,
        config_event: bool,
        /// Every feature set `features_negotiated` was told about.
        negotiated: Vec<u64>,
        /// Kicks answer false even after completing buffers.
        kick_denies_completion: bool,
    }

    /// The probe is the test's view of the device, not guest state: nothing to save.
    #[derive(crate::snapshot::Snapshot)]
    struct ProbeDev(#[snapshot(skip)] Arc<Mutex<Probe>>);

    impl ProbeDev {
        fn drain(&self, queue: usize, queues: &mut [Queue], mem: &mut GuestMem) -> bool {
            let mut any = false;
            while let Some(chain) = queues[queue].pop(mem) {
                let mut probe = self.0.lock().unwrap();
                probe.popped.push((
                    chain.head,
                    chain
                        .segs
                        .iter()
                        .map(|seg| (seg.addr, seg.len, seg.device_writable))
                        .collect(),
                ));
                drop(probe);
                queues[queue].push_used(mem, chain.head, chain.writable() as u32);
                any = true;
            }
            any
        }
    }

    impl VirtioDev for ProbeDev {
        fn device_type(&self) -> u16 {
            DEVICE_TYPE_BLOCK
        }
        fn features(&self) -> u64 {
            self.0.lock().unwrap().features
        }
        fn num_queues(&self) -> usize {
            self.0.lock().unwrap().queue_count
        }
        fn config_read(&self, off: usize) -> u8 {
            self.0.lock().unwrap().config.get(off).copied().unwrap_or(0)
        }
        fn config_write(&mut self, off: usize, value: u8) {
            self.0.lock().unwrap().config_writes.push((off, value));
        }
        fn kick(&mut self, queue: usize, queues: &mut [Queue], mem: &mut GuestMem) -> bool {
            self.0.lock().unwrap().kicks.push(queue);
            let completed = self.drain(queue, queues, mem);
            completed && !self.0.lock().unwrap().kick_denies_completion
        }
        fn poll(&mut self, queues: &mut [Queue], mem: &mut GuestMem) -> bool {
            let queue = self.0.lock().unwrap().poll_pops_queue;
            queue.is_some_and(|queue| self.drain(queue, queues, mem))
        }
        fn config_event(&mut self) -> bool {
            std::mem::take(&mut self.0.lock().unwrap().config_event)
        }
        fn reset(&mut self) {
            self.0.lock().unwrap().resets += 1;
        }
        fn features_negotiated(&mut self, features: u64) {
            self.0.lock().unwrap().negotiated.push(features);
        }
    }

    struct Rig {
        transport: Transport,
        probe: Arc<Mutex<Probe>>,
        ram: Vec<u8>,
    }

    impl Rig {
        fn new(queue_count: usize, features: u64) -> Rig {
            let probe = Arc::new(Mutex::new(Probe {
                queue_count,
                features,
                ..Default::default()
            }));
            Rig {
                transport: Transport::new(Box::new(ProbeDev(probe.clone()))),
                probe,
                ram: vec![0; RAM_BYTES],
            }
        }

        fn read(&mut self, off: u64, size: u8) -> u32 {
            self.transport.mmio_read(off, size)
        }

        fn write(&mut self, off: u64, size: u8, value: u32) -> bool {
            let mut mem = test_mem(&mut self.ram);
            self.transport.mmio_write(off, size, value, &mut mem)
        }

        fn poll(&mut self) -> bool {
            let mut mem = test_mem(&mut self.ram);
            self.transport.poll(&mut mem)
        }

        fn status(&mut self) -> u8 {
            self.read(COMMON_DEVICE_STATUS, 1) as u8
        }

        /// Programs queue `index` through the common config registers like a driver would.
        fn program_queue(&mut self, index: u16, size: u16, desc: u64, avail: u64, used: u64) {
            self.write(COMMON_QUEUE_SELECT, 2, index as u32);
            self.write(COMMON_QUEUE_SIZE, 2, size as u32);
            for (base, addr) in [
                (COMMON_QUEUE_DESC, desc),
                (COMMON_QUEUE_DRIVER, avail),
                (COMMON_QUEUE_DEVICE, used),
            ] {
                self.write(base, 4, addr as u32);
                self.write(base + QUEUE_ADDR_HIGH_HALF, 4, (addr >> 32) as u32);
            }
            self.write(COMMON_QUEUE_ENABLE, 2, 1);
        }

        /// Full driver bring-up: negotiate everything offered but the ring features (so the
        /// tests of the plain ring see `NO_INTERRUPT` honored), program queue 0 (and 1 if
        /// present), set DRIVER_OK.
        fn bring_up(&mut self) {
            self.bring_up_negotiating(self.transport.dev_features() & !RING_FEATURES);
        }

        /// `bring_up` taking indirect descriptors and event idx too.
        fn bring_up_with_ring_features(&mut self) {
            self.bring_up_negotiating(self.transport.dev_features());
        }

        fn bring_up_negotiating(&mut self, features: u64) {
            self.write(COMMON_DEVICE_STATUS, 1, STATUS_ACKNOWLEDGE as u32);
            self.write(
                COMMON_DEVICE_STATUS,
                1,
                (STATUS_ACKNOWLEDGE | STATUS_DRIVER) as u32,
            );
            for select in 0..2 {
                self.write(COMMON_DRIVER_FEATURE_SELECT, 4, select);
                self.write(COMMON_DRIVER_FEATURE, 4, (features >> (32 * select)) as u32);
            }
            let base = STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK;
            self.write(COMMON_DEVICE_STATUS, 1, base as u32);
            self.program_queue(0, QUEUE_SIZE, DESC0, AVAIL0, USED0);
            if self.transport.queues.len() > 1 {
                self.program_queue(1, QUEUE_SIZE, DESC1, AVAIL1, USED1);
            }
            self.write(COMMON_DEVICE_STATUS, 1, (base | STATUS_DRIVER_OK) as u32);
        }

        fn kick(&mut self, queue: u64) -> bool {
            self.write(
                NOTIFY_OFFSET + queue * NOTIFY_OFF_MULTIPLIER as u64,
                2,
                queue as u32,
            )
        }

        fn popped(&self) -> usize {
            self.probe.lock().unwrap().popped.len()
        }
    }

    #[test]
    fn extended_feature_selectors_do_not_alias() {
        let mut t = Transport::new(Box::new(VirtioBlk::new(Disk::memory(vec![0; 4096]))));
        let mut ram = vec![0u8; 4096];
        let mut mem = test_mem(&mut ram);
        let mut w = |t: &mut Transport, off: u64, size, v| t.mmio_write(off, size, v, &mut mem);
        // Linux 6.18 negotiates 128 feature bits: it reads and writes selectors 0..=3.
        let mut offered = [0u32; 4];
        for sel in 0..4 {
            w(&mut t, COMMON_DEVICE_FEATURE_SELECT, 4, sel);
            offered[sel as usize] = t.mmio_read(COMMON_DEVICE_FEATURE, 4);
        }
        assert_eq!(offered[2..], [0, 0]);
        assert_ne!(offered[1] & 1, 0, "VERSION_1 offered");
        for sel in 0..4 {
            w(&mut t, COMMON_DRIVER_FEATURE_SELECT, 4, sel);
            w(&mut t, COMMON_DRIVER_FEATURE, 4, offered[sel as usize]);
        }
        w(
            &mut t,
            COMMON_DEVICE_STATUS,
            1,
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK) as u32,
        );
        assert_ne!(
            t.mmio_read(COMMON_DEVICE_STATUS, 1) & STATUS_FEATURES_OK as u32,
            0,
            "FEATURES_OK must stick"
        );
    }

    fn kicks(rig: &Rig) -> Vec<usize> {
        rig.probe.lock().unwrap().kicks.clone()
    }

    #[test]
    fn a_deferred_doorbell_kicks_the_device_on_the_next_poll_and_only_then() {
        let mut rig = Rig::new(2, 0);
        rig.transport.defer_kicks = true;
        rig.bring_up();
        assert!(!rig.kick(1));
        assert!(!rig.kick(0));
        assert!(kicks(&rig).is_empty(), "the doorbell itself runs nothing");
        rig.poll();
        assert_eq!(kicks(&rig), [0, 1]);
        rig.poll();
        assert_eq!(kicks(&rig), [0, 1], "each doorbell is run once");
    }

    #[test]
    fn deferred_doorbells_on_one_queue_run_as_one_kick() {
        let mut rig = Rig::new(1, 0);
        rig.transport.defer_kicks = true;
        rig.bring_up();
        rig.kick(0);
        rig.kick(0);
        rig.poll();
        assert_eq!(kicks(&rig), [0]);
    }

    #[test]
    fn a_deferred_kick_completes_the_guests_buffers_and_interrupts_from_the_poll() {
        let mut rig = Rig::new(1, 0);
        rig.transport.defer_kicks = true;
        rig.bring_up();
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(!rig.kick(0));
        assert_eq!(rig.popped(), 0);
        assert!(
            rig.poll(),
            "the completion raises the interrupt from the device thread"
        );
        assert_eq!(rig.popped(), 1);
    }

    #[test]
    fn a_reset_drops_kicks_still_waiting_for_the_device_thread() {
        let mut rig = Rig::new(1, 0);
        rig.transport.defer_kicks = true;
        rig.bring_up();
        rig.kick(0);
        rig.write(COMMON_DEVICE_STATUS, 1, 0);
        rig.bring_up();
        rig.poll();
        assert!(kicks(&rig).is_empty());
    }

    #[test]
    fn without_deferral_the_doorbell_kicks_at_once() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        rig.kick(0);
        assert_eq!(kicks(&rig), [0]);
    }

    #[test]
    fn avail_idx_ahead_of_ring_size_marks_device_needs_reset() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        set_avail_idx(&mut rig.ram, AVAIL0, QUEUE_SIZE + 1);
        rig.kick(0);
        assert_eq!(rig.popped(), 0);
        assert_ne!(rig.status() & STATUS_DEVICE_NEEDS_RESET, 0);
    }

    #[test]
    fn avail_flag_no_interrupt_suppresses_interrupt_and_isr() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        set_avail_flags(&mut rig.ram, AVAIL0, RING_F_NO_INTERRUPT);
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 16, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(!rig.kick(0));
        assert_eq!(rig.popped(), 1);
        assert_eq!(used_idx(&rig.ram, USED0), 1);
        assert_eq!(rig.read(ISR_OFFSET, 1), 0);
    }

    #[test]
    fn descriptor_loop_marks_device_needs_reset() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 16, DESC_F_NEXT, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        rig.kick(0);
        assert_eq!(rig.popped(), 0);
        assert_ne!(rig.status() & STATUS_DEVICE_NEEDS_RESET, 0);
    }

    #[test]
    fn head_index_beyond_queue_size_marks_device_needs_reset() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, QUEUE_SIZE);
        rig.kick(0);
        assert_eq!(rig.popped(), 0);
        assert_ne!(rig.status() & STATUS_DEVICE_NEEDS_RESET, 0);
    }

    #[test]
    fn descriptor_outside_ram_marks_device_needs_reset() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        put_desc(&mut rig.ram, DESC0, 0, RAM_BYTES as u64 - 4, 16, 0, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        rig.kick(0);
        assert_eq!(rig.popped(), 0);
        assert_ne!(rig.status() & STATUS_DEVICE_NEEDS_RESET, 0);
    }

    /// Offsets inside the common config region, as the spec's `struct virtio_pci_common_cfg` lays
    /// them out; spelled out here so a renumbering in the implementation is caught.
    const SPEC_DEVICE_FEATURE_SELECT: u64 = 0x00;
    const SPEC_DEVICE_FEATURE: u64 = 0x04;
    const SPEC_DRIVER_FEATURE_SELECT: u64 = 0x08;
    const SPEC_DRIVER_FEATURE: u64 = 0x0c;
    const SPEC_MSIX_CONFIG: u64 = 0x10;
    const SPEC_NUM_QUEUES: u64 = 0x12;
    const SPEC_DEVICE_STATUS: u64 = 0x14;
    const SPEC_CONFIG_GENERATION: u64 = 0x15;
    const SPEC_QUEUE_SELECT: u64 = 0x16;
    const SPEC_QUEUE_SIZE: u64 = 0x18;
    const SPEC_QUEUE_MSIX_VECTOR: u64 = 0x1a;
    const SPEC_QUEUE_ENABLE: u64 = 0x1c;
    const SPEC_QUEUE_NOTIFY_OFF: u64 = 0x1e;
    const SPEC_QUEUE_DESC: u64 = 0x20;
    const SPEC_QUEUE_DRIVER: u64 = 0x28;
    const SPEC_QUEUE_DEVICE: u64 = 0x30;
    const VERSION_1_HIGH_WORD_BIT: u32 = 1;
    const NO_VECTOR: u32 = 0xffff;
    const OFFERED_FEATURES: u64 = (1 << 40) | 0x24;

    #[test]
    fn spec_offsets_match_the_implementation() {
        assert_eq!(COMMON_DEVICE_FEATURE_SELECT, SPEC_DEVICE_FEATURE_SELECT);
        assert_eq!(COMMON_DEVICE_FEATURE, SPEC_DEVICE_FEATURE);
        assert_eq!(COMMON_DRIVER_FEATURE_SELECT, SPEC_DRIVER_FEATURE_SELECT);
        assert_eq!(COMMON_DRIVER_FEATURE, SPEC_DRIVER_FEATURE);
        assert_eq!(COMMON_MSIX_CONFIG, SPEC_MSIX_CONFIG);
        assert_eq!(COMMON_NUM_QUEUES, SPEC_NUM_QUEUES);
        assert_eq!(COMMON_DEVICE_STATUS, SPEC_DEVICE_STATUS);
        assert_eq!(COMMON_CONFIG_GENERATION, SPEC_CONFIG_GENERATION);
        assert_eq!(COMMON_QUEUE_SELECT, SPEC_QUEUE_SELECT);
        assert_eq!(COMMON_QUEUE_SIZE, SPEC_QUEUE_SIZE);
        assert_eq!(COMMON_QUEUE_MSIX_VECTOR, SPEC_QUEUE_MSIX_VECTOR);
        assert_eq!(COMMON_QUEUE_ENABLE, SPEC_QUEUE_ENABLE);
        assert_eq!(COMMON_QUEUE_NOTIFY_OFF, SPEC_QUEUE_NOTIFY_OFF);
        assert_eq!(COMMON_QUEUE_DESC, SPEC_QUEUE_DESC);
        assert_eq!(COMMON_QUEUE_DRIVER, SPEC_QUEUE_DRIVER);
        assert_eq!(COMMON_QUEUE_DEVICE, SPEC_QUEUE_DEVICE);
    }

    #[test]
    fn queue_max_is_a_power_of_two_the_16_bit_indices_wrap_on() {
        assert!(QUEUE_MAX.is_power_of_two());
        assert_eq!(0x1_0000u32 % QUEUE_MAX as u32, 0);
    }

    #[test]
    fn bar_regions_are_disjoint_and_page_sized() {
        let mut regions = [
            COMMON_CFG_OFFSET,
            ISR_OFFSET,
            DEVICE_CFG_OFFSET,
            NOTIFY_OFFSET,
        ];
        regions.sort();
        for pair in regions.windows(2) {
            assert!(pair[1] - pair[0] >= REGION_SIZE);
        }
        assert!(REGION_SIZE.is_power_of_two());
    }

    #[test]
    fn device_feature_words_are_selected_by_device_feature_select() {
        let mut rig = Rig::new(1, OFFERED_FEATURES);
        rig.write(COMMON_DEVICE_FEATURE_SELECT, 4, 0);
        assert_eq!(
            rig.read(COMMON_DEVICE_FEATURE, 4),
            0x24 | RING_FEATURES as u32
        );
        rig.write(COMMON_DEVICE_FEATURE_SELECT, 4, 1);
        assert_eq!(
            rig.read(COMMON_DEVICE_FEATURE, 4),
            (1 << 8) | VERSION_1_HIGH_WORD_BIT
        );
    }

    #[test]
    fn version_1_and_the_ring_features_are_offered_even_when_the_device_offers_nothing() {
        let mut rig = Rig::new(1, 0);
        rig.write(COMMON_DEVICE_FEATURE_SELECT, 4, 0);
        assert_eq!(rig.read(COMMON_DEVICE_FEATURE, 4), RING_FEATURES as u32);
        rig.write(COMMON_DEVICE_FEATURE_SELECT, 4, 1);
        assert_eq!(rig.read(COMMON_DEVICE_FEATURE, 4), VERSION_1_HIGH_WORD_BIT);
    }

    #[test]
    fn feature_selectors_read_back_what_was_written_including_large_values() {
        let mut rig = Rig::new(1, 0);
        rig.write(COMMON_DEVICE_FEATURE_SELECT, 4, 3);
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 0xdead_beef);
        assert_eq!(rig.read(COMMON_DEVICE_FEATURE_SELECT, 4), 3);
        assert_eq!(rig.read(COMMON_DRIVER_FEATURE_SELECT, 4), 0xdead_beef);
    }

    #[test]
    fn device_feature_for_selectors_two_and_up_reads_zero() {
        let mut rig = Rig::new(1, u64::MAX >> 1);
        for select in [2, 3, 0x8000_0000, u32::MAX] {
            rig.write(COMMON_DEVICE_FEATURE_SELECT, 4, select);
            assert_eq!(
                rig.read(COMMON_DEVICE_FEATURE, 4),
                0,
                "selector {select:#x}"
            );
        }
    }

    #[test]
    fn driver_features_are_stored_per_32_bit_word_and_read_back() {
        let mut rig = Rig::new(1, OFFERED_FEATURES);
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 0);
        rig.write(COMMON_DRIVER_FEATURE, 4, 0x24);
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 1);
        rig.write(COMMON_DRIVER_FEATURE, 4, 0x101);
        assert_eq!(rig.read(COMMON_DRIVER_FEATURE, 4), 0x101);
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 0);
        assert_eq!(rig.read(COMMON_DRIVER_FEATURE, 4), 0x24);
        rig.write(COMMON_DRIVER_FEATURE, 4, 0x20);
        assert_eq!(
            rig.read(COMMON_DRIVER_FEATURE, 4),
            0x20,
            "rewriting a word replaces it"
        );
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 1);
        assert_eq!(
            rig.read(COMMON_DRIVER_FEATURE, 4),
            0x101,
            "other word untouched"
        );
    }

    #[test]
    fn driver_feature_writes_for_selectors_two_and_up_are_ignored() {
        let mut rig = Rig::new(1, 0);
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 2);
        rig.write(COMMON_DRIVER_FEATURE, 4, 0xffff_ffff);
        assert_eq!(rig.read(COMMON_DRIVER_FEATURE, 4), 0);
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 0);
        assert_eq!(rig.read(COMMON_DRIVER_FEATURE, 4), 0);
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 1);
        assert_eq!(rig.read(COMMON_DRIVER_FEATURE, 4), 0);
    }

    fn negotiate(rig: &mut Rig, low: u32, high: u32) -> u8 {
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 0);
        rig.write(COMMON_DRIVER_FEATURE, 4, low);
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 1);
        rig.write(COMMON_DRIVER_FEATURE, 4, high);
        rig.write(
            COMMON_DEVICE_STATUS,
            1,
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK) as u32,
        );
        rig.status()
    }

    #[test]
    fn features_ok_sticks_for_version_1_plus_a_subset_of_the_offered_features() {
        let mut rig = Rig::new(1, OFFERED_FEATURES);
        let status = negotiate(&mut rig, 0x04, VERSION_1_HIGH_WORD_BIT);
        assert_eq!(
            status,
            STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK
        );
    }

    #[test]
    fn features_ok_sticks_for_exactly_everything_offered() {
        let mut rig = Rig::new(1, OFFERED_FEATURES);
        let status = negotiate(&mut rig, 0x24, (1 << 8) | VERSION_1_HIGH_WORD_BIT);
        assert_ne!(status & STATUS_FEATURES_OK, 0);
    }

    #[test]
    fn the_device_learns_the_features_once_features_ok_sticks() {
        let mut rig = Rig::new(1, OFFERED_FEATURES);
        negotiate(&mut rig, 0x24, VERSION_1_HIGH_WORD_BIT);
        assert_eq!(
            rig.probe.lock().unwrap().negotiated,
            vec![0x24 | VIRTIO_F_VERSION_1]
        );
    }

    #[test]
    fn a_refused_feature_set_is_not_passed_to_the_device() {
        let mut rig = Rig::new(1, OFFERED_FEATURES);
        negotiate(&mut rig, 0x24 | 0x100, VERSION_1_HIGH_WORD_BIT);
        negotiate(&mut rig, 0x24, 0);
        assert!(rig.probe.lock().unwrap().negotiated.is_empty());
    }

    #[test]
    fn features_ok_is_refused_without_version_1() {
        let mut rig = Rig::new(1, OFFERED_FEATURES);
        let status = negotiate(&mut rig, 0x24, 0);
        assert_eq!(status, STATUS_ACKNOWLEDGE | STATUS_DRIVER);
    }

    #[test]
    fn features_ok_is_refused_for_a_feature_the_device_did_not_offer() {
        let mut rig = Rig::new(1, OFFERED_FEATURES);
        let status = negotiate(&mut rig, 0x24 | 0x100, VERSION_1_HIGH_WORD_BIT);
        assert_eq!(status & STATUS_FEATURES_OK, 0);
        let status = negotiate(&mut rig, 0x24, VERSION_1_HIGH_WORD_BIT | 0x4);
        assert_eq!(status & STATUS_FEATURES_OK, 0);
    }

    #[test]
    fn access_platform_is_offered_only_behind_an_iommu_and_then_the_driver_may_take_it() {
        const ACCESS_PLATFORM_HIGH_WORD_BIT: u32 = 1 << 1;
        let mut plain = Rig::new(1, 0);
        plain.write(COMMON_DEVICE_FEATURE_SELECT, 4, 1);
        assert_eq!(
            plain.read(COMMON_DEVICE_FEATURE, 4),
            VERSION_1_HIGH_WORD_BIT
        );
        let status = negotiate(
            &mut plain,
            0,
            VERSION_1_HIGH_WORD_BIT | ACCESS_PLATFORM_HIGH_WORD_BIT,
        );
        assert_eq!(
            status & STATUS_FEATURES_OK,
            0,
            "not offered, so not accepted"
        );

        let mut behind = Rig::new(1, 0);
        behind.transport.set_behind_iommu(true);
        behind.write(COMMON_DEVICE_FEATURE_SELECT, 4, 1);
        assert_eq!(
            behind.read(COMMON_DEVICE_FEATURE, 4),
            VERSION_1_HIGH_WORD_BIT | ACCESS_PLATFORM_HIGH_WORD_BIT
        );
        let status = negotiate(
            &mut behind,
            0,
            VERSION_1_HIGH_WORD_BIT | ACCESS_PLATFORM_HIGH_WORD_BIT,
        );
        assert_ne!(status & STATUS_FEATURES_OK, 0);
    }

    #[test]
    fn features_ok_can_be_retried_after_fixing_the_feature_set() {
        let mut rig = Rig::new(1, OFFERED_FEATURES);
        assert_eq!(negotiate(&mut rig, 0x100, 0) & STATUS_FEATURES_OK, 0);
        assert_ne!(
            negotiate(&mut rig, 0x4, VERSION_1_HIGH_WORD_BIT) & STATUS_FEATURES_OK,
            0
        );
    }

    #[test]
    fn refused_features_ok_keeps_the_other_status_bits() {
        let mut rig = Rig::new(1, 0);
        rig.write(
            COMMON_DEVICE_STATUS,
            1,
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_FEATURES_OK | STATUS_DRIVER_OK) as u32,
        );
        assert_eq!(
            rig.status(),
            STATUS_ACKNOWLEDGE | STATUS_DRIVER | STATUS_DRIVER_OK
        );
    }

    #[test]
    fn status_bits_are_stored_and_read_back() {
        let mut rig = Rig::new(1, 0);
        assert_eq!(rig.status(), 0);
        rig.write(COMMON_DEVICE_STATUS, 1, STATUS_ACKNOWLEDGE as u32);
        assert_eq!(rig.status(), STATUS_ACKNOWLEDGE);
        rig.write(
            COMMON_DEVICE_STATUS,
            1,
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER) as u32,
        );
        assert_eq!(rig.status(), STATUS_ACKNOWLEDGE | STATUS_DRIVER);
        rig.write(COMMON_DEVICE_STATUS, 1, STATUS_FAILED as u32 | 3);
        assert_eq!(rig.status(), STATUS_FAILED | 3);
    }

    #[test]
    fn status_writes_of_the_wrong_width_are_ignored() {
        let mut rig = Rig::new(1, 0);
        rig.write(COMMON_DEVICE_STATUS, 2, 3);
        rig.write(COMMON_DEVICE_STATUS, 4, 3);
        assert_eq!(rig.status(), 0);
    }

    #[test]
    fn writing_zero_status_resets_the_device() {
        let mut rig = Rig::new(2, 0);
        rig.bring_up();
        rig.write(COMMON_QUEUE_SELECT, 2, 1);
        rig.write(COMMON_DEVICE_FEATURE_SELECT, 4, 1);
        rig.write(COMMON_DRIVER_FEATURE_SELECT, 4, 1);
        rig.write(COMMON_DRIVER_FEATURE, 4, 1);
        rig.transport.isr = 3;
        rig.transport.config_gen = 5;
        rig.write(COMMON_DEVICE_STATUS, 1, 0);
        assert_eq!(rig.status(), 0);
        assert_eq!(rig.transport.isr, 0);
        assert_eq!(rig.read(COMMON_QUEUE_SELECT, 2), 0);
        assert_eq!(rig.read(COMMON_DEVICE_FEATURE_SELECT, 4), 0);
        assert_eq!(rig.read(COMMON_DRIVER_FEATURE_SELECT, 4), 0);
        assert_eq!(rig.read(COMMON_DRIVER_FEATURE, 4), 0);
        assert_eq!(
            rig.read(COMMON_CONFIG_GENERATION, 1),
            5,
            "config_gen survives a reset"
        );
        assert_eq!(rig.probe.lock().unwrap().resets, 1);
        for queue in &rig.transport.queues {
            assert!(!queue.enabled);
            assert_eq!(
                (queue.desc, queue.avail, queue.used, queue.last_avail),
                (0, 0, 0, 0)
            );
            assert_eq!(queue.size, QUEUE_MAX);
        }
    }

    #[test]
    fn reset_lets_the_driver_bring_the_device_up_again() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        rig.write(COMMON_DEVICE_STATUS, 1, 0);
        rig.bring_up();
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(rig.kick(0));
        assert_eq!(rig.popped(), 1);
    }

    #[test]
    fn queue_count_is_reported() {
        for count in [1, 2, 5] {
            let mut rig = Rig::new(count, 0);
            assert_eq!(rig.read(COMMON_NUM_QUEUES, 2), count as u32);
        }
    }

    #[test]
    fn config_generation_is_readable_as_a_byte() {
        let mut rig = Rig::new(1, 0);
        rig.transport.config_gen = 0x42;
        assert_eq!(rig.read(COMMON_CONFIG_GENERATION, 1), 0x42);
    }

    const MSIX_MESSAGE_ADDRESS: u64 = 0xfee0_1000;
    const MSIX_MESSAGE_DATA: u32 = 0x41;

    fn table_entry(vector: u64, field: u64) -> u64 {
        MSIX_TABLE_OFFSET + vector * MSIX_ENTRY_SIZE + field
    }

    /// Points table entry `vector` at `MSIX_MESSAGE_ADDRESS` with data `MSIX_MESSAGE_DATA +
    /// vector`, unmasked.
    fn program_vector(rig: &mut Rig, vector: u64) {
        rig.write(
            table_entry(vector, MSIX_ENTRY_ADDRESS_LOW),
            4,
            MSIX_MESSAGE_ADDRESS as u32,
        );
        rig.write(table_entry(vector, MSIX_ENTRY_ADDRESS_HIGH), 4, 0);
        rig.write(
            table_entry(vector, MSIX_ENTRY_DATA),
            4,
            MSIX_MESSAGE_DATA + vector as u32,
        );
        rig.write(table_entry(vector, MSIX_ENTRY_CONTROL), 4, 0);
    }

    fn assign_queue_vector(rig: &mut Rig, queue: u32, vector: u32) {
        rig.write(COMMON_QUEUE_SELECT, 2, queue);
        rig.write(COMMON_QUEUE_MSIX_VECTOR, 2, vector);
    }

    fn enable_msix(rig: &mut Rig) {
        rig.transport.set_msix_control(MSIX_CONTROL_ENABLE);
    }

    fn complete_one_buffer(rig: &mut Rig, head: u16) -> bool {
        put_desc(&mut rig.ram, DESC0, head, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, head);
        rig.kick(0)
    }

    #[test]
    fn msix_vectors_start_unassigned_and_stick_only_inside_the_table() {
        let mut rig = Rig::new(2, 0);
        assert_eq!(rig.transport.msix_vectors(), 3, "config plus one per queue");
        assert_eq!(rig.read(COMMON_MSIX_CONFIG, 2), NO_VECTOR);
        assert_eq!(rig.read(COMMON_QUEUE_MSIX_VECTOR, 2), NO_VECTOR);
        rig.write(COMMON_MSIX_CONFIG, 2, 0);
        assert_eq!(rig.read(COMMON_MSIX_CONFIG, 2), 0);
        assign_queue_vector(&mut rig, 1, 2);
        assert_eq!(rig.read(COMMON_QUEUE_MSIX_VECTOR, 2), 2);
        assign_queue_vector(&mut rig, 1, 3);
        assert_eq!(
            rig.read(COMMON_QUEUE_MSIX_VECTOR, 2),
            NO_VECTOR,
            "no entry 3"
        );
        assign_queue_vector(&mut rig, 0, 1);
        assert_eq!(
            rig.read(COMMON_QUEUE_MSIX_VECTOR, 2),
            1,
            "queues are independent"
        );
    }

    #[test]
    fn a_device_reset_unassigns_the_vectors_but_keeps_the_table() {
        let mut rig = Rig::new(1, 0);
        program_vector(&mut rig, 1);
        rig.write(COMMON_MSIX_CONFIG, 2, 0);
        assign_queue_vector(&mut rig, 0, 1);
        rig.write(COMMON_DEVICE_STATUS, 1, 0);
        assert_eq!(rig.read(COMMON_MSIX_CONFIG, 2), NO_VECTOR);
        assert_eq!(rig.read(COMMON_QUEUE_MSIX_VECTOR, 2), NO_VECTOR);
        assert_eq!(
            rig.read(table_entry(1, MSIX_ENTRY_DATA), 4),
            MSIX_MESSAGE_DATA + 1
        );
    }

    #[test]
    fn table_entries_are_masked_at_reset_and_read_back_in_pieces() {
        let mut rig = Rig::new(1, 0);
        assert_eq!(rig.read(table_entry(0, MSIX_ENTRY_CONTROL), 4), 1);
        program_vector(&mut rig, 0);
        assert_eq!(
            rig.read(table_entry(0, MSIX_ENTRY_ADDRESS_LOW), 4),
            MSIX_MESSAGE_ADDRESS as u32
        );
        assert_eq!(
            rig.read(table_entry(0, MSIX_ENTRY_ADDRESS_LOW) + 1, 1),
            0x10
        );
        assert_eq!(rig.read(table_entry(0, MSIX_ENTRY_CONTROL), 4), 0);
        assert_eq!(
            rig.read(table_entry(2, MSIX_ENTRY_DATA), 4),
            0,
            "no entry 2 with one queue"
        );
    }

    #[test]
    fn table_writes_that_are_not_dwords_are_ignored() {
        let mut rig = Rig::new(1, 0);
        rig.write(table_entry(0, MSIX_ENTRY_DATA), 2, 0x1234);
        rig.write(table_entry(0, MSIX_ENTRY_DATA), 1, 0x12);
        assert_eq!(rig.read(table_entry(0, MSIX_ENTRY_DATA), 4), 0);
    }

    #[test]
    fn with_msix_on_a_completion_sends_the_queues_message_not_an_intx() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        program_vector(&mut rig, 1);
        assign_queue_vector(&mut rig, 0, 1);
        enable_msix(&mut rig);
        assert!(!complete_one_buffer(&mut rig, 0), "no INTx edge");
        assert_eq!(
            rig.transport.take_messages(),
            vec![(MSIX_MESSAGE_ADDRESS, MSIX_MESSAGE_DATA + 1)]
        );
        assert_eq!(rig.read(ISR_OFFSET, 1), 0, "the ISR stays out of MSI-X");
        assert!(rig.transport.take_messages().is_empty(), "taken once");
    }

    #[test]
    fn each_completion_is_its_own_message() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        program_vector(&mut rig, 1);
        assign_queue_vector(&mut rig, 0, 1);
        enable_msix(&mut rig);
        complete_one_buffer(&mut rig, 0);
        complete_one_buffer(&mut rig, 1);
        assert_eq!(rig.transport.take_messages().len(), 2);
    }

    #[test]
    fn a_queue_without_a_vector_sends_nothing() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        program_vector(&mut rig, 1);
        enable_msix(&mut rig);
        assert!(!complete_one_buffer(&mut rig, 0));
        assert!(rig.transport.take_messages().is_empty());
    }

    #[test]
    fn with_msix_off_the_ordinary_intx_path_is_unchanged() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        program_vector(&mut rig, 1);
        assign_queue_vector(&mut rig, 0, 1);
        assert!(complete_one_buffer(&mut rig, 0));
        assert!(rig.transport.take_messages().is_empty());
    }

    #[test]
    fn a_masked_entry_latches_its_pending_bit_and_delivers_on_unmask() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        program_vector(&mut rig, 1);
        rig.write(table_entry(1, MSIX_ENTRY_CONTROL), 4, 1);
        assign_queue_vector(&mut rig, 0, 1);
        enable_msix(&mut rig);
        complete_one_buffer(&mut rig, 0);
        complete_one_buffer(&mut rig, 1);
        assert!(rig.transport.take_messages().is_empty());
        assert_eq!(
            rig.read(MSIX_PBA_OFFSET, 8) & 0b10,
            0b10,
            "pending bit of vector 1"
        );
        rig.write(table_entry(1, MSIX_ENTRY_CONTROL), 4, 0);
        assert_eq!(
            rig.transport.take_messages().len(),
            1,
            "pending is one message"
        );
        assert_eq!(rig.read(MSIX_PBA_OFFSET, 8), 0);
    }

    #[test]
    fn the_function_mask_holds_every_vector_until_it_is_cleared() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        program_vector(&mut rig, 1);
        assign_queue_vector(&mut rig, 0, 1);
        rig.transport
            .set_msix_control(MSIX_CONTROL_ENABLE | MSIX_CONTROL_FUNCTION_MASK);
        complete_one_buffer(&mut rig, 0);
        assert!(rig.transport.take_messages().is_empty());
        enable_msix(&mut rig);
        assert_eq!(rig.transport.take_messages().len(), 1);
    }

    #[test]
    fn a_config_change_uses_the_config_vector() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        program_vector(&mut rig, 0);
        rig.write(COMMON_MSIX_CONFIG, 2, 0);
        enable_msix(&mut rig);
        rig.probe.lock().unwrap().config_event = true;
        assert!(!rig.poll());
        assert_eq!(
            rig.transport.take_messages(),
            vec![(MSIX_MESSAGE_ADDRESS, MSIX_MESSAGE_DATA)]
        );
    }

    #[test]
    fn msix_control_keeps_only_enable_and_function_mask() {
        let mut rig = Rig::new(1, 0);
        rig.transport.set_msix_control(0xffff);
        assert_eq!(
            rig.transport.msix_control(),
            MSIX_CONTROL_ENABLE | MSIX_CONTROL_FUNCTION_MASK
        );
    }

    #[test]
    fn queue_defaults_to_max_size_disabled_with_zero_addresses() {
        let mut rig = Rig::new(2, 0);
        assert_eq!(rig.read(COMMON_QUEUE_SIZE, 2), QUEUE_MAX as u32);
        assert_eq!(rig.read(COMMON_QUEUE_ENABLE, 2), 0);
        for base in [COMMON_QUEUE_DESC, COMMON_QUEUE_DRIVER, COMMON_QUEUE_DEVICE] {
            assert_eq!(rig.read(base, 4), 0);
            assert_eq!(rig.read(base + QUEUE_ADDR_HIGH_HALF, 4), 0);
        }
    }

    #[test]
    fn queue_select_picks_which_queue_the_registers_address() {
        let mut rig = Rig::new(2, 0);
        rig.write(COMMON_QUEUE_SELECT, 2, 1);
        rig.write(COMMON_QUEUE_SIZE, 2, 64);
        rig.write(COMMON_QUEUE_SELECT, 2, 0);
        assert_eq!(rig.read(COMMON_QUEUE_SIZE, 2), QUEUE_MAX as u32);
        rig.write(COMMON_QUEUE_SELECT, 2, 1);
        assert_eq!(rig.read(COMMON_QUEUE_SIZE, 2), 64);
        assert_eq!(rig.read(COMMON_QUEUE_SELECT, 2), 1);
    }

    #[test]
    fn queue_notify_off_is_the_queue_index() {
        let mut rig = Rig::new(3, 0);
        for index in 0..3 {
            rig.write(COMMON_QUEUE_SELECT, 2, index);
            assert_eq!(rig.read(COMMON_QUEUE_NOTIFY_OFF, 2), index);
        }
    }

    #[test]
    fn nonexistent_queue_reads_size_zero_and_ignores_writes() {
        let mut rig = Rig::new(2, 0);
        rig.write(COMMON_QUEUE_SELECT, 2, 2);
        assert_eq!(rig.read(COMMON_QUEUE_SIZE, 2), 0);
        rig.write(COMMON_QUEUE_SIZE, 2, 16);
        rig.write(COMMON_QUEUE_ENABLE, 2, 1);
        rig.write(COMMON_QUEUE_DESC, 4, 0x1000);
        assert_eq!(rig.read(COMMON_QUEUE_SIZE, 2), 0);
        assert_eq!(rig.read(COMMON_QUEUE_ENABLE, 2), 0);
        assert_eq!(rig.read(COMMON_QUEUE_DESC, 4), 0);
        rig.write(COMMON_QUEUE_SELECT, 2, 0xffff);
        assert_eq!(rig.read(COMMON_QUEUE_SIZE, 2), 0);
        for queue in &rig.transport.queues {
            assert!(!queue.enabled && queue.desc == 0);
        }
    }

    #[test]
    fn queue_size_accepts_powers_of_two_up_to_the_maximum() {
        let mut rig = Rig::new(1, 0);
        for size in [1u32, 2, 4, 8, 16, 32, 64, 128, 256] {
            rig.write(COMMON_QUEUE_SIZE, 2, size);
            assert_eq!(rig.read(COMMON_QUEUE_SIZE, 2), size);
        }
    }

    #[test]
    fn queue_size_rejects_zero_non_powers_and_too_large_values() {
        let mut rig = Rig::new(1, 0);
        rig.write(COMMON_QUEUE_SIZE, 2, 16);
        for bad in [0u32, 3, 100, 255, 512, 0x8000, 0x1_0010] {
            rig.write(COMMON_QUEUE_SIZE, 2, bad);
            assert_eq!(
                rig.read(COMMON_QUEUE_SIZE, 2),
                16,
                "size {bad:#x} must be refused"
            );
        }
    }

    #[test]
    fn queue_addresses_roundtrip_as_two_32_bit_halves() {
        let mut rig = Rig::new(1, 0);
        for base in [COMMON_QUEUE_DESC, COMMON_QUEUE_DRIVER, COMMON_QUEUE_DEVICE] {
            rig.write(base, 4, 0x1234_5000);
            rig.write(base + QUEUE_ADDR_HIGH_HALF, 4, 0x0000_00ab);
            assert_eq!(rig.read(base, 4), 0x1234_5000);
            assert_eq!(rig.read(base + QUEUE_ADDR_HIGH_HALF, 4), 0xab);
        }
        let queue = &rig.transport.queues[0];
        assert_eq!(queue.desc, 0xab_1234_5000);
        assert_eq!(queue.avail, 0xab_1234_5000);
        assert_eq!(queue.used, 0xab_1234_5000);
    }

    #[test]
    fn writing_one_half_of_a_queue_address_keeps_the_other() {
        let mut rig = Rig::new(1, 0);
        rig.write(COMMON_QUEUE_DESC, 4, 0xffff_ffff);
        rig.write(COMMON_QUEUE_DESC + QUEUE_ADDR_HIGH_HALF, 4, 0x7);
        rig.write(COMMON_QUEUE_DESC, 4, 0x1000);
        assert_eq!(rig.transport.queues[0].desc, 0x7_0000_1000);
        rig.write(COMMON_QUEUE_DESC + QUEUE_ADDR_HIGH_HALF, 4, 0x1);
        assert_eq!(rig.transport.queues[0].desc, 0x1_0000_1000);
    }

    #[test]
    fn queue_address_reads_work_at_byte_and_word_granularity() {
        let mut rig = Rig::new(1, 0);
        rig.write(COMMON_QUEUE_DESC, 4, 0x4433_2211);
        rig.write(COMMON_QUEUE_DESC + QUEUE_ADDR_HIGH_HALF, 4, 0x8877_6655);
        assert_eq!(rig.read(COMMON_QUEUE_DESC, 1), 0x11);
        assert_eq!(rig.read(COMMON_QUEUE_DESC + 1, 1), 0x22);
        assert_eq!(rig.read(COMMON_QUEUE_DESC + 2, 2), 0x4433);
        assert_eq!(rig.read(COMMON_QUEUE_DESC + 6, 2), 0x8877);
        assert_eq!(rig.read(COMMON_QUEUE_DESC + 7, 1), 0x88);
    }

    #[test]
    fn queue_address_writes_that_are_not_dwords_are_ignored() {
        let mut rig = Rig::new(1, 0);
        rig.write(COMMON_QUEUE_DESC, 2, 0x1234);
        rig.write(COMMON_QUEUE_DESC, 1, 0x12);
        rig.write(COMMON_QUEUE_DESC + 2, 4, 0x1234);
        assert_eq!(rig.transport.queues[0].desc, 0);
    }

    #[test]
    fn queue_enable_sets_the_flag_and_rewinds_last_avail() {
        let mut rig = Rig::new(1, 0);
        rig.transport.queues[0].last_avail = 77;
        rig.write(COMMON_QUEUE_ENABLE, 2, 1);
        assert_eq!(rig.read(COMMON_QUEUE_ENABLE, 2), 1);
        assert_eq!(rig.transport.queues[0].last_avail, 0);
        rig.write(COMMON_QUEUE_ENABLE, 2, 0);
        assert_eq!(rig.read(COMMON_QUEUE_ENABLE, 2), 0);
    }

    #[test]
    fn common_registers_read_at_odd_offsets_see_the_right_bytes() {
        let mut rig = Rig::new(3, 0);
        assert_eq!(rig.read(COMMON_NUM_QUEUES, 1), 3);
        assert_eq!(rig.read(COMMON_NUM_QUEUES + 1, 1), 0);
        rig.write(COMMON_DEVICE_FEATURE_SELECT, 4, 0x1122_3344);
        assert_eq!(rig.read(COMMON_DEVICE_FEATURE_SELECT + 1, 1), 0x33);
        assert_eq!(rig.read(COMMON_DEVICE_FEATURE_SELECT + 2, 2), 0x1122);
    }

    #[test]
    fn common_config_bytes_past_the_last_register_read_zero() {
        let mut rig = Rig::new(1, 0);
        for off in [0x38, 0x3c, 0x40, 0x100, 0xffc, 0xfff] {
            assert_eq!(rig.read(COMMON_CFG_OFFSET + off, 4), 0, "offset {off:#x}");
        }
    }

    #[test]
    fn region_offsets_wrap_within_their_4k_window() {
        let mut rig = Rig::new(2, 0);
        assert_eq!(rig.read(COMMON_CFG_OFFSET + 0x12, 2), 2);
        assert_eq!(
            rig.read(NOTIFY_OFFSET, 4),
            0,
            "the notify region is write-only"
        );
        assert_eq!(rig.read(REGION_SIZE * 4, 4), 0);
        assert_eq!(rig.read(REGION_SIZE * 7, 4), 0);
    }

    #[test]
    fn device_config_reads_compose_bytes_little_endian() {
        let mut rig = Rig::new(1, 0);
        rig.probe.lock().unwrap().config[..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(rig.read(DEVICE_CFG_OFFSET, 1), 1);
        assert_eq!(rig.read(DEVICE_CFG_OFFSET + 1, 2), 0x0302);
        assert_eq!(rig.read(DEVICE_CFG_OFFSET, 4), 0x0403_0201);
        assert_eq!(rig.read(DEVICE_CFG_OFFSET + 4, 4), 0x0807_0605);
        assert_eq!(
            rig.read(DEVICE_CFG_OFFSET + 15, 4),
            0,
            "past the config bytes the device returns 0"
        );
    }

    #[test]
    fn device_config_writes_are_forwarded_byte_by_byte() {
        let mut rig = Rig::new(1, 0);
        rig.write(DEVICE_CFG_OFFSET + 4, 4, 0x4433_2211);
        rig.write(DEVICE_CFG_OFFSET + 9, 1, 0x7f);
        rig.write(DEVICE_CFG_OFFSET + 2, 2, 0xbeef);
        assert_eq!(
            rig.probe.lock().unwrap().config_writes,
            vec![
                (4, 0x11),
                (5, 0x22),
                (6, 0x33),
                (7, 0x44),
                (9, 0x7f),
                (2, 0xef),
                (3, 0xbe)
            ]
        );
    }

    #[test]
    fn notify_before_driver_ok_does_nothing() {
        let mut rig = Rig::new(1, 0);
        rig.program_queue(0, QUEUE_SIZE, DESC0, AVAIL0, USED0);
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(!rig.kick(0));
        assert!(rig.probe.lock().unwrap().kicks.is_empty());
        assert_eq!(used_idx(&rig.ram, USED0), 0);
    }

    #[test]
    fn notify_after_failed_does_nothing() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        rig.write(
            COMMON_DEVICE_STATUS,
            1,
            (STATUS_DRIVER_OK | STATUS_FAILED) as u32,
        );
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(!rig.kick(0));
        assert!(rig.probe.lock().unwrap().kicks.is_empty());
        assert!(!rig.transport.driver_ok());
    }

    #[test]
    fn notify_address_selects_the_queue_by_multiplier() {
        let mut rig = Rig::new(2, 0);
        rig.bring_up();
        rig.write(NOTIFY_OFFSET, 2, 7);
        rig.write(NOTIFY_OFFSET + NOTIFY_OFF_MULTIPLIER as u64, 2, 7);
        rig.write(NOTIFY_OFFSET + 3, 1, 7);
        rig.write(NOTIFY_OFFSET + 2 * NOTIFY_OFF_MULTIPLIER as u64, 2, 0);
        rig.write(NOTIFY_OFFSET + 0xff0, 2, 0);
        assert_eq!(rig.probe.lock().unwrap().kicks, vec![0, 1, 0]);
    }

    #[test]
    fn notify_value_written_is_irrelevant() {
        let mut rig = Rig::new(2, 0);
        rig.bring_up();
        rig.write(NOTIFY_OFFSET + NOTIFY_OFF_MULTIPLIER as u64, 2, 0);
        rig.write(NOTIFY_OFFSET, 4, 1);
        assert_eq!(rig.probe.lock().unwrap().kicks, vec![1, 0]);
    }

    #[test]
    fn completed_kick_raises_once_until_the_isr_is_read() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        for head in 0..2u16 {
            put_desc(&mut rig.ram, DESC0, head, BUF_A, 4, DESC_F_WRITE, 0);
            post(&mut rig.ram, AVAIL0, QUEUE_SIZE, head);
        }
        // Both buffers are available before the first kick: one interrupt covers them.
        assert!(rig.kick(0));
        assert_eq!(rig.popped(), 2);
        put_desc(&mut rig.ram, DESC0, 2, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 2);
        assert!(
            !rig.kick(0),
            "ISR still set: edge-triggered line must not re-raise"
        );
        assert_eq!(rig.read(ISR_OFFSET, 1), 1);
        assert_eq!(rig.read(ISR_OFFSET, 1), 0, "reading the ISR clears it");
        put_desc(&mut rig.ram, DESC0, 3, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 3);
        assert!(
            rig.kick(0),
            "after the read the next completion raises again"
        );
    }

    #[test]
    fn kick_with_nothing_available_raises_nothing() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        assert!(!rig.kick(0));
        assert_eq!(rig.read(ISR_OFFSET, 1), 0);
    }

    #[test]
    fn isr_reads_clear_at_any_offset_and_size() {
        let mut rig = Rig::new(1, 0);
        rig.transport.isr = 3;
        assert_eq!(rig.read(ISR_OFFSET + 0x20, 4), 3);
        assert_eq!(rig.transport.isr, 0);
    }

    #[test]
    fn isr_writes_are_ignored() {
        let mut rig = Rig::new(1, 0);
        rig.transport.isr = 1;
        rig.write(ISR_OFFSET, 1, 0);
        assert_eq!(rig.transport.isr, 1);
    }

    #[test]
    fn poll_is_inert_before_driver_ok() {
        let mut rig = Rig::new(1, 0);
        rig.probe.lock().unwrap().config_event = true;
        assert!(!rig.poll());
        assert_eq!(rig.read(ISR_OFFSET, 1), 0);
        assert_eq!(rig.transport.config_gen, 0);
    }

    #[test]
    fn poll_completion_sets_the_queue_interrupt_bit_once() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        rig.probe.lock().unwrap().poll_pops_queue = Some(0);
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(rig.poll());
        put_desc(&mut rig.ram, DESC0, 1, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 1);
        assert!(!rig.poll(), "ISR not read yet");
        assert_eq!(rig.read(ISR_OFFSET, 1), 1);
    }

    #[test]
    fn config_event_bumps_generation_and_sets_the_config_isr_bit() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        rig.probe.lock().unwrap().config_event = true;
        assert!(rig.poll());
        assert_eq!(rig.read(COMMON_CONFIG_GENERATION, 1), 1);
        assert_eq!(rig.read(ISR_OFFSET, 1), 2);
        assert!(!rig.poll(), "the event is consumed");
        assert_eq!(rig.read(COMMON_CONFIG_GENERATION, 1), 1);
    }

    #[test]
    fn config_generation_wraps_at_256() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        rig.transport.config_gen = 255;
        rig.probe.lock().unwrap().config_event = true;
        rig.poll();
        assert_eq!(rig.read(COMMON_CONFIG_GENERATION, 1), 0);
    }

    #[test]
    fn completion_and_config_event_in_one_poll_set_both_isr_bits() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        {
            let mut probe = rig.probe.lock().unwrap();
            probe.poll_pops_queue = Some(0);
            probe.config_event = true;
        }
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(rig.poll());
        assert_eq!(rig.read(ISR_OFFSET, 1), 3);
    }

    #[test]
    fn driver_ok_requires_the_bit_and_no_failed_or_needs_reset() {
        let mut rig = Rig::new(1, 0);
        assert!(!rig.transport.driver_ok());
        for (status, expected) in [
            (STATUS_DRIVER_OK, true),
            (STATUS_DRIVER_OK | STATUS_FAILED, false),
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER, false),
        ] {
            rig.transport.status = status;
            assert_eq!(rig.transport.driver_ok(), expected, "status {status:#x}");
        }
        rig.transport.status = STATUS_DRIVER_OK | STATUS_DEVICE_NEEDS_RESET;
        assert!(!rig.transport.driver_ok());
    }

    #[test]
    fn avail_overrun_notifies_with_a_config_change_and_stops_the_device() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        set_avail_idx(&mut rig.ram, AVAIL0, QUEUE_SIZE + 1);
        assert!(rig.kick(0), "the driver is told through an interrupt");
        assert_eq!(rig.read(ISR_OFFSET, 1), 2, "configuration change bit");
        assert_eq!(
            rig.status(),
            STATUS_ACKNOWLEDGE
                | STATUS_DRIVER
                | STATUS_FEATURES_OK
                | STATUS_DRIVER_OK
                | STATUS_DEVICE_NEEDS_RESET
        );
        assert!(rig.transport.queues[0].broken);
        // Fixing the ring does not revive the device: only a reset does.
        set_avail_idx(&mut rig.ram, AVAIL0, 0);
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(!rig.kick(0));
        assert_eq!(rig.popped(), 0);
        assert_eq!(
            rig.probe.lock().unwrap().kicks,
            vec![0],
            "no kick reaches the device again"
        );
    }

    #[test]
    fn reset_clears_needs_reset_and_the_broken_queue() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        set_avail_idx(&mut rig.ram, AVAIL0, QUEUE_SIZE + 1);
        rig.kick(0);
        rig.write(COMMON_DEVICE_STATUS, 1, 0);
        assert_eq!(rig.status(), 0);
        assert!(!rig.transport.queues[0].broken);
        set_avail_idx(&mut rig.ram, AVAIL0, 0);
        rig.bring_up();
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(rig.kick(0));
    }

    #[test]
    fn driver_cannot_set_or_clear_needs_reset() {
        let mut rig = Rig::new(1, 0);
        rig.write(
            COMMON_DEVICE_STATUS,
            1,
            (STATUS_DRIVER | STATUS_DEVICE_NEEDS_RESET) as u32,
        );
        assert_eq!(rig.status(), STATUS_DRIVER);
        rig.bring_up();
        set_avail_idx(&mut rig.ram, AVAIL0, QUEUE_SIZE + 1);
        rig.kick(0);
        rig.write(
            COMMON_DEVICE_STATUS,
            1,
            (STATUS_ACKNOWLEDGE | STATUS_DRIVER) as u32,
        );
        assert_ne!(rig.status() & STATUS_DEVICE_NEEDS_RESET, 0);
    }

    #[test]
    fn broken_queue_found_while_polling_sets_needs_reset_and_raises_config_interrupt() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        rig.probe.lock().unwrap().poll_pops_queue = Some(0);
        set_avail_idx(&mut rig.ram, AVAIL0, QUEUE_SIZE + 1);
        assert!(rig.poll());
        assert_ne!(rig.status() & STATUS_DEVICE_NEEDS_RESET, 0);
        assert_eq!(rig.read(ISR_OFFSET, 1), 2);
        assert!(!rig.poll(), "a device that needs reset is no longer polled");
    }

    #[test]
    fn no_interrupt_flag_applies_per_completion() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up();
        set_avail_flags(&mut rig.ram, AVAIL0, RING_F_NO_INTERRUPT);
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(!rig.kick(0));
        set_avail_flags(&mut rig.ram, AVAIL0, 0);
        put_desc(&mut rig.ram, DESC0, 1, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 1);
        assert!(rig.kick(0));
    }

    #[test]
    fn queues_of_one_device_have_independent_state() {
        let mut rig = Rig::new(2, 0);
        rig.bring_up();
        put_desc(&mut rig.ram, DESC1, 0, BUF_B, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL1, QUEUE_SIZE, 0);
        assert!(rig.kick(1));
        assert_eq!(used_idx(&rig.ram, USED1), 1);
        assert_eq!(used_idx(&rig.ram, USED0), 0);
    }

    struct QueueRig {
        ram: Vec<u8>,
        queue: Queue,
    }

    impl QueueRig {
        fn new(size: u16) -> QueueRig {
            let mut ram = vec![0u8; RAM_BYTES];
            let queue = setup_queue(&mut ram, DESC0, AVAIL0, USED0, size);
            QueueRig { ram, queue }
        }

        /// A queue whose driver negotiated indirect descriptors and event idx.
        fn with_ring_features(size: u16) -> QueueRig {
            let mut rig = QueueRig::new(size);
            rig.queue.indirect_desc = true;
            rig.queue.event_idx = true;
            rig
        }

        fn pop(&mut self) -> Option<Chain> {
            let mut mem = test_mem(&mut self.ram);
            self.queue.pop(&mut mem)
        }

        /// (address, length, device-writable) of each segment of the next chain.
        fn pop_segments(&mut self) -> Option<PoppedChain> {
            let chain = self.pop()?;
            let segs = chain
                .segs
                .iter()
                .map(|seg| (seg.addr, seg.len, seg.device_writable))
                .collect();
            Some((chain.head, segs))
        }

        fn push_used(&mut self, head: u16, len: u32) {
            let mut mem = test_mem(&mut self.ram);
            self.queue.push_used(&mut mem, head, len);
        }
    }

    #[test]
    fn ready_needs_enable_size_and_all_three_addresses() {
        let full = Queue {
            size: 8,
            enabled: true,
            desc: 1,
            avail: 2,
            used: 3,
            ..Default::default()
        };
        assert!(full.ready());
        assert!(
            !Queue {
                enabled: false,
                ..full.clone()
            }
            .ready()
        );
        assert!(
            !Queue {
                size: 0,
                ..full.clone()
            }
            .ready()
        );
        assert!(
            !Queue {
                desc: 0,
                ..full.clone()
            }
            .ready()
        );
        assert!(
            !Queue {
                avail: 0,
                ..full.clone()
            }
            .ready()
        );
        assert!(
            !Queue {
                used: 0,
                ..full.clone()
            }
            .ready()
        );
    }

    #[test]
    fn pop_from_a_queue_that_is_not_ready_returns_none() {
        let mut q = QueueRig::new(8);
        post(&mut q.ram, AVAIL0, 8, 0);
        q.queue.enabled = false;
        assert!(q.pop().is_none());
        assert!(!q.queue.broken);
    }

    #[test]
    fn pop_on_an_empty_ring_returns_none() {
        let mut q = QueueRig::new(8);
        assert!(q.pop().is_none());
        assert!(!q.queue.broken);
    }

    #[test]
    fn pop_returns_a_single_descriptor_chain() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 3, BUF_A, 100, 0, 0);
        post(&mut q.ram, AVAIL0, 8, 3);
        let chain = q.pop().unwrap();
        assert_eq!(chain.head, 3);
        assert_eq!(chain.segs.len(), 1);
        assert_eq!(
            (
                chain.segs[0].addr,
                chain.segs[0].len,
                chain.segs[0].device_writable
            ),
            (BUF_A, 100, false)
        );
        assert!(q.pop().is_none());
        assert_eq!(q.queue.last_avail, 1);
    }

    #[test]
    fn pop_follows_next_links_and_keeps_segment_order_and_direction() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 0, BUF_A, 16, DESC_F_NEXT, 5);
        put_desc(
            &mut q.ram,
            DESC0,
            5,
            BUF_B,
            32,
            DESC_F_NEXT | DESC_F_WRITE,
            2,
        );
        put_desc(&mut q.ram, DESC0, 2, BUF_B + 0x100, 1, DESC_F_WRITE, 7);
        post(&mut q.ram, AVAIL0, 8, 0);
        let chain = q.pop().unwrap();
        assert_eq!(chain.head, 0);
        let segs: Vec<_> = chain
            .segs
            .iter()
            .map(|s| (s.addr, s.len, s.device_writable))
            .collect();
        assert_eq!(
            segs,
            vec![
                (BUF_A, 16, false),
                (BUF_B, 32, true),
                (BUF_B + 0x100, 1, true)
            ]
        );
    }

    #[test]
    fn next_field_is_ignored_when_the_next_flag_is_clear() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 0, BUF_A, 4, 0, 1);
        put_desc(&mut q.ram, DESC0, 1, BUF_B, 4, 0, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        assert_eq!(q.pop().unwrap().segs.len(), 1);
    }

    #[test]
    fn pop_returns_chains_in_posting_order() {
        let mut q = QueueRig::new(8);
        for head in [4u16, 1, 6] {
            put_desc(&mut q.ram, DESC0, head, BUF_A, 4, 0, 0);
            post(&mut q.ram, AVAIL0, 8, head);
        }
        let heads: Vec<u16> = std::iter::from_fn(|| q.pop())
            .map(|chain| chain.head)
            .collect();
        assert_eq!(heads, vec![4, 1, 6]);
    }

    #[test]
    fn chain_using_every_descriptor_of_the_queue_is_valid() {
        let mut q = QueueRig::new(4);
        for index in 0..4u16 {
            let (flags, next) = if index == 3 {
                (0, 0)
            } else {
                (DESC_F_NEXT, index + 1)
            };
            put_desc(
                &mut q.ram,
                DESC0,
                index,
                BUF_A + 0x10 * index as u64,
                4,
                flags,
                next,
            );
        }
        post(&mut q.ram, AVAIL0, 4, 0);
        assert_eq!(q.pop().unwrap().segs.len(), 4);
        assert!(!q.queue.broken);
    }

    #[test]
    fn full_ring_of_outstanding_entries_is_not_an_overrun() {
        let mut q = QueueRig::new(4);
        for head in 0..4u16 {
            put_desc(&mut q.ram, DESC0, head, BUF_A, 4, 0, 0);
            post(&mut q.ram, AVAIL0, 4, head);
        }
        assert_eq!(std::iter::from_fn(|| q.pop()).count(), 4);
        assert!(!q.queue.broken);
    }

    #[test]
    fn ring_slot_is_the_free_running_index_modulo_the_size() {
        let mut q = QueueRig::new(4);
        for round in 0..3u16 {
            for slot in 0..4u16 {
                let head = (slot + round) % 4;
                put_desc(&mut q.ram, DESC0, head, BUF_A, 4, 0, 0);
                post(&mut q.ram, AVAIL0, 4, head);
                assert_eq!(q.pop().unwrap().head, head);
            }
        }
        assert_eq!(q.queue.last_avail, 12);
    }

    #[test]
    fn available_index_wrap_around_at_65536_keeps_working() {
        let mut q = QueueRig::new(8);
        q.queue.last_avail = u16::MAX;
        set_avail_idx(&mut q.ram, AVAIL0, u16::MAX);
        put_desc(&mut q.ram, DESC0, 2, BUF_A, 4, 0, 0);
        post(&mut q.ram, AVAIL0, 8, 2);
        assert_eq!(
            q.ram[AVAIL0 as usize + 2..AVAIL0 as usize + 4],
            [0, 0],
            "idx wrapped to 0"
        );
        // 65535 % 8 == 7: the head was posted into slot 7.
        assert_eq!(q.pop().unwrap().head, 2);
        assert_eq!(q.queue.last_avail, 0);
        assert!(q.pop().is_none());
        assert!(!q.queue.broken);
    }

    #[test]
    fn used_index_wrap_around_at_65536_keeps_working() {
        let mut q = QueueRig::new(8);
        q.queue.next_used = u16::MAX;
        q.push_used(6, 0x1234);
        assert_eq!(used_idx(&q.ram, USED0), 0);
        assert_eq!(used_entry(&q.ram, USED0, 7), (6, 0x1234));
        q.push_used(1, 9);
        assert_eq!(used_idx(&q.ram, USED0), 1);
        assert_eq!(used_entry(&q.ram, USED0, 0), (1, 9));
    }

    #[test]
    fn a_used_ring_on_top_of_the_available_ring_does_not_feed_itself() {
        let mut q = QueueRig::new(8);
        q.queue.used = AVAIL0;
        post(&mut q.ram, AVAIL0, 8, 0);
        let mut taken = 0;
        while let Some(chain) = q.pop() {
            q.push_used(chain.head, 0);
            taken += 1;
            assert!(taken <= 8, "each completion is taken as another chain");
        }
        assert_eq!(taken, 1);
    }

    #[test]
    fn push_used_records_head_and_length_and_increments_idx() {
        let mut q = QueueRig::new(8);
        q.push_used(5, 100);
        q.push_used(2, 0);
        q.push_used(7, u32::MAX);
        assert_eq!(used_idx(&q.ram, USED0), 3);
        assert_eq!(used_entry(&q.ram, USED0, 0), (5, 100));
        assert_eq!(used_entry(&q.ram, USED0, 1), (2, 0));
        assert_eq!(used_entry(&q.ram, USED0, 2), (7, u32::MAX));
    }

    /// A merged receive buffer is several chains the driver must see all at once: the entries go
    /// in first and `idx` moves once, past all of them.
    #[test]
    fn push_used_all_publishes_every_entry_with_one_index_update() {
        let mut q = QueueRig::new(4);
        q.queue.next_used = u16::MAX;
        let mut mem = test_mem(&mut q.ram);
        q.queue.push_used_all(&mut mem, &[(3, 30), (0, 1), (2, 22)]);
        assert_eq!(used_idx(&q.ram, USED0), 2, "65535 + 3 wraps to 2");
        assert_eq!(used_entry(&q.ram, USED0, 3), (3, 30));
        assert_eq!(used_entry(&q.ram, USED0, 0), (0, 1));
        assert_eq!(used_entry(&q.ram, USED0, 1), (2, 22));
        assert!(q.queue.interrupt_due);
    }

    #[test]
    fn push_used_all_with_the_rings_moved_out_of_ram_breaks_the_queue() {
        for event_idx in [false, true] {
            let mut q = if event_idx {
                QueueRig::with_ring_features(4)
            } else {
                QueueRig::new(4)
            };
            q.queue.avail = 0xffff_ffff_ffff_fff0;
            q.queue.used = 0xffff_ffff_ffff_fff0;
            let mut mem = test_mem(&mut q.ram);
            q.queue.push_used_all(&mut mem, &[(0, 0)]);
            assert!(q.queue.broken, "event_idx {event_idx}");
            assert!(!q.queue.interrupt_due);
        }
    }

    #[test]
    fn push_used_all_of_nothing_changes_nothing() {
        let mut q = QueueRig::new(4);
        let mut mem = test_mem(&mut q.ram);
        q.queue.push_used_all(&mut mem, &[]);
        assert_eq!(used_idx(&q.ram, USED0), 0);
        assert!(!q.queue.interrupt_due);
    }

    #[test]
    fn push_used_wraps_the_slot_by_queue_size() {
        let mut q = QueueRig::new(2);
        for head in 0..3u16 {
            q.push_used(head, head as u32 * 10);
        }
        assert_eq!(used_entry(&q.ram, USED0, 0), (2, 20));
        assert_eq!(used_entry(&q.ram, USED0, 1), (1, 10));
    }

    #[test]
    fn push_used_flags_an_interrupt_unless_the_driver_suppressed_it() {
        let mut q = QueueRig::new(8);
        q.push_used(0, 0);
        assert!(q.queue.interrupt_due);
        q.queue.interrupt_due = false;
        set_avail_flags(&mut q.ram, AVAIL0, RING_F_NO_INTERRUPT);
        q.push_used(0, 0);
        assert!(!q.queue.interrupt_due);
        set_avail_flags(&mut q.ram, AVAIL0, 0x2);
        q.push_used(0, 0);
        assert!(q.queue.interrupt_due, "only bit 0 suppresses");
    }

    #[test]
    fn suppressed_completion_does_not_clear_a_pending_interrupt() {
        let mut q = QueueRig::new(8);
        q.push_used(0, 0);
        set_avail_flags(&mut q.ram, AVAIL0, RING_F_NO_INTERRUPT);
        q.push_used(1, 0);
        assert!(q.queue.interrupt_due);
    }

    #[test]
    fn rewind_returns_the_chains_to_the_ring_in_order() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 3, BUF_A, 4, 0, 0);
        put_desc(&mut q.ram, DESC0, 5, BUF_B, 4, 0, 0);
        post(&mut q.ram, AVAIL0, 8, 3);
        post(&mut q.ram, AVAIL0, 8, 5);
        let mark = q.queue.last_avail;
        assert_eq!(q.pop().unwrap().head, 3);
        assert_eq!(q.pop().unwrap().head, 5);
        q.queue.rewind_to(mark);
        assert_eq!(q.pop().unwrap().head, 3);
        assert_eq!(q.pop().unwrap().head, 5);
        assert!(q.pop().is_none());
    }

    #[test]
    fn rewind_works_across_the_index_wrap() {
        let mut q = QueueRig::new(8);
        q.queue.last_avail = 1;
        q.queue.rewind_to(u16::MAX);
        assert_eq!(q.queue.last_avail, u16::MAX);
    }

    #[test]
    fn available_index_ahead_by_more_than_the_size_breaks_the_queue() {
        let mut q = QueueRig::new(8);
        set_avail_idx(&mut q.ram, AVAIL0, 9);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn available_index_behind_last_avail_is_an_overrun_too() {
        let mut q = QueueRig::new(8);
        q.queue.last_avail = 10;
        set_avail_idx(&mut q.ram, AVAIL0, 5);
        assert!(q.pop().is_none());
        assert!(
            q.queue.broken,
            "idx moving backwards wraps to a huge pending count"
        );
    }

    #[test]
    fn broken_queue_never_yields_again_even_if_the_ring_is_repaired() {
        let mut q = QueueRig::new(8);
        set_avail_idx(&mut q.ram, AVAIL0, 200);
        assert!(q.pop().is_none());
        set_avail_idx(&mut q.ram, AVAIL0, 1);
        put_desc(&mut q.ram, DESC0, 0, BUF_A, 4, 0, 0);
        assert!(q.pop().is_none());
    }

    #[test]
    fn indirect_descriptors_break_the_queue_when_not_negotiated() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, TABLE, 0, BUF_A, 16, 0, 0);
        put_desc(&mut q.ram, DESC0, 0, TABLE, 16, DESC_F_INDIRECT, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn indirect_descriptor_ending_a_chain_breaks_the_queue_when_not_negotiated() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, TABLE, 0, BUF_A, 16, 0, 0);
        put_desc(&mut q.ram, DESC0, 0, BUF_A, 16, DESC_F_NEXT, 1);
        put_desc(&mut q.ram, DESC0, 1, TABLE, 16, DESC_F_INDIRECT, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    /// Indirect tables live here, away from the rings and the buffers.
    const TABLE: u64 = 0xa000;
    const BUF_C: u64 = 0xb000;

    #[test]
    fn indirect_table_yields_its_chain_in_next_order_under_the_heads_id() {
        let mut q = QueueRig::with_ring_features(8);
        // Entry 0 links to 2, 2 to 1: the order of the table is not the order of the chain.
        put_desc(&mut q.ram, TABLE, 0, BUF_A, 16, DESC_F_NEXT, 2);
        put_desc(
            &mut q.ram,
            TABLE,
            2,
            BUF_B,
            512,
            DESC_F_NEXT | DESC_F_WRITE,
            1,
        );
        put_desc(&mut q.ram, TABLE, 1, BUF_C, 1, DESC_F_WRITE, 0);
        // The pointing descriptor's WRITE flag means nothing.
        put_desc(
            &mut q.ram,
            DESC0,
            5,
            TABLE,
            3 * 16,
            DESC_F_INDIRECT | DESC_F_WRITE,
            0,
        );
        post(&mut q.ram, AVAIL0, 8, 5);
        let (head, segs) = q.pop_segments().unwrap();
        assert_eq!(head, 5);
        assert_eq!(
            segs,
            vec![(BUF_A, 16, false), (BUF_B, 512, true), (BUF_C, 1, true)]
        );
        q.push_used(head, 513);
        assert_eq!(used_entry(&q.ram, USED0, 0), (5, 513));
        assert!(!q.queue.broken);
    }

    #[test]
    fn direct_descriptors_may_lead_into_an_indirect_table() {
        let mut q = QueueRig::with_ring_features(8);
        put_desc(&mut q.ram, TABLE, 0, BUF_B, 8, DESC_F_WRITE, 0);
        put_desc(&mut q.ram, DESC0, 0, BUF_A, 16, DESC_F_NEXT, 1);
        put_desc(&mut q.ram, DESC0, 1, TABLE, 16, DESC_F_INDIRECT, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        let (_, segs) = q.pop_segments().unwrap();
        assert_eq!(segs, vec![(BUF_A, 16, false), (BUF_B, 8, true)]);
    }

    #[test]
    fn indirect_table_larger_than_the_queue_is_accepted() {
        // Linux sizes the table by the request (virtio-blk: up to SEG_MAX + 2), not the queue.
        const ENTRIES: u16 = 128;
        let mut q = QueueRig::with_ring_features(8);
        for entry in 0..ENTRIES {
            let flags = if entry + 1 < ENTRIES { DESC_F_NEXT } else { 0 };
            put_desc(&mut q.ram, TABLE, entry, BUF_A, 1, flags, entry + 1);
        }
        put_desc(
            &mut q.ram,
            DESC0,
            0,
            TABLE,
            ENTRIES as u32 * 16,
            DESC_F_INDIRECT,
            0,
        );
        post(&mut q.ram, AVAIL0, 8, 0);
        assert_eq!(q.pop_segments().unwrap().1.len(), ENTRIES as usize);
    }

    /// Posts a chain of one indirect descriptor pointing at `table_len` bytes at TABLE, flagged
    /// `flags` besides INDIRECT, after `fill` wrote the table, and returns whether the queue broke.
    fn indirect_breaks(table_len: u32, flags: u16, fill: impl FnOnce(&mut [u8])) -> bool {
        let mut q = QueueRig::with_ring_features(8);
        fill(&mut q.ram);
        put_desc(
            &mut q.ram,
            DESC0,
            0,
            TABLE,
            table_len,
            DESC_F_INDIRECT | flags,
            1,
        );
        put_desc(&mut q.ram, DESC0, 1, BUF_A, 4, 0, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        let popped = q.pop().is_some();
        assert_eq!(
            popped, !q.queue.broken,
            "a chain or a broken queue, never both"
        );
        q.queue.broken
    }

    fn one_entry(ram: &mut [u8]) {
        put_desc(ram, TABLE, 0, BUF_A, 4, 0, 0);
    }

    #[test]
    fn a_well_formed_indirect_table_does_not_break_the_queue() {
        assert!(!indirect_breaks(16, 0, one_entry));
    }

    #[test]
    fn indirect_with_next_breaks_the_queue() {
        assert!(indirect_breaks(16, DESC_F_NEXT, one_entry));
    }

    #[test]
    fn empty_indirect_table_breaks_the_queue() {
        assert!(indirect_breaks(0, 0, one_entry));
    }

    #[test]
    fn indirect_table_length_not_a_whole_number_of_descriptors_breaks_the_queue() {
        assert!(indirect_breaks(24, 0, one_entry));
        assert!(indirect_breaks(15, 0, one_entry));
    }

    #[test]
    fn indirect_table_over_the_limit_breaks_the_queue() {
        assert!(indirect_breaks(
            (INDIRECT_MAX_ENTRIES as u32 + 1) * 16,
            0,
            one_entry
        ));
    }

    #[test]
    fn indirect_table_outside_ram_breaks_the_queue() {
        let mut q = QueueRig::with_ring_features(8);
        let past_the_end = RAM_BYTES as u64 - 16;
        put_desc(&mut q.ram, DESC0, 0, past_the_end, 32, DESC_F_INDIRECT, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn nested_indirect_table_breaks_the_queue() {
        assert!(indirect_breaks(32, 0, |ram| {
            put_desc(ram, TABLE, 0, BUF_A, 4, DESC_F_NEXT, 1);
            put_desc(ram, TABLE, 1, TABLE, 16, DESC_F_INDIRECT, 0);
        }));
    }

    #[test]
    fn indirect_next_past_the_end_of_the_table_breaks_the_queue() {
        assert!(indirect_breaks(32, 0, |ram| {
            put_desc(ram, TABLE, 0, BUF_A, 4, DESC_F_NEXT, 2);
            // Entry 2 would be valid in the queue's table, but this table has two entries.
            put_desc(ram, TABLE, 2, BUF_A, 4, 0, 0);
        }));
    }

    #[test]
    fn indirect_table_loop_breaks_the_queue() {
        assert!(indirect_breaks(32, 0, |ram| {
            put_desc(ram, TABLE, 0, BUF_A, 4, DESC_F_NEXT, 1);
            put_desc(ram, TABLE, 1, BUF_A, 4, DESC_F_NEXT, 0);
        }));
    }

    #[test]
    fn indirect_buffer_outside_ram_breaks_the_queue() {
        assert!(indirect_breaks(16, 0, |ram| {
            put_desc(ram, TABLE, 0, RAM_BYTES as u64 - 2, 4, 0, 0);
        }));
    }

    #[test]
    fn a_malformed_indirect_table_puts_the_device_into_needs_reset() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up_with_ring_features();
        put_desc(&mut rig.ram, TABLE, 0, BUF_A, 4, DESC_F_INDIRECT, 0);
        put_desc(&mut rig.ram, DESC0, 0, TABLE, 16, DESC_F_INDIRECT, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(rig.kick(0), "the driver is told through an interrupt");
        assert_eq!(rig.popped(), 0);
        assert_eq!(rig.read(ISR_OFFSET, 1), 2, "configuration change bit");
        assert_ne!(rig.status() & STATUS_DEVICE_NEEDS_RESET, 0);
    }

    #[test]
    fn an_indirect_chain_reaches_the_device_through_a_kick() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up_with_ring_features();
        put_desc(&mut rig.ram, TABLE, 0, BUF_A, 4, DESC_F_NEXT, 1);
        put_desc(&mut rig.ram, TABLE, 1, BUF_B, 8, DESC_F_WRITE, 0);
        put_desc(&mut rig.ram, DESC0, 0, TABLE, 32, DESC_F_INDIRECT, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(rig.kick(0));
        assert_eq!(
            rig.probe.lock().unwrap().popped,
            vec![(0, vec![(BUF_A, 4, false), (BUF_B, 8, true)])]
        );
        assert_eq!(used_entry(&rig.ram, USED0, 0), (0, 8));
    }

    #[test]
    fn need_event_is_true_exactly_when_the_move_passes_the_event_index() {
        assert!(need_event(0, 1, 0));
        assert!(!need_event(1, 1, 0), "event 1 is passed by the move to 2");
        assert!(need_event(1, 2, 0));
        assert!(need_event(1, 3, 0));
        assert!(!need_event(3, 3, 0));
        assert!(!need_event(0, 3, 1), "the event was already behind");
        assert!(need_event(0xffff, 1, 0xfffe), "across the wrap");
        assert!(!need_event(1, 0, 0), "no move, nothing passed");
    }

    fn set_used_event(ram: &mut [u8], avail: u64, size: u16, event: u16) {
        let at = (avail + AVAIL_RING + AVAIL_ENTRY_SIZE * size as u64) as usize;
        ram[at..at + 2].copy_from_slice(&event.to_le_bytes());
    }

    fn avail_event(ram: &[u8], used: u64, size: u16) -> u16 {
        let at = (used + USED_RING + USED_ENTRY_SIZE * size as u64) as usize;
        u16::from_le_bytes([ram[at], ram[at + 1]])
    }

    #[test]
    fn used_event_asks_for_the_interrupt_of_one_completion() {
        let mut q = QueueRig::with_ring_features(8);
        set_used_event(&mut q.ram, AVAIL0, 8, 2);
        q.push_used(0, 0);
        assert!(!q.queue.interrupt_due, "0 -> 1 does not pass entry 2");
        q.push_used(0, 0);
        assert!(!q.queue.interrupt_due, "1 -> 2 does not either");
        q.push_used(0, 0);
        assert!(q.queue.interrupt_due, "2 -> 3 publishes entry 2");
        q.queue.interrupt_due = false;
        q.push_used(0, 0);
        assert!(!q.queue.interrupt_due, "only once");
    }

    #[test]
    fn used_event_inside_a_batch_asks_for_its_interrupt() {
        let mut q = QueueRig::with_ring_features(8);
        set_used_event(&mut q.ram, AVAIL0, 8, 1);
        let mut mem = test_mem(&mut q.ram);
        q.queue.push_used_all(&mut mem, &[(0, 0), (1, 0), (2, 0)]);
        assert!(q.queue.interrupt_due);
    }

    #[test]
    fn used_event_behind_the_used_index_suppresses_interrupts() {
        let mut q = QueueRig::with_ring_features(8);
        set_used_event(&mut q.ram, AVAIL0, 8, 0);
        q.push_used(0, 0);
        assert!(q.queue.interrupt_due);
        q.queue.interrupt_due = false;
        for _ in 0..3 {
            q.push_used(0, 0);
        }
        assert!(!q.queue.interrupt_due);
    }

    #[test]
    fn with_event_idx_the_no_interrupt_flag_is_ignored() {
        let mut q = QueueRig::with_ring_features(8);
        set_avail_flags(&mut q.ram, AVAIL0, RING_F_NO_INTERRUPT);
        q.push_used(0, 0);
        assert!(
            q.queue.interrupt_due,
            "used_event 0 asked for the first one"
        );
        q.queue.interrupt_due = false;
        set_avail_flags(&mut q.ram, AVAIL0, 0);
        q.push_used(0, 0);
        assert!(
            !q.queue.interrupt_due,
            "and the cleared flag asks for nothing either"
        );
    }

    #[test]
    fn without_event_idx_used_event_is_ignored() {
        let mut q = QueueRig::new(8);
        set_used_event(&mut q.ram, AVAIL0, 8, 5);
        q.push_used(0, 0);
        assert!(q.queue.interrupt_due);
    }

    #[test]
    fn pop_asks_for_a_kick_at_the_next_unconsumed_entry() {
        let mut q = QueueRig::with_ring_features(8);
        for head in 0..3 {
            put_desc(&mut q.ram, DESC0, head, BUF_A, 4, 0, 0);
            post(&mut q.ram, AVAIL0, 8, head);
        }
        assert_eq!(avail_event(&q.ram, USED0, 8), 0);
        q.pop().unwrap();
        q.pop().unwrap();
        assert_eq!(
            avail_event(&q.ram, USED0, 8),
            1,
            "written before the second pop"
        );
        q.pop().unwrap();
        assert!(q.pop().is_none());
        assert_eq!(
            avail_event(&q.ram, USED0, 8),
            3,
            "drained: the next entry the driver publishes is worth a kick"
        );
    }

    #[test]
    fn pop_on_an_empty_ring_still_asks_for_a_kick() {
        let mut q = QueueRig::with_ring_features(8);
        q.queue.last_avail = 40;
        set_avail_idx(&mut q.ram, AVAIL0, 40);
        assert!(q.pop().is_none());
        assert_eq!(avail_event(&q.ram, USED0, 8), 40);
    }

    /// The `avail_event` write is guest RAM like any other DMA write: a delta snapshot that missed
    /// it would restore a stale value and the guest would stop kicking (`cpu/dirty_tests.rs` has
    /// the CPU's write paths; this queue is not reachable from there).
    #[test]
    fn pop_with_event_idx_marks_the_used_ring_in_the_dirty_log() {
        const PARENT: [u8; 16] = [7; 16];
        let mut q = QueueRig::with_ring_features(8);
        let pages = crate::ram::CodePages::new(RAM_BYTES >> 12);
        pages.dirty_log().arm(PARENT);
        let mut mem = GuestMem::for_pages(q.ram.as_mut_slice(), &pages);
        assert!(q.queue.pop(&mut mem).is_none());
        drop(mem);
        assert!(pages.dirty_log().is_dirty((USED0 >> 12) as usize));
        assert!(!pages.dirty_log().is_dirty((AVAIL0 >> 12) as usize));
        assert!(!pages.dirty_log().is_dirty((DESC0 >> 12) as usize));
    }

    #[test]
    fn without_event_idx_pop_leaves_avail_event_alone() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 0, BUF_A, 4, 0, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        let at = (USED0 + USED_RING + USED_ENTRY_SIZE * 8) as usize;
        q.ram[at..at + 2].copy_from_slice(&0x1234u16.to_le_bytes());
        q.pop().unwrap();
        assert!(q.pop().is_none());
        assert_eq!(avail_event(&q.ram, USED0, 8), 0x1234);
    }

    #[test]
    fn the_queues_learn_the_negotiated_ring_features_and_a_reset_forgets_them() {
        let mut rig = Rig::new(2, 0);
        rig.bring_up();
        assert!(
            rig.transport
                .queues
                .iter()
                .all(|queue| !queue.event_idx && !queue.indirect_desc)
        );
        rig.write(COMMON_DEVICE_STATUS, 1, 0);
        rig.bring_up_with_ring_features();
        assert!(
            rig.transport
                .queues
                .iter()
                .all(|queue| queue.event_idx && queue.indirect_desc)
        );
        rig.write(COMMON_DEVICE_STATUS, 1, 0);
        assert!(
            rig.transport
                .queues
                .iter()
                .all(|queue| !queue.event_idx && !queue.indirect_desc)
        );
    }

    #[test]
    fn with_event_idx_a_kick_interrupts_only_when_used_event_asks() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up_with_ring_features();
        set_used_event(&mut rig.ram, AVAIL0, QUEUE_SIZE, 1);
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(
            !rig.kick(0),
            "the driver wants the interrupt of the second completion"
        );
        assert_eq!(used_idx(&rig.ram, USED0), 1);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(rig.kick(0));
        assert_eq!(avail_event(&rig.ram, USED0, QUEUE_SIZE), 2);
    }

    /// With event idx the driver asks once, for one completion; that interrupt cannot be put off
    /// to the next one, so a published completion interrupts whatever the device answers.
    #[test]
    fn a_completion_the_device_did_not_report_still_interrupts_when_asked_for() {
        let mut rig = Rig::new(1, 0);
        rig.bring_up_with_ring_features();
        rig.probe.lock().unwrap().kick_denies_completion = true;
        put_desc(&mut rig.ram, DESC0, 0, BUF_A, 4, DESC_F_WRITE, 0);
        post(&mut rig.ram, AVAIL0, QUEUE_SIZE, 0);
        assert!(rig.kick(0));
        assert_eq!(used_idx(&rig.ram, USED0), 1);
    }

    #[test]
    fn every_device_is_offered_indirect_descriptors_and_event_idx() {
        let mut rig = Rig::new(1, 0);
        rig.write(COMMON_DEVICE_FEATURE_SELECT, 4, 0);
        let low = rig.read(COMMON_DEVICE_FEATURE, 4) as u64;
        assert_eq!(low & RING_FEATURES, RING_FEATURES);
    }

    #[test]
    fn self_referencing_descriptor_breaks_the_queue() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 2, BUF_A, 4, DESC_F_NEXT, 2);
        post(&mut q.ram, AVAIL0, 8, 2);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn two_descriptor_cycle_breaks_the_queue() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 0, BUF_A, 4, DESC_F_NEXT, 1);
        put_desc(&mut q.ram, DESC0, 1, BUF_A, 4, DESC_F_NEXT, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn head_index_equal_to_the_queue_size_breaks_the_queue() {
        let mut q = QueueRig::new(8);
        post(&mut q.ram, AVAIL0, 8, 8);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn next_index_outside_the_queue_breaks_the_queue() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 0, BUF_A, 4, DESC_F_NEXT, 8);
        post(&mut q.ram, AVAIL0, 8, 0);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn descriptor_table_partly_outside_ram_breaks_the_queue() {
        let mut q = QueueRig::new(8);
        q.queue.desc = RAM_BYTES as u64 - 16 * 8 + 1;
        post(&mut q.ram, AVAIL0, 8, 0);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn rings_ending_exactly_at_the_end_of_ram_are_accepted() {
        let mut q = QueueRig::new(8);
        q.queue.desc = RAM_BYTES as u64 - 16 * 8;
        q.queue.used = RAM_BYTES as u64 - (6 + 8 * 8);
        q.queue.avail = RAM_BYTES as u64 - (6 + 2 * 8);
        assert!(q.pop().is_none());
        assert!(!q.queue.broken);
    }

    #[test]
    fn available_and_used_rings_outside_ram_break_the_queue() {
        for which in 0..2 {
            let mut q = QueueRig::new(8);
            if which == 0 {
                q.queue.avail = RAM_BYTES as u64 - 4;
            } else {
                q.queue.used = RAM_BYTES as u64 - 4;
            }
            assert!(q.pop().is_none());
            assert!(q.queue.broken, "ring {which}");
        }
    }

    #[test]
    fn queue_address_overflowing_u64_breaks_the_queue_without_panicking() {
        let mut q = QueueRig::new(8);
        q.queue.desc = u64::MAX - 4;
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn segment_ending_exactly_at_the_end_of_ram_is_valid() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 0, RAM_BYTES as u64 - 16, 16, 0, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        assert!(q.pop().is_some());
    }

    #[test]
    fn segment_crossing_the_end_of_ram_breaks_the_queue() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 0, RAM_BYTES as u64 - 16, 17, 0, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn segment_with_overflowing_address_breaks_the_queue() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 0, u64::MAX - 1, 16, 0, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        assert!(q.pop().is_none());
        assert!(q.queue.broken);
    }

    #[test]
    fn zero_length_segment_is_allowed() {
        let mut q = QueueRig::new(8);
        put_desc(&mut q.ram, DESC0, 0, BUF_A, 0, 0, 0);
        post(&mut q.ram, AVAIL0, 8, 0);
        assert_eq!(q.pop().unwrap().segs[0].len, 0);
    }

    fn chain_of(segs: &[(u64, u32, bool)]) -> Chain {
        Chain {
            head: 0,
            segs: segs
                .iter()
                .map(|&(addr, len, device_writable)| Segment {
                    addr,
                    len,
                    device_writable,
                })
                .collect(),
        }
    }

    #[test]
    fn read_all_concatenates_readable_segments_and_skips_writable_ones() {
        let mut ram = vec![0u8; RAM_BYTES];
        ram[0x100..0x104].copy_from_slice(b"abcd");
        ram[0x200..0x202].copy_from_slice(b"ef");
        ram[0x300..0x303].copy_from_slice(b"zzz");
        let chain = chain_of(&[(0x100, 4, false), (0x300, 3, true), (0x200, 2, false)]);
        let mem = test_mem(&mut ram);
        assert_eq!(chain.read_all(&mem, usize::MAX), b"abcdef");
        assert_eq!(chain.readable(), 6);
        assert_eq!(chain.writable(), 3);
    }

    #[test]
    fn read_from_skips_into_and_across_readable_segments() {
        let mut ram = vec![0u8; RAM_BYTES];
        ram[0x100..0x104].copy_from_slice(b"abcd");
        ram[0x200..0x203].copy_from_slice(b"efg");
        ram[0x300..0x303].copy_from_slice(b"zzz");
        let chain = chain_of(&[(0x100, 4, false), (0x300, 3, true), (0x200, 3, false)]);
        let mem = test_mem(&mut ram);
        let mut out = [0u8; 4];
        assert_eq!(chain.read_from(&mem, 2, &mut out), 4);
        assert_eq!(&out, b"cdef");
        let mut rest = [0u8; 8];
        assert_eq!(chain.read_from(&mem, 5, &mut rest), 2);
        assert_eq!(&rest[..2], b"fg");
        assert_eq!(chain.read_from(&mem, 7, &mut rest), 0);
    }

    #[test]
    fn read_helpers_stop_before_a_write_only_dma_page() {
        let mut ram = vec![0u8; RAM_BYTES];
        ram[0x100..0x103].copy_from_slice(b"abc");
        ram[0xc000..0xc003].copy_from_slice(b"bad");
        let chain = chain_of(&[(0x100, 3, false), (0xc000, 3, false)]);
        let mut iommu = iommu_deny_read(&mut ram, 0xc000);
        let mut mem = test_mem(&mut ram);
        mem.with_dma(&mut iommu, 0x18, |mem| {
            assert_eq!(chain.read_all(mem, 6), b"abc");
            let mut pieces = Vec::new();
            chain.read_chunks(mem, 3, |piece| pieces.push(piece.to_vec()));
            assert_eq!(pieces, [b"abc".to_vec()]);
            let mut out = [0xee; 6];
            assert_eq!(chain.read_from(mem, 0, &mut out), 3);
            assert_eq!(&out[..3], b"abc");
        });
    }

    #[test]
    fn read_all_truncates_at_the_limit_even_inside_a_segment() {
        let mut ram = vec![0u8; RAM_BYTES];
        ram[0x100..0x104].copy_from_slice(b"abcd");
        ram[0x200..0x202].copy_from_slice(b"ef");
        let chain = chain_of(&[(0x100, 4, false), (0x200, 2, false)]);
        let mem = test_mem(&mut ram);
        assert_eq!(chain.read_all(&mem, 5), b"abcde");
        assert_eq!(chain.read_all(&mem, 4), b"abcd");
        assert_eq!(chain.read_all(&mem, 1), b"a");
        assert_eq!(chain.read_all(&mem, 0), b"");
    }

    #[test]
    fn read_all_of_a_chain_without_readable_segments_is_empty() {
        let mut ram = vec![0u8; RAM_BYTES];
        let chain = chain_of(&[(0x100, 4, true)]);
        let mem = test_mem(&mut ram);
        assert!(chain.read_all(&mem, 100).is_empty());
        assert_eq!(chain.readable(), 0);
    }

    #[test]
    fn read_chunks_delivers_every_readable_byte_in_bounded_pieces() {
        let mut ram = vec![0u8; RAM_BYTES];
        for (i, byte) in ram[0x100..0x10a].iter_mut().enumerate() {
            *byte = i as u8;
        }
        ram[0x200..0x203].copy_from_slice(&[0xa0, 0xa1, 0xa2]);
        let chain = chain_of(&[(0x100, 10, false), (0x180, 5, true), (0x200, 3, false)]);
        let mem = test_mem(&mut ram);
        let mut pieces: Vec<Vec<u8>> = Vec::new();
        chain.read_chunks(&mem, 4, |piece| pieces.push(piece.to_vec()));
        assert_eq!(
            pieces,
            vec![
                vec![0, 1, 2, 3],
                vec![4, 5, 6, 7],
                vec![8, 9],
                vec![0xa0, 0xa1, 0xa2]
            ]
        );
    }

    #[test]
    fn read_chunks_on_empty_chain_never_calls_the_sink() {
        let mut ram = vec![0u8; RAM_BYTES];
        let chain = chain_of(&[(0x100, 0, false)]);
        let mem = test_mem(&mut ram);
        chain.read_chunks(&mem, 16, |_| panic!("no data"));
    }

    #[test]
    fn write_at_fills_writable_segments_in_order_and_reports_what_fit() {
        let mut ram = vec![0u8; RAM_BYTES];
        let chain = chain_of(&[(0x100, 3, true), (0x180, 4, false), (0x200, 4, true)]);
        let mut mem = test_mem(&mut ram);
        assert_eq!(chain.write_at(&mut mem, 0, b"0123456789"), 7);
        assert_eq!(&ram[0x100..0x103], b"012");
        assert_eq!(
            &ram[0x180..0x184],
            &[0; 4],
            "readable segments are never written"
        );
        assert_eq!(&ram[0x200..0x204], b"3456");
        assert_eq!(&ram[0x204..0x208], &[0; 4]);
    }

    #[test]
    fn write_at_offset_skips_into_the_right_segment() {
        let mut ram = vec![0u8; RAM_BYTES];
        let chain = chain_of(&[(0x100, 4, true), (0x200, 4, true)]);
        let mut mem = test_mem(&mut ram);
        assert_eq!(chain.write_at(&mut mem, 2, b"abcd"), 4);
        assert_eq!(&ram[0x100..0x104], &[0, 0, b'a', b'b']);
        assert_eq!(&ram[0x200..0x204], &[b'c', b'd', 0, 0]);
        let mut mem = test_mem(&mut ram);
        assert_eq!(chain.write_at(&mut mem, 4, b"X"), 1);
        assert_eq!(ram[0x200], b'X');
    }

    #[test]
    fn write_at_offset_beyond_the_writable_space_writes_nothing() {
        let mut ram = vec![0u8; RAM_BYTES];
        let chain = chain_of(&[(0x100, 4, true)]);
        let mut mem = test_mem(&mut ram);
        assert_eq!(chain.write_at(&mut mem, 4, b"abc"), 0);
        assert_eq!(chain.write_at(&mut mem, 100, b"abc"), 0);
        assert_eq!(chain.write_at(&mut mem, 0, b""), 0);
        assert_eq!(&ram[0x100..0x108], &[0; 8]);
    }

    #[test]
    fn write_at_the_last_byte_of_the_last_segment() {
        let mut ram = vec![0u8; RAM_BYTES];
        let chain = chain_of(&[(0x100, 2, true), (0x200, 3, true)]);
        let mut mem = test_mem(&mut ram);
        assert_eq!(chain.write_at(&mut mem, 4, &[0x55]), 1);
        assert_eq!(ram[0x202], 0x55);
    }

    #[test]
    fn write_at_skips_zero_length_writable_segments() {
        let mut ram = vec![0u8; RAM_BYTES];
        let chain = chain_of(&[(0x100, 0, true), (0x200, 2, true)]);
        let mut mem = test_mem(&mut ram);
        assert_eq!(chain.write_at(&mut mem, 0, b"ab"), 2);
        assert_eq!(&ram[0x200..0x202], b"ab");
    }

    #[test]
    fn write_at_records_code_pages_it_dirtied() {
        let mut ram = vec![0u8; RAM_BYTES];
        let mut code = vec![0u8; RAM_BYTES >> 12];
        code[0x1f] = 1;
        let chain = chain_of(&[(0x1f000, 8, true)]);
        let mut mem = GuestMem::new(&mut ram, &code);
        chain.write_at(&mut mem, 0, b"12345678");
        assert_eq!(mem.code_pages_written, vec![0x1f]);
    }

    #[test]
    fn push_used_records_code_pages_of_the_used_ring() {
        let mut ram = vec![0u8; RAM_BYTES];
        let mut code = vec![0u8; RAM_BYTES >> 12];
        code[(USED0 >> 12) as usize] = 1;
        let mut queue = setup_queue(&mut ram, DESC0, AVAIL0, USED0, 8);
        let mut mem = GuestMem::new(&mut ram, &code);
        queue.push_used(&mut mem, 0, 1);
        assert_eq!(mem.code_pages_written, vec![(USED0 >> 12) as usize]);
    }

    /// A snapshot from before a virtio disk had a queue per vCPU holds one queue and two
    /// vectors: its driver goes on with those, and the next one finds the others.
    #[test]
    fn a_restored_transport_has_every_queue_its_device_offers() {
        let disk = || crate::disk::Disk::memory(vec![0; 4096]);
        let block = |cpus| {
            let dev = crate::dev::vblk::VirtioBlk::new(disk()).with_queue_per_cpu(cpus);
            Transport::new(Box::new(dev))
        };
        let mut old = block(1);
        old.queues[0].desc = 0x1000;
        old.queue_vectors[0] = 1;
        let mut transport = block(4);
        transport.queues = old.queues;
        transport.queue_vectors = old.queue_vectors;
        transport.msix_table = old.msix_table;
        transport.restored();
        assert_eq!(transport.queues.len(), 4);
        assert_eq!(transport.queues[0].desc, 0x1000);
        assert_eq!(
            transport.queue_vectors,
            [1, MSI_NO_VECTOR, MSI_NO_VECTOR, MSI_NO_VECTOR]
        );
        assert_eq!(transport.msix_vectors(), 5);
        assert_eq!(transport.queues[3].size, QUEUE_MAX);
    }
}

impl Snapshot for Box<dyn VirtioDev> {
    fn save(
        &self,
        w: &mut crate::snapshot::Writer<'_>,
    ) -> Result<(), crate::snapshot::SnapshotError> {
        (**self).save(w)
    }

    fn load(
        &mut self,
        r: &mut crate::snapshot::Reader<'_>,
    ) -> Result<(), crate::snapshot::SnapshotError> {
        (**self).load(r)
    }
}
