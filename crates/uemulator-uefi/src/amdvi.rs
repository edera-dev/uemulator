//! An AMD IOMMU (AMD-Vi) driver just big enough for passthrough on AMD x86 hosts
//! (`passthrough.rs`), the counterpart of `vtd.rs`: every other device keeps reaching memory
//! untranslated, the passed-through ones translate through host page tables mapping device
//! address `a` (guest-physical) onto the host memory holding guest RAM, plus a doorbell page per
//! device for its MSI-X writes.
//!
//! Reference: AMD I/O Virtualization Technology (IOMMU) Specification, publication 48882:
//! 2.2.2 (device table entry), 2.2.3 (page tables), 2.4 (commands), 3.4 (MMIO registers). The
//! library's emulation of the same IOMMU for guests (`uemulator/src/dev/iommu`) decodes what this
//! encodes, and was the cross-check for the bit positions.
//!
//! An all-zero device table entry has V clear, which the IOMMU takes as "no translation": a
//! fresh, zeroed table leaves every device as it was before the IOMMU went on. Only the
//! passed-through devices' entries are ever written.

/// A device table entry: 256 bits, as four quadwords.
pub type DeviceTableEntry = [u64; 4];

const DTE_VALID: u64 = 1 << 0;
const DTE_TRANSLATION_VALID: u64 = 1 << 1;
/// Mode (bits 11:9): the depth of the page table, 3 for 39-bit and 4 for 48-bit addresses.
const DTE_MODE_SHIFT: u32 = 9;
const DTE_ROOT_MASK: u64 = 0x000f_ffff_ffff_f000;
const DTE_READ_ALLOWED: u64 = 1 << 61;
const DTE_WRITE_ALLOWED: u64 = 1 << 62;
const DTE_DOMAIN_MASK: u64 = 0xffff;

/// A device translated through the page tables at `root`, `levels` deep, tagged `domain` in the
/// IOTLB. The interrupt quadword (2) stays zero: IV clear, so the device's interrupts are not
/// remapped, which the doorbells (plain DMA writes) do not need.
pub fn device_entry(root: u64, levels: u32, domain: u16) -> DeviceTableEntry {
    [
        DTE_VALID
            | DTE_TRANSLATION_VALID
            | (levels as u64) << DTE_MODE_SHIFT
            | (root & DTE_ROOT_MASK)
            | DTE_READ_ALLOWED
            | DTE_WRITE_ALLOWED,
        domain as u64 & DTE_DOMAIN_MASK,
        0,
        0,
    ]
}

/// Commands (48882, 2.4): two quadwords, the opcode in bits 63:60 of the first.
pub type Command = [u64; 2];
const OPCODE_SHIFT: u32 = 60;
const OPCODE_COMPLETION_WAIT: u64 = 0x1;
const OPCODE_INVALIDATE_DEVTAB_ENTRY: u64 = 0x2;
const OPCODE_INVALIDATE_IOMMU_PAGES: u64 = 0x3;
const COMPLETION_WAIT_STORE: u64 = 1 << 0;
const COMPLETION_WAIT_ADDRESS_MASK: u64 = 0x000f_ffff_ffff_fff8;
const COMMAND_DOMAIN_SHIFT: u32 = 32;
/// INVALIDATE_IOMMU_PAGES with S set and every address bit from 12 up but the top: all pages of
/// the domain, page directory entries included (PDE, bit 1).
const INVALIDATE_ALL_PAGES: u64 = 0x7fff_ffff_ffff_f000 | 1 << 1 | 1 << 0;

pub fn command_completion_wait(store_address: u64, value: u64) -> Command {
    [
        OPCODE_COMPLETION_WAIT << OPCODE_SHIFT
            | (store_address & COMPLETION_WAIT_ADDRESS_MASK)
            | COMPLETION_WAIT_STORE,
        value,
    ]
}

pub fn command_invalidate_device(device_id: u16) -> Command {
    [
        OPCODE_INVALIDATE_DEVTAB_ENTRY << OPCODE_SHIFT | device_id as u64,
        0,
    ]
}

pub fn command_invalidate_domain(domain: u16) -> Command {
    [
        OPCODE_INVALIDATE_IOMMU_PAGES << OPCODE_SHIFT | (domain as u64) << COMMAND_DOMAIN_SHIFT,
        INVALIDATE_ALL_PAGES,
    ]
}

#[cfg(all(target_os = "uefi", target_arch = "x86_64"))]
pub use hardware::AmdVi;

#[cfg(all(target_os = "uefi", target_arch = "x86_64"))]
mod hardware {
    use super::*;
    use crate::io_tables::{Format, PageTables};
    use alloc::alloc::{Layout, alloc_zeroed};
    use alloc::boxed::Box;
    use alloc::format;
    use alloc::string::String;
    use alloc::vec::Vec;
    use core::sync::atomic::{AtomicU64, Ordering};
    use core::time::Duration;

    // Register offsets (48882, 3.4).
    const DEVICE_TABLE_BASE: usize = 0x0000;
    const COMMAND_BUFFER_BASE: usize = 0x0008;
    const CONTROL: usize = 0x0018;
    const COMMAND_BUFFER_HEAD: usize = 0x2000;
    const COMMAND_BUFFER_TAIL: usize = 0x2008;
    const CONTROL_IOMMU_ENABLE: u64 = 1 << 0;
    const CONTROL_EVENT_LOG_ENABLE: u64 = 1 << 2;
    /// Device table fetches snoop the processor caches.
    const CONTROL_COHERENT: u64 = 1 << 10;
    const CONTROL_COMMAND_BUFFER_ENABLE: u64 = 1 << 12;
    /// One entry per 16-bit device ID: 2 MiB, which the size field (bits 8:0) gives in 4 KiB
    /// pages minus one.
    const DEVICE_IDS: usize = 1 << 16;
    const DEVICE_TABLE_ENTRY_BYTES: usize = 32;
    const DEVICE_TABLE_BYTES: usize = DEVICE_IDS * DEVICE_TABLE_ENTRY_BYTES;
    const TABLE_ALIGNMENT: usize = 4096;
    /// 256 commands (ComLen, bits 59:56, is log2 of the entry count).
    const COMMAND_BUFFER_LOG2_ENTRIES: u64 = 8;
    const COMMAND_BUFFER_LENGTH_SHIFT: u32 = 56;
    const COMMAND_BYTES: usize = 16;
    const COMMAND_BUFFER_BYTES: usize = (1 << COMMAND_BUFFER_LOG2_ENTRIES) * COMMAND_BYTES;
    const BASE_ADDRESS_MASK: u64 = 0x000f_ffff_ffff_f000;
    /// Four levels, 48-bit device addresses: every AMD IOMMU translates at least that many
    /// (EFR.HATS reports 4, 5 or 6).
    const LEVELS: u32 = 4;
    const POLL_INTERVAL: Duration = Duration::from_micros(10);
    const POLL_ATTEMPTS: usize = 100_000;
    /// The domain the passed-through devices share; untouched devices have no entry at all.
    const PASSTHROUGH_DOMAIN: u16 = 1;

    pub struct AmdVi {
        base: usize,
        coherent: bool,
        device_table: &'static mut [DeviceTableEntry],
        commands: &'static mut [Command],
        tail: usize,
        /// Where COMPLETION_WAIT stores its value, and the last value asked for.
        completion: Box<AtomicU64>,
        sequence: u64,
        tables: PageTables,
        /// An address space with nothing mapped, which an attached device uses while blocked.
        empty: PageTables,
        attached: Vec<u16>,
    }

    // Owned by the passthrough devices behind it, under their lock; only the boot processor
    // (machine build and reset) changes it.
    unsafe impl Send for AmdVi {}

    fn leak_zeroed(bytes: usize) -> Option<*mut u8> {
        let layout = Layout::from_size_align(bytes, TABLE_ALIGNMENT).ok()?;
        let pointer = unsafe { alloc_zeroed(layout) };
        (!pointer.is_null()).then_some(pointer)
    }

    impl AmdVi {
        fn read64(&self, register: usize) -> u64 {
            unsafe { core::ptr::read_volatile((self.base + register) as *const u64) }
        }

        fn write64(&self, register: usize, value: u64) {
            unsafe { core::ptr::write_volatile((self.base + register) as *mut u64, value) }
        }

        fn flush(&self, start: u64, bytes: u64) {
            if !self.coherent {
                crate::cache::flush_to_memory(start as usize, bytes as usize);
            }
        }

        pub fn input_bits(&self) -> u32 {
            Format::AmdVi { levels: LEVELS }.input_bits()
        }

        /// Takes the IOMMU at `base` over with an empty device table (every device untranslated)
        /// and a command buffer, then turns it on. `coherent` is the IVHD's word on its walks.
        pub fn take_over(base: u64, coherent: bool) -> Result<AmdVi, String> {
            let table =
                leak_zeroed(DEVICE_TABLE_BYTES).ok_or("no memory for the IOMMU's device table")?;
            let commands = leak_zeroed(COMMAND_BUFFER_BYTES)
                .ok_or("no memory for the IOMMU's command buffer")?;
            let iommu = AmdVi {
                base: base as usize,
                coherent,
                device_table: unsafe {
                    core::slice::from_raw_parts_mut(table.cast::<DeviceTableEntry>(), DEVICE_IDS)
                },
                commands: unsafe {
                    core::slice::from_raw_parts_mut(
                        commands.cast::<Command>(),
                        1 << COMMAND_BUFFER_LOG2_ENTRIES,
                    )
                },
                tail: 0,
                completion: Box::new(AtomicU64::new(0)),
                sequence: 0,
                tables: PageTables::new(Format::AmdVi { levels: LEVELS }),
                empty: PageTables::new(Format::AmdVi { levels: LEVELS }),
                attached: Vec::new(),
            };
            iommu.flush(table as u64, DEVICE_TABLE_BYTES as u64);
            for (start, bytes) in iommu.empty.table_ranges() {
                iommu.flush(start, bytes);
            }
            // Off while the tables change: the device table base may only be written then.
            let control = iommu.read64(CONTROL)
                & !(CONTROL_IOMMU_ENABLE
                    | CONTROL_COMMAND_BUFFER_ENABLE
                    | CONTROL_EVENT_LOG_ENABLE);
            iommu.write64(CONTROL, control);
            let size_field = (DEVICE_TABLE_BYTES / TABLE_ALIGNMENT - 1) as u64;
            iommu.write64(
                DEVICE_TABLE_BASE,
                (table as u64 & BASE_ADDRESS_MASK) | size_field,
            );
            iommu.write64(
                COMMAND_BUFFER_BASE,
                (commands as u64 & BASE_ADDRESS_MASK)
                    | COMMAND_BUFFER_LOG2_ENTRIES << COMMAND_BUFFER_LENGTH_SHIFT,
            );
            iommu.write64(COMMAND_BUFFER_HEAD, 0);
            iommu.write64(COMMAND_BUFFER_TAIL, 0);
            iommu.write64(
                CONTROL,
                control | CONTROL_COHERENT | CONTROL_COMMAND_BUFFER_ENABLE,
            );
            iommu.write64(
                CONTROL,
                control | CONTROL_COHERENT | CONTROL_COMMAND_BUFFER_ENABLE | CONTROL_IOMMU_ENABLE,
            );
            Ok(iommu)
        }

        /// Issues `commands` and a COMPLETION_WAIT, and waits until the IOMMU has stored its
        /// value: every command before it has then taken effect.
        fn run(&mut self, commands: &[Command]) -> Result<(), String> {
            self.sequence += 1;
            let completion = self.completion.as_ptr() as u64;
            let wait = command_completion_wait(completion, self.sequence);
            for command in commands.iter().chain([&wait]) {
                let next = (self.tail + 1) % self.commands.len();
                // Full: wait for the IOMMU to take some (head chases tail, in bytes).
                for _ in 0..POLL_ATTEMPTS {
                    if self.read64(COMMAND_BUFFER_HEAD) as usize / COMMAND_BYTES != next {
                        break;
                    }
                    uefi::boot::stall(POLL_INTERVAL);
                }
                self.commands[self.tail] = *command;
                let entry = &self.commands[self.tail] as *const Command as u64;
                self.flush(entry, COMMAND_BYTES as u64);
                self.tail = next;
                self.write64(COMMAND_BUFFER_TAIL, (self.tail * COMMAND_BYTES) as u64);
            }
            for _ in 0..POLL_ATTEMPTS {
                if self.completion.load(Ordering::Acquire) == self.sequence {
                    return Ok(());
                }
                uefi::boot::stall(POLL_INTERVAL);
            }
            Err(format!(
                "AMD-Vi: command {} did not complete",
                self.sequence
            ))
        }

        /// Points `device_id`'s entry at `root`. Only quadword 0 changes after `attach`, in one
        /// store, so the IOMMU never reads a half-written entry and the device is never untranslated.
        fn point(&mut self, device_id: u16, root: u64) -> Result<(), String> {
            let entry = device_entry(root, LEVELS, PASSTHROUGH_DOMAIN);
            let slot = &mut self.device_table[device_id as usize];
            unsafe { core::ptr::write_volatile(&mut slot[0], entry[0]) };
            let address = slot.as_ptr() as u64;
            self.flush(address, DEVICE_TABLE_ENTRY_BYTES as u64);
            self.run(&[
                command_invalidate_device(device_id),
                command_invalidate_domain(PASSTHROUGH_DOMAIN),
            ])
        }

        /// The device `device_id` faults on every access until `map` gives it memory.
        pub fn attach(&mut self, device_id: u16) -> Result<(), String> {
            let blocked = device_entry(self.empty.root(), LEVELS, PASSTHROUGH_DOMAIN);
            let slot = &mut self.device_table[device_id as usize];
            // The domain first, while V is still clear and nothing reads the rest.
            slot[1] = blocked[1];
            self.attached.push(device_id);
            self.point(device_id, self.empty.root())
        }

        /// Replaces the address space of every attached device with `mappings`: (device
        /// address, host address, bytes).
        pub fn map(&mut self, mappings: &[(u64, u64, u64)]) -> Result<(), String> {
            let mut tables = PageTables::new(Format::AmdVi { levels: LEVELS });
            for &(device_address, host, bytes) in mappings {
                tables.map(device_address, host, bytes);
            }
            for (start, bytes) in tables.table_ranges() {
                self.flush(start, bytes);
            }
            let root = tables.root();
            for device_id in self.attached.clone() {
                self.point(device_id, root)?;
            }
            // The old tables are unreachable now, and `point` invalidated what was cached of them.
            self.tables = tables;
            Ok(())
        }

        /// Every attached device faults again: for a machine reset, before guest RAM goes away.
        pub fn block(&mut self) -> Result<(), String> {
            let empty = self.empty.root();
            for device_id in self.attached.clone() {
                self.point(device_id, empty)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_translated_entry_is_valid_with_its_mode_root_permissions_and_domain() {
        let entry = device_entry(0x12_3456_7000, 4, 1);
        assert_eq!(entry[0] & 0b11, 0b11, "V and TV");
        assert_eq!((entry[0] >> 9) & 0b111, 4, "Mode");
        assert_eq!(entry[0] & DTE_ROOT_MASK, 0x12_3456_7000);
        assert_ne!(entry[0] & DTE_READ_ALLOWED, 0);
        assert_ne!(entry[0] & DTE_WRITE_ALLOWED, 0);
        assert_eq!(entry[1], 1);
        assert_eq!(entry[2], 0, "no interrupt remapping");
    }

    #[test]
    fn commands_put_the_opcode_in_the_top_nibble() {
        let wait = command_completion_wait(0x1000_0008, 7);
        assert_eq!(wait[0] >> 60, 1);
        assert_eq!(wait[0] & 0x000f_ffff_ffff_fff8, 0x1000_0008);
        assert_eq!(wait[0] & 1, 1, "store the value");
        assert_eq!(wait[1], 7);
        assert_eq!(command_invalidate_device(0x0018), [0x2 << 60 | 0x18, 0]);
        let pages = command_invalidate_domain(1);
        assert_eq!(pages[0], 0x3 << 60 | 1 << 32);
        assert_eq!(pages[1] & 0b11, 0b11, "S and PDE: everything");
        assert_eq!(pages[1] >> 12, 0x7_ffff_ffff_ffff);
    }
}
