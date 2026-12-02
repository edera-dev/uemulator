//! An Intel VT-d driver just big enough for passthrough on x86 hosts (`passthrough.rs`), the
//! counterpart of `smmu.rs`: every other device keeps reaching memory untranslated
//! (pass-through context entries), the passed-through ones translate through second-level
//! tables mapping device address `a` (guest-physical) onto the host memory holding guest RAM,
//! plus a doorbell page per device for its MSI-X writes.
//!
//! Reference: Intel Virtualization Technology for Directed I/O, Architecture Specification
//! (rev 4.x): 3.4 (root and context tables, legacy mode), 9.1 to 9.4 (entry formats), 9.8
//! (second-level paging entries), 10.4 (registers), 6.5 (invalidation). Legacy mode, not
//! scalable mode: every VT-d unit has it, QEMU's `intel-iommu` defaults to it.
//!
//! The entry encoders are plain data, tested on the host; `Vtd` programs the unit.

/// A root or context entry: 128 bits, as two doublewords (VT-d 9.1, 9.3).
pub type Entry = [u64; 2];

const ENTRY_PRESENT: u64 = 1 << 0;
const ENTRY_ADDRESS_MASK: u64 = 0x000f_ffff_ffff_f000;
/// Context entry translation type, bits 3:2 of the low doubleword: 00 translates through the
/// second-level tables, 10 passes the device's addresses through untranslated (ECAP.PT).
const CONTEXT_TT_SHIFT: u32 = 2;
const CONTEXT_TT_TRANSLATED: u64 = 0b00;
const CONTEXT_TT_PASS_THROUGH: u64 = 0b10;
/// High doubleword: the address width (AW, bits 2:0; 1 = 39-bit, 3 levels; 2 = 48-bit, 4
/// levels) and the domain ID (bits 23:8), which tags the IOTLB entries.
const CONTEXT_AW_MASK: u64 = 0b111;
const CONTEXT_DOMAIN_SHIFT: u32 = 8;
/// AW and SAGAW encode a table depth as `levels - 2`.
const AW_LEVELS_OFFSET: u32 = 2;

pub fn root_entry(context_table: u64) -> Entry {
    [(context_table & ENTRY_ADDRESS_MASK) | ENTRY_PRESENT, 0]
}

fn address_width(levels: u32) -> u64 {
    (levels - AW_LEVELS_OFFSET) as u64 & CONTEXT_AW_MASK
}

/// A device translated through the second-level tables at `root`, `levels` deep.
pub fn context_translated(root: u64, levels: u32, domain: u16) -> Entry {
    [
        (root & ENTRY_ADDRESS_MASK) | CONTEXT_TT_TRANSLATED << CONTEXT_TT_SHIFT | ENTRY_PRESENT,
        address_width(levels) | (domain as u64) << CONTEXT_DOMAIN_SHIFT,
    ]
}

/// A device whose DMA goes to memory untranslated, as before VT-d was turned on. AW must still
/// be a width the unit supports (VT-d 9.3).
pub fn context_pass_through(levels: u32, domain: u16) -> Entry {
    [
        CONTEXT_TT_PASS_THROUGH << CONTEXT_TT_SHIFT | ENTRY_PRESENT,
        address_width(levels) | (domain as u64) << CONTEXT_DOMAIN_SHIFT,
    ]
}

/// A device with no context: its DMA faults.
pub const CONTEXT_BLOCKED: Entry = [0, 0];

/// CAP.SAGAW (bits 12:8): one bit per supported table depth, bit 1 for 3 levels, bit 2 for 4.
const CAP_SAGAW_SHIFT: u32 = 8;
const CAP_SAGAW_MASK: u64 = 0b1_1111;

/// The deepest table the unit supports, up to four levels: 3 or 4, or `None`.
pub fn supported_levels(capability: u64) -> Option<u32> {
    let sagaw = (capability >> CAP_SAGAW_SHIFT) & CAP_SAGAW_MASK;
    [4, 3]
        .into_iter()
        .find(|levels| sagaw & (1 << (levels - AW_LEVELS_OFFSET)) != 0)
}

/// GCMD bits (VT-d 10.4.4): software writes the wanted state of every persistent bit with one
/// one-shot command; reading GSTS and masking off the one-shot status bits (SRTP, SFL, WBF,
/// SIRTP; the spec's 0x96FFFFFF) gives the persistent state to keep.
pub const GCMD_TE: u32 = 1 << 31;
pub const GCMD_SRTP: u32 = 1 << 30;
/// Queued invalidation enable, and its status bit (the same bit of GSTS). Firmware with
/// pre-boot DMA protection (EDK2's IntelVTdDxe) leaves it on; register-based invalidation is
/// undefined while it is (VT-d 6.5), so `Vtd::take_over` turns it off first.
pub const GCMD_QIE: u32 = 1 << 26;
pub const GSTS_QIES: u32 = 1 << 26;
const GSTS_PERSISTENT_MASK: u32 = 0x96ff_ffff;

pub fn global_command(status: u32, command: u32) -> u32 {
    (status & GSTS_PERSISTENT_MASK) | command
}

pub fn global_command_off(status: u32, command: u32) -> u32 {
    (status & GSTS_PERSISTENT_MASK) & !command
}

/// CCMD (VT-d 10.4.7): invalidate the whole context cache.
pub const CCMD_GLOBAL_INVALIDATE: u64 = 1 << 63 | 0b01 << 61;
/// IOTLB invalidate register (VT-d 10.4.8.1): global, draining reads and writes first.
pub const IOTLB_GLOBAL_INVALIDATE: u64 = 1 << 63 | 0b01 << 60 | 1 << 49 | 1 << 48;
pub const INVALIDATE_BUSY: u64 = 1 << 63;

#[cfg(all(target_os = "uefi", target_arch = "x86_64"))]
pub use hardware::Vtd;

#[cfg(all(target_os = "uefi", target_arch = "x86_64"))]
mod hardware {
    use super::*;
    use crate::io_tables::{Format, PageTables};
    use alloc::boxed::Box;
    use alloc::format;
    use alloc::string::String;
    use alloc::vec::Vec;
    use core::time::Duration;

    // Register offsets (VT-d 10.4).
    const CAP: usize = 0x08;
    const ECAP: usize = 0x10;
    const GCMD: usize = 0x18;
    const GSTS: usize = 0x1c;
    const RTADDR: usize = 0x20;
    const CCMD: usize = 0x28;
    /// Invalidation queue head and tail (VT-d 10.4.22, 10.4.23), in bytes into the queue.
    const IQH: usize = 0x80;
    const IQT: usize = 0x88;
    /// ECAP.IRO (bits 17:8) places the IOTLB registers, in 16-byte units; the invalidate
    /// register is the second quadword there.
    const ECAP_IRO_SHIFT: u32 = 8;
    const ECAP_IRO_MASK: u64 = 0x3ff;
    const IRO_UNIT_BYTES: usize = 16;
    const IOTLB_INVALIDATE_OFFSET: usize = 8;
    /// ECAP.C: the unit snoops the CPU's caches when it walks the tables.
    const ECAP_COHERENT: u64 = 1 << 0;
    /// ECAP.PT: context entries may pass a device through untranslated.
    const ECAP_PASS_THROUGH: u64 = 1 << 6;
    const GSTS_TES: u32 = 1 << 31;
    const GSTS_RTPS: u32 = 1 << 30;
    const ENTRIES_PER_TABLE: usize = 256;
    const BUSES: usize = 256;
    const ENTRY_BYTES: u64 = 16;
    const TABLE_BYTES: usize = ENTRIES_PER_TABLE * ENTRY_BYTES as usize;
    const POLL_INTERVAL: Duration = Duration::from_micros(10);
    const POLL_ATTEMPTS: usize = 100_000;
    /// Domain IDs tag cached translations: one for every untouched device, one for the
    /// passed-through ones, which share an address space.
    const PASS_THROUGH_DOMAIN: u16 = 1;
    const PASSTHROUGH_DOMAIN: u16 = 2;
    const DEVFN_PER_BUS: usize = 256;

    /// A root table or one bus's context table: 256 entries of 16 bytes, page aligned.
    #[repr(C, align(4096))]
    struct EntryTable([Entry; ENTRIES_PER_TABLE]);

    pub struct Vtd {
        base: usize,
        coherent: bool,
        levels: u32,
        iotlb_invalidate: usize,
        root: Box<EntryTable>,
        /// One per bus, in bus order; never freed while the unit can walk them.
        contexts: Vec<Box<EntryTable>>,
        tables: PageTables,
        /// Passed-through devices, as (bus, devfn).
        attached: Vec<(u8, u8)>,
    }

    // Owned by the passthrough devices behind it, under their lock; only the boot processor
    // (machine build and reset) changes it.
    unsafe impl Send for Vtd {}

    impl Vtd {
        fn read32(&self, register: usize) -> u32 {
            unsafe { core::ptr::read_volatile((self.base + register) as *const u32) }
        }

        fn write32(&self, register: usize, value: u32) {
            unsafe { core::ptr::write_volatile((self.base + register) as *mut u32, value) }
        }

        fn read64(&self, register: usize) -> u64 {
            unsafe { core::ptr::read_volatile((self.base + register) as *const u64) }
        }

        fn write64(&self, register: usize, value: u64) {
            unsafe { core::ptr::write_volatile((self.base + register) as *mut u64, value) }
        }

        fn wait_for(&self, what: &str, mut done: impl FnMut(&Vtd) -> bool) -> Result<(), String> {
            for _ in 0..POLL_ATTEMPTS {
                if done(self) {
                    return Ok(());
                }
                uefi::boot::stall(POLL_INTERVAL);
            }
            Err(format!("VT-d: timed out waiting for {what}"))
        }

        fn flush(&self, start: u64, bytes: u64) {
            if !self.coherent {
                crate::cache::flush_to_memory(start as usize, bytes as usize);
            }
        }

        /// The device address width the tables cover, for placing the doorbells inside it.
        pub fn input_bits(&self) -> u32 {
            Format::VtdSecondLevel {
                levels: self.levels,
            }
            .input_bits()
        }

        /// Takes the unit at `base` over: every device on every bus passes through as before,
        /// then translation goes on.
        pub fn take_over(base: u64) -> Result<Vtd, String> {
            let base = base as usize;
            let read64 = |register: usize| unsafe {
                core::ptr::read_volatile((base + register) as *const u64)
            };
            let capability = read64(CAP);
            let extended = read64(ECAP);
            let levels = supported_levels(capability)
                .ok_or("the VT-d unit supports neither 3- nor 4-level tables")?;
            if extended & ECAP_PASS_THROUGH == 0 {
                return Err(
                    "the VT-d unit cannot pass devices through untranslated, which the firmware's \
                     own devices need"
                        .into(),
                );
            }
            let mut contexts = Vec::with_capacity(BUSES);
            let mut root = Box::new(EntryTable([[0; 2]; ENTRIES_PER_TABLE]));
            for bus in 0..BUSES {
                let context = Box::new(EntryTable(
                    [context_pass_through(levels, PASS_THROUGH_DOMAIN); DEVFN_PER_BUS],
                ));
                root.0[bus] = root_entry(context.0.as_ptr() as u64);
                contexts.push(context);
            }
            let vtd = Vtd {
                base,
                coherent: extended & ECAP_COHERENT != 0,
                levels,
                iotlb_invalidate: ((extended >> ECAP_IRO_SHIFT) & ECAP_IRO_MASK) as usize
                    * IRO_UNIT_BYTES
                    + IOTLB_INVALIDATE_OFFSET,
                root,
                contexts,
                tables: PageTables::new(Format::VtdSecondLevel { levels }),
                attached: Vec::new(),
            };
            for context in &vtd.contexts {
                vtd.flush(context.0.as_ptr() as u64, TABLE_BYTES as u64);
            }
            vtd.flush(vtd.root.0.as_ptr() as u64, TABLE_BYTES as u64);
            // Queued invalidation off if the firmware left it on: every invalidation here goes
            // through the registers, which is undefined while it is on (VT-d 6.5; QEMU ignores
            // them, real units may keep stale entries). It may only go off once the unit has
            // fetched every descriptor (head == tail, 10.4.22).
            if vtd.read32(GSTS) & GSTS_QIES != 0 {
                vtd.wait_for("the firmware's invalidation queue to drain", |unit| {
                    unit.read64(IQH) == unit.read64(IQT)
                })?;
                vtd.write32(GCMD, global_command_off(vtd.read32(GSTS), GCMD_QIE));
                vtd.wait_for("queued invalidation off", |unit| {
                    unit.read32(GSTS) & GSTS_QIES == 0
                })?;
            }
            // Off first if the firmware left it on: the root table is only switched while
            // translation is off.
            let status = vtd.read32(GSTS);
            if status & GSTS_TES != 0 {
                vtd.write32(GCMD, global_command_off(status, GCMD_TE));
                vtd.wait_for("translation off", |unit| unit.read32(GSTS) & GSTS_TES == 0)?;
            }
            // Legacy mode: TTM (bits 11:10) zero.
            vtd.write64(RTADDR, vtd.root.0.as_ptr() as u64 & ENTRY_ADDRESS_MASK);
            vtd.write32(GCMD, global_command(vtd.read32(GSTS), GCMD_SRTP));
            vtd.wait_for("the root table pointer", |unit| {
                unit.read32(GSTS) & GSTS_RTPS != 0
            })?;
            vtd.invalidate()?;
            vtd.write32(GCMD, global_command(vtd.read32(GSTS), GCMD_TE));
            vtd.wait_for("translation on", |unit| unit.read32(GSTS) & GSTS_TES != 0)?;
            Ok(vtd)
        }

        /// Drops every cached context and translation (VT-d 6.5.1, register-based).
        fn invalidate(&self) -> Result<(), String> {
            self.write64(CCMD, CCMD_GLOBAL_INVALIDATE);
            self.wait_for("the context cache", |unit| {
                unit.read64(CCMD) & INVALIDATE_BUSY == 0
            })?;
            self.write64(self.iotlb_invalidate, IOTLB_GLOBAL_INVALIDATE);
            self.wait_for("the IOTLB", |unit| {
                unit.read64(unit.iotlb_invalidate) & INVALIDATE_BUSY == 0
            })
        }

        /// A context entry is 128 bits and the unit may read it at any time, so a present one is
        /// first made not present and invalidated, then rewritten with present last (VT-d 6.5.3).
        fn write_context(&mut self, bus: u8, devfn: u8, entry: Entry) -> Result<(), String> {
            let address = {
                let slot = &mut self.contexts[bus as usize].0[devfn as usize];
                slot[0] = 0;
                slot.as_ptr() as u64
            };
            self.flush(address, ENTRY_BYTES);
            self.invalidate()?;
            let slot = &mut self.contexts[bus as usize].0[devfn as usize];
            slot[1] = entry[1];
            slot[0] = entry[0];
            self.flush(address, ENTRY_BYTES);
            self.invalidate()
        }

        /// The device `bus`:`devfn` faults on every access until `map` gives it memory.
        pub fn attach(&mut self, bus: u8, devfn: u8) -> Result<(), String> {
            self.write_context(bus, devfn, CONTEXT_BLOCKED)?;
            self.attached.push((bus, devfn));
            Ok(())
        }

        /// Replaces the address space of every attached device with `mappings`: (device
        /// address, host address, bytes).
        pub fn map(&mut self, mappings: &[(u64, u64, u64)]) -> Result<(), String> {
            for (bus, devfn) in self.attached.clone() {
                self.write_context(bus, devfn, CONTEXT_BLOCKED)?;
            }
            let mut tables = PageTables::new(Format::VtdSecondLevel {
                levels: self.levels,
            });
            for &(device_address, host, bytes) in mappings {
                tables.map(device_address, host, bytes);
            }
            for (start, bytes) in tables.table_ranges() {
                self.flush(start, bytes);
            }
            let entry = context_translated(tables.root(), self.levels, PASSTHROUGH_DOMAIN);
            // The old tables are unreachable now that no device uses them; `write_context`
            // invalidates what the unit cached of them.
            self.tables = tables;
            for (bus, devfn) in self.attached.clone() {
                self.write_context(bus, devfn, entry)?;
            }
            Ok(())
        }

        /// Every attached device faults again: for a machine reset, before guest RAM goes away.
        pub fn block(&mut self) -> Result<(), String> {
            for (bus, devfn) in self.attached.clone() {
                self.write_context(bus, devfn, CONTEXT_BLOCKED)?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turning_queued_invalidation_off_keeps_translation_and_interrupt_remapping() {
        const GSTS_IRES: u32 = 1 << 25;
        // Translation, queued invalidation and interrupt remapping on, as firmware with DMA
        // protection leaves them, plus a one-shot status bit (RTPS) that must not be echoed.
        let status = GCMD_TE | GSTS_QIES | GSTS_IRES | GCMD_SRTP;
        assert_eq!(global_command_off(status, GCMD_QIE), GCMD_TE | GSTS_IRES);
    }

    #[test]
    fn a_root_entry_points_at_its_bus_context_table() {
        assert_eq!(root_entry(0x1234_5000), [0x1234_5001, 0]);
    }

    #[test]
    fn translated_context_entries_carry_the_tables_width_and_domain() {
        let entry = context_translated(0x8_0000_0000, 3, 2);
        assert_eq!(entry[0], 0x8_0000_0001, "present, TT 00");
        assert_eq!(entry[1], 1 | 2 << 8, "AW 1 (39-bit), domain 2");
        assert_eq!(
            context_translated(0x1000, 4, 7)[1],
            2 | 7 << 8,
            "AW 2 (48-bit)"
        );
    }

    #[test]
    fn pass_through_context_entries_have_no_tables() {
        let entry = context_pass_through(3, 1);
        assert_eq!(entry[0], 0b1001, "present, TT 10");
        assert_eq!(entry[1], 1 | 1 << 8);
        assert_eq!(CONTEXT_BLOCKED[0] & ENTRY_PRESENT, 0);
    }

    #[test]
    fn the_deepest_supported_table_is_chosen_up_to_four_levels() {
        assert_eq!(supported_levels(0b00100 << 8), Some(4));
        assert_eq!(
            supported_levels(0b00010 << 8),
            Some(3),
            "QEMU's default, aw-bits=39"
        );
        assert_eq!(supported_levels(0b00110 << 8), Some(4));
        assert_eq!(supported_levels(0b01000 << 8), None, "5 levels only");
    }

    #[test]
    fn global_commands_keep_persistent_state_and_drop_one_shot_bits() {
        let translating_with_stale_srtp = GCMD_TE | GCMD_SRTP;
        assert_eq!(
            global_command(translating_with_stale_srtp, GCMD_SRTP),
            GCMD_TE | GCMD_SRTP
        );
        assert_eq!(global_command(GCMD_SRTP, GCMD_TE), GCMD_TE);
        assert_eq!(global_command_off(GCMD_TE | GCMD_SRTP, GCMD_TE), 0);
    }
}
