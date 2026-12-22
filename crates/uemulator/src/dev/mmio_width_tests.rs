//! What reaches the CPU from a device register, and the register from the CPU, at every access
//! width: only the bits of the access, whichever device decodes the address.

use super::*;
use crate::dev::guestmem::test_mem;
use crate::kv::{KeyValueStore, MemoryKeyValueStore};
use crate::sync::Mutex;

const RAM_BYTES: usize = 0x2000;
const LAPIC_BASE: u64 = 0xfee0_0000;
const LAPIC_SPURIOUS: u64 = LAPIC_BASE + 0xf0;
const LAPIC_LVT_ERROR: u64 = LAPIC_BASE + 0x370;
const LAPIC_TIMER_INITIAL: u64 = LAPIC_BASE + 0x380;
const IOAPIC_SELECT: u64 = ioapic::IOAPIC_DEFAULT_BASE;
const IOAPIC_WINDOW: u64 = ioapic::IOAPIC_DEFAULT_BASE + 0x10;
const HPET_COMPARATOR: u64 = hpet::HPET_BASE + 0x108;
const TPM_CONTROL_CANCEL: u64 = tpm::TPM_CRB_BASE + 0x48;
const FCH_PM_BLOCK: u64 = fch::ACPI_MMIO_BASE + 0x300;
const FCH_WATCHDOG_DECODE: u64 = 1 << 7;
const VGA_WINDOW: u64 = 0xa_0000;
const CFG_COMMAND: u64 = 0x04;
const CFG_REVISION_AND_CLASS: u64 = 0x08;
const CFG_BAR0: u64 = 0x10;
const CFG_BAR5: u64 = 0x24;
const CFG_INTERRUPT_LINE: u64 = 0x3c;
const CONFIG_BYTES: u64 = 0x100;
const CLASS_NVME: u64 = 0x01_08_02;
const COMMAND_MEMORY_SPACE: u64 = 1 << 1;
const BAR_FLAG_BITS: u64 = 0xf;
const FUNCTIONS_ON_BUS_0: u64 = 256;
const DISK_BYTES: usize = 3 << 20;
const SECTOR_BYTES: u64 = 512;
/// The virtio BAR's device configuration region.
const VIRTIO_DEVICE_CONFIG: u64 = 0x2000;
const NVME_MSIX_TABLE: u64 = 0x2000;
/// Set bits above every narrow access the tests make.
const JUNK: u64 = 0xa5a5_a5a5_a5a5_0000;

/// A machine with every device that decodes MMIO; `bus` picks the disk controller.
fn every_device(bus: DiskBus) -> Devices {
    let disk = || Disk::memory(vec![0; DISK_BYTES]);
    let store: Box<dyn KeyValueStore> = Box::new(MemoryKeyValueStore::new());
    let mut dev = Devices::new(
        ConsoleHandle::default(),
        DevConfig {
            disks: vec![disk()],
            cdroms: vec![disk()],
            disk_bus: bus,
            nets: vec![([2, 0, 0, 0, 0, 1], NetHandle::default())],
            nic_model: NicModel::E1000e,
            virtio_consoles: vec![ConsoleHandle::default()],
            iommu: true,
            tpm: Some(tpm::TpmConfig {
                random: RngSource::Seeded(1),
                store: Arc::new(Mutex::new(store)),
            }),
            vga: true,
            usb: true,
            ..Default::default()
        },
    );
    for config in functions(&mut dev) {
        write(&mut dev, config + CFG_COMMAND, 2, COMMAND_MEMORY_SPACE);
    }
    dev
}

/// The config space of every PCI function present.
fn functions(dev: &mut Devices) -> Vec<u64> {
    (0..FUNCTIONS_ON_BUS_0)
        .map(|function| pci::ECAM_BASE + (function << 12))
        .filter(|&config| dev.mmio_read(config, 2) != Some(0xffff))
        .collect()
}

/// Where the PCI functions' registers are.
fn bars(dev: &mut Devices) -> Vec<u64> {
    let mut bars = Vec::new();
    for config in functions(dev) {
        for register in [CFG_BAR0, CFG_BAR5] {
            let bar = read(dev, config + register, 4) & !BAR_FLAG_BITS;
            if bar != 0 && dev.mmio_read(bar, 4).is_some() {
                bars.push(bar);
            }
        }
    }
    bars
}

#[track_caller]
fn write(dev: &mut Devices, address: u64, size: u8, value: u64) {
    let mut ram = vec![0u8; RAM_BYTES];
    assert!(
        dev.mmio_write(address, size, value, &mut test_mem(&mut ram)),
        "nothing decodes {address:#x}"
    );
}

#[track_caller]
fn read(dev: &mut Devices, address: u64, size: u8) -> u64 {
    let value = dev.mmio_read(address, size);
    value.unwrap_or_else(|| panic!("nothing decodes {address:#x}"))
}

#[test]
fn every_device_gives_a_read_only_the_bits_of_its_width() {
    for bus in [DiskBus::Nvme, DiskBus::Virtio, DiskBus::Sata] {
        let mut dev = every_device(bus);
        write(&mut dev, LAPIC_TIMER_INITIAL, 4, 0x7fff_ffff);
        write(&mut dev, IOAPIC_SELECT, 4, 1);
        write(&mut dev, FCH_PM_BLOCK, 1, FCH_WATCHDOG_DECODE);
        let mut windows = vec![
            (LAPIC_BASE, 0x400),
            (IOAPIC_SELECT, 0x40),
            (hpet::HPET_BASE, 0x400),
            (tpm::TPM_CRB_BASE, 0x100),
            (FCH_PM_BLOCK, 0x100),
            (fch::WATCHDOG_BASE, 8),
            (iommu::MMIO_BASE, 0x200),
            (VGA_WINDOW, 0x20),
        ];
        // The virtio regions are 4 KiB apart; in the other BARs these are more registers.
        let bars = bars(&mut dev);
        assert!(bars.len() >= 4, "{bars:x?}");
        for bar in bars {
            windows.extend((0..8).map(|region| (bar + region * 0x1000, 0x100)));
        }
        windows.extend(
            functions(&mut dev)
                .into_iter()
                .map(|config| (config, 0x100)),
        );
        for (base, bytes) in windows {
            for address in base..base + bytes {
                for size in [1u8, 2, 4] {
                    if let Some(value) = dev.mmio_read(address, size) {
                        assert_eq!(value >> (8 * size), 0, "{size} bytes at {address:#x}");
                    }
                }
                if address.is_multiple_of(8)
                    && let (Some(low), Some(high)) =
                        (dev.mmio_read(address, 4), dev.mmio_read(address + 4, 4))
                {
                    assert_eq!(
                        dev.mmio_read(address, 8),
                        Some(low | high << 32),
                        "8 bytes at {address:#x}"
                    );
                }
            }
        }
    }
}

#[test]
fn narrow_local_apic_reads_take_their_bytes_of_the_register() {
    let mut dev = every_device(DiskBus::Virtio);
    write(&mut dev, LAPIC_TIMER_INITIAL, 4, 0x89ab_cdef);
    for (offset, size, expected) in [
        (0, 1, 0xef),
        (1, 1, 0xcd),
        (2, 1, 0xab),
        (3, 1, 0x89),
        (0, 2, 0xcdef),
        (1, 2, 0xabcd),
        (2, 2, 0x89ab),
        (3, 2, 0x89),
        (0, 4, 0x89ab_cdef),
        (0, 8, 0x89ab_cdef),
        (2, 4, 0x89ab),
        (4, 4, 0),
        (8, 8, 0),
        (15, 1, 0),
    ] {
        assert_eq!(
            read(&mut dev, LAPIC_TIMER_INITIAL + offset, size),
            expected,
            "{size} bytes at {offset}"
        );
    }
}

#[test]
fn local_apic_writes_narrower_than_a_dword_or_off_the_register_are_dropped() {
    const ENABLED: u64 = 0x1ff;
    const MASKED: u64 = 0x1_0033;
    let mut dev = every_device(DiskBus::Virtio);
    write(&mut dev, LAPIC_SPURIOUS, 4, ENABLED);
    write(&mut dev, LAPIC_LVT_ERROR, 4, MASKED);
    for (offset, size) in [(0, 1), (0, 2), (1, 1), (2, 2), (4, 4), (1, 4), (8, 8)] {
        write(&mut dev, LAPIC_SPURIOUS + offset, size, 0);
        write(&mut dev, LAPIC_LVT_ERROR + offset, size, 0);
        assert_eq!(read(&mut dev, LAPIC_SPURIOUS, 4), ENABLED);
        assert_eq!(read(&mut dev, LAPIC_LVT_ERROR, 4), MASKED);
    }
    write(&mut dev, LAPIC_LVT_ERROR, 8, 0xdead_beef_0000_0044);
    assert_eq!(read(&mut dev, LAPIC_LVT_ERROR, 4), 0x44);
}

#[test]
fn a_device_sees_only_the_bits_of_a_write() {
    let mut dev = every_device(DiskBus::Virtio);
    write(&mut dev, TPM_CONTROL_CANCEL, 1, JUNK | 1);
    assert_eq!(read(&mut dev, TPM_CONTROL_CANCEL, 4), 1);
    write(&mut dev, IOAPIC_SELECT, 1, JUNK | 0x10);
    write(&mut dev, IOAPIC_WINDOW, 1, JUNK | 0x35);
    assert_eq!(read(&mut dev, IOAPIC_WINDOW, 4), 0x35);
    write(&mut dev, HPET_COMPARATOR, 8, 0);
    write(&mut dev, HPET_COMPARATOR + 2, 2, JUNK | 0x77);
    assert_eq!(read(&mut dev, HPET_COMPARATOR, 8), 0x77_0000);
}

#[test]
fn qword_accesses_reach_both_dwords_of_dword_registers() {
    let mut dev = every_device(DiskBus::Virtio);
    let capacity = Some(DISK_BYTES as u64 / SECTOR_BYTES);
    assert!(
        bars(&mut dev)
            .into_iter()
            .any(|bar| dev.mmio_read(bar + VIRTIO_DEVICE_CONFIG, 8) == capacity),
        "virtio-blk's capacity"
    );

    // An NVMe BAR is a pair of config dwords.
    const MOVED_TO: u64 = 1 << 32 | 0xd800_0000;
    let mut dev = every_device(DiskBus::Nvme);
    let nvme = functions(&mut dev)
        .into_iter()
        .find(|&config| read(&mut dev, config + CFG_REVISION_AND_CLASS, 4) >> 8 == CLASS_NVME)
        .unwrap();
    write(&mut dev, nvme + CFG_BAR0, 8, MOVED_TO);
    assert_eq!(
        read(&mut dev, nvme + CFG_BAR0, 8) & !BAR_FLAG_BITS,
        MOVED_TO
    );
    // Address, then data and vector control, of its first MSI-X entry.
    const ENTRY: [u64; 2] = [0x1_fee0_0000, 0x41];
    for (index, value) in ENTRY.into_iter().enumerate() {
        let at = MOVED_TO + NVME_MSIX_TABLE + 8 * index as u64;
        write(&mut dev, at, 8, value);
        assert_eq!(read(&mut dev, at, 8), value);
    }
}

/// PCI_COMMAND is 16 bits wide and PCI_INTERRUPT_LINE 8, and drivers write them as that.
#[test]
fn a_narrow_ecam_write_changes_only_its_bytes_of_the_dword() {
    const COMMAND_BUS_MASTER: u64 = 1 << 2;
    const LINE: u64 = 0x5a;
    fn dwords(dev: &mut Devices, config: u64) -> Vec<u64> {
        (0..CONFIG_BYTES)
            .step_by(4)
            .map(|register| read(dev, config + register, 4))
            .collect()
    }
    for bus in [DiskBus::Nvme, DiskBus::Virtio, DiskBus::Sata, DiskBus::Ide] {
        let mut dev = every_device(bus);
        let mut by_dwords = every_device(bus);
        let functions = functions(&mut dev);
        let mut with_command = 0;
        for &config in &functions {
            let command = config + CFG_COMMAND;
            if read(&mut dev, command, 2) & COMMAND_MEMORY_SPACE != 0 {
                with_command += 1;
                let status = read(&mut dev, command + 2, 2);
                let pin = read(&mut dev, config + CFG_INTERRUPT_LINE + 1, 1);
                for dev in [&mut dev, &mut by_dwords] {
                    let value = COMMAND_MEMORY_SPACE | COMMAND_BUS_MASTER;
                    write(dev, command, 2, value);
                    assert_eq!(read(dev, command, 4), status << 16 | value);
                    // Without a pin (the IOMMU) there is no line to name.
                    if pin != 0 {
                        write(dev, config + CFG_INTERRUPT_LINE, 1, LINE);
                        assert_eq!(read(dev, config + CFG_INTERRUPT_LINE, 2), pin << 8 | LINE);
                    }
                }
            }
            // Every other register: as if the dword had been written with the rest unchanged.
            for size in [1u8, 2] {
                for register in (0..CONFIG_BYTES).step_by(size as usize) {
                    let dword = config + (register & !3);
                    let lane = 8 * (register & 3);
                    let mask = mmio_size_mask(size) << lane;
                    let old = read(&mut dev, dword, 4);
                    write(&mut dev, config + register, size, (!old & mask) >> lane);
                    write(&mut by_dwords, dword, 4, old & !mask | !old & mask);
                    assert_eq!(
                        dwords(&mut dev, config),
                        dwords(&mut by_dwords, config),
                        "{size} bytes at {:#x} of {config:#x}",
                        register
                    );
                }
            }
        }
        assert!(with_command >= 4, "{with_command} of {functions:x?}");
    }
}
