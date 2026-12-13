use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU32, Ordering};
use core::time::Duration;

use alloc::sync::Arc;
use uefi::fs::FileSystem;
use uefi::prelude::*;
use uefi::proto::loaded_image::LoadedImage;
use uefi::proto::rng::Rng;
use uefi::runtime::{Daylight, ResetType};
use uemulator::{
    DisplayHandle, DisplayMode, EmulatedMachine, ExitReason, InputHandle, JitMode,
    MAX_DISPLAY_SIZE, MIN_DISPLAY_SIZE, MachineConfig, NetHandle,
};

use crate::config::{Accel, CONFIG_FILE, Config, Firmware, Jit};
use crate::console;
use crate::jit_cache::JitCacheFile;
use crate::unix_time::FirmwareTime;

/// The vCPU calls the poll hook every few thousand instructions; the firmware is only asked
/// for input on every this-many of them.
const INPUT_EVERY: u32 = 32;
/// How long the guest being halted waits in the firmware per idle poll.
const IDLE_STALL: Duration = Duration::from_micros(200);
/// The machine's own devices the guest's are connected to, moved along from the poll hook. The
/// library's handles exist only once the machine does, after the poll hook was configured, so
/// this starts empty and is filled in then.
#[derive(Default)]
struct Frontend {
    nic: Option<(crate::net::FirmwareNic, NetHandle)>,
    screen: Option<(crate::screen::FirmwareScreen, DisplayHandle)>,
    /// With a screen, the keyboard types into the guest's virtio keyboard, not its console.
    keyboard: Option<InputHandle>,
}

const MIB_SHIFT: u32 = 20;
/// Any code above 0xFFFF; it only matters for a watchdog that fires, which a zero timeout
/// never does.
const WATCHDOG_CODE: u64 = 0x1_0000;

/// How long an error message stays up before returning to the firmware, so it can be read.
const ERROR_MESSAGE_DELAY: Duration = Duration::from_secs(10);

#[entry]
fn efi_main() -> Status {
    crate::heap::init();
    uefi::helpers::init().expect("uefi helpers");
    // The boot manager arms a five-minute watchdog before starting a boot option (UEFI spec,
    // EFI_BOOT_SERVICES.SetWatchdogTimer), meant for loaders that hang. A guest runs far longer:
    // left armed, it resets the machine under the guest five minutes in.
    let _ = uefi::boot::set_watchdog_timer(0, WATCHDOG_CODE, None);
    match run() {
        Ok(_) => uefi::runtime::reset(ResetType::SHUTDOWN, Status::SUCCESS, None),
        Err(msg) => {
            console::print(&format!("uemulator: {msg}\n"));
            uefi::boot::stall(ERROR_MESSAGE_DELAY);
            Status::ABORTED
        }
    }
}

fn load_options() -> String {
    let Ok(image) = uefi::boot::open_protocol_exclusive::<LoadedImage>(uefi::boot::image_handle())
    else {
        return String::new();
    };
    image
        .load_options_as_cstr16()
        .map(String::from)
        .unwrap_or_default()
}

fn read_file(fs: &mut FileSystem, path: &str) -> Result<Vec<u8>, String> {
    let path = uefi::fs::PathBuf::from(
        uefi::CString16::try_from(path).map_err(|_| format!("bad path {path:?}"))?,
    );
    fs.read(&path)
        .map_err(|e| format!("cannot read {path}: {e}"))
}

impl crate::jit_cache::Volume for FileSystem {
    fn read(&mut self, path: &str) -> Result<Vec<u8>, String> {
        read_file(self, path)
    }

    fn write(&mut self, path: &str, bytes: &[u8]) -> Result<(), String> {
        let path = uefi::fs::PathBuf::from(
            uefi::CString16::try_from(path).map_err(|_| format!("bad path {path:?}"))?,
        );
        // `write` opens the file without truncating it: a shorter image would keep the old
        // tail, which makes the file one the library refuses.
        let _ = self.remove_file(&path);
        uefi::fs::FileSystem::write(self, &path, bytes).map_err(|e| format!("{e}"))
    }
}

fn run() -> Result<ExitReason, String> {
    let mut cfg = Config::default();
    let image = uefi::boot::image_handle();
    let sfs = uefi::boot::get_image_file_system(image)
        .map_err(|e| format!("no filesystem on the boot device: {e}"))?;
    let mut fs = FileSystem::new(sfs);

    if let Ok(bytes) = read_file(&mut fs, CONFIG_FILE) {
        cfg.apply(&String::from_utf8_lossy(&bytes))
            .map_err(|e| format!("{CONFIG_FILE}: {e}"))?;
    }
    // Load options come last so they override the config file.
    cfg.apply(&load_options())
        .map_err(|e| format!("load options: {e}"))?;

    crate::heap::extend(cfg.heap_mib << MIB_SHIFT)?;
    let processors = if cfg.cpus > 1 {
        match crate::mp::Processors::find() {
            Some(found) if found.count() >= cfg.cpus => {
                console::print(&format!(
                    "uemulator: {} vCPUs on processors started through {}\n",
                    cfg.cpus,
                    found.describe()
                ));
                Some(found)
            }
            Some(found) => {
                return Err(format!(
                    "cpus={} needs that many processors besides this one; the firmware has {}",
                    cfg.cpus,
                    found.count()
                ));
            }
            None => {
                console::print(
                    "uemulator: no way to start the other processors: the vCPUs take turns on this one\n",
                );
                None
            }
        }
    } else {
        None
    };

    if cfg.kernel.is_none() && cfg.firmware != Firmware::Uefi {
        return Err("kernel=none boots the disks, which needs firmware=uefi".into());
    }
    let kernel = match &cfg.kernel {
        Some(path) => read_file(&mut fs, path)?,
        None => Vec::new(),
    };
    let initrd = match &cfg.initrd {
        Some(p) if cfg.kernel.is_some() => Some(read_file(&mut fs, p)?),
        _ => None,
    };
    let jit_cache = match cfg.jit {
        Jit::Auto => JitCacheFile::open(&mut fs, &cfg.jit_cache_file, cfg.jit_cache_mib),
        Jit::Off => None,
    };
    drop(fs);

    // Before the disks are listed: the firmware's own driver for a passed-through NVMe drive
    // would list it as one of them.
    let passthrough = {
        let mut domains = crate::passthrough::Domains::default();
        let mut devices = Vec::new();
        for (index, location) in cfg.passthrough.iter().enumerate() {
            let device = crate::passthrough::HostDevice::open(*location, index, &mut domains)?;
            let bridges = device.bridges();
            let behind = if bridges.is_empty() {
                String::new()
            } else {
                format!(" behind {bridges}")
            };
            console::print(&format!(
                "uemulator: passing {}{behind} through\n",
                device.pci_location()
            ));
            devices.push(device);
        }
        devices
    };

    let whole_disks = crate::storage::whole_disks();
    console::print(&crate::storage::describe(&whole_disks));
    let mut disks = Vec::new();
    if !cfg.disks.is_empty() {
        let mut volume = uefi::boot::get_image_file_system(image)
            .map_err(|e| format!("no filesystem on the boot device: {e}"))?;
        let mut root = volume
            .open_volume()
            .map_err(|e| format!("cannot open the boot filesystem: {e}"))?;
        for source in &cfg.disks {
            disks.push(crate::storage::open(source, &whole_disks, &mut root)?);
        }
    }

    let nic = match cfg.net {
        Some(index) => {
            let handle = *crate::net::nics()
                .get(index)
                .ok_or_else(|| format!("no network card snp:{index}"))?;
            Some(crate::net::FirmwareNic::open(handle)?)
        }
        None => None,
    };

    let screen = if cfg.display {
        Some(
            crate::screen::FirmwareScreen::open()
                .ok_or("display=on, but the machine has no display")?,
        )
    } else {
        None
    };

    // The hardware path has no virtio devices, no firmware to boot through, one vCPU and no
    // lockstep check: anything else asked for picks the emulator (or is refused with accel=hv)
    // rather than being dropped without a word.
    #[cfg(target_arch = "x86_64")]
    let needs_emulator = !disks.is_empty()
        || !passthrough.is_empty()
        || nic.is_some()
        || screen.is_some()
        || cfg.firmware == Firmware::Uefi
        || cfg.cpus > 1
        || cfg.verify;
    #[cfg(target_arch = "x86_64")]
    if cfg.accel == Accel::Hardware && needs_emulator {
        return Err("accel=hv has no disks, network, screen, passthrough, firmware=uefi, cpus above 1 or verify=on; use accel=auto or emu".into());
    }
    #[cfg(target_arch = "x86_64")]
    if cfg.accel != Accel::Emulator && !needs_emulator {
        match crate::hv::detect() {
            // The hardware path runs the whole guest itself and returns its exit reason.
            Some(kind) => {
                // The serial command line, not `DEFAULT_CMDLINE`: the hardware path only forwards
                // legacy port I/O to `Platform`, which has no virtio devices and no MMIO exits,
                // so an `hvc0` console would never appear.
                let mut cmdline = String::from(uemulator::DEFAULT_SERIAL_CMDLINE);
                for extra in &cfg.cmdline_extra {
                    cmdline.push(' ');
                    cmdline.push_str(extra);
                }
                return crate::hv::run(
                    kind,
                    &kernel,
                    initrd.as_deref(),
                    cfg.memory_mib,
                    &cmdline,
                    unix_time(),
                );
            }
            None if cfg.accel == Accel::Hardware => {
                return Err(
                    "no usable hardware virtualization (VMX with EPT, or SVM with NPT)".into(),
                );
            }
            None => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    if cfg.accel == Accel::Hardware {
        return Err("hardware virtualization is only available on x86_64".into());
    }

    // The emulator path uses the library's default virtio console (`hvc0`); its device is plain
    // PCI MMIO and DMA, which the no_std build supports like the hosted one.
    let frontend: Arc<spin::Mutex<Frontend>> = Arc::default();
    let polled_frontend = frontend.clone();
    let mut mc = MachineConfig::new()
        .kernel(kernel)
        .memory_mib(cfg.memory_mib)
        .cpus(cfg.cpus)
        .jit(match cfg.jit {
            Jit::Auto => JitMode::Auto,
            Jit::Off => JitMode::Off,
        })
        .code_memory(crate::code_memory::allocate)
        .verify_jit(cfg.verify)
        .poll(move |con, idle| {
            // Idle polls (guest halted) always run; the others are thinned out to `INPUT_EVERY`.
            static TICKS: AtomicU32 = AtomicU32::new(0);
            if idle {
                uefi::boot::stall(IDLE_STALL);
            } else if !TICKS
                .fetch_add(1, Ordering::Relaxed)
                .is_multiple_of(INPUT_EVERY)
            {
                return;
            }
            console::flush();
            let Some(mut frontend) = polled_frontend.try_lock() else {
                return;
            };
            if let Some((nic, guest)) = frontend.nic.as_mut() {
                nic.poll(guest);
            }
            if let Some((screen, display)) = frontend.screen.as_mut() {
                screen.draw(display);
            }
            match &frontend.keyboard {
                Some(keyboard) => {
                    for (scan, character) in console::read_keys() {
                        for (key, pressed) in crate::keymap::events(scan, character) {
                            keyboard.key(key, pressed);
                        }
                    }
                }
                None => {
                    let input = console::read_input();
                    if !input.is_empty() {
                        con.write(&input);
                    }
                }
            }
        });
    let processors = processors.map(|found| Arc::new(spin::Mutex::new(found)));
    if let Some(processors) = &processors {
        // The vCPUs run on the other processors and the firmware may only be called from this
        // one, which runs the devices: a doorbell must leave the disk and network work to it.
        mc = mc
            .thread_spawner(crate::mp::spawner(processors.clone()))
            .host_clock(crate::mp::host_clock())
            .deferred_device_kicks(true);
    }
    if let Some(t) = unix_time() {
        mc = mc.unix_time(t);
    }
    mc = mc.random_seed(random_seed());
    if let Some(i) = initrd {
        mc = mc.initrd(i);
    }
    if cfg.firmware == Firmware::Uefi {
        mc = mc.uefi_firmware(crate::firmware::IMAGE);
    }
    for disk in disks {
        mc = mc.disk(disk);
    }
    if let Some(nic) = &nic {
        mc = mc.net(nic.mac());
    }
    for device in passthrough {
        mc = mc.pci_passthrough(alloc::boxed::Box::new(device));
    }
    if let Some(screen) = &screen {
        let (width, height) = screen.size();
        mc = mc
            .display(DisplayMode::Framebuffer)
            .display_size(
                width.clamp(MIN_DISPLAY_SIZE.0, MAX_DISPLAY_SIZE.0),
                height.clamp(MIN_DISPLAY_SIZE.1, MAX_DISPLAY_SIZE.1),
            )
            .input(true);
    }
    for extra in &cfg.cmdline_extra {
        mc = mc.cmdline_append(extra.as_str());
    }
    if let Some(file) = &jit_cache {
        let (store, max_bytes) = file.store();
        mc = mc.jit_cache(store, max_bytes);
    }

    let mut machine = EmulatedMachine::new(mc).map_err(|e| format!("{e}"))?;
    machine.console().on_output(console::queue);
    {
        let mut frontend = frontend.lock();
        if let (Some(nic), Some(guest)) = (nic, machine.net()) {
            frontend.nic = Some((nic, guest));
        }
        if let (Some(screen), Some(display)) = (screen, machine.display()) {
            frontend.screen = Some((screen, display));
            frontend.keyboard = machine.input();
        }
    }
    machine.start().map_err(|e| format!("{e}"))?;
    let reason = machine.wait();
    console::flush();
    if let Some(processors) = &processors {
        processors.lock().shutdown();
    }
    // The library saved into the store as the run ended; the file is written from here, the
    // processor the firmware takes calls on.
    if let (Some(file), Some(cache)) = (&jit_cache, machine.jit_cache()) {
        let stats = cache.stats();
        console::print(&format!(
            "uemulator: JIT cache: {} blocks loaded{}, {} hits, {} compiled\n",
            stats.loaded,
            if stats.ignored_file {
                " (the file was not usable)"
            } else {
                ""
            },
            stats.hits,
            stats.misses
        ));
        let written = uefi::boot::get_image_file_system(image)
            .map_err(|e| format!("{e}"))
            .and_then(|sfs| file.write_back(&mut FileSystem::new(sfs)));
        if let Err(error) = written {
            console::print(&format!(
                "uemulator: the JIT cache was not saved to {}: {error}\n",
                cfg.jit_cache_file
            ));
        }
    }
    Ok(reason)
}

/// Seed for the guest's rdrand and the emulated firmware's EFI_RNG_PROTOCOL, which is all the
/// entropy the guest's KASLR gets: the library's clock is virtual under UEFI, so with its default
/// seed every boot would pick the same kernel base. Comes from the platform's EFI_RNG_PROTOCOL;
/// a firmware without one gets the time of day and the cycle counter, which at least differ
/// from boot to boot.
fn random_seed() -> u64 {
    let from_platform = || {
        let handle = uefi::boot::get_handle_for_protocol::<Rng>().ok()?;
        let mut rng = uefi::boot::open_protocol_exclusive::<Rng>(handle).ok()?;
        let mut bytes = [0u8; 8];
        rng.get_rng(None, &mut bytes).ok()?;
        Some(u64::from_le_bytes(bytes))
    };
    from_platform().unwrap_or_else(|| {
        let nanoseconds = uefi::runtime::get_time().map_or(0, |time| time.nanosecond() as u64);
        unix_time().unwrap_or(0) ^ nanoseconds.rotate_left(32) ^ cycle_counter()
    })
}

#[cfg(target_arch = "x86_64")]
fn cycle_counter() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

#[cfg(target_arch = "aarch64")]
fn cycle_counter() -> u64 {
    let count: u64;
    unsafe {
        core::arch::asm!(
            "mrs {}, cntvct_el0",
            out(reg) count,
            options(nomem, nostack, preserves_flags)
        )
    };
    count
}

/// The firmware's real-time clock as seconds since the Unix epoch, with its time zone and daylight
/// saving fields applied.
fn unix_time() -> Option<u64> {
    let time = uefi::runtime::get_time().ok()?;
    FirmwareTime {
        year: time.year(),
        month: time.month(),
        day: time.day(),
        hour: time.hour(),
        minute: time.minute(),
        second: time.second(),
        time_zone: time.time_zone(),
        in_daylight: time.daylight().contains(Daylight::IN_DAYLIGHT),
    }
    .unix_seconds()
}
