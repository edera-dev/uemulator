use std::io::{IsTerminal, Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use uemulator::{
    BlockBackend, ConsoleKind, Disk, DisplayMode, EmulatedMachine, ExitReason, FileSnapshotSink,
    FileSnapshotSource, GdbStub, JitMode, MachineConfig, NetHandle, NetOffloads, SmpMode,
    StopHandle,
};

use crate::args::{
    ConsoleArg, DEFAULT_VIEWER_ADDRESS, DisplayArg, HostMmuArg, NetLink, NetModel, RuntimeArgs,
    Settings, SmpArg,
};
use crate::checkpoints::{self, MachineFiles};
use crate::console_writer::ConsoleWriter;
use crate::frontend::web::WebViewer;
use crate::frontend::{Frontend, Screen};
use crate::gpu::GpuHost;
use crate::input::TerminalInput;
use crate::netgw;
use crate::term::{stty, term_size};

/// QEMU's conventional default NIC MAC (52:54:00 is its locally administered prefix).
pub(crate) const GUEST_MAC: [u8; 6] = [0x52, 0x54, 0x00, 0x12, 0x34, 0x56];
pub(crate) const DEFAULT_MEMORY_MIB: usize = 2048;
/// Ctrl-] (GS). Raw mode passes Ctrl-C and friends to the guest, so this is the host's escape.
const ESCAPE_BYTE: u8 = 0x1d;
/// Polled rather than signal driven (SIGWINCH has no portable path here).
const TERM_SIZE_POLL_INTERVAL: Duration = Duration::from_millis(200);
const UDP_MAX_DATAGRAM: usize = 65536;
/// One thread both receives from the socket and drains guest frames, so a blocking recv must
/// time out quickly to keep guest-to-host frames flowing.
const UDP_RECV_TIMEOUT: Duration = Duration::from_millis(2);
const GATEWAY_RECV_TIMEOUT: Duration = Duration::from_millis(5);
const GDB_READ_CHUNK: usize = 4096;
const GDB_WRITE_TIMEOUT: Duration = Duration::from_secs(5);

/// Splits `--network-link-udp LOCAL,REMOTE` at the first comma.
fn parse_udp_spec(spec: &str) -> Result<(&str, &str), String> {
    spec.split_once(',')
        .ok_or_else(|| "--network-link-udp takes LOCAL,REMOTE".to_string())
}

fn open_udp_socket(spec: &str) -> Result<std::net::UdpSocket, String> {
    let (local, remote) = parse_udp_spec(spec)?;
    let sock = std::net::UdpSocket::bind(local).map_err(|e| format!("bind {local}: {e}"))?;
    sock.connect(remote)
        .map_err(|e| format!("connect {remote}: {e}"))?;
    sock.set_read_timeout(Some(UDP_RECV_TIMEOUT))
        .map_err(|e| e.to_string())?;
    Ok(sock)
}

/// The consoles to configure: a machine that chose none gets the virtio console, like the library.
fn console_list(settings: &Settings) -> Vec<ConsoleArg> {
    match settings.consoles.is_empty() {
        true => vec![ConsoleArg::Virtio],
        false => settings.consoles.clone(),
    }
}

/// Always set on the config, never skipped for the "default": the library's own default is
/// virtio, so leaving `--console serial` unapplied would silently give hvc0.
fn console_kind(arg: ConsoleArg) -> ConsoleKind {
    match arg {
        ConsoleArg::Serial => ConsoleKind::Serial,
        ConsoleArg::Virtio => ConsoleKind::Virtio,
    }
}

/// The MAC of the `index`-th NIC: `GUEST_MAC` with the last byte counted up, so every NIC is
/// distinct (the library caps a machine at 31 virtio devices, so the byte never wraps).
fn guest_mac(index: usize) -> [u8; 6] {
    let mut mac = GUEST_MAC;
    mac[5] = mac[5].wrapping_add(index as u8);
    mac
}

/// Raw mode passes Ctrl-C and friends to the guest, so a chunk holding the escape byte is the
/// host asking to stop. The whole chunk is dropped, not forwarded.
fn contains_escape(chunk: &[u8]) -> bool {
    chunk.contains(&ESCAPE_BYTE)
}

/// The key that, after Ctrl-], takes a checkpoint.
const CHECKPOINT_KEY: u8 = b'c';

/// What Ctrl-] means for a machine that takes checkpoints: the next key decides.
#[derive(Debug, PartialEq, Eq)]
enum Escape {
    /// Forward these bytes to the guest.
    Forward(Vec<u8>),
    Checkpoint,
    Stop,
}

/// Splits a chunk of terminal input for a machine that takes checkpoints. `pending` carries a
/// Ctrl-] that ended the previous chunk. Bytes after a decision are dropped, as a chunk with
/// Ctrl-] always was.
fn read_escape(chunk: &[u8], pending: &mut bool) -> Vec<Escape> {
    let mut out = Vec::new();
    let mut rest = chunk;
    if *pending {
        let Some((&key, _)) = rest.split_first() else {
            return out;
        };
        *pending = false;
        out.push(if key == CHECKPOINT_KEY {
            Escape::Checkpoint
        } else {
            Escape::Stop
        });
        return out;
    }
    if let Some(at) = rest.iter().position(|&byte| byte == ESCAPE_BYTE) {
        if at > 0 {
            out.push(Escape::Forward(rest[..at].to_vec()));
        }
        rest = &rest[at + 1..];
        match rest.first() {
            None => *pending = true,
            Some(&CHECKPOINT_KEY) => out.push(Escape::Checkpoint),
            Some(_) => out.push(Escape::Stop),
        }
    } else if !rest.is_empty() {
        out.push(Escape::Forward(rest.to_vec()));
    }
    out
}

/// The writable disks of `settings` and the nvram: what a checkpoint copies beside itself.
pub(crate) fn machine_files(settings: &Settings, nvram: Option<&std::path::Path>) -> MachineFiles {
    let disks: Vec<std::path::PathBuf> = settings
        .disks
        .iter()
        .filter(|disk| !disk.read_only)
        .map(|disk| disk.path.clone())
        .collect();
    MachineFiles::new(&disks, nvram)
}

/// Where this run's checkpoints go: `--checkpoint-dir`, else beside the checkpoint it resumed.
fn checkpoint_directory(runtime: &RuntimeArgs) -> Option<std::path::PathBuf> {
    runtime.checkpoint_dir.clone().or_else(|| {
        let resumed = runtime.resume_from.as_deref()?;
        checkpoints::is_checkpoint(resumed).then(|| {
            resumed
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .to_path_buf()
        })
    })
}

/// Puts the terminal behind `stty` into raw mode. Returns the settings to hand back to `stty` on
/// exit, or `None` if raw mode was not entered (no `stty`, not a terminal, not unix). Without the
/// saved settings the terminal could not be restored, so raw mode is not attempted then.
fn enter_raw_mode(stty: impl Fn(&[&str]) -> Option<String>) -> Option<String> {
    let saved = stty(&["-g"])?;
    if stty(&["raw", "-echo"]).is_none() {
        stty(&[&saved]);
        return None;
    }
    Some(saved)
}

/// What each link handles in the guest's place, which decides the offloads its NIC offers.
/// usernet terminates TCP and never checks a checksum, so it takes the guest's 64 KiB segments
/// and sends large ones back. A UDP link's far end is another machine expecting real Ethernet,
/// and the loop gateway reads frames itself: both get MTU-sized checksummed frames.
fn offloads_for(link: &NetLink) -> NetOffloads {
    match link {
        NetLink::User => NetOffloads {
            takes_guest_segments: true,
            sends_large_segments: true,
        },
        NetLink::Udp(_) | NetLink::Loop => NetOffloads::default(),
    }
}

fn spawn_udp(net: NetHandle, spec: &str) -> Result<(), String> {
    let sock = open_udp_socket(spec)?;
    std::thread::spawn(move || {
        let mut buf = vec![0u8; UDP_MAX_DATAGRAM];
        loop {
            if let Ok(n) = sock.recv(&mut buf) {
                net.send_frame(&buf[..n]);
            }
            while let Some(frame) = net.try_recv_frame() {
                let _ = sock.send(&frame);
            }
        }
    });
    Ok(())
}

fn spawn_gateway(net: NetHandle) {
    std::thread::spawn(move || {
        loop {
            if let Some(frame) = net.recv_frame(GATEWAY_RECV_TIMEOUT)
                && let Some(reply) = netgw::handle(&frame)
            {
                net.send_frame(&reply);
            }
        }
    });
}

/// What a machine's configuration is made for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Purpose {
    Run,
    /// `go_back`'s check that the checkpoint loads into this machine, before its disks and nvram
    /// are put back. The live ones are not opened: they may be unreadable, which is a reason to
    /// go back, and the check must not write them.
    CheckResume,
}

/// Stands in for a disk under `Purpose::CheckResume`: loading a snapshot does not look at one.
struct NoDisk {
    read_only: bool,
}

impl BlockBackend for NoDisk {
    fn len(&self) -> u64 {
        /// Any size a disk can have.
        const NOMINAL_BYTES: u64 = 1 << 20;
        NOMINAL_BYTES
    }
    fn read_at(&mut self, _: u64, _: &mut [u8]) -> std::io::Result<()> {
        Err(std::io::ErrorKind::UnexpectedEof.into())
    }
    fn write_at(&mut self, _: u64, _: &[u8]) -> std::io::Result<()> {
        Err(std::io::ErrorKind::UnexpectedEof.into())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
    fn read_only(&self) -> bool {
        self.read_only
    }
}

/// Resuming a checkpoint, puts its disks and nvram back over the machine's, once the library has
/// read the whole snapshot into the machine `check` configures. That is the resume's own loading
/// code: a checkpoint of another build, another machine or a damaged one is only found out
/// there, and by then the current disks must still be the current ones. Returns why it was
/// refused, with nothing replaced; `None` to go on.
fn go_back(
    runtime: &RuntimeArgs,
    files: &MachineFiles,
    check: impl FnOnce() -> Result<MachineConfig, String>,
) -> Result<Option<ExitReason>, String> {
    let Some(checkpoint) = runtime
        .resume_from
        .as_deref()
        .filter(|path| checkpoints::is_checkpoint(path))
    else {
        return Ok(None);
    };
    files.check_copies(checkpoint)?;
    files.refuse_in_use()?;
    let machine = EmulatedMachine::new(check()?).map_err(|e| e.to_string())?;
    match machine.check_resume() {
        ExitReason::Stopped => files.restore_from(checkpoint).map(|()| None),
        refused => {
            eprintln!(
                "{}\nthe machine's disks and variables were left as they are",
                exit_message(&refused)
            );
            Ok(Some(refused))
        }
    }
}

/// Goes back to a checkpoint if one is resumed, then runs the machine `configure` makes.
fn run_configured(
    settings: &Settings,
    runtime: &RuntimeArgs,
    nvram: Option<&std::path::Path>,
    mut configure: impl FnMut(Purpose) -> Result<MachineConfig, String>,
) -> Result<ExitReason, String> {
    let tty = std::io::stdin().is_terminal();
    let files = machine_files(settings, nvram);
    if let Some(refused) = go_back(runtime, &files, || configure(Purpose::CheckResume))? {
        return Ok(refused);
    }
    run_config(configure(Purpose::Run)?, settings, runtime, tty, &files)
}

/// The kernel or initramfs for a configuration: the run takes it, a check before that copies it.
fn image_for(purpose: Purpose, image: &mut Vec<u8>) -> Vec<u8> {
    match purpose {
        Purpose::Run => std::mem::take(image),
        Purpose::CheckResume => image.clone(),
    }
}

/// The combinations of run options that are refused. Checked before a checkpoint's disks are
/// copied back: a resume that is refused must leave the disks as they are.
pub(crate) fn refuse_runtime_conflicts(runtime: &RuntimeArgs) -> Result<(), String> {
    if runtime.checkpoint_every.is_some() && checkpoint_directory(runtime).is_none() {
        return Err("--checkpoint-every needs --checkpoint-dir".into());
    }
    if runtime.checkpoint_every == Some(0) {
        return Err("--checkpoint-every needs at least 1 second".into());
    }
    if runtime.verify && checkpoint_directory(runtime).is_some() {
        return Err("checkpoints cannot be combined with --verify (its twin is not saved)".into());
    }
    if runtime
        .suspend_to
        .as_deref()
        .is_some_and(checkpoints::is_checkpoint)
    {
        return Err(format!(
            "--suspend-to: a .{} file is resumed as a checkpoint; use another name",
            checkpoints::EXTENSION
        ));
    }
    Ok(())
}

fn build_config(
    kernel: Vec<u8>,
    initramfs: Option<Vec<u8>>,
    settings: &Settings,
    runtime: &RuntimeArgs,
    purpose: Purpose,
) -> Result<MachineConfig, String> {
    let mut cfg = MachineConfig::new()
        .kernel(kernel)
        .debug(runtime.debug)
        .verify_jit(runtime.verify)
        .check_dirty_tracking(runtime.check_dirty_tracking);
    if let Some(path) = &runtime.suspend_to {
        cfg = cfg.suspend_to(FileSnapshotSink::new(path));
    }
    refuse_runtime_conflicts(runtime)?;
    match &runtime.resume_from {
        Some(path) if checkpoints::is_checkpoint(path) => {
            cfg = cfg.resume_from_chain(checkpoints::sources(path)?);
        }
        Some(path) => {
            cfg = cfg.resume_from(FileSnapshotSource::open(path).map_err(|e| e.to_string())?);
        }
        None => {}
    }
    if runtime.gdb.is_some() {
        cfg = cfg.gdb_stub(runtime.gdb_wait);
    }
    if runtime.debug {
        cfg = cfg.log(|line| eprintln!("{line}"));
    }
    if let Some(initramfs) = initramfs {
        cfg = cfg.initrd(initramfs);
    }
    cfg = cfg.memory_mib(settings.memory.unwrap_or(DEFAULT_MEMORY_MIB));
    if let Some(cmdline) = &settings.cmdline {
        cfg = cfg.cmdline(cmdline.clone());
    }
    if let Some(extra) = &settings.append {
        cfg = cfg.cmdline_append(extra.clone());
    }
    for disk in &settings.disks {
        if purpose == Purpose::CheckResume {
            cfg = cfg.disk(Disk::from_backend(NoDisk {
                read_only: disk.read_only,
            }));
            continue;
        }
        let path = disk.path.display();
        let location = crate::images::Location::File(disk.path.clone());
        let backend = crate::images::open_disk(&location, disk.read_only)
            .map_err(|e| format!("open disk {path}: {e}"))?;
        cfg = cfg.disk(Disk::from_backend(backend));
    }
    for path in &settings.cdroms {
        let iso = Disk::open(path, true)
            .map_err(|e| format!("open CD-ROM image {}: {e}", path.display()))?;
        cfg = cfg.cdrom(iso);
    }
    for index in 0..settings.networks.len() {
        cfg = cfg.net(guest_mac(index));
    }
    // The library gives every NIC one model.
    if let Some(first) = settings.networks.first() {
        if settings.networks.iter().any(|nic| nic.model != first.model) {
            return Err("a machine's NICs must all be the same model (--network)".into());
        }
        cfg = cfg.nic_model(match first.model {
            NetModel::Virtio => uemulator::NicModel::Virtio,
            NetModel::E1000e => uemulator::NicModel::E1000e,
        });
    }
    for console in console_list(settings) {
        cfg = cfg.console(console_kind(console));
    }
    let display = settings.display.unwrap_or_default();
    if settings.gpu {
        refuse_gpu_conflicts(display, runtime)?;
    }
    if display.has_screen() {
        cfg = cfg
            .display(DisplayMode::Framebuffer)
            .console_on_screen(display == DisplayArg::Framebuffer);
    }
    if let Some(input) = settings.input {
        cfg = cfg.input(input);
    }
    if let Some(t) = runtime.time {
        cfg = cfg.unix_time(t);
    }
    cfg = cfg.random_seed(host_random_seed());
    cfg = cfg.rng(!settings.disable_rng);
    if settings.disable_jit {
        cfg = cfg.jit(JitMode::Off);
    }
    cfg = cfg.host_mmu(settings.host_mmu.unwrap_or_default().library());
    if purpose == Purpose::Run
        && let Some((path, bytes)) = jit_cache(settings, runtime)
    {
        cfg = cfg.jit_cache(uemulator::FileJitCacheStore::new(path), bytes);
    }
    cfg = cfg
        .reboot(!settings.no_reboot)
        .iommu(settings.iommu)
        .acpi(settings.acpi.unwrap_or(true))
        .i8042(settings.i8042.unwrap_or(false))
        .usb(settings.usb.unwrap_or(false))
        .disk_bus(settings.disk_bus.unwrap_or_default().library())
        .vga(settings.vga.unwrap_or(false))
        .tpm(settings.tpm)
        .secure_boot(settings.secure_boot);
    if let Some(cpus) = settings.cpus {
        cfg = cfg.cpus(cpus);
    }
    if let Some(smt) = settings.smt {
        cfg = cfg.smt(smt);
    }
    if let Some(smp) = settings.smp {
        cfg = cfg.smp(match smp {
            SmpArg::Auto => SmpMode::Auto,
            SmpArg::Timeshare => SmpMode::Timeshare,
            SmpArg::Threads => SmpMode::Threads,
        });
    }
    Ok(cfg)
}

/// What `--gpu` cannot run with. Checked before the GL context is made, so a refused run says
/// why instead of starting a render thread first.
pub(crate) fn refuse_gpu_conflicts(
    display: DisplayArg,
    runtime: &RuntimeArgs,
) -> Result<(), String> {
    if !display.has_screen() {
        return Err("--gpu needs a screen: add --display framebuffer or --display both".into());
    }
    if runtime.verify {
        return Err("--gpu cannot run with --verify (its twin would need a renderer too)".into());
    }
    // The device's 3D resources live in the renderer's GL context, which no snapshot holds: a
    // resumed guest would find its textures and contexts gone under it.
    if runtime.suspend_to.is_some()
        || runtime.resume_from.is_some()
        || checkpoint_directory(runtime).is_some()
    {
        return Err(
            "--gpu cannot be combined with --suspend-to, --resume-from or checkpoints: the \
             host GPU's textures are not part of a snapshot"
                .into(),
        );
    }
    Ok(())
}

const BYTES_PER_MIB: usize = 1 << 20;

/// Where this run keeps its persistent JIT cache and how big it may grow, if it has one: the
/// `--jit-cache` file, else the named machine's; none with the JIT, the persistence or the size
/// turned off.
pub(crate) fn jit_cache(
    settings: &Settings,
    runtime: &RuntimeArgs,
) -> Option<(std::path::PathBuf, usize)> {
    let path = runtime
        .jit_cache
        .clone()
        .or_else(|| settings.jit_cache_file.clone())?;
    let mib = settings
        .jit_cache_size
        .unwrap_or(uemulator::DEFAULT_JIT_CACHE_MIB);
    // Saturating: a size past what the host can count means no limit, not a small or empty cache.
    (!settings.disable_jit && !settings.disable_jit_persist && mib > 0)
        .then_some((path, mib.saturating_mul(BYTES_PER_MIB)))
}

/// The line printed when the machine ends: a guest power-off and a guest reset (only seen with
/// `--no-reboot`) read differently from a host stop or a failure.
pub(crate) fn exit_message(reason: &ExitReason) -> String {
    match reason {
        ExitReason::Shutdown => "machine powered off".to_string(),
        ExitReason::Reset => "machine reset".to_string(),
        ExitReason::Stopped => "machine stopped".to_string(),
        ExitReason::Suspended => "machine suspended".to_string(),
        ExitReason::SuspendFailed(message) => format!("suspend failed: {message}"),
        ExitReason::ResumeFailed(message) => format!("resume failed: {message}"),
        ExitReason::TripleFault => "machine failed: guest triple fault".to_string(),
        ExitReason::Internal(message) => format!("machine failed: {message}"),
    }
}

/// Runs the machine to its end and reports why it ended. `Err` is a setup failure; the machine's
/// own failures come back as an `ExitReason` for `main` to map to a status.
pub fn run(
    mut kernel: Vec<u8>,
    mut initramfs: Option<Vec<u8>>,
    settings: &Settings,
    runtime: &RuntimeArgs,
) -> Result<ExitReason, String> {
    refuse_secure_boot_without_uefi(settings)?;
    run_configured(settings, runtime, None, |purpose| {
        let kernel = image_for(purpose, &mut kernel);
        let initramfs = initramfs.as_mut().map(|image| image_for(purpose, image));
        build_config(kernel, initramfs, settings, runtime, purpose)
    })
}

/// Secure Boot is the UEFI firmware's: the direct boot and the BIOS check nothing.
fn refuse_secure_boot_without_uefi(settings: &Settings) -> Result<(), String> {
    if settings.secure_boot {
        return Err("--secure-boot needs the UEFI firmware (--firmware uefi)".into());
    }
    Ok(())
}

/// Like `run`, for the machine's first disk booted through the library's BIOS: the disk's own boot
/// loader loads the system, so there is no kernel, initramfs or command line here.
pub fn run_disk(settings: &Settings, runtime: &RuntimeArgs) -> Result<ExitReason, String> {
    refuse_secure_boot_without_uefi(settings)?;
    run_configured(settings, runtime, None, |purpose| {
        Ok(build_config(Vec::new(), None, settings, runtime, purpose)?.boot_disk(true))
    })
}

/// Like `run`, for a firmware image started in real mode at the reset vector.
pub fn run_firmware(
    mut image: Vec<u8>,
    settings: &Settings,
    runtime: &RuntimeArgs,
) -> Result<ExitReason, String> {
    refuse_secure_boot_without_uefi(settings)?;
    run_configured(settings, runtime, None, |purpose| {
        let image = image_for(purpose, &mut image);
        Ok(build_config(Vec::new(), None, settings, runtime, purpose)?.firmware(image))
    })
}

/// A hypervisor for `run_uefi`, as read from disk (gzipped or not).
pub struct Hypervisor {
    pub image: Vec<u8>,
    /// `None` is the library's default (Xen's console on the 16550).
    pub cmdline: Option<String>,
}

/// Xen keeps the 16550 and passes dom0's console (`hvc0`) through it, while a virtio console is a
/// second `hvc` in dom0 that nothing writes to. So under a hypervisor the terminal has to be on a
/// serial console, first in the list, whatever the command line or the saved machine says.
fn serial_console_first(settings: &mut Settings) {
    settings
        .consoles
        .retain(|console| *console != ConsoleArg::Serial);
    settings.consoles.insert(0, ConsoleArg::Serial);
}

/// Like `run`, through the built-in UEFI firmware. An empty `kernel` boots the machine's disks;
/// otherwise the firmware boots that kernel (an EFI-stub bzImage, or any bzImage as the dom0 of
/// `hypervisor`) with `initramfs`. `nvram` keeps the firmware's variables in a file;
/// `boot_entry` (loader path, load options) is written into it first so that a boot goes where
/// the caller asked.
pub fn run_uefi(
    mut kernel: Vec<u8>,
    mut initramfs: Option<Vec<u8>>,
    mut hypervisor: Option<Hypervisor>,
    settings: &Settings,
    runtime: &RuntimeArgs,
    nvram: Option<&std::path::Path>,
    nvram_setup: &crate::firmware::NvramSetup,
) -> Result<ExitReason, String> {
    let mut settings = settings.clone();
    if hypervisor.is_some() {
        serial_console_first(&mut settings);
    }
    let settings = &settings;
    run_configured(settings, runtime, nvram, |purpose| {
        let kernel = image_for(purpose, &mut kernel);
        let initramfs = initramfs.as_mut().map(|image| image_for(purpose, image));
        let mut cfg = build_config(kernel, initramfs, settings, runtime, purpose)?;
        if let Some(hypervisor) = &mut hypervisor {
            cfg = cfg.hypervisor(image_for(purpose, &mut hypervisor.image));
            if let Some(cmdline) = &hypervisor.cmdline {
                cfg = cfg.hypervisor_cmdline(cmdline.clone());
            }
        }
        with_uefi_firmware(cfg, nvram, nvram_setup, purpose)
    })
}

/// Adds the built-in UEFI firmware and the store its variables and the TPM's state live in.
fn with_uefi_firmware(
    cfg: MachineConfig,
    nvram: Option<&std::path::Path>,
    nvram_setup: &crate::firmware::NvramSetup,
    purpose: Purpose,
) -> Result<MachineConfig, String> {
    let mut cfg = cfg.uefi_firmware(crate::firmware::IMAGE);
    match nvram {
        // The machine has a store; what is in it is not part of a snapshot.
        Some(_) if purpose == Purpose::CheckResume => {
            cfg = cfg.key_value_store(uemulator::MemoryKeyValueStore::new());
        }
        Some(path) => {
            let mut store = uemulator::FileKeyValueStore::open(path).map_err(|e| e.to_string())?;
            nvram_setup.apply(&mut store).map_err(|e| e.to_string())?;
            cfg = cfg.key_value_store(store);
        }
        None if nvram_setup.boot_menu || nvram_setup.boot_timeout.is_some() => {
            return Err("--boot-menu and --boot-timeout need --nvram".into());
        }
        // Keys for this run only: the TPM's state lands in the same store and goes with it.
        None if nvram_setup.secure_boot.is_some() => {
            let mut store = uemulator::MemoryKeyValueStore::new();
            nvram_setup.apply(&mut store).map_err(|e| e.to_string())?;
            cfg = cfg.key_value_store(store);
        }
        None => {}
    }
    Ok(cfg)
}

/// Where the viewer was asked to listen: `--viewer-address`, or `--viewer-host` and
/// `--viewer-port` over the default address's parts. `None` when none was given.
fn viewer_address(runtime: &RuntimeArgs) -> Option<String> {
    if let Some(address) = &runtime.viewer_address {
        return Some(address.clone());
    }
    if runtime.viewer_host.is_none() && runtime.viewer_port.is_none() {
        return None;
    }
    let (default_host, default_port) = DEFAULT_VIEWER_ADDRESS.rsplit_once(':').unwrap();
    let host = runtime.viewer_host.as_deref().unwrap_or(default_host);
    // An IPv6 literal needs its brackets to be followed by a port.
    let host = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    let port = runtime
        .viewer_port
        .map_or(default_port.to_string(), |port| port.to_string());
    Some(format!("{host}:{port}"))
}

/// The viewer for a machine with a screen or input: where the viewer options say, or the
/// default address, or any free loopback port when something else holds the default one.
fn bind_viewer(runtime: &RuntimeArgs) -> Result<WebViewer, String> {
    let names = &runtime.viewer_allow_host;
    match viewer_address(runtime) {
        Some(address) => WebViewer::bind(&address, names),
        None => WebViewer::bind(DEFAULT_VIEWER_ADDRESS, names)
            .or_else(|_| WebViewer::bind("127.0.0.1:0", names)),
    }
}

/// What to say when `--host-mmu on` was asked for (or saved) and the machine runs without it.
/// `auto` promises nothing, so there it is only in `--debug`'s log.
fn host_mmu_warning(mode: HostMmuArg, unavailable: Option<String>) -> Option<String> {
    let reason = unavailable.filter(|_| mode == HostMmuArg::On)?;
    Some(format!(
        "warning: --host-mmu on has no effect, the machine runs as with off: {reason}"
    ))
}

fn run_config(
    cfg: MachineConfig,
    settings: &Settings,
    runtime: &RuntimeArgs,
    tty: bool,
    files: &MachineFiles,
) -> Result<ExitReason, String> {
    // Before the machine: the guest's driver reads the capsets, made from the host's GL limits,
    // when it probes the GPU.
    let mut gpu = None;
    let cfg = if settings.gpu {
        match GpuHost::start() {
            Ok(host) => {
                eprintln!("gpu: {}", host.description);
                let cfg = cfg.gpu(host.link());
                gpu = Some(host);
                cfg
            }
            Err(message) => {
                eprintln!("gpu: {message}; the screen stays 2D");
                cfg
            }
        }
    } else {
        cfg
    };
    let mut machine = EmulatedMachine::new(cfg).map_err(|e| e.to_string())?;
    let host_mmu = settings.host_mmu.unwrap_or_default();
    if let Some(warning) = host_mmu_warning(host_mmu, machine.host_mmu_unavailable()) {
        // Before raw mode, so a plain newline ends the line.
        eprintln!("{warning}");
    }
    if let (Some(host), Some(display)) = (&mut gpu, machine.display()) {
        host.present_to(display);
    }
    let screen = Screen {
        display: machine.display(),
        input: machine.input(),
    };
    if screen.display.is_some() || screen.input.is_some() {
        let viewer: Box<dyn Frontend> = Box::new(bind_viewer(runtime)?);
        // Before raw mode, so a plain newline ends the line.
        eprintln!("{}", viewer.start(screen)?);
    }
    if let (Some(address), Some(stub)) = (&runtime.gdb, machine.gdb_stub()) {
        // Before raw mode, so a plain newline ends the line.
        eprintln!("{}", serve_gdb(stub, address)?);
    }
    let console = machine.console();
    if machine.consoles().len() > 1 {
        eprintln!(
            "note: the terminal is attached to the first console; the other {} have no host side",
            machine.consoles().len() - 1
        );
    }
    // `build_config` made one NIC per entry, in this order.
    for (net, nic) in machine.nets().into_iter().zip(&settings.networks) {
        if let Some(link) = &nic.link {
            // Before `start`: the guest's driver reads the features once it probes the NIC.
            net.set_offloads(offloads_for(link));
        }
        match &nic.link {
            Some(NetLink::Udp(spec)) => spawn_udp(net, spec)?,
            Some(NetLink::Loop) => spawn_gateway(net),
            Some(NetLink::User) => crate::usernet::spawn(net),
            None => {}
        }
    }
    if let Some((cols, rows)) = term_size() {
        console.resize(cols, rows);
    }
    let sizer = console.clone();
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(TERM_SIZE_POLL_INTERVAL);
            if let Some((cols, rows)) = term_size() {
                sizer.resize(cols, rows);
            }
        }
    });
    let marker_watch = runtime.marker_watch.clone();
    let console_writer = ConsoleWriter::new(std::io::stdout()).map_err(|e| e.to_string())?;
    let write_output = console_writer.sink();
    console.on_output(move |b| {
        if let Some(watch) = &marker_watch {
            watch.feed(b);
        }
        write_output(b);
    });
    // `stty -g` output is the exact setting string to hand back to `stty` on exit.
    let saved_tty = if tty { enter_raw_mode(stty) } else { None };
    let input = console.clone();
    let stopper = machine.stop_handle();
    // Ctrl-] and --timeout end the run; with --suspend-to they suspend it.
    let suspending = runtime.suspend_to.is_some();
    let end = move |handle: &StopHandle| {
        if suspending {
            handle.suspend();
        } else {
            handle.stop();
        }
    };
    let checkpoint_dir = checkpoint_directory(runtime);
    let checkpoint = checkpoint_dir.clone().map(|directory| {
        let files = files.clone();
        move |handle: &StopHandle| checkpoints::take(handle, &directory, &files)
    });
    // Set once the machine has ended, so that the next machine of this process (a bootstrap's
    // installed system) gets the terminal.
    let ended = Arc::new(AtomicBool::new(false));
    let mut pending = false;
    TerminalInput::stdin().attach(ended.clone(), move |chunk| {
        let Some(checkpoint) = &checkpoint else {
            if contains_escape(chunk) {
                end(&stopper);
                return false;
            }
            input.write(chunk);
            return true;
        };
        for action in read_escape(chunk, &mut pending) {
            match action {
                Escape::Forward(bytes) => input.write(&bytes),
                Escape::Checkpoint => checkpoint(&stopper),
                Escape::Stop => {
                    end(&stopper);
                    return false;
                }
            }
        }
        if pending {
            eprint!("\r\n[c: checkpoint, any other key: stop]\r\n");
        }
        true
    });
    if let (Some(secs), Some(directory)) = (runtime.checkpoint_every, checkpoint_dir) {
        let handle = machine.stop_handle();
        let files = files.clone();
        let ended = ended.clone();
        std::thread::spawn(move || {
            every_until_ended(Duration::from_secs(secs), &ended, || {
                checkpoints::take(&handle, &directory, &files)
            })
        });
    }
    if let Some(secs) = runtime.timeout {
        let stop = machine.stop_handle();
        let ended = ended.clone();
        std::thread::spawn(move || {
            after_unless_ended(Duration::from_secs(secs), &ended, || end(&stop))
        });
    }

    let started = machine.start().map_err(|e| e.to_string());
    let reason = started.map(|()| machine.wait());
    ended.store(true, Ordering::Release);
    // The guest's last words come before anything said about its end.
    drop(console_writer);
    // Restore before `reason?` so a failed start does not leave the terminal raw.
    if let Some(saved) = saved_tty {
        stty(&[&saved]);
    }
    let reason = reason?;
    // Clean exits (power-off, reset, stop) stay silent; failures are reported, and so is a
    // suspend, which says where the machine went.
    match &reason {
        ExitReason::TripleFault
        | ExitReason::Internal(_)
        | ExitReason::SuspendFailed(_)
        | ExitReason::ResumeFailed(_) => eprintln!("\r\n{}", exit_message(&reason)),
        ExitReason::Suspended => eprintln!(
            "\r\n{} to {}",
            exit_message(&reason),
            runtime
                .suspend_to
                .as_deref()
                .unwrap_or(std::path::Path::new(""))
                .display()
        ),
        _ => {}
    }
    Ok(reason)
}

/// Listens for a debugger on `address` and moves bytes between each connection (one at a time)
/// and the machine's stub. Returns the line to print.
fn serve_gdb(stub: GdbStub, address: &str) -> Result<String, String> {
    let listener =
        std::net::TcpListener::bind(address).map_err(|e| format!("--gdb {address}: {e}"))?;
    let bound = listener.local_addr().map_err(|e| e.to_string())?;
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else {
                continue;
            };
            // Every packet waits for its answer: Nagle would hold each one back.
            let _ = stream.set_nodelay(true);
            // Output is written from the stopped vCPU's thread: a client that stops reading must
            // not keep the machine from noticing it is told to stop.
            let _ = stream.set_write_timeout(Some(GDB_WRITE_TIMEOUT));
            let Ok(writer) = stream.try_clone() else {
                continue;
            };
            let writer = std::sync::Mutex::new(writer);
            stub.on_output(move |bytes| {
                let _ = writer.lock().unwrap().write_all(bytes);
            });
            stub.connected();
            let mut buf = [0u8; GDB_READ_CHUNK];
            while let Ok(n) = stream.read(&mut buf) {
                if n == 0 {
                    break;
                }
                stub.from_client(&buf[..n]);
            }
            stub.disconnected();
        }
    });
    Ok(format!(
        "gdb: listening on {bound} (gdb: target remote {bound}, lldb: gdb-remote {bound})"
    ))
}

/// Seed for the guest's rdrand/rdseed from the host's per-process random hasher keys (which the
/// standard library draws from the OS CSPRNG), so two boots do not see the same "hardware" random
/// numbers.
fn host_random_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish()
}

/// The `--checkpoint-every` timer. It must stop with its run: `quick bootstrap` runs a second
/// machine in the same process, and a checkpoint of the ended installer fails, says so every
/// interval over the installed system's console, and spends a checkpoint number.
fn every_until_ended(interval: Duration, ended: &AtomicBool, mut action: impl FnMut()) {
    loop {
        std::thread::sleep(interval);
        if ended.load(Ordering::Acquire) {
            return;
        }
        action();
    }
}

/// The `--timeout` timer, which does nothing once its run is over (see `every_until_ended`).
fn after_unless_ended(delay: Duration, ended: &AtomicBool, action: impl FnOnce()) {
    std::thread::sleep(delay);
    if !ended.load(Ordering::Acquire) {
        action();
    }
}

/// A checkpoint of the machine `settings` and `nvram` describe, just powered on, with the copies
/// of its first disk and its nvram: what `checkpoints::take` leaves.
#[cfg(test)]
pub(crate) fn write_test_checkpoint(
    checkpoint: &std::path::Path,
    settings: &Settings,
    runtime: &RuntimeArgs,
    nvram: &std::path::Path,
) {
    let cfg = build_config(Vec::new(), None, settings, runtime, Purpose::Run).unwrap();
    let cfg = with_uefi_firmware(cfg, Some(nvram), &Default::default(), Purpose::Run)
        .unwrap()
        .suspend_to(FileSnapshotSink::new(checkpoint));
    let mut machine = EmulatedMachine::new(cfg).unwrap();
    machine.suspend();
    machine.start().unwrap();
    assert_eq!(machine.wait(), ExitReason::Suspended);
    drop(machine);
    std::fs::copy(&settings.disks[0].path, checkpoint.with_extension("disk-0")).unwrap();
    std::fs::copy(nvram, checkpoint.with_extension("nvram")).unwrap();
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_host_mmu_on_warns_that_there_is_none() {
        use super::host_mmu_warning;
        use crate::args::HostMmuArg;
        let reason = || Some("no /dev/kvm".to_string());
        assert_eq!(
            host_mmu_warning(HostMmuArg::On, reason()).as_deref(),
            Some("warning: --host-mmu on has no effect, the machine runs as with off: no /dev/kvm")
        );
        assert_eq!(host_mmu_warning(HostMmuArg::On, None), None);
        assert_eq!(host_mmu_warning(HostMmuArg::Auto, reason()), None);
        assert_eq!(host_mmu_warning(HostMmuArg::Off, reason()), None);
    }

    #[test]
    fn the_persistent_jit_cache_is_the_machines_unless_turned_off_or_replaced() {
        use crate::args::{RuntimeArgs, Settings};
        let machine = Settings {
            jit_cache_file: Some("/m/jit-cache.bin".into()),
            ..Settings::default()
        };
        let runtime = RuntimeArgs::default();
        let default_bytes = uemulator::DEFAULT_JIT_CACHE_MIB << 20;
        assert_eq!(
            super::jit_cache(&machine, &runtime),
            Some(("/m/jit-cache.bin".into(), default_bytes))
        );
        assert_eq!(
            super::jit_cache(&Settings::default(), &runtime),
            None,
            "advanced boot without --jit-cache keeps nothing"
        );
        let explicit = RuntimeArgs {
            jit_cache: Some("/tmp/cache".into()),
            ..RuntimeArgs::default()
        };
        assert_eq!(
            super::jit_cache(&Settings::default(), &explicit),
            Some(("/tmp/cache".into(), default_bytes))
        );
        assert_eq!(
            super::jit_cache(&machine, &explicit).unwrap().0,
            std::path::PathBuf::from("/tmp/cache")
        );
        for off in [
            Settings {
                disable_jit_persist: true,
                ..machine.clone()
            },
            Settings {
                disable_jit: true,
                ..machine.clone()
            },
            Settings {
                jit_cache_size: Some(0),
                ..machine.clone()
            },
        ] {
            assert_eq!(super::jit_cache(&off, &runtime), None);
        }
        let small = Settings {
            jit_cache_size: Some(16),
            ..machine.clone()
        };
        assert_eq!(super::jit_cache(&small, &runtime).unwrap().1, 16 << 20);
        let boundless = Settings {
            jit_cache_size: Some(1 << (usize::BITS - 20)),
            ..machine.clone()
        };
        assert_eq!(
            super::jit_cache(&boundless, &runtime).unwrap().1,
            usize::MAX
        );
    }

    #[test]
    fn the_timers_stop_when_their_run_ends() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::mpsc;
        const TICK: Duration = Duration::from_millis(1);
        let ended = Arc::new(AtomicBool::new(false));
        let ticks = Arc::new(AtomicUsize::new(0));
        let (done, finished) = mpsc::channel();
        let (ended_in, ticks_in) = (ended.clone(), ticks.clone());
        std::thread::spawn(move || {
            every_until_ended(TICK, &ended_in, || {
                ticks_in.fetch_add(1, Ordering::Relaxed);
            });
            done.send(()).unwrap();
        });
        while ticks.load(Ordering::Relaxed) < 3 {
            std::thread::yield_now();
        }
        ended.store(true, Ordering::Release);
        finished
            .recv_timeout(Duration::from_secs(5))
            .expect("the checkpoint timer outlived its run");
        let mut fired = false;
        after_unless_ended(TICK, &ended, || fired = true);
        assert!(!fired, "the timeout fired after its run ended");
        let running = AtomicBool::new(false);
        after_unless_ended(TICK, &running, || fired = true);
        assert!(fired);
    }

    use std::cell::RefCell;
    use std::fs;

    use super::*;
    use crate::test_support::TempDir;
    use crate::{AdvancedCmd, Cmd};

    #[test]
    fn under_a_hypervisor_the_terminal_is_on_a_serial_console_first() {
        for (saved, want) in [
            (vec![], vec![ConsoleArg::Serial]),
            (
                vec![ConsoleArg::Virtio],
                vec![ConsoleArg::Serial, ConsoleArg::Virtio],
            ),
            (
                vec![ConsoleArg::Virtio, ConsoleArg::Serial],
                vec![ConsoleArg::Serial, ConsoleArg::Virtio],
            ),
        ] {
            let mut settings = Settings {
                consoles: saved,
                ..Settings::default()
            };
            serial_console_first(&mut settings);
            assert_eq!(settings.consoles, want);
        }
    }

    #[test]
    fn only_usernet_gets_offloads() {
        assert_eq!(
            offloads_for(&NetLink::User),
            NetOffloads {
                takes_guest_segments: true,
                sends_large_segments: true,
            }
        );
        assert_eq!(offloads_for(&NetLink::Loop), NetOffloads::default());
        assert_eq!(
            offloads_for(&NetLink::Udp("127.0.0.1:1,127.0.0.1:2".into())),
            NetOffloads::default()
        );
    }

    const SAVED_SETTINGS: &str = "4500:5:bf:8a3b:3:1c:7f:15:4:0:1:0:11:13:1a:0:12:f:17:16:0:0";
    use uemulator::{MAX_MEMORY_MIB, MIN_MEMORY_MIB};

    /// The settings and runtime options `advanced boot --kernel k <extra>` parses to.
    fn boot_args(extra: &[&str]) -> (Settings, RuntimeArgs) {
        let mut argv = vec!["uemulator", "advanced", "boot", "--kernel", "k"];
        argv.extend_from_slice(extra);
        match crate::parse_cli(argv).unwrap().cmd {
            Cmd::Advanced {
                cmd:
                    AdvancedCmd::Boot {
                        hardware,
                        linux,
                        runtime,
                        ..
                    },
            } => (crate::settings_of(&hardware, &linux).unwrap(), runtime),
            _ => unreachable!(),
        }
    }

    fn build(extra: &[&str], initramfs: Option<Vec<u8>>) -> Result<MachineConfig, String> {
        let (settings, runtime) = boot_args(extra);
        build_config(Vec::new(), initramfs, &settings, &runtime, Purpose::Run)
    }

    #[test]
    fn a_refused_resume_leaves_the_disks_alone() {
        // Every refusal comes before a checkpoint's disks are copied back: a resume that does not
        // happen must not throw away what was written since.
        let directory = TempDir::new("run-refused-resume");
        let disk = directory.path().join("disk.img");
        let checkpoint = directory.path().join("0001.checkpoint");
        fs::write(&checkpoint, crate::test_support::snapshot_header(1, None)).unwrap();
        fs::write(checkpoint.with_extension("disk-0"), b"then").unwrap();
        fs::write(&disk, b"now").unwrap();
        let checkpoint_arg = checkpoint.to_string_lossy().into_owned();
        let (settings, runtime) =
            boot_args(&["--resume-from", &checkpoint_arg, "--checkpoint-every", "0"]);
        let files = MachineFiles::new(std::slice::from_ref(&disk), None);
        let error = go_back(&runtime, &files, || {
            build_config(Vec::new(), None, &settings, &runtime, Purpose::CheckResume)
        })
        .unwrap_err();
        assert!(error.contains("at least 1 second"), "{error}");
        assert_eq!(fs::read(&disk).unwrap(), b"now");
    }

    #[test]
    fn a_checkpoint_of_another_build_replaces_nothing_and_one_that_loads_does() {
        let directory = TempDir::new("run-other-build");
        let path = |name: &str| directory.path().join(name);
        let (disk, nvram, checkpoint) =
            (path("disk.img"), path("nvram.kv"), path("0001.checkpoint"));
        fs::write(&disk, vec![0x11; 1 << 20]).unwrap();
        let text = |path: &std::path::Path| path.to_string_lossy().into_owned();
        let resume = [
            "uemulator",
            "advanced",
            "boot-uefi",
            "--nvram",
            &text(&nvram),
            "--disk",
            &text(&disk),
            "--resume-from",
            &text(&checkpoint),
            // Only reached if a resume that must be refused is not.
            "--timeout",
            "1",
        ];
        let Cmd::Advanced {
            cmd: AdvancedCmd::BootUefi {
                hardware, runtime, ..
            },
        } = crate::parse_cli(resume).unwrap().cmd
        else {
            unreachable!()
        };
        let settings = crate::settings_of(&hardware, &Default::default()).unwrap();
        let fresh = boot_args(&[]).1;
        write_test_checkpoint(&checkpoint, &settings, &fresh, &nvram);
        let (then_disk, then_nvram) = (fs::read(&disk).unwrap(), fs::read(&nvram).unwrap());
        fs::write(&disk, vec![0x22; 1 << 20]).unwrap();
        fs::write(&nvram, b"written since").unwrap();

        let good = fs::read(&checkpoint).unwrap();
        crate::test_support::change_snapshot_layout(&checkpoint);
        let reason = crate::execute(crate::parse_cli(resume).unwrap()).unwrap();
        let Some(ExitReason::ResumeFailed(why)) = reason else {
            panic!("{reason:?}");
        };
        assert!(why.contains("it comes from another build"), "{why}");
        assert_eq!(fs::read(&disk).unwrap(), vec![0x22; 1 << 20]);
        assert_eq!(fs::read(&nvram).unwrap(), b"written since");

        fs::write(&checkpoint, good).unwrap();
        #[cfg(unix)]
        {
            let running = uemulator::ImageFile::open(&disk, false).unwrap();
            assert!(running.claim());
            let error = crate::execute(crate::parse_cli(resume).unwrap()).unwrap_err();
            assert!(error.contains("another running machine"), "{error}");
            assert_eq!(fs::read(&disk).unwrap(), vec![0x22; 1 << 20]);
        }
        let files = machine_files(&settings, Some(&nvram));
        let refused = go_back(&runtime, &files, || {
            let purpose = Purpose::CheckResume;
            let cfg = build_config(Vec::new(), None, &settings, &runtime, purpose)?;
            with_uefi_firmware(cfg, Some(&nvram), &Default::default(), purpose)
        });
        assert_eq!(refused, Ok(None));
        assert!(fs::read(&disk).unwrap() == then_disk);
        assert!(fs::read(&nvram).unwrap() == then_nvram);
    }

    /// What the library says about `cfg` before it looks at the kernel. The kernel is empty, so
    /// the only way to get past the configuration checks is to fail on the kernel image.
    fn machine_error(cfg: MachineConfig) -> String {
        match EmulatedMachine::new(cfg) {
            Ok(_) => panic!("an empty kernel must not boot"),
            Err(e) => e.to_string(),
        }
    }

    /// A fake `stty` that records its calls and answers from a script.
    struct FakeStty {
        calls: RefCell<Vec<Vec<String>>>,
        fail_on: Option<&'static str>,
    }

    impl FakeStty {
        fn working() -> Self {
            FakeStty {
                calls: RefCell::new(Vec::new()),
                fail_on: None,
            }
        }

        fn failing_on(first_arg: &'static str) -> Self {
            FakeStty {
                calls: RefCell::new(Vec::new()),
                fail_on: Some(first_arg),
            }
        }

        fn call(&self, args: &[&str]) -> Option<String> {
            self.calls
                .borrow_mut()
                .push(args.iter().map(|a| a.to_string()).collect());
            if self.fail_on == Some(args[0]) {
                return None;
            }
            Some(if args[0] == "-g" {
                SAVED_SETTINGS.to_string()
            } else {
                String::new()
            })
        }

        fn calls(&self) -> Vec<Vec<String>> {
            self.calls.borrow().clone()
        }
    }

    #[test]
    fn each_console_argument_maps_to_its_own_kind() {
        assert_eq!(console_kind(ConsoleArg::Serial), ConsoleKind::Serial);
        assert_eq!(console_kind(ConsoleArg::Virtio), ConsoleKind::Virtio);
    }

    #[test]
    fn every_exit_reason_prints_a_distinct_message() {
        assert_eq!(exit_message(&ExitReason::Shutdown), "machine powered off");
        assert_eq!(exit_message(&ExitReason::Reset), "machine reset");
        assert_eq!(exit_message(&ExitReason::Stopped), "machine stopped");
        assert_eq!(
            exit_message(&ExitReason::TripleFault),
            "machine failed: guest triple fault"
        );
        assert_eq!(
            exit_message(&ExitReason::Internal("jit divergence".into())),
            "machine failed: jit divergence"
        );
    }

    #[test]
    fn udp_spec_splits_at_the_first_comma() {
        assert_eq!(
            parse_udp_spec("127.0.0.1:1234,127.0.0.1:5678"),
            Ok(("127.0.0.1:1234", "127.0.0.1:5678"))
        );
        assert_eq!(parse_udp_spec("a,b,c"), Ok(("a", "b,c")));
        assert_eq!(parse_udp_spec(","), Ok(("", "")));
    }

    #[test]
    fn udp_spec_without_comma_is_rejected_with_usage() {
        assert_eq!(
            parse_udp_spec("127.0.0.1:1234"),
            Err("--network-link-udp takes LOCAL,REMOTE".to_string())
        );
        assert!(parse_udp_spec("").is_err());
    }

    #[test]
    fn udp_socket_is_bound_connected_and_has_a_short_read_timeout() {
        let peer = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        peer.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let sock = open_udp_socket(&format!("127.0.0.1:0,{}", peer.local_addr().unwrap())).unwrap();
        assert_eq!(sock.read_timeout().unwrap(), Some(UDP_RECV_TIMEOUT));
        assert_eq!(sock.peer_addr().unwrap(), peer.local_addr().unwrap());
        sock.send(b"frame").unwrap();
        let mut buf = [0u8; 16];
        let (n, from) = peer.recv_from(&mut buf).unwrap();
        assert_eq!(&buf[..n], b"frame");
        assert_eq!(from, sock.local_addr().unwrap());
    }

    #[test]
    fn udp_socket_receive_times_out_instead_of_blocking() {
        let peer = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let sock = open_udp_socket(&format!("127.0.0.1:0,{}", peer.local_addr().unwrap())).unwrap();
        let mut buf = [0u8; 16];
        let started = std::time::Instant::now();
        assert!(sock.recv(&mut buf).is_err());
        assert!(started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn udp_socket_bind_failure_names_the_local_address() {
        let taken = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let local = taken.local_addr().unwrap();
        let err = open_udp_socket(&format!("{local},127.0.0.1:9")).unwrap_err();
        assert!(err.starts_with(&format!("bind {local}: ")), "{err}");
        let err = open_udp_socket("not-an-address,127.0.0.1:9").unwrap_err();
        assert!(err.starts_with("bind not-an-address: "), "{err}");
    }

    #[test]
    fn udp_socket_connect_failure_names_the_remote_address() {
        let err = open_udp_socket("127.0.0.1:0,not-an-address").unwrap_err();
        assert!(err.starts_with("connect not-an-address: "), "{err}");
    }

    #[test]
    fn udp_socket_without_comma_reports_usage() {
        assert_eq!(
            open_udp_socket("127.0.0.1:0").unwrap_err(),
            "--network-link-udp takes LOCAL,REMOTE"
        );
    }

    #[test]
    fn every_network_adds_a_nic_whether_or_not_it_is_linked() {
        for (flags, count) in [
            (&[][..], 0),
            (&["--network", "virtio"], 1),
            (&["--network", "virtio", "--network-link-loop"], 1),
            (
                &[
                    "--network",
                    "virtio",
                    "--network-link-user",
                    "--network",
                    "virtio",
                ],
                2,
            ),
            (
                &[
                    "--network",
                    "virtio",
                    "--network-link-user",
                    "--network",
                    "virtio",
                    "--network-link-udp",
                    "a,b",
                    "--network",
                    "virtio",
                ],
                3,
            ),
        ] {
            assert_eq!(boot_args(flags).0.networks.len(), count, "{flags:?}");
        }
    }

    #[test]
    fn a_machine_that_chose_no_console_gets_the_virtio_one() {
        assert_eq!(console_list(&Settings::default()), vec![ConsoleArg::Virtio]);
        let serial = Settings {
            consoles: vec![ConsoleArg::Serial, ConsoleArg::Virtio],
            ..Settings::default()
        };
        assert_eq!(
            console_list(&serial),
            vec![ConsoleArg::Serial, ConsoleArg::Virtio]
        );
    }

    #[test]
    fn every_nic_gets_its_own_mac_counted_up_from_the_guest_mac() {
        assert_eq!(guest_mac(0), GUEST_MAC);
        let macs: Vec<[u8; 6]> = (0..31).map(guest_mac).collect();
        for (index, mac) in macs.iter().enumerate() {
            assert_eq!(mac[..5], GUEST_MAC[..5]);
            assert_eq!(mac[5], GUEST_MAC[5] + index as u8);
            assert_eq!(mac[0] & 0x01, 0, "unicast");
        }
        let mut unique = macs.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), macs.len());
    }

    #[test]
    fn repeated_disks_nics_and_consoles_build_one_machine() {
        let dir = TempDir::new("run-multi");
        let (first, second) = (dir.path().join("a.img"), dir.path().join("b.img"));
        std::fs::write(&first, vec![0u8; 4096]).unwrap();
        std::fs::write(&second, vec![0u8; 4096]).unwrap();
        let (first, second) = (first.to_str().unwrap(), second.to_str().unwrap());
        let cfg = build(
            &[
                "--disk",
                first,
                "--disk",
                &format!("{second},ro"),
                "--network",
                "virtio",
                "--network-link-loop",
                "--network",
                "virtio",
                "--network-link-user",
                "--console",
                "serial",
                "--console",
                "virtio",
            ],
            None,
        )
        .unwrap();
        // The empty kernel fails only after the configuration (device count, console rules)
        // was accepted.
        assert!(!machine_error(cfg).contains("virtio devices"));
    }

    #[test]
    fn the_gdb_options_parse_with_and_without_an_address() {
        let (_, runtime) = boot_args(&["--gdb"]);
        assert_eq!(
            runtime.gdb.as_deref(),
            Some(crate::args::DEFAULT_GDB_ADDRESS)
        );
        assert!(!runtime.gdb_wait);
        let (_, runtime) = boot_args(&["--gdb", "0.0.0.0:9000", "--gdb-wait"]);
        assert_eq!(runtime.gdb.as_deref(), Some("0.0.0.0:9000"));
        assert!(runtime.gdb_wait);
        let (_, runtime) = boot_args(&[]);
        assert_eq!(runtime.gdb, None);
        assert!(
            crate::parse_cli([
                "uemulator",
                "advanced",
                "boot",
                "--kernel",
                "k",
                "--gdb-wait"
            ])
            .is_err(),
            "--gdb-wait needs --gdb"
        );
        // The stub is the library's: the config takes it, and the library refuses it together
        // with verification.
        assert!(build(&["--gdb"], None).is_ok());
        let refused = EmulatedMachine::new(build(&["--gdb", "--verify"], None).unwrap());
        assert!(refused.err().unwrap().to_string().contains("GDB"));
    }

    #[test]
    fn gpu_needs_a_screen_and_refuses_verification_and_snapshots() {
        let refused = |extra: &[&str]| build(extra, None).err().unwrap();
        assert!(refused(&["--gpu"]).contains("--display framebuffer"));
        assert!(refused(&["--gpu", "--display", "serial"]).contains("needs a screen"));
        for extra in [
            &["--verify"][..],
            &["--suspend-to", "machine.snapshot"],
            &["--checkpoint-dir", "checkpoints"],
        ] {
            let mut argv = vec!["--gpu", "--display", "framebuffer"];
            argv.extend_from_slice(extra);
            assert!(refused(&argv).contains("--gpu cannot"), "{extra:?}");
        }
        // Only the checks: the render thread starts in `run_config`, not here.
        assert!(build(&["--gpu", "--display", "both"], None).is_ok());
        assert!(build(&["--gpu=false"], None).is_ok());
    }

    #[test]
    fn a_gdb_address_in_use_is_an_error() {
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = taken.local_addr().unwrap().to_string();
        let config = MachineConfig::new()
            .firmware(vec![0xf4; 16])
            .gdb_stub(false);
        let machine = EmulatedMachine::new(config).unwrap();
        let message = serve_gdb(machine.gdb_stub().unwrap(), &address).unwrap_err();
        assert!(message.contains(&address), "{message}");
    }

    #[test]
    fn the_display_option_and_the_viewer_address_parse() {
        let (settings, runtime) = boot_args(&[
            "--display",
            "framebuffer",
            "--viewer-address",
            "0.0.0.0:6000",
        ]);
        assert_eq!(settings.display, Some(DisplayArg::Framebuffer));
        assert_eq!(runtime.viewer_address.as_deref(), Some("0.0.0.0:6000"));
        let (settings, runtime) = boot_args(&[]);
        assert_eq!(settings.display, None, "serial unless asked");
        assert_eq!(runtime.viewer_address, None);
        assert!(
            crate::parse_cli([
                "uemulator",
                "advanced",
                "boot",
                "--kernel",
                "k",
                "--display",
                "vga"
            ])
            .is_err()
        );
    }

    #[test]
    fn display_both_and_input_parse_and_old_values_still_do() {
        let (settings, _) = boot_args(&["--display", "both", "--input=false"]);
        assert_eq!(settings.display, Some(DisplayArg::Both));
        assert_eq!(settings.input, Some(false));
        let (settings, _) = boot_args(&["--input"]);
        assert_eq!((settings.display, settings.input), (None, Some(true)));
    }

    #[test]
    fn a_screen_beside_the_terminal_and_input_alone_build_the_machines_they_say() {
        // Through the firmware, which needs no kernel; whether tty0 ends up on the command line
        // is the library's business (`console_on_screen`), tested there.
        let machine = |flags: &[&str]| {
            EmulatedMachine::new(
                build(flags, None)
                    .unwrap()
                    .uefi_firmware(crate::firmware::IMAGE),
            )
            .unwrap()
        };
        let both = machine(&["--display", "both"]);
        assert!(both.display().is_some() && both.input().is_some());
        let input_only = machine(&["--input"]);
        assert!(input_only.display().is_none() && input_only.input().is_some());
        let screen_only = machine(&["--display", "framebuffer", "--input=false"]);
        assert!(screen_only.display().is_some() && screen_only.input().is_none());
    }

    #[test]
    fn the_viewer_host_and_port_compose_over_the_default() {
        let runtime = |host: Option<&str>, port: Option<u16>| RuntimeArgs {
            viewer_host: host.map(str::to_string),
            viewer_port: port,
            ..RuntimeArgs::default()
        };
        assert_eq!(viewer_address(&runtime(None, None)), None);
        assert_eq!(
            viewer_address(&runtime(Some("0.0.0.0"), None)).as_deref(),
            Some("0.0.0.0:5800")
        );
        assert_eq!(
            viewer_address(&runtime(None, Some(6000))).as_deref(),
            Some("127.0.0.1:6000")
        );
        assert_eq!(
            viewer_address(&runtime(Some("::"), Some(6000))).as_deref(),
            Some("[::]:6000")
        );
        assert_eq!(
            viewer_address(&runtime(Some("vm.example"), Some(80))).as_deref(),
            Some("vm.example:80")
        );
        let (_, parsed) = boot_args(&[
            "--viewer-host",
            "0.0.0.0",
            "--viewer-port",
            "6001",
            "--viewer-allow-host",
            "vm.example",
            "--viewer-allow-host",
            "proxy.example",
        ]);
        assert_eq!(viewer_address(&parsed).as_deref(), Some("0.0.0.0:6001"));
        assert_eq!(parsed.viewer_allow_host, ["vm.example", "proxy.example"]);
        assert!(
            crate::parse_cli([
                "uemulator",
                "advanced",
                "boot",
                "--kernel",
                "k",
                "--viewer-address",
                "127.0.0.1:1",
                "--viewer-port",
                "2"
            ])
            .is_err(),
            "the address and its parts conflict"
        );
    }

    #[test]
    fn a_framebuffer_machine_takes_three_more_pci_functions() {
        // 31 functions: the console, 26 NICs, the entropy source, and the display's three.
        let mut flags = vec!["--display", "framebuffer"];
        for _ in 0..27 {
            flags.extend(["--network", "virtio"]);
        }
        let message = machine_error(build(&flags, None).unwrap());
        assert!(message.contains("display"), "{message}");
        let message = machine_error(build(&flags[2..], None).unwrap());
        assert!(!message.contains("virtio devices"), "{message}");
    }

    #[test]
    fn the_default_viewer_address_falls_back_to_a_free_port_but_an_explicit_one_does_not() {
        let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = taken.local_addr().unwrap().to_string();
        let explicit = RuntimeArgs {
            viewer_address: Some(address.clone()),
            ..RuntimeArgs::default()
        };
        assert!(bind_viewer(&explicit).is_err());
        let any = RuntimeArgs {
            viewer_address: Some("127.0.0.1:0".into()),
            ..RuntimeArgs::default()
        };
        assert!(
            bind_viewer(&any)
                .unwrap()
                .url()
                .starts_with("http://127.0.0.1:")
        );
    }

    #[test]
    fn two_serial_consoles_are_rejected_by_the_library() {
        let cfg = build(&["--console", "serial", "--console", "serial"], None).unwrap();
        assert!(machine_error(cfg).contains("only once"));
    }

    #[test]
    fn escape_byte_is_ctrl_right_bracket() {
        assert_eq!(ESCAPE_BYTE, 0x1d);
        assert_eq!(ESCAPE_BYTE, b']' & 0x1f);
    }

    #[test]
    fn chunk_with_escape_byte_anywhere_stops_the_machine() {
        assert!(contains_escape(&[ESCAPE_BYTE]));
        assert!(contains_escape(&[b'a', b'b', ESCAPE_BYTE]));
        assert!(contains_escape(&[ESCAPE_BYTE, b'a']));
        assert!(contains_escape(b"typed ahead \x1d and more"));
    }

    #[test]
    fn with_checkpoints_the_key_after_the_escape_decides() {
        let mut pending = false;
        assert_eq!(
            read_escape(b"ls\x1dc", &mut pending),
            [Escape::Forward(b"ls".to_vec()), Escape::Checkpoint]
        );
        assert_eq!(read_escape(b"\x1dq", &mut pending), [Escape::Stop]);
        assert_eq!(
            read_escape(b"abc", &mut pending),
            [Escape::Forward(b"abc".to_vec())]
        );
        // Ctrl-] at the end of one chunk, its key in the next.
        assert_eq!(
            read_escape(b"x\x1d", &mut pending),
            [Escape::Forward(b"x".to_vec())]
        );
        assert!(pending);
        assert_eq!(read_escape(b"c", &mut pending), [Escape::Checkpoint]);
        assert!(!pending);
        assert_eq!(read_escape(b"\x1d", &mut pending), []);
        assert_eq!(read_escape(b"\x1d", &mut pending), [Escape::Stop]);
    }

    #[test]
    fn chunk_without_escape_byte_is_forwarded() {
        assert!(!contains_escape(&[]));
        assert!(!contains_escape(b"ls -l\r"));
        assert!(!contains_escape(&[0x03, 0x1c, 0x1e, 0x04]));
        assert!(!contains_escape(&[0xff; crate::input::READ_CHUNK_LEN]));
    }

    #[test]
    fn raw_mode_saves_settings_then_goes_raw() {
        let stty = FakeStty::working();
        let saved = enter_raw_mode(|args| stty.call(args));
        assert_eq!(saved.as_deref(), Some(SAVED_SETTINGS));
        assert_eq!(
            stty.calls(),
            vec![vec!["-g".to_string()], vec!["raw".into(), "-echo".into()]]
        );
    }

    #[test]
    fn raw_mode_is_not_entered_when_stty_is_unavailable() {
        // This is the non-unix case, where `stty` always returns `None`: no raw mode, so the
        // caller must not claim there is one.
        assert_eq!(enter_raw_mode(|_| None), None);
    }

    #[test]
    fn raw_mode_is_not_attempted_without_saved_settings() {
        let stty = FakeStty::failing_on("-g");
        assert_eq!(enter_raw_mode(|args| stty.call(args)), None);
        assert_eq!(stty.calls(), vec![vec!["-g".to_string()]]);
    }

    #[test]
    fn failed_raw_mode_restores_the_saved_settings() {
        let stty = FakeStty::failing_on("raw");
        assert_eq!(enter_raw_mode(|args| stty.call(args)), None);
        assert_eq!(
            stty.calls(),
            vec![
                vec!["-g".to_string()],
                vec!["raw".into(), "-echo".into()],
                vec![SAVED_SETTINGS.to_string()],
            ]
        );
    }

    #[cfg(not(unix))]
    #[test]
    fn real_stty_never_enters_raw_mode_off_unix() {
        assert_eq!(enter_raw_mode(stty), None);
    }

    #[test]
    fn guest_mac_is_a_locally_administered_unicast_address() {
        assert_eq!(GUEST_MAC[0] & 0x01, 0, "unicast");
        assert_eq!(GUEST_MAC[0] & 0x02, 0x02, "locally administered");
        assert_eq!(GUEST_MAC[..3], [0x52, 0x54, 0x00]);
    }

    #[test]
    fn default_memory_fits_the_library_limits() {
        assert!((MIN_MEMORY_MIB..=MAX_MEMORY_MIB).contains(&DEFAULT_MEMORY_MIB));
    }

    #[test]
    fn memory_below_the_library_minimum_is_rejected_by_the_library() {
        let memory = (MIN_MEMORY_MIB - 1).to_string();
        let cfg = build(&["-m", &memory, "--disable-jit"], None).unwrap();
        assert!(machine_error(cfg).contains(&format!("between 64 and {MAX_MEMORY_MIB}")));
    }

    #[test]
    fn memory_above_the_library_maximum_is_rejected_by_the_library() {
        let memory = (MAX_MEMORY_MIB + 1).to_string();
        let cfg = build(&["--memory", &memory, "--disable-jit"], None).unwrap();
        assert!(machine_error(cfg).contains(&format!("between 64 and {MAX_MEMORY_MIB}")));
    }

    #[test]
    fn the_minimum_memory_is_accepted_by_the_library() {
        // Only the minimum is probed: acceptance at the maximum would reserve a terabyte of
        // address space.
        let memory = MIN_MEMORY_MIB.to_string();
        let cfg = build(&["-m", &memory, "--disable-jit"], None).unwrap();
        assert!(machine_error(cfg).contains("kernel"));
    }

    #[test]
    fn missing_disk_image_is_a_setup_error_naming_the_path() {
        let dir = TempDir::new("run-disk");
        let missing = dir.path().join("missing.img");
        let spec = missing.to_string_lossy().into_owned();
        let err = build(&["--disk", &spec], None).err().unwrap();
        assert!(err.starts_with(&format!("open disk {spec}: ")), "{err}");
    }

    #[test]
    fn read_only_suffix_is_not_part_of_the_opened_path() {
        let dir = TempDir::new("run-disk-ro");
        let missing = dir.path().join("missing.img");
        let path = missing.to_string_lossy().into_owned();
        let spec = format!("{path},ro");
        let err = build(&["--disk", &spec], None).err().unwrap();
        assert!(err.starts_with(&format!("open disk {path}: ")), "{err}");
    }

    #[test]
    fn existing_disk_images_open_read_write_and_read_only() {
        let dir = TempDir::new("run-disk-ok");
        let image = dir.path().join("disk.img");
        std::fs::write(&image, vec![0u8; 4096]).unwrap();
        let path = image.to_string_lossy().into_owned();
        for spec in [path.clone(), format!("{path},ro")] {
            assert!(build(&["--disk", &spec], None).is_ok(), "{spec}");
        }
    }

    #[test]
    fn every_backend_and_console_combination_builds_a_config() {
        for flags in [
            &["--network", "virtio", "--network-link-loop"][..],
            &["--network", "virtio", "--network-link-user"],
            &["--network", "virtio", "--network-link-udp", "a,b"],
            &["--network", "virtio"],
            &["--console", "virtio"],
            &["--console", "serial"],
            &["--time", "1700000000"],
            &["--debug", "--verify", "--disable-jit"],
            &["--host-mmu", "on"],
            &["--host-mmu", "off", "--disable-jit"],
            &["--cmdline", "console=ttyS0", "--append", "quiet"],
        ] {
            assert!(build(flags, Some(vec![1, 2, 3])).is_ok(), "{flags:?}");
        }
    }
}
