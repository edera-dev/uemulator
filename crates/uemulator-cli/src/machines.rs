//! Named machines, kept under `<home>/machines/<name>/`:
//!
//! - `machine.toml`: the distro it installs and its `Settings`, and for a machine `quick bootstrap`
//!   installs, the answers under `[bootstrap]` (never a password or its hash)
//! - `nvram.kv`: the UEFI firmware's variables, for a machine whose firmware is `uefi`; created by
//!   its first boot and removed with the directory
//! - `artifacts/`: the distro's netboot kernel and initramfs, which `reinstall` throws away and
//!   `update-artifacts` replaces
//! - `hypervisor`: a copy of the image `--hypervisor` named, so the machine does not depend on
//!   the original staying put; kept out of `artifacts/`, which the CLI replaces wholesale
//! - `disk-<n>.udisk`: the images `--create-disk` made (`disk-<n>.img`, raw, in machines made
//!   before the udisk format). Disks attached with `--disk` stay where they are; neither kind is
//!   ever deleted by the CLI.

use std::fs;
use std::io::{self, Cursor};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use uemulator_bootstrap::{Answers, InstallDisk, append_to_initramfs, render};

use crate::args::{
    Base, BootSource, ConsoleArg, DiskBus, DiskSpec, DiskStep, DisplayArg, Firmware, HardwareArgs,
    HypervisorArgs, LinuxArgs, NetLink, NetModel, Nic, RemoveArgs, Settings, attach_only,
    set_or_clear,
};
use crate::bootstrap::BootstrapRecord;
use crate::checkpoints;
use crate::images;
use crate::quick::{Artifacts, Distro, artifacts_present, ensure_in, write_atomically};
use crate::run::{DEFAULT_MEMORY_MIB, Hypervisor, machine_files};

const MACHINES_DIR: &str = "machines";
const MACHINE_FILE: &str = "machine.toml";
const ARTIFACTS_DIR: &str = "artifacts";
const NVRAM_FILE: &str = "nvram.kv";
const JIT_CACHE_FILE: &str = "jit-cache.bin";
const HYPERVISOR_FILE: &str = "hypervisor";
/// Where `update-artifacts` downloads to, so a failed update leaves the old kernel and initramfs
/// together: the Alpine initramfs and its modloop must come from the release of the kernel.
const STAGING_DIR: &str = "artifacts.new";
const MAX_NAME_LEN: usize = 64;
const MIB_SHIFT: u32 = 20;
/// The disk a machine gets when none was asked for: sparse, so only what the guest writes takes
/// room. Every quick machine is an installer's, and Debian 13's guided partitioning (UEFI, the
/// `atomic` recipe) gives up on 8 GiB; 64 GiB is also what the Apple app makes
/// (`Presets.easyDiskGib`).
const DEFAULT_DISK_MIB: u64 = 64 * 1024;
const MAX_DISK_LETTERS: usize = 26;

/// Root of all CLI state: `$UEMULATOR_HOME`, else `~/.uemulator`. `HOME` is unix only, so named
/// machines need `UEMULATOR_HOME` on Windows.
pub fn home() -> Result<PathBuf, String> {
    home_from(|name| std::env::var(name).ok())
}

fn home_from(env: impl Fn(&str) -> Option<String>) -> Result<PathBuf, String> {
    // Absolute, because machine.toml keeps paths under it and is read from other directories.
    if let Some(dir) = env("UEMULATOR_HOME").filter(|dir| !dir.is_empty()) {
        return std::path::absolute(&dir).map_err(|e| format!("UEMULATOR_HOME {dir}: {e}"));
    }
    let home = env("HOME").ok_or_else(|| "HOME not set".to_string())?;
    Ok(Path::new(&home).join(".uemulator"))
}

/// The name becomes a directory, so it must not be able to name another one: no separators, no
/// `..`, nothing that starts like an option or a hidden file.
pub fn validate_name(name: &str) -> Result<(), String> {
    let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-');
    let starts_well = name
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphanumeric());
    if name.len() > MAX_NAME_LEN || !starts_well || !name.chars().all(allowed) {
        return Err(format!(
            "invalid machine name {name:?}: use up to {MAX_NAME_LEN} letters, digits, '.', '_' or '-', starting with a letter or digit"
        ));
    }
    Ok(())
}

/// The on-disk form of `Machine`.
#[derive(Serialize, Deserialize)]
struct MachineFile {
    /// Absent for a machine that installs from its CD-ROM: there is no installer to fetch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    install: Option<Distro>,
    #[serde(default)]
    boot_from: BootSource,
    #[serde(default)]
    firmware: Firmware,
    /// `SavedHypervisor::source_name`; the image itself is `HYPERVISOR_FILE`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hypervisor: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hypervisor_cmdline: Option<String>,
    #[serde(flatten)]
    settings: Settings,
    /// After `settings`: toml writes tables after plain keys, and `[bootstrap]` is a table.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bootstrap: Option<BootstrapRecord>,
}

pub struct Machine {
    pub name: String,
    pub dir: PathBuf,
    /// `None`: the machine installs from its CD-ROM, through its firmware, like a PC from a
    /// disc (`quick create --cdrom ISO` without `--install`).
    pub install: Option<Distro>,
    pub boot_from: BootSource,
    pub firmware: Firmware,
    /// What installer boots run under; its image is `hypervisor_path`.
    pub hypervisor: Option<SavedHypervisor>,
    pub settings: Settings,
    /// The answers of `quick bootstrap`, for `quick reinstall` to repeat.
    pub bootstrap: Option<BootstrapRecord>,
}

pub struct SavedHypervisor {
    /// The name of the file the image was copied from: whether it is xen.gz or xen.efi.
    pub source_name: String,
    /// `None` is the library's default.
    pub cmdline: Option<String>,
}

impl Machine {
    /// The distro whose installer the machine fetches and boots, for the commands that need one.
    pub fn distro(&self) -> Result<Distro, String> {
        self.install.ok_or_else(|| {
            let name = &self.name;
            format!(
                "machine {name} installs from its CD-ROM and has no installer to fetch: \
                 `quick reinstall {name} --install DISTRO` gives it one"
            )
        })
    }

    /// What `quick list` and `describe` say the machine installs.
    pub fn install_name(&self) -> &'static str {
        self.install.map_or(CDROM_INSTALL_NAME, Distro::name)
    }

    pub fn default_memory_mib(&self) -> usize {
        self.install
            .map_or(DEFAULT_MEMORY_MIB, Distro::default_memory_mib)
    }

    fn config_path(&self) -> PathBuf {
        self.dir.join(MACHINE_FILE)
    }

    pub fn nvram_path(&self) -> PathBuf {
        self.dir.join(NVRAM_FILE)
    }

    /// The persistent JIT cache (`docs/plans/40-jit-persistence.md`); a missing or stale one is
    /// only a cold start.
    pub fn jit_cache_path(&self) -> PathBuf {
        self.dir.join(JIT_CACHE_FILE)
    }

    pub fn artifacts_dir(&self) -> PathBuf {
        self.dir.join(ARTIFACTS_DIR)
    }

    pub fn hypervisor_path(&self) -> PathBuf {
        self.dir.join(HYPERVISOR_FILE)
    }

    /// Saves the new choice right away: `quick bootstrap` sets `auto` once the install has
    /// finished, before it boots the disk, so a disk boot that is stopped still left the machine
    /// pointing at its install. Only `boot_from` is written, onto machine.toml as it is now:
    /// `self` was loaded before an install that takes many minutes, and nothing locks the file,
    /// so saving `self` whole would undo a `quick edit` made meanwhile. `self` becomes the fresh
    /// copy, so the disk boot that follows runs with that edit too.
    pub fn set_boot_from(&mut self, boot_from: BootSource) -> Result<(), String> {
        let mut fresh = load_dir(self.dir.clone(), &self.name)?;
        fresh.boot_from = boot_from;
        fresh.save()?;
        *self = fresh;
        Ok(())
    }

    fn save(&self) -> Result<(), String> {
        let file = MachineFile {
            install: self.install,
            boot_from: self.boot_from,
            firmware: self.firmware,
            hypervisor: self.hypervisor.as_ref().map(|h| h.source_name.clone()),
            hypervisor_cmdline: self.hypervisor.as_ref().and_then(|h| h.cmdline.clone()),
            settings: self.settings.clone(),
            bootstrap: self.bootstrap.clone(),
        };
        let text =
            toml::to_string_pretty(&file).map_err(|e| format!("encode {}: {e}", self.name))?;
        let path = self.config_path();
        write_atomically(Cursor::new(text.into_bytes()), &path)
            .map_err(|e| format!("write {}: {e}", path.display()))
    }
}

const CDROM_INSTALL_NAME: &str = "cdrom";

/// Whether `name` is taken, as `create` would find it.
pub fn exists(home: &Path, name: &str) -> bool {
    home.join(MACHINES_DIR).join(name).exists()
}

pub fn load(home: &Path, name: &str) -> Result<Machine, String> {
    validate_name(name)?;
    load_dir(home.join(MACHINES_DIR).join(name), name)
}

fn load_dir(dir: PathBuf, name: &str) -> Result<Machine, String> {
    let path = dir.join(MACHINE_FILE);
    let text = fs::read_to_string(&path).map_err(|e| match e.kind() {
        io::ErrorKind::NotFound => format!(
            "no machine named {name}: create it with `uemulator quick create {name} --install DISTRO`"
        ),
        _ => format!("read {}: {e}", path.display()),
    })?;
    let file: MachineFile =
        toml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Machine {
        name: name.to_string(),
        dir,
        install: file.install,
        boot_from: file.boot_from,
        firmware: file.firmware,
        hypervisor: file.hypervisor.map(|source_name| SavedHypervisor {
            source_name,
            cmdline: file.hypervisor_cmdline,
        }),
        settings: file.settings,
        bootstrap: file.bootstrap,
    })
}

fn hypervisor_needs_uefi(firmware: Firmware) -> String {
    format!(
        "a hypervisor is booted by the UEFI firmware, and the machine's firmware is {}: use \
         --firmware uefi, or do without the hypervisor",
        firmware.name()
    )
}

/// Applies `--remove-hypervisor`, then `--hypervisor` (which keeps a saved command line), then
/// `--hypervisor-cmdline` to the machine, and checks the result against its firmware. Nothing is
/// written: the image to copy in, if any, comes back for `install_hypervisor`.
fn change_hypervisor(
    machine: &mut Machine,
    args: &HypervisorArgs,
    remove: bool,
) -> Result<Option<PathBuf>, String> {
    if remove {
        machine.hypervisor = None;
    }
    if let Some(path) = &args.hypervisor {
        let source_name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or_else(|| format!("--hypervisor {}: not a file", path.display()))?;
        let cmdline = machine.hypervisor.take().and_then(|saved| saved.cmdline);
        machine.hypervisor = Some(SavedHypervisor {
            source_name,
            cmdline,
        });
    }
    if args.hypervisor_cmdline.is_some() {
        let Some(saved) = &mut machine.hypervisor else {
            return Err("--hypervisor-cmdline needs a hypervisor: give --hypervisor IMAGE".into());
        };
        set_or_clear(&mut saved.cmdline, &args.hypervisor_cmdline);
    }
    if machine.hypervisor.is_some() && machine.firmware != Firmware::Uefi {
        return Err(hypervisor_needs_uefi(machine.firmware));
    }
    Ok(args.hypervisor.clone())
}

/// Refuses NICs of more than one model, which no boot of the machine could take: the library
/// gives every NIC one model, so `quick boot` would fail on every run of what was saved.
fn refuse_mixed_nics(settings: &Settings) -> Result<(), String> {
    let mut models = settings.networks.iter().map(|nic| nic.model);
    match models.next() {
        Some(first) if models.any(|model| model != first) => {
            Err("--network: a machine's NICs must all be the same model".into())
        }
        _ => Ok(()),
    }
}

/// Refuses a CD-ROM nothing would read. The BIOS reads a disc on any bus; the UEFI firmware
/// reads one on the AHCI controller, where `--disk-bus sata` and `nvme` put CD-ROMs, but not on
/// IDE or beside virtio disks. A distro's installer boots as a kernel, which sees a disc only on a
/// controller it drives: IDE or AHCI, never beside virtio disks.
fn refuse_unseen_cdroms(
    settings: &Settings,
    firmware: Firmware,
    install: Option<Distro>,
) -> Result<(), String> {
    if settings.cdroms.is_empty() {
        return Ok(());
    }
    let on_ahci = matches!(settings.disk_bus, Some(DiskBus::Sata | DiskBus::Nvme));
    if install.is_none() && firmware != Firmware::Bios && !on_ahci {
        return Err(format!(
            "--cdrom: this machine's firmware is {}, which reads a disc only on SATA: give \
             --base legacy, --base modern, --firmware bios or --disk-bus sata",
            firmware.name()
        ));
    }
    if install.is_some() && matches!(settings.disk_bus, None | Some(DiskBus::Virtio)) {
        return Err(
            "--cdrom with --install: the installer boots as a kernel, which sees no disc beside \
             virtio disks: give --base legacy or --disk-bus ide or sata"
                .into(),
        );
    }
    Ok(())
}

/// Refuses an installer that is an EFI application (netboot.xyz) where it cannot run: under
/// another firmware, or as a hypervisor's dom0. Checked before a machine is made or its artifacts
/// are replaced, and again at every boot, since `quick edit` and a hand-edited file can change the
/// firmware or the hypervisor later.
fn installer_fits(
    install: Distro,
    firmware: Firmware,
    name: &str,
    hypervisor: bool,
) -> Result<(), String> {
    if install.needs_uefi() && firmware != Firmware::Uefi {
        return Err(format!(
            "the {} installer is an EFI application, and the machine's firmware is {}: \
             `quick edit {name} --firmware uefi` first",
            install.name(),
            firmware.name(),
        ));
    }
    if install.needs_uefi() && hypervisor {
        return Err(format!(
            "the {} installer is not a kernel the hypervisor can run as dom0: boot it without \
             the hypervisor (--remove-hypervisor)",
            install.name()
        ));
    }
    Ok(())
}

/// Copies `source` in as the machine's hypervisor image, replacing any earlier one whole.
fn install_hypervisor(machine: &Machine, source: &Path) -> Result<(), String> {
    let image =
        fs::File::open(source).map_err(|e| format!("hypervisor {}: {e}", source.display()))?;
    let path = machine.hypervisor_path();
    write_atomically(image, &path).map_err(|e| format!("write {}: {e}", path.display()))
}

/// Creates `path` (and its parent directories) as an empty udisk image of `mib` MiB, which takes
/// next to no space until the guest writes to it.
fn create_disk_image(path: &Path, mib: u64) -> Result<(), String> {
    let len = mib
        .checked_mul(1 << MIB_SHIFT)
        .ok_or_else(|| format!("a disk of {mib} MiB is too large"))?;
    images::create_udisk(path, Some(len), None, None).map(|_| ())
}

/// The images `--create-disk` makes are `disk-<n>.udisk`; machines made before the udisk format
/// have `disk-<n>.img`.
const CREATED_DISK_EXTENSIONS: [&str; 2] = [images::UDISK_EXTENSION, "img"];

/// The first `disk-<n>.udisk` whose number no image in `dir` has: a detached image keeps its
/// name, so a new disk never lands on top of it or reads as its sibling.
fn next_disk_path(dir: &Path) -> PathBuf {
    (0..)
        .find(|n| {
            CREATED_DISK_EXTENSIONS
                .iter()
                .all(|extension| !dir.join(format!("disk-{n}.{extension}")).exists())
        })
        .map(|n| dir.join(format!("disk-{n}.{}", images::UDISK_EXTENSION)))
        .expect("an unused disk name")
}

/// Turns the disk steps of a command line into disks to save: attached images get an absolute
/// path (the machine boots from any directory) and created ones are made in `dir`. Every attached
/// image is checked before any is created, so a typo does not leave an image behind.
fn persist_disks(dir: &Path, steps: &[DiskStep]) -> Result<Vec<DiskSpec>, String> {
    let attached: Vec<Option<PathBuf>> = steps
        .iter()
        .map(|step| match step {
            DiskStep::Attach(disk) => fs::canonicalize(&disk.path)
                .map(Some)
                .map_err(|e| format!("disk {}: {e}", disk.path.display())),
            DiskStep::Create { .. } => Ok(None),
        })
        .collect::<Result<_, _>>()?;
    steps
        .iter()
        .zip(attached)
        .map(|(step, resolved)| match (step, resolved) {
            (DiskStep::Attach(disk), Some(path)) => Ok(DiskSpec {
                path,
                read_only: disk.read_only,
            }),
            (DiskStep::Create { mib }, _) => {
                let path = next_disk_path(dir);
                create_disk_image(&path, *mib)?;
                eprintln!("created {mib} MiB disk {}", path.display());
                Ok(DiskSpec {
                    path,
                    read_only: false,
                })
            }
            (DiskStep::Attach(_), None) => unreachable!("every attached disk was resolved"),
        })
        .collect()
}

/// A new machine. Whatever the command line leaves out gets the `quick` defaults, saved so that
/// `edit` can change them: one 64 GiB disk, one NAT NIC (the installers fetch packages over the
/// network), one virtio console. Nothing is left behind if it fails. `bootstrap` is the record
/// of a machine `quick bootstrap` installs.
#[allow(clippy::too_many_arguments)]
pub fn create(
    home: &Path,
    name: &str,
    install: Option<Distro>,
    hardware: &HardwareArgs,
    linux: &LinuxArgs,
    boot_from: Option<BootSource>,
    firmware: Option<Firmware>,
    bootstrap: Option<BootstrapRecord>,
) -> Result<Machine, String> {
    validate_name(name)?;
    let machines = home.join(MACHINES_DIR);
    fs::create_dir_all(&machines).map_err(|e| format!("create {}: {e}", machines.display()))?;
    let dir = machines.join(name);
    fs::create_dir(&dir).map_err(|e| match e.kind() {
        io::ErrorKind::AlreadyExists => {
            format!("machine {name} already exists: use `uemulator quick edit {name}`")
        }
        _ => format!("create {}: {e}", dir.display()),
    })?;
    let built = (|| {
        let mut steps = hardware.disk_steps.clone();
        if steps.is_empty() {
            steps.push(DiskStep::Create {
                mib: DEFAULT_DISK_MIB,
            });
        }
        let mut settings = Settings::default();
        settings.add(hardware, linux, persist_disks(&dir, &steps)?);
        if settings.networks.is_empty() {
            settings.networks.push(Nic {
                model: settings.base.map_or(NetModel::Virtio, Base::nic_model),
                link: Some(NetLink::User),
            });
        }
        if settings.consoles.is_empty() {
            // The kernels netboot.xyz chains to put their console on ttyS0 or the screen, never
            // hvc0, and with a virtio console the terminal's keystrokes go to hvc0 once the
            // guest's driver is up, which would leave such an installer unreachable.
            settings
                .consoles
                .push(if install == Some(Distro::NetbootXyz) {
                    ConsoleArg::Serial
                } else {
                    ConsoleArg::Virtio
                });
        }
        let mut machine = Machine {
            name: name.to_string(),
            dir: dir.clone(),
            install,
            boot_from: boot_from.unwrap_or_default(),
            firmware: firmware.unwrap_or_default(),
            hypervisor: None,
            settings,
            bootstrap,
        };
        if install.is_none() && machine.settings.cdroms.is_empty() {
            return Err(
                "a machine installs either from a distro's netboot installer (--install DISTRO) \
                 or from an install disc (--cdrom ISO)"
                    .into(),
            );
        }
        refuse_unseen_cdroms(&machine.settings, machine.firmware, machine.install)?;
        refuse_mixed_nics(&machine.settings)?;
        // The netboot kernels are signed by their distros' keys, if at all, never by one in the
        // db Secure Boot enrolls, so the firmware would refuse the installer at every boot.
        if install.is_some() && machine.settings.secure_boot {
            return Err(
                "Secure Boot refuses the netboot installers' kernels: give --secure-boot=false \
                 (with --base modern too)"
                    .into(),
            );
        }
        let source = change_hypervisor(&mut machine, &linux.hypervisor, false)?;
        if let Some(install) = machine.install {
            installer_fits(
                install,
                machine.firmware,
                name,
                machine.hypervisor.is_some(),
            )?;
        }
        if let Some(source) = source {
            install_hypervisor(&machine, &source)?;
        }
        machine.save()?;
        Ok(machine)
    })();
    if built.is_err() {
        let _ = fs::remove_dir_all(&dir);
    }
    built
}

pub struct Edited {
    pub machine: Machine,
    /// The disks `--remove-disk` detached; their images are untouched.
    pub detached: Vec<DiskSpec>,
}

/// Removals first (their indices refer to the saved list), then additions. A removed hypervisor's
/// image is deleted once the file no longer names it.
pub fn edit(
    home: &Path,
    name: &str,
    hardware: &HardwareArgs,
    linux: &LinuxArgs,
    remove: &RemoveArgs,
    boot_from: Option<BootSource>,
    firmware: Option<Firmware>,
) -> Result<Edited, String> {
    let mut machine = load(home, name)?;
    machine.boot_from = boot_from.unwrap_or(machine.boot_from);
    machine.firmware = firmware.unwrap_or(machine.firmware);
    // Checked before any disk is created, so a refused edit leaves nothing behind.
    let new_hypervisor =
        change_hypervisor(&mut machine, &linux.hypervisor, remove.remove_hypervisor)?;
    let detached = machine.settings.remove_devices(remove)?;
    let mut probe = machine.settings.clone();
    probe.add(hardware, linux, Vec::new());
    refuse_unseen_cdroms(&probe, machine.firmware, machine.install)?;
    refuse_mixed_nics(&probe)?;
    let disks = persist_disks(&machine.dir, &hardware.disk_steps)?;
    machine.settings.add(hardware, linux, disks);
    if let Some(source) = &new_hypervisor {
        install_hypervisor(&machine, source)?;
    }
    machine.save()?;
    if machine.hypervisor.is_none() {
        let path = machine.hypervisor_path();
        match fs::remove_file(&path) {
            Err(e) if e.kind() != io::ErrorKind::NotFound => {
                return Err(format!("remove {}: {e}", path.display()));
            }
            _ => {}
        }
    }
    Ok(Edited { machine, detached })
}

/// Everything `run` needs to boot a named machine.
pub struct Launch {
    /// What was chosen: never `Auto`.
    pub source: BootSource,
    /// Empty for a boot from the disk, whose boot loader brings its own kernel.
    pub kernel: Vec<u8>,
    pub initramfs: Option<Vec<u8>>,
    /// What starts the machine. The installer boots through it only when it is UEFI; the BIOS
    /// cannot boot a kernel, so a `bios` machine runs its installer directly.
    pub firmware: Firmware,
    /// The UEFI variable store of a boot through the UEFI firmware, installer or disk.
    pub nvram: Option<PathBuf>,
    /// What the installer's kernel boots under, as its dom0. Never on a disk boot.
    pub hypervisor: Option<Hypervisor>,
    /// The saved settings with this boot's overrides and the distro's defaults applied.
    pub settings: Settings,
}

/// What to tell the user before an installer boot, if anything. netboot.xyz's menu is on the
/// terminal, but many of the kernels it starts (Debian's among them) put their console on the
/// screen only; and they never use hvc0, so with a virtio first console (a machine reinstalled to
/// netboot-xyz keeps its console) the terminal's keys go to hvc0 once the guest's driver is up and
/// the installer on ttyS0 hears nothing.
pub fn installer_hint(machine: &Machine, launch: &Launch) -> Option<String> {
    if machine.install != Some(Distro::NetbootXyz) || launch.source != BootSource::Installer {
        return None;
    }
    let name = &machine.name;
    let mut hints = Vec::new();
    if launch.settings.consoles.first() == Some(&ConsoleArg::Virtio) {
        hints.push(format!(
            "the installers netboot.xyz starts use ttyS0, and this machine's first console is \
             virtio, which takes the keyboard once the guest loads its driver: \
             `quick edit {name} --remove-console 0 --console serial` fixes that"
        ));
    }
    let screen = matches!(
        launch.settings.display,
        Some(DisplayArg::Framebuffer | DisplayArg::Both)
    );
    if !screen {
        hints.push(format!(
            "the installers netboot.xyz starts may show only on a screen: \
             `quick boot {name} --display both` gives the machine one"
        ));
    }
    (!hints.is_empty()).then(|| hints.join("\n"))
}

/// The distro's contribution to an installer boot, applied last so it never reaches the saved
/// file: its kernel arguments come before the user's, and its memory default stands in for an
/// unset one.
pub fn with_distro_defaults(mut settings: Settings, distro: Distro) -> Settings {
    if distro.bare_cmdline() {
        settings.cmdline.get_or_insert_with(String::new);
    }
    let distro_args = distro.cmdline();
    if !distro_args.is_empty() {
        settings.append = Some(match settings.append.take() {
            Some(user) => format!("{distro_args} {user}"),
            None => distro_args.to_string(),
        });
    }
    settings.memory.get_or_insert(distro.default_memory_mib());
    settings
}

/// A disk is blank, as far as `auto` can tell, when the start of it is all zeros: partition tables,
/// boot sectors and the first filesystem structures all live in the first 32 KiB.
const BLANK_CHECK_BYTES: u64 = 32 * 1024;

/// Read through the image's format: a udisk image's header is never zero, its guest bytes are.
/// `copy` is the disk `path` or a checkpoint's copy of it.
fn disk_is_blank(copy: &Path, path: &Path) -> Result<bool, String> {
    let start = images::read_start(copy, path, BLANK_CHECK_BYTES)?;
    Ok(start.iter().all(|byte| *byte == 0))
}

fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))
}

/// The hypervisor image and command line of one boot: the saved ones with the command line's
/// changes, which are not saved.
fn boot_hypervisor(
    machine: &Machine,
    args: &HypervisorArgs,
    remove: bool,
) -> Result<Option<(PathBuf, Option<String>)>, String> {
    let saved = machine.hypervisor.as_ref().filter(|_| !remove);
    let image = match (&args.hypervisor, saved) {
        (Some(path), _) => path.clone(),
        (None, Some(_)) => machine.hypervisor_path(),
        (None, None) if args.hypervisor_cmdline.is_some() => {
            return Err("--hypervisor-cmdline needs a hypervisor: give --hypervisor IMAGE".into());
        }
        (None, None) => return Ok(None),
    };
    let mut cmdline = saved.and_then(|saved| saved.cmdline.clone());
    set_or_clear(&mut cmdline, &args.hypervisor_cmdline);
    if machine.firmware != Firmware::Uefi {
        // `quick boot` has no --firmware to suggest.
        return Err(format!(
            "a hypervisor is booted by the UEFI firmware, and the machine's firmware is {}: \
             `quick edit {} --firmware uefi` first",
            machine.firmware.name(),
            machine.name
        ));
    }
    Ok(Some((image, cmdline)))
}

/// The machine's saved settings with this command line's overrides applied, which are not saved:
/// what a boot of it runs with.
pub fn boot_settings(
    machine: &Machine,
    hardware: &HardwareArgs,
    linux: &LinuxArgs,
    remove: &RemoveArgs,
) -> Result<Settings, String> {
    let mut settings = machine.settings.clone();
    settings.remove_devices(remove)?;
    settings.add(hardware, linux, attach_only(&hardware.disk_steps)?);
    Ok(settings)
}

/// A boot of a saved machine with this command line's overrides, which are not saved. Missing
/// installer artifacts (never fetched, or thrown away by `reinstall`) are fetched first.
///
/// Resuming a checkpoint, the choice between installer and disk is the one the machine's next
/// reboot makes, so it looks at the disk the resumed guest has, which is the checkpoint's copy:
/// the run puts it back only once the library has accepted the snapshot (`run::go_back`).
pub fn prepare_boot(
    machine: &Machine,
    hardware: &HardwareArgs,
    linux: &LinuxArgs,
    remove: &RemoveArgs,
    boot_from: Option<BootSource>,
    resume_from: Option<&Path>,
    fetch: impl FnMut(&str, &Path) -> Result<(), String>,
) -> Result<Launch, String> {
    let mut settings = boot_settings(machine, hardware, linux, remove)?;
    settings.jit_cache_file = Some(machine.jit_cache_path());
    let nvram = (machine.firmware == Firmware::Uefi).then(|| machine.nvram_path());
    let hypervisor = boot_hypervisor(machine, &linux.hypervisor, remove.remove_hypervisor)?;
    let files = machine_files(&settings, nvram.as_deref());
    let checkpoint = resume_from.filter(|path| checkpoints::is_checkpoint(path));
    if let Some(checkpoint) = checkpoint {
        checkpoints::sources(checkpoint)?;
        files.check_copies(checkpoint)?;
    }
    let installed = match (
        boot_from.unwrap_or(machine.boot_from),
        settings.disks.first(),
    ) {
        // The firmware boots the disc, whose boot sector boots the disk when it has an install on
        // it (Windows' "Press any key to boot from CD"), so every boot of such a machine is
        // the firmware's.
        _ if machine.install.is_none() => true,
        (BootSource::Installer, _) => false,
        (BootSource::Auto, first) => match first {
            Some(disk) => {
                let copy = checkpoint.map(|checkpoint| files.as_of(checkpoint, &disk.path));
                !disk_is_blank(copy.as_deref().unwrap_or(&disk.path), &disk.path)?
            }
            None => false,
        },
        (BootSource::Disk, Some(_)) => true,
        (BootSource::Disk, None) => return Err("the machine has no disk to boot".into()),
    };
    if installed {
        // The installed system's boot loader picks its kernel and starts it itself; the firmware
        // has nothing to hand to the hypervisor instead.
        if hypervisor.is_some() {
            let name = &machine.name;
            return Err(format!(
                "the disk has an install on it, and its boot loader cannot start under the \
                 hypervisor, which boots the installer's kernel as dom0: boot the installer \
                 (--boot-from installer), or the disk without the hypervisor \
                 (--remove-hypervisor; `quick edit {name} --remove-hypervisor` for good)"
            ));
        }
        if machine.firmware == Firmware::None {
            return Err(
                "firmware none cannot boot a disk; edit the machine to --firmware bios (a disk installed with none was installed without UEFI) or uefi"
                    .into(),
            );
        }
        // The boot loader on the disk decides the kernel and its arguments, and what memory the
        // installer needed is over.
        settings.memory.get_or_insert(DEFAULT_MEMORY_MIB);
        return Ok(Launch {
            source: BootSource::Disk,
            kernel: Vec::new(),
            initramfs: None,
            firmware: machine.firmware,
            nvram: (machine.firmware == Firmware::Uefi).then(|| machine.nvram_path()),
            hypervisor: None,
            settings,
        });
    }
    let install = machine.distro()?;
    installer_fits(
        install,
        machine.firmware,
        &machine.name,
        hypervisor.is_some(),
    )?;
    let artifacts = ensure_in(&machine.artifacts_dir(), install, false, fetch)?;
    Ok(Launch {
        source: BootSource::Installer,
        kernel: read_file(&artifacts.kernel)?,
        initramfs: artifacts.initramfs.as_deref().map(read_file).transpose()?,
        firmware: machine.firmware,
        // The installer writes the boot entries the installed system is found through.
        nvram: (machine.firmware == Firmware::Uefi).then(|| machine.nvram_path()),
        hypervisor: match hypervisor {
            Some((image, cmdline)) => Some(Hypervisor {
                image: read_file(&image)?,
                cmdline,
            }),
            None => None,
        },
        settings: with_distro_defaults(settings, install),
    })
}

/// The installer boot of `quick bootstrap`: `prepare_boot`'s installer with the rendered answer
/// files appended to its initramfs and their kernel arguments after the distro's and the user's.
/// The appended initramfs (which holds the password hashes) lives only in memory.
///
/// The library's reboot restarts in place with the same kernel and initramfs, which would run the
/// installer again: the run is ended at the reset instead, and `main` boots the disk itself once
/// the install has printed its completion marker.
pub fn bootstrap_launch(
    machine: &Machine,
    answers: &Answers,
    fetch: impl FnMut(&str, &Path) -> Result<(), String>,
) -> Result<Launch, String> {
    let answers = Answers {
        disk: match machine.settings.disk_bus.unwrap_or_default() {
            DiskBus::Virtio => InstallDisk::Virtio,
            DiskBus::Nvme => InstallDisk::Nvme,
            DiskBus::Ide | DiskBus::Sata => InstallDisk::Ata,
        },
        ..answers.clone()
    };
    let payload = render(machine.distro()?.try_into()?, &answers)?;
    let mut launch = prepare_boot(
        machine,
        &HardwareArgs::default(),
        &LinuxArgs::default(),
        &RemoveArgs::default(),
        Some(BootSource::Installer),
        None,
        fetch,
    )?;
    let base = launch.initramfs.take().unwrap_or_default();
    launch.initramfs = Some(append_to_initramfs(&base, &payload.files));
    let settings = &mut launch.settings;
    settings.append = Some(match settings.append.take() {
        Some(before) => format!("{before} {}", payload.cmdline),
        None => payload.cmdline,
    });
    settings.no_reboot = true;
    Ok(launch)
}

/// Fetches what is missing, for a machine that is not about to boot.
pub fn fetch_artifacts(
    machine: &Machine,
    fetch: impl FnMut(&str, &Path) -> Result<(), String>,
) -> Result<Artifacts, String> {
    ensure_in(&machine.artifacts_dir(), machine.distro()?, false, fetch)
}

/// Throws the artifacts away (the disk and the settings stay), optionally switches the distro and
/// replaces the saved bootstrap answers (`None` keeps them), and fetches the new artifacts.
pub fn reinstall(
    home: &Path,
    name: &str,
    install: Option<Distro>,
    bootstrap: Option<BootstrapRecord>,
    fetch: impl FnMut(&str, &Path) -> Result<(), String>,
) -> Result<Machine, String> {
    let mut machine = load(home, name)?;
    if install.is_some() {
        machine.install = install;
    }
    if bootstrap.is_some() {
        machine.bootstrap = bootstrap;
    }
    // Before anything changes: a refused reinstall leaves the machine, its boot and its artifacts
    // as they were.
    installer_fits(
        machine.distro()?,
        machine.firmware,
        name,
        machine.hypervisor.is_some(),
    )?;
    // A machine made from a disc has none of what the installer's kernel boot needs for it.
    refuse_unseen_cdroms(&machine.settings, machine.firmware, machine.install)?;
    machine.boot_from = BootSource::Installer;
    machine.save()?;
    let artifacts = machine.artifacts_dir();
    match fs::remove_dir_all(&artifacts) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => {
            return Err(format!("remove {}: {e}", artifacts.display()));
        }
        _ => {}
    }
    fetch_artifacts(&machine, fetch)?;
    Ok(machine)
}

/// Downloads the distro's current kernel and initramfs next to the old ones and swaps them in
/// only once both have arrived.
pub fn update_artifacts(
    home: &Path,
    name: &str,
    fetch: impl FnMut(&str, &Path) -> Result<(), String>,
) -> Result<Machine, String> {
    let machine = load(home, name)?;
    let staging = machine.dir.join(STAGING_DIR);
    let _ = fs::remove_dir_all(&staging);
    let fetched = ensure_in(&staging, machine.distro()?, true, fetch);
    if let Err(e) = fetched {
        let _ = fs::remove_dir_all(&staging);
        return Err(e);
    }
    let live = machine.artifacts_dir();
    let _ = fs::remove_dir_all(&live);
    fs::rename(&staging, &live).map_err(|e| format!("replace {}: {e}", live.display()))?;
    Ok(machine)
}

/// A machine's name and either the machine or why it could not be read.
pub type Listing = (String, Result<Machine, String>);

/// The saved machines by name, each either loaded or with the reason it could not be. A directory
/// without a `machine.toml` is not a machine and is skipped.
pub fn list(home: &Path) -> Result<Vec<Listing>, String> {
    let machines = home.join(MACHINES_DIR);
    let entries = match fs::read_dir(&machines) {
        Ok(entries) => entries,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("read {}: {e}", machines.display())),
    };
    let mut found = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("read {}: {e}", machines.display()))?;
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        if validate_name(&name).is_ok() && entry.path().join(MACHINE_FILE).is_file() {
            let machine = load(home, &name);
            found.push((name, machine));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(found)
}

/// One line per machine, columns aligned.
pub fn format_list(entries: &[Listing]) -> String {
    let width = entries
        .iter()
        .map(|(name, _)| name.len())
        .max()
        .unwrap_or(0);
    let distro_width = entries
        .iter()
        .filter_map(|(_, machine)| machine.as_ref().ok())
        .map(|machine| machine.install_name().len())
        .max()
        .unwrap_or(0);
    let mut out = String::new();
    for (name, machine) in entries {
        let line = match machine {
            Ok(machine) => {
                let settings = &machine.settings;
                let memory = settings.memory.unwrap_or(machine.default_memory_mib());
                format!(
                    "{:<distro_width$} {memory} MiB, {} disk(s), {} network(s)",
                    machine.install_name(),
                    settings.disks.len(),
                    settings.networks.len()
                )
            }
            Err(error) => format!("unreadable: {error}"),
        };
        out.push_str(&format!("{name:<width$}  {line}\n"));
    }
    out
}

/// `describe` plus where the machine lives and whether it can boot without downloading.
pub fn show(machine: &Machine) -> String {
    let artifacts = match machine.install {
        None => "none (it installs from its CD-ROM)",
        Some(install) => match artifacts_present(&machine.artifacts_dir(), install) {
            true => "fetched",
            false => "missing (the next boot downloads them)",
        },
    };
    let mut out = format!(
        "{}  directory {}\n  artifacts {artifacts}\n",
        describe(machine),
        machine.dir.display()
    );
    if machine.firmware == Firmware::Uefi {
        let nvram = machine.nvram_path();
        let state = match nvram.is_file() {
            true => "present",
            false => "not created yet (the first boot makes it)",
        };
        out.push_str(&format!("  nvram     {} {state}\n", nvram.display()));
    }
    out
}

/// What `delete` removes: the machine's directory, and with it the disk images made in it.
#[derive(Debug)]
pub struct Removal {
    pub dir: PathBuf,
    pub created_disks: Vec<PathBuf>,
}

/// Looks at what deleting `name` would remove. Only a directory holding a `machine.toml` counts,
/// so a name can never point this at some other directory; disks attached with `--disk` live
/// elsewhere and are never touched.
pub fn removal(home: &Path, name: &str) -> Result<Removal, String> {
    validate_name(name)?;
    let dir = home.join(MACHINES_DIR).join(name);
    if !dir.join(MACHINE_FILE).is_file() {
        return Err(format!("no machine named {name}"));
    }
    let mut created_disks: Vec<PathBuf> = fs::read_dir(&dir)
        .map_err(|e| format!("read {}: {e}", dir.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            let file = path.file_name().and_then(|f| f.to_str()).unwrap_or("");
            file.starts_with("disk-")
                && CREATED_DISK_EXTENSIONS
                    .iter()
                    .any(|extension| file.ends_with(&format!(".{extension}")))
        })
        .collect();
    created_disks.sort();
    Ok(Removal { dir, created_disks })
}

pub fn delete(removal: &Removal) -> Result<(), String> {
    fs::remove_dir_all(&removal.dir).map_err(|e| format!("remove {}: {e}", removal.dir.display()))
}

/// `vda`, `vdb`, ... for the disk at `index`: the order the guest sees them in.
fn guest_disk_name(index: usize) -> String {
    match index < MAX_DISK_LETTERS {
        true => format!("vd{}", char::from(b'a' + index as u8)),
        false => format!("disk {index}"),
    }
}

/// The machine as a numbered device list: the numbers are what `--remove-*` takes.
pub fn describe(machine: &Machine) -> String {
    let settings = &machine.settings;
    let mut out = format!(
        "machine {} (installs {})\n",
        machine.name,
        machine.install_name()
    );
    let memory = settings.memory.unwrap_or(machine.default_memory_mib());
    out.push_str(&format!("  memory    {memory} MiB\n"));
    if let Some(cpus) = settings.cpus {
        out.push_str(&format!("  cpus      {cpus}\n"));
    }
    if let Some(smt) = settings.smt {
        out.push_str(&format!("  smt       {}\n", if smt { "on" } else { "off" }));
    }
    if let Some(smp) = settings.smp {
        out.push_str(&format!("  smp       {smp:?}\n").to_lowercase());
    }
    let boot = match machine.boot_from {
        BootSource::Auto => "auto (the disk once an install is on it, else the installer)",
        BootSource::Installer => "installer",
        BootSource::Disk => "disk",
    };
    out.push_str(&format!("  boots     {boot}\n"));
    out.push_str(&format!("  firmware  {}\n", machine.firmware.name()));
    if let Some(base) = settings.base {
        out.push_str(&format!("  base      {}\n", base.name()));
    }
    let devices = [
        (settings.acpi == Some(false), "no ACPI"),
        (settings.i8042 == Some(true), "i8042"),
        (settings.usb == Some(true), "USB"),
        (settings.vga == Some(true), "VGA"),
        (settings.tpm, "TPM"),
        (settings.secure_boot, "Secure Boot"),
    ];
    let devices: Vec<_> = devices
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, name)| *name)
        .collect();
    if !devices.is_empty() {
        out.push_str(&format!("  devices   {}\n", devices.join(", ")));
    }
    if let Some(hypervisor) = &machine.hypervisor {
        out.push_str(&format!(
            "  hypervisor {}, with the installer's kernel as dom0\n",
            hypervisor.source_name
        ));
        if let Some(cmdline) = &hypervisor.cmdline {
            out.push_str(&format!("             command line {cmdline}\n"));
        }
    }
    let display = settings.display.unwrap_or_default();
    match display {
        DisplayArg::Serial => {}
        DisplayArg::Framebuffer => out.push_str("  display   framebuffer (the console)\n"),
        DisplayArg::Both => out.push_str("  display   framebuffer (the terminal is the console)\n"),
    }
    let input = settings.input.unwrap_or(display.has_screen());
    if input != display.has_screen() {
        let state = if input { "keyboard and tablet" } else { "none" };
        out.push_str(&format!("  input     {state}\n"));
    }
    for (index, disk) in settings.disks.iter().enumerate() {
        let mode = if disk.read_only { "ro" } else { "rw" };
        let name = match settings.disk_bus.unwrap_or_default() {
            DiskBus::Ide => "ide".to_string(),
            // A controller per disk, one namespace each.
            DiskBus::Nvme => format!("nvme{index}n1"),
            DiskBus::Virtio => guest_disk_name(index),
            DiskBus::Sata => "sata".to_string(),
        };
        out.push_str(&format!(
            "  disk {index}    {name} {} ({mode})\n",
            disk.path.display()
        ));
    }
    for (index, path) in settings.cdroms.iter().enumerate() {
        out.push_str(&format!("  cdrom {index}   {}\n", path.display()));
    }
    for (index, nic) in settings.networks.iter().enumerate() {
        let link = match &nic.link {
            None => "no link".to_string(),
            Some(NetLink::User) => "link user".to_string(),
            Some(NetLink::Loop) => "link loop".to_string(),
            Some(NetLink::Udp(spec)) => format!("link udp {spec}"),
        };
        let model = match nic.model {
            NetModel::Virtio => "virtio",
            NetModel::E1000e => "e1000e",
        };
        out.push_str(&format!("  network {index} {model}, {link}\n"));
    }
    for (index, console) in settings.consoles.iter().enumerate() {
        let kind = match console {
            ConsoleArg::Serial => "serial",
            ConsoleArg::Virtio => "virtio",
        };
        out.push_str(&format!("  console {index} {kind}\n"));
    }
    out
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::args::Base;
    use crate::test_support::{EnvGuard, TempDir, snapshot_header};
    use crate::{Cmd, QuickCmd, parse_cli};

    const MIB: u64 = 1 << MIB_SHIFT;

    fn env_of<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            pairs
                .iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        }
    }

    /// The hardware and Linux arguments a `quick create` command line parses to.
    fn create_args(extra: &[&str]) -> (HardwareArgs, LinuxArgs) {
        let mut argv = vec!["uemulator", "quick", "create", "m", "--install", "alpine"];
        argv.extend_from_slice(extra);
        match parse_cli(argv).unwrap().cmd {
            Cmd::Quick {
                cmd: QuickCmd::Create {
                    hardware, linux, ..
                },
            } => (hardware, linux),
            _ => unreachable!(),
        }
    }

    fn edit_args(extra: &[&str]) -> (HardwareArgs, LinuxArgs, RemoveArgs) {
        let mut argv = vec!["uemulator", "quick", "edit", "m"];
        argv.extend_from_slice(extra);
        match parse_cli(argv).unwrap().cmd {
            Cmd::Quick {
                cmd:
                    QuickCmd::Edit {
                        hardware,
                        linux,
                        remove,
                        ..
                    },
            } => (hardware, linux, remove),
            _ => unreachable!(),
        }
    }

    fn boot_args(extra: &[&str]) -> (HardwareArgs, LinuxArgs, RemoveArgs) {
        let mut argv = vec!["uemulator", "quick", "boot", "m"];
        argv.extend_from_slice(extra);
        match parse_cli(argv).unwrap().cmd {
            Cmd::Quick {
                cmd:
                    QuickCmd::Boot {
                        hardware,
                        linux,
                        remove,
                        ..
                    },
            } => (hardware, linux, remove),
            _ => unreachable!(),
        }
    }

    fn create_machine(home: &Path, extra: &[&str]) -> Machine {
        let (hardware, linux) = create_args(extra);
        create(
            home,
            "m",
            Some(Distro::Alpine),
            &hardware,
            &linux,
            None,
            None,
            None,
        )
        .unwrap()
    }

    /// Records every requested URL and writes the URL itself as the file contents.
    struct FakeFetcher {
        urls: RefCell<Vec<String>>,
        fail_on: Option<&'static str>,
    }

    impl FakeFetcher {
        fn new() -> Self {
            FakeFetcher {
                urls: RefCell::new(Vec::new()),
                fail_on: None,
            }
        }

        fn fetch(&self, url: &str, dest: &Path) -> Result<(), String> {
            self.urls.borrow_mut().push(url.to_string());
            if self.fail_on.is_some_and(|needle| url.contains(needle)) {
                return Err(format!("download of {url} failed: injected"));
            }
            fs::write(dest, url).map_err(|e| e.to_string())
        }

        fn count(&self) -> usize {
            self.urls.borrow().len()
        }
    }

    #[test]
    fn home_prefers_uemulator_home() {
        let env = [("UEMULATOR_HOME", "/data/emu"), ("HOME", "/home/me")];
        assert_eq!(home_from(env_of(&env)).unwrap(), PathBuf::from("/data/emu"));
    }

    /// `machine.toml` keeps the paths of the disks made under the home, so a relative one would
    /// boot only from the directory the machine was created in.
    #[test]
    fn a_relative_home_is_made_absolute_and_an_empty_one_is_unset() {
        let env = [("UEMULATOR_HOME", "scratch/emu"), ("HOME", "/home/me")];
        assert_eq!(
            home_from(env_of(&env)).unwrap(),
            std::env::current_dir().unwrap().join("scratch/emu")
        );
        let env = [("UEMULATOR_HOME", ""), ("HOME", "/home/me")];
        assert_eq!(
            home_from(env_of(&env)).unwrap(),
            PathBuf::from("/home/me/.uemulator")
        );
    }

    #[test]
    fn home_falls_back_to_dot_uemulator_under_home() {
        let env = [("HOME", "/home/me")];
        assert_eq!(
            home_from(env_of(&env)).unwrap(),
            PathBuf::from("/home/me/.uemulator")
        );
    }

    #[test]
    fn home_without_any_variable_is_an_error() {
        assert_eq!(home_from(env_of(&[])).unwrap_err(), "HOME not set");
    }

    #[test]
    fn uemulator_home_works_without_home() {
        let dir = if cfg!(windows) {
            "C:\\emu"
        } else {
            "/data/emu"
        };
        let env = [("UEMULATOR_HOME", dir)];
        assert_eq!(home_from(env_of(&env)).unwrap(), PathBuf::from(dir));
    }

    #[test]
    fn real_home_reads_the_process_environment() {
        let _env = EnvGuard::set(&[("UEMULATOR_HOME", Some("/tmp/uemulator-env-home"))]);
        assert_eq!(home().unwrap(), PathBuf::from("/tmp/uemulator-env-home"));
    }

    #[test]
    fn machine_names_cannot_name_another_directory() {
        for good in ["test", "a", "alpine-4.0_x", "7up", "A.b"] {
            assert!(validate_name(good).is_ok(), "{good}");
        }
        for bad in [
            "",
            ".",
            "..",
            ".hidden",
            "-rf",
            "a/b",
            "../x",
            "a\\b",
            "sp ace",
            "ünï",
            &"x".repeat(MAX_NAME_LEN + 1),
        ] {
            assert!(validate_name(bad).is_err(), "{bad:?}");
        }
        assert!(validate_name(&"x".repeat(MAX_NAME_LEN)).is_ok());
    }

    #[test]
    fn create_makes_the_directory_the_config_and_the_default_devices() {
        let home = TempDir::new("machines-create");
        let machine = create_machine(home.path(), &[]);
        let dir = home.path().join("machines/m");
        assert_eq!(machine.dir, dir);
        assert!(dir.join(MACHINE_FILE).is_file());
        // The app's size for an install (`Presets.easyDiskGib`). Debian 13's guided partitioning
        // refused 8 GiB under UEFI ("Unable to satisfy all constraints on the partition").
        assert_eq!(disk_size(&dir.join("disk-0.udisk")), 64 * 1024 * MIB);
        let settings = load(home.path(), "m").unwrap().settings;
        assert_eq!(
            settings.disks,
            vec![DiskSpec {
                path: dir.join("disk-0.udisk"),
                read_only: false
            }]
        );
        assert_eq!(
            settings.networks,
            vec![Nic {
                model: NetModel::Virtio,
                link: Some(NetLink::User)
            }]
        );
        assert_eq!(settings.consoles, vec![ConsoleArg::Virtio]);
        assert_eq!(settings.memory, None);
        assert_eq!(
            load(home.path(), "m").unwrap().install,
            Some(Distro::Alpine)
        );
    }

    #[test]
    fn create_keeps_what_the_command_line_chose_instead_of_the_defaults() {
        let home = TempDir::new("machines-create-chosen");
        let machine = create_machine(
            home.path(),
            &[
                "--memory",
                "512",
                "--create-disk",
                "16",
                "--network",
                "virtio",
                "--network-link-loop",
                "--console",
                "serial",
                "--append",
                "quiet",
                "--no-reboot",
                "--disable-jit",
            ],
        );
        let settings = load(home.path(), "m").unwrap().settings;
        assert_eq!(settings, machine.settings);
        assert_eq!(settings.memory, Some(512));
        assert_eq!(settings.disks.len(), 1);
        assert_eq!(disk_size(&settings.disks[0].path), 16 * MIB);
        assert_eq!(
            settings.networks,
            vec![Nic {
                model: NetModel::Virtio,
                link: Some(NetLink::Loop)
            }]
        );
        assert_eq!(settings.consoles, vec![ConsoleArg::Serial]);
        assert_eq!(settings.append.as_deref(), Some("quiet"));
        assert!(settings.no_reboot && settings.disable_jit);
    }

    #[test]
    fn set_boot_from_keeps_an_edit_made_while_the_machine_ran() {
        let home = TempDir::new("machines-boot-from-edit");
        let mut running = create_machine(home.path(), &[]);
        let (hardware, linux) = create_args(&["--memory", "4096"]);
        edit(
            home.path(),
            "m",
            &hardware,
            &linux,
            &RemoveArgs::default(),
            None,
            None,
        )
        .unwrap();
        running.set_boot_from(BootSource::Installer).unwrap();
        let saved = load(home.path(), "m").unwrap();
        assert_eq!(saved.boot_from, BootSource::Installer);
        assert_eq!(saved.settings.memory, Some(4096));
        // The disk boot that follows runs with the edit too.
        assert_eq!(running.settings.memory, Some(4096));
    }

    #[test]
    fn create_refuses_an_existing_name_and_leaves_it_alone() {
        let home = TempDir::new("machines-create-twice");
        create_machine(home.path(), &[]);
        let (hardware, linux) = create_args(&["--memory", "99"]);
        let error = create(
            home.path(),
            "m",
            Some(Distro::Debian),
            &hardware,
            &linux,
            None,
            None,
            None,
        )
        .err()
        .unwrap();
        assert!(error.contains("already exists"), "{error}");
        let kept = load(home.path(), "m").unwrap();
        assert_eq!(kept.install, Some(Distro::Alpine));
        assert_eq!(kept.settings.memory, None);
    }

    #[test]
    fn a_failed_create_leaves_no_directory_behind() {
        let home = TempDir::new("machines-create-fail");
        let missing = home.path().join("missing.img");
        let (hardware, linux) =
            create_args(&["--create-disk", "1", "--disk", &missing.to_string_lossy()]);
        let error = create(
            home.path(),
            "m",
            Some(Distro::Alpine),
            &hardware,
            &linux,
            None,
            None,
            None,
        )
        .err()
        .unwrap();
        assert!(error.starts_with("disk "), "{error}");
        assert!(!home.path().join("machines/m").exists());
    }

    #[test]
    fn a_missing_disk_is_reported_before_any_image_is_created() {
        let dir = TempDir::new("machines-disk-order");
        let missing = dir.path().join("missing.img");
        let steps = [
            DiskStep::Create { mib: 1 },
            DiskStep::Attach(DiskSpec {
                path: missing,
                read_only: false,
            }),
        ];
        assert!(persist_disks(dir.path(), &steps).is_err());
        assert!(!dir.path().join("disk-0.udisk").exists());
    }

    #[test]
    fn disks_keep_command_line_order_and_attached_paths_become_absolute() {
        let home = TempDir::new("machines-disk-interleave");
        let existing = home.path().join("existing.img");
        fs::write(&existing, b"x").unwrap();
        let other = home.path().join("other.img");
        fs::write(&other, b"y").unwrap();
        let existing_arg = existing.to_string_lossy().into_owned();
        let other_arg = format!("{},ro", other.to_string_lossy());
        let machine = create_machine(
            home.path(),
            &[
                "--disk",
                &existing_arg,
                "--create-disk",
                "2",
                "--disk",
                &other_arg,
                "--create-disk",
                "3",
            ],
        );
        let disks = &machine.settings.disks;
        let dir = home.path().join("machines/m");
        assert_eq!(disks.len(), 4);
        assert_eq!(disks[0].path, fs::canonicalize(&existing).unwrap());
        assert_eq!(disks[1].path, dir.join("disk-0.udisk"));
        assert_eq!(disks[2].path, fs::canonicalize(&other).unwrap());
        assert!(disks[2].read_only);
        assert_eq!(disks[3].path, dir.join("disk-1.udisk"));
        assert_eq!(disk_size(&disks[1].path), 2 * MIB);
        assert_eq!(disk_size(&disks[3].path), 3 * MIB);
    }

    #[test]
    fn a_created_disk_never_reuses_the_name_of_a_detached_image() {
        let home = TempDir::new("machines-disk-names");
        create_machine(home.path(), &[]);
        let (hardware, linux, remove) = edit_args(&["--remove-disk", "0", "--create-disk", "1"]);
        let edited = edit(home.path(), "m", &hardware, &linux, &remove, None, None).unwrap();
        let dir = home.path().join("machines/m");
        assert_eq!(edited.detached.len(), 1);
        assert_eq!(edited.detached[0].path, dir.join("disk-0.udisk"));
        assert!(
            dir.join("disk-0.udisk").exists(),
            "detaching must not delete the image"
        );
        assert_eq!(edited.machine.settings.disks.len(), 1);
        assert_eq!(
            edited.machine.settings.disks[0].path,
            dir.join("disk-1.udisk")
        );
    }

    #[test]
    fn edit_removes_before_adding_and_saves() {
        let home = TempDir::new("machines-edit");
        create_machine(home.path(), &["--create-disk", "1", "--create-disk", "1"]);
        let (hardware, linux, remove) = edit_args(&[
            "--memory",
            "256",
            "--remove-disk",
            "1",
            "--remove-network",
            "0",
            "--network",
            "virtio",
            "--network-link-udp",
            "a,b",
            "--create-disk",
            "4",
        ]);
        let edited = edit(home.path(), "m", &hardware, &linux, &remove, None, None).unwrap();
        let reloaded = load(home.path(), "m").unwrap().settings;
        assert_eq!(reloaded, edited.machine.settings);
        assert_eq!(reloaded.memory, Some(256));
        let dir = home.path().join("machines/m");
        assert_eq!(
            reloaded
                .disks
                .iter()
                .map(|d| d.path.clone())
                .collect::<Vec<_>>(),
            vec![dir.join("disk-0.udisk"), dir.join("disk-2.udisk")]
        );
        assert_eq!(
            reloaded.networks,
            vec![Nic {
                model: NetModel::Virtio,
                link: Some(NetLink::Udp("a,b".into()))
            }]
        );
    }

    #[test]
    fn adding_an_e1000e_nic_gives_the_machines_other_nics_its_model() {
        let home = TempDir::new("machines-edit-nic-model");
        create_machine(home.path(), &["--network", "virtio"]);
        let edited = edit_with(home.path(), &["--network", "e1000e"], None).unwrap();
        let models: Vec<_> = edited
            .machine
            .settings
            .networks
            .iter()
            .map(|n| n.model)
            .collect();
        assert_eq!(models, vec![NetModel::E1000e, NetModel::E1000e]);
        assert_eq!(load(home.path(), "m").unwrap().settings.networks.len(), 2);
    }

    #[test]
    fn a_line_mixing_nic_models_is_refused_and_saves_nothing() {
        let home = TempDir::new("machines-edit-nic-mix");
        create_machine(home.path(), &["--network", "virtio"]);
        let error = edit_with(
            home.path(),
            &["--network", "virtio", "--network", "e1000e"],
            None,
        )
        .err()
        .unwrap();
        assert!(error.contains("same model"), "{error}");
        let saved = load(home.path(), "m").unwrap().settings.networks;
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].model, NetModel::Virtio);
    }

    #[test]
    fn edit_with_a_bad_index_changes_nothing_and_makes_nothing() {
        let home = TempDir::new("machines-edit-bad");
        create_machine(home.path(), &[]);
        let before = fs::read_to_string(home.path().join("machines/m/machine.toml")).unwrap();
        let (hardware, linux, remove) =
            edit_args(&["--remove-disk", "5", "--create-disk", "1", "--memory", "99"]);
        let error = edit(home.path(), "m", &hardware, &linux, &remove, None, None)
            .err()
            .unwrap();
        assert_eq!(error, "--remove-disk 5: there is 1 disk, numbered 0");
        assert_eq!(
            fs::read_to_string(home.path().join("machines/m/machine.toml")).unwrap(),
            before
        );
        assert!(!home.path().join("machines/m/disk-1.udisk").exists());
    }

    #[test]
    fn edit_can_turn_a_saved_flag_back_off_and_clear_a_string() {
        let home = TempDir::new("machines-edit-off");
        create_machine(
            home.path(),
            &["--disable-jit", "--no-reboot", "--cmdline", "root=/dev/vda"],
        );
        let (hardware, linux, remove) =
            edit_args(&["--disable-jit=false", "--no-reboot=false", "--cmdline", ""]);
        let settings = edit(home.path(), "m", &hardware, &linux, &remove, None, None)
            .unwrap()
            .machine
            .settings;
        assert!(!settings.disable_jit && !settings.no_reboot);
        assert_eq!(settings.cmdline, None);
    }

    #[test]
    fn a_boot_overrides_the_saved_host_mmu_mode_for_that_run_only() {
        use crate::args::HostMmuArg;
        let home = TempDir::new("machines-host-mmu");
        create_machine(home.path(), &["--host-mmu", "off"]);
        let machine = load(home.path(), "m").unwrap();
        assert_eq!(machine.settings.host_mmu, Some(HostMmuArg::Off));
        let (hardware, linux, remove) = boot_args(&["--host-mmu", "on"]);
        let run = boot_settings(&machine, &hardware, &linux, &remove).unwrap();
        assert_eq!(run.host_mmu, Some(HostMmuArg::On));
        let saved = || load(home.path(), "m").unwrap().settings.host_mmu;
        assert_eq!(saved(), Some(HostMmuArg::Off));
        let (hardware, linux, remove) = edit_args(&["--host-mmu", "auto"]);
        edit(home.path(), "m", &hardware, &linux, &remove, None, None).unwrap();
        assert_eq!(saved(), Some(HostMmuArg::Auto));
    }

    #[test]
    fn edit_of_a_missing_machine_says_how_to_create_it() {
        let home = TempDir::new("machines-edit-missing");
        let (hardware, linux, remove) = edit_args(&[]);
        let error = edit(home.path(), "m", &hardware, &linux, &remove, None, None)
            .err()
            .unwrap();
        assert!(error.contains("no machine named m"), "{error}");
        assert!(error.contains("quick create m --install"), "{error}");
    }

    #[test]
    fn a_corrupt_machine_file_names_the_file() {
        let home = TempDir::new("machines-corrupt");
        create_machine(home.path(), &[]);
        let path = home.path().join("machines/m/machine.toml");
        fs::write(&path, "install = 5").unwrap();
        let error = load(home.path(), "m").err().unwrap();
        assert!(
            error.contains(&path.to_string_lossy().into_owned()),
            "{error}"
        );
    }

    #[test]
    fn boot_overrides_are_applied_to_the_launch_and_not_saved() {
        let home = TempDir::new("machines-boot-override");
        let machine = create_machine(home.path(), &["--memory", "512"]);
        let extra = home.path().join("installer.iso");
        fs::write(&extra, b"iso").unwrap();
        let extra_arg = format!("{},ro", extra.to_string_lossy());
        let (hardware, linux, remove) = boot_args(&[
            "--memory",
            "1024",
            "--disk",
            &extra_arg,
            "--remove-console",
            "0",
            "--console",
            "serial",
        ]);
        let fetcher = FakeFetcher::new();
        let launch = prepare_boot(&machine, &hardware, &linux, &remove, None, None, |u, d| {
            fetcher.fetch(u, d)
        })
        .unwrap();
        assert_eq!(launch.settings.memory, Some(1024));
        assert_eq!(launch.settings.disks.len(), 2);
        assert!(launch.settings.disks[1].read_only);
        assert_eq!(launch.settings.consoles, vec![ConsoleArg::Serial]);
        let saved = load(home.path(), "m").unwrap().settings;
        assert_eq!(saved.memory, Some(512));
        assert_eq!(saved.disks.len(), 1);
        assert_eq!(saved.consoles, vec![ConsoleArg::Virtio]);
    }

    #[test]
    fn a_disc_no_firmware_would_see_is_refused_at_create_and_edit() {
        let home = TempDir::new("machines-unseen-cdrom");
        let iso = home.path().join("xp.iso");
        fs::write(&iso, [0u8; 2048]).unwrap();
        let iso_arg = iso.display().to_string();
        let (hardware, linux) = create_args(&["--cdrom", &iso_arg]);
        let error = create(home.path(), "m", None, &hardware, &linux, None, None, None)
            .err()
            .unwrap();
        assert!(error.contains("--base legacy"), "{error}");
        assert!(!home.path().join("machines/m").exists());
        // The IDE controller alone is no help to a machine the UEFI firmware boots at every boot.
        let (hardware, linux) = create_args(&["--cdrom", &iso_arg, "--disk-bus", "ide"]);
        let error = create(
            home.path(),
            "ide",
            None,
            &hardware,
            &linux,
            None,
            None,
            None,
        )
        .err()
        .unwrap();
        assert!(error.contains("--firmware bios"), "{error}");
        assert!(!home.path().join("machines/ide").exists());
        create(
            home.path(),
            "ide",
            None,
            &hardware,
            &linux,
            None,
            Some(Firmware::Bios),
            None,
        )
        .unwrap();
        // Moving such a machine off the BIOS is refused too.
        let (hardware, linux, remove) = edit_args(&[]);
        let error = edit(
            home.path(),
            "ide",
            &hardware,
            &linux,
            &remove,
            None,
            Some(Firmware::Uefi),
        )
        .err()
        .unwrap();
        assert!(error.contains("--firmware bios"), "{error}");
        assert_eq!(load(home.path(), "ide").unwrap().firmware, Firmware::Bios);
        // A distro's installer is entered as a kernel, which sees a disc on the IDE controller
        // alone: the BIOS is not enough for it.
        let (hardware, linux) = create_args(&["--cdrom", &iso_arg]);
        let error = create(
            home.path(),
            "inst",
            Some(Distro::Alpine),
            &hardware,
            &linux,
            None,
            Some(Firmware::Bios),
            None,
        )
        .err()
        .unwrap();
        assert!(error.contains("--disk-bus ide"), "{error}");
        assert!(!home.path().join("machines/inst").exists());
        let (hardware, linux) = create_args(&["--base", "legacy", "--cdrom", &iso_arg]);
        create(
            home.path(),
            "inst",
            Some(Distro::Alpine),
            &hardware,
            &linux,
            None,
            Some(Firmware::Bios),
            None,
        )
        .unwrap();
        // A disc machine given a distro by `quick reinstall` is a machine the installer's kernel
        // boot cannot give its disc: refused before anything changes.
        let (hardware, linux) = create_args(&["--cdrom", &iso_arg]);
        create(
            home.path(),
            "disc",
            None,
            &hardware,
            &linux,
            None,
            Some(Firmware::Bios),
            None,
        )
        .unwrap();
        let error = reinstall(home.path(), "disc", Some(Distro::Debian), None, |_, _| {
            panic!("nothing is fetched for a refused reinstall")
        })
        .err()
        .unwrap();
        assert!(error.contains("--disk-bus ide"), "{error}");
        assert_eq!(load(home.path(), "disc").unwrap().install, None);
        // A machine without one refuses an edit that adds a disc.
        create_machine(home.path(), &[]);
        let (hardware, linux, remove) = edit_args(&["--cdrom", &iso_arg]);
        let error = edit(home.path(), "m", &hardware, &linux, &remove, None, None)
            .err()
            .unwrap();
        assert!(error.contains("--disk-bus"), "{error}");
        assert!(load(home.path(), "m").unwrap().settings.cdroms.is_empty());
        // The UEFI firmware reads a disc on the AHCI controller, which SATA and NVMe disks bring.
        for bus in ["sata", "nvme"] {
            let (hardware, linux) = create_args(&["--cdrom", &iso_arg, "--disk-bus", bus]);
            create(home.path(), bus, None, &hardware, &linux, None, None, None).unwrap();
        }
    }

    #[test]
    fn a_machine_made_from_a_disc_boots_it_through_its_firmware_and_fetches_nothing() {
        let home = TempDir::new("machines-cdrom");
        let iso = home.path().join("xp.iso");
        fs::write(&iso, [0u8; 2048]).unwrap();
        let iso_arg = iso.display().to_string();
        let (hardware, linux) = create_args(&["--base", "legacy", "--cdrom", &iso_arg]);
        let machine = create(
            home.path(),
            "m",
            None,
            &hardware,
            &linux,
            None,
            Some(Base::Legacy.firmware()),
            None,
        )
        .unwrap();
        let saved = load(home.path(), "m").unwrap();
        assert_eq!(saved.install, None);
        assert_eq!(saved.firmware, Firmware::Bios);
        assert_eq!(saved.settings.base, Some(Base::Legacy));
        assert_eq!(saved.settings.consoles, vec![ConsoleArg::Serial]);
        let described = describe(&saved);
        for line in [
            "installs cdrom",
            "base      legacy",
            "no ACPI, i8042, VGA",
            "disk 0    ide",
        ] {
            assert!(described.contains(line), "{line}: {described}");
        }
        assert!(
            described.contains(&format!("cdrom 0   {}", iso.display())),
            "{described}"
        );
        let (hardware, linux, remove) = boot_args(&[]);
        let fetcher = FakeFetcher::new();
        let launch = prepare_boot(&machine, &hardware, &linux, &remove, None, None, |u, d| {
            fetcher.fetch(u, d)
        })
        .unwrap();
        assert_eq!(fetcher.count(), 0);
        assert_eq!(
            launch.source,
            BootSource::Disk,
            "the disk is blank, the disc boots"
        );
        assert!(launch.kernel.is_empty());
        assert_eq!(launch.firmware, Firmware::Bios);
        assert_eq!(launch.settings.cdroms, vec![iso]);
        let refused = fetch_artifacts(&machine, |u, d| fetcher.fetch(u, d))
            .err()
            .unwrap();
        assert!(refused.contains("installs from its CD-ROM"), "{refused}");
    }

    #[test]
    fn a_netboot_install_under_secure_boot_is_refused_before_the_machine_exists() {
        let home = TempDir::new("machines-secure-boot-netboot");
        let (hardware, linux) = create_args(&["--base", "modern"]);
        let create_with = |hardware: &HardwareArgs| {
            create(
                home.path(),
                "m",
                Some(Distro::Alpine),
                hardware,
                &linux,
                None,
                None,
                None,
            )
        };
        let refused = create_with(&hardware).err().unwrap();
        assert!(refused.contains("--secure-boot=false"), "{refused}");
        assert!(!exists(home.path(), "m"));
        let (hardware, _) = create_args(&["--base", "modern", "--secure-boot=false"]);
        let machine = create_with(&hardware).unwrap();
        assert!(machine.settings.tpm && machine.settings.usb == Some(true));
    }

    #[test]
    fn a_machine_needs_a_distro_or_a_disc_to_install_from() {
        let home = TempDir::new("machines-no-install");
        let (hardware, linux) = create_args(&[]);
        let refused = create(home.path(), "m", None, &hardware, &linux, None, None, None)
            .err()
            .unwrap();
        assert!(refused.contains("--cdrom ISO"), "{refused}");
        assert!(!exists(home.path(), "m"), "nothing is left behind");
    }

    #[test]
    fn a_netboot_xyz_machine_boots_its_efi_image_bare_through_uefi_on_a_serial_console() {
        let home = TempDir::new("machines-netboot-xyz");
        let (hardware, linux) = create_args(&["--append", "quiet"]);
        let machine = create(
            home.path(),
            "m",
            Some(Distro::NetbootXyz),
            &hardware,
            &linux,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(machine.settings.consoles, vec![ConsoleArg::Serial]);
        assert_eq!(machine.firmware, Firmware::Uefi);
        let (hardware, linux, remove) = boot_args(&[]);
        let fetcher = FakeFetcher::new();
        let launch = prepare_boot(&machine, &hardware, &linux, &remove, None, None, |u, d| {
            fetcher.fetch(u, d)
        })
        .unwrap();
        assert_eq!(fetcher.count(), 1);
        assert_eq!(launch.kernel, Distro::NetbootXyz.source_urls().0.as_bytes());
        assert_eq!(launch.initramfs, None);
        // No library default `console=`: iPXE runs its load options as a script. The user's own
        // arguments still go where they asked.
        assert_eq!(launch.settings.cmdline.as_deref(), Some(""));
        assert_eq!(launch.settings.append.as_deref(), Some("quiet"));
        assert_eq!(
            launch.settings.memory,
            Some(Distro::NetbootXyz.default_memory_mib())
        );
    }

    #[test]
    fn a_netboot_xyz_boot_without_a_screen_says_how_to_get_one() {
        let home = TempDir::new("machines-netboot-xyz-hint");
        let (hardware, linux) = create_args(&[]);
        let machine = create(
            home.path(),
            "m",
            Some(Distro::NetbootXyz),
            &hardware,
            &linux,
            None,
            None,
            None,
        )
        .unwrap();
        let fetcher = FakeFetcher::new();
        let launch_with = |extra: &[&str]| {
            let (hardware, linux, remove) = boot_args(extra);
            prepare_boot(&machine, &hardware, &linux, &remove, None, None, |u, d| {
                fetcher.fetch(u, d)
            })
            .unwrap()
        };
        let bare = launch_with(&[]);
        assert!(
            installer_hint(&machine, &bare)
                .unwrap()
                .contains("--display both")
        );
        let screen = launch_with(&["--display", "both"]);
        assert_eq!(installer_hint(&machine, &screen), None);
        let alpine = create_machine(&home.path().join("other"), &[]);
        let launch = prepare_boot(
            &alpine,
            &boot_args(&[]).0,
            &boot_args(&[]).1,
            &boot_args(&[]).2,
            None,
            None,
            |u, d| fetcher.fetch(u, d),
        )
        .unwrap();
        assert_eq!(installer_hint(&alpine, &launch), None);
        let virtio = launch_with(&[
            "--remove-console",
            "0",
            "--console",
            "virtio",
            "--display",
            "both",
        ]);
        let hint = installer_hint(&machine, &virtio).unwrap();
        assert!(
            hint.contains("--remove-console 0 --console serial"),
            "{hint}"
        );
        assert!(!hint.contains("--display both"), "{hint}");
    }

    #[test]
    fn a_netboot_xyz_installer_is_refused_without_the_uefi_firmware() {
        let home = TempDir::new("machines-netboot-xyz-bios");
        let (hardware, linux) = create_args(&[]);
        let mut machine = create(
            home.path(),
            "m",
            Some(Distro::NetbootXyz),
            &hardware,
            &linux,
            None,
            None,
            None,
        )
        .unwrap();
        // Only `quick edit` or a hand-edited file gets a machine here: `create` refuses it.
        machine.firmware = Firmware::Bios;
        let (hardware, linux, remove) = boot_args(&[]);
        let fetcher = FakeFetcher::new();
        let error = prepare_boot(&machine, &hardware, &linux, &remove, None, None, |u, d| {
            fetcher.fetch(u, d)
        })
        .err()
        .unwrap();
        assert!(error.contains("--firmware uefi"), "{error}");
        assert_eq!(
            fetcher.count(),
            0,
            "nothing fetched for a boot that cannot run"
        );
    }

    #[test]
    fn creating_a_netboot_xyz_machine_without_the_uefi_firmware_leaves_nothing() {
        let home = TempDir::new("machines-netboot-xyz-create");
        for firmware in [Firmware::Bios, Firmware::None] {
            let (hardware, linux) = create_args(&[]);
            let error = create(
                home.path(),
                "m",
                Some(Distro::NetbootXyz),
                &hardware,
                &linux,
                None,
                Some(firmware),
                None,
            )
            .err()
            .unwrap();
            assert!(error.contains("--firmware uefi"), "{error}");
            assert!(!home.path().join("machines/m").exists());
        }
    }

    #[test]
    fn a_refused_reinstall_to_netboot_xyz_changes_nothing() {
        let home = TempDir::new("machines-netboot-xyz-reinstall");
        let mut machine = create_machine(home.path(), &[]);
        machine.firmware = Firmware::Bios;
        machine.save().unwrap();
        let fetcher = FakeFetcher::new();
        fetch_artifacts(&machine, |u, d| fetcher.fetch(u, d)).unwrap();
        let before = fs::read_to_string(machine.dir.join(MACHINE_FILE)).unwrap();
        let error = reinstall(home.path(), "m", Some(Distro::NetbootXyz), None, |u, d| {
            fetcher.fetch(u, d)
        })
        .err()
        .unwrap();
        assert!(error.contains("--firmware uefi"), "{error}");
        assert_eq!(
            fs::read_to_string(machine.dir.join(MACHINE_FILE)).unwrap(),
            before
        );
        assert!(machine.artifacts_dir().join("vmlinuz-virt").is_file());
    }

    #[test]
    fn booting_fetches_missing_artifacts_once_and_uses_the_distro_defaults() {
        let home = TempDir::new("machines-boot-fetch");
        let machine = create_machine(home.path(), &["--append", "quiet"]);
        let (hardware, linux, remove) = boot_args(&[]);
        let fetcher = FakeFetcher::new();
        let launch = prepare_boot(&machine, &hardware, &linux, &remove, None, None, |u, d| {
            fetcher.fetch(u, d)
        })
        .unwrap();
        assert_eq!(fetcher.count(), 2);
        assert_eq!(launch.source, BootSource::Installer);
        assert_eq!(launch.kernel, Distro::Alpine.source_urls().0.as_bytes());
        assert!(
            home.path()
                .join("machines/m/artifacts/vmlinuz-virt")
                .is_file()
        );
        assert_eq!(
            launch.settings.append,
            Some(format!("{} quiet", Distro::Alpine.cmdline()))
        );
        assert_eq!(
            launch.settings.memory,
            Some(Distro::Alpine.default_memory_mib())
        );
        prepare_boot(&machine, &hardware, &linux, &remove, None, None, |u, d| {
            fetcher.fetch(u, d)
        })
        .unwrap();
        assert_eq!(fetcher.count(), 2, "cached artifacts are not fetched again");
        assert_eq!(machine.settings.append.as_deref(), Some("quiet"));
    }

    /// Puts something in the machine's first disk, the way an installer does: a partition table
    /// entry in the first sector.
    /// Writes a partition table entry, through the image's format, as an installer would.
    fn finish_install(machine: &Machine) {
        let path = machine.settings.disks[0].path.clone();
        let mut disk = images::open_disk(&images::Location::File(path), false).unwrap();
        disk.write_at(446, &[0x80, 0x01, 0x01, 0x00, 0x83]).unwrap();
        disk.flush().unwrap();
    }

    fn blank(path: &Path) -> bool {
        disk_is_blank(path, path).unwrap()
    }

    /// The size the guest sees, whatever the image's format.
    fn disk_size(path: &Path) -> u64 {
        images::open_disk(&images::Location::File(path.to_path_buf()), true)
            .unwrap()
            .len()
    }

    fn launch(machine: &Machine, boot_from: Option<BootSource>) -> Result<Launch, String> {
        launch_with(machine, &[], boot_from)
    }

    fn launch_with(
        machine: &Machine,
        extra: &[&str],
        boot_from: Option<BootSource>,
    ) -> Result<Launch, String> {
        let (hardware, linux, remove) = boot_args(extra);
        let fetcher = FakeFetcher::new();
        prepare_boot(
            machine,
            &hardware,
            &linux,
            &remove,
            boot_from,
            None,
            |u, d| fetcher.fetch(u, d),
        )
    }

    #[test]
    fn auto_boots_the_installer_until_something_is_on_the_disk_and_then_the_disk() {
        let home = TempDir::new("machines-auto");
        let machine = create_machine(home.path(), &[]);
        assert_eq!(machine.boot_from, BootSource::Auto);
        let installer = launch(&machine, None).unwrap();
        assert_eq!(installer.source, BootSource::Installer);
        assert!(!installer.kernel.is_empty());

        finish_install(&machine);
        let installed = launch(&machine, None).unwrap();
        assert_eq!(installed.source, BootSource::Disk);
        assert!(installed.kernel.is_empty() && installed.initramfs.is_none());
    }

    #[test]
    fn a_disk_is_blank_when_the_first_32_kib_are_zeros() {
        let dir = TempDir::new("machines-blank");
        let path = dir.path().join("d.img");
        let with_byte_at = |offset: usize| {
            let mut bytes = vec![0u8; 3 * BLANK_CHECK_BYTES as usize];
            bytes[offset] = 1;
            fs::write(&path, bytes).unwrap();
            blank(&path)
        };
        assert!(!with_byte_at(0));
        assert!(!with_byte_at(BLANK_CHECK_BYTES as usize - 1));
        assert!(
            with_byte_at(BLANK_CHECK_BYTES as usize),
            "past the first 32 KiB is not looked at"
        );
        fs::write(&path, vec![0u8; 100]).unwrap();
        assert!(blank(&path), "a short file of zeros is blank");
        fs::write(&path, b"").unwrap();
        assert!(blank(&path));
        fs::write(&path, [0, 0, 7]).unwrap();
        assert!(!blank(&path));
        let error = disk_is_blank(&dir.path().join("missing.img"), &path).unwrap_err();
        assert!(error.starts_with("open "), "{error}");
    }

    #[test]
    fn a_new_udisk_image_is_blank_until_written() {
        let dir = TempDir::new("machines-blank-udisk");
        let path = dir.path().join("d.udisk");
        create_disk_image(&path, 1).unwrap();
        assert!(blank(&path), "the header is not the guest's data");
        let mut disk = images::open_disk(&images::Location::File(path.clone()), false).unwrap();
        disk.write_at(BLANK_CHECK_BYTES - 1, &[1]).unwrap();
        disk.flush().unwrap();
        drop(disk);
        assert!(!blank(&path));
    }

    #[test]
    fn a_disk_boot_leaves_the_installer_arguments_out_and_uses_the_plain_memory_default() {
        let home = TempDir::new("machines-disk-defaults");
        let machine = create_machine(home.path(), &["--append", "debug"]);
        finish_install(&machine);
        let settings = launch(&machine, None).unwrap().settings;
        assert_eq!(
            settings.append.as_deref(),
            Some("debug"),
            "no modloop, no ip=dhcp"
        );
        assert_eq!(settings.memory, Some(DEFAULT_MEMORY_MIB));

        let fedora = create(
            home.path(),
            "f",
            Some(Distro::Fedora),
            &HardwareArgs::default(),
            &LinuxArgs::default(),
            None,
            None,
            None,
        )
        .unwrap();
        finish_install(&fedora);
        let settings = launch(&fedora, None).unwrap().settings;
        assert_eq!(
            settings.memory,
            Some(DEFAULT_MEMORY_MIB),
            "not the installer's 4096"
        );
        let installer = launch(&fedora, Some(BootSource::Installer)).unwrap();
        assert_eq!(
            installer.settings.memory,
            Some(Distro::Fedora.default_memory_mib())
        );
    }

    #[test]
    fn a_checkpoint_whose_chain_is_broken_leaves_the_disks_alone() {
        let home = TempDir::new("machines-broken-chain");
        let machine = create_machine(home.path(), &[]);
        let checkpoints = home.path().join("checkpoints");
        fs::create_dir(&checkpoints).unwrap();
        // A delta whose parent is gone: the resume must fail before anything is copied back.
        let checkpoint = checkpoints.join("0002.checkpoint");
        fs::write(&checkpoint, snapshot_header(2, Some(1))).unwrap();
        fs::copy(
            &machine.settings.disks[0].path,
            checkpoint.with_extension("disk-0"),
        )
        .unwrap();
        fs::write(checkpoint.with_extension("nvram"), b"").unwrap();
        finish_install(&machine);

        let (hardware, linux, remove) = boot_args(&[]);
        let fetcher = FakeFetcher::new();
        let result = prepare_boot(
            &machine,
            &hardware,
            &linux,
            &remove,
            None,
            Some(&checkpoint),
            |u, d| fetcher.fetch(u, d),
        );
        assert!(result.is_err());
        assert!(
            !blank(&machine.settings.disks[0].path),
            "the install written since the checkpoint is still there"
        );
    }

    #[test]
    fn resuming_a_checkpoint_decides_on_the_disk_the_checkpoint_saw() {
        let home = TempDir::new("machines-resume-checkpoint");
        let machine = create_machine(home.path(), &[]);
        // The checkpoint was taken during the install, while the disk was still blank; the
        // install finished afterwards, and now the machine goes back to the checkpoint.
        let checkpoints = home.path().join("checkpoints");
        fs::create_dir(&checkpoints).unwrap();
        let checkpoint = checkpoints.join("0001.checkpoint");
        fs::write(&checkpoint, snapshot_header(1, None)).unwrap();
        fs::copy(
            &machine.settings.disks[0].path,
            checkpoint.with_extension("disk-0"),
        )
        .unwrap();
        fs::write(checkpoint.with_extension("nvram"), b"").unwrap();
        finish_install(&machine);

        let (hardware, linux, remove) = boot_args(&[]);
        let fetcher = FakeFetcher::new();
        let launch = prepare_boot(
            &machine,
            &hardware,
            &linux,
            &remove,
            None,
            Some(&checkpoint),
            |u, d| fetcher.fetch(u, d),
        )
        .unwrap();
        // A guest reboot after the resume goes where the resumed guest expects: the installer.
        assert_eq!(launch.source, BootSource::Installer);
        assert!(
            !blank(&machine.settings.disks[0].path),
            "looking at the checkpoint's disk does not put it back"
        );
    }

    #[test]
    fn a_checkpoint_of_another_build_leaves_the_disk_and_the_nvram_alone() {
        let home = TempDir::new("machines-other-build");
        let machine = create_machine(home.path(), &[]);
        finish_install(&machine);
        let checkpoint = home.path().join("0001.checkpoint");
        let resume = [
            "uemulator",
            "quick",
            "boot",
            "m",
            "--resume-from",
            &checkpoint.to_string_lossy(),
        ];
        let mut runtime = match parse_cli(resume).unwrap().cmd {
            Cmd::Quick {
                cmd: QuickCmd::Boot { runtime, .. },
            } => runtime,
            _ => unreachable!(),
        };
        runtime.resume_from = None;
        let settings = launch(&machine, None).unwrap().settings;
        let nvram = machine.nvram_path();
        crate::run::write_test_checkpoint(&checkpoint, &settings, &runtime, &nvram);
        crate::test_support::change_snapshot_layout(&checkpoint);
        let disk = &machine.settings.disks[0].path;
        let mut image = images::open_disk(&images::Location::File(disk.clone()), false).unwrap();
        image.write_at(1 << 20, b"written since").unwrap();
        image.flush().unwrap();
        drop(image);
        fs::write(&nvram, b"written since").unwrap();
        let now = fs::read(disk).unwrap();

        let home_text = home.path().to_string_lossy();
        let _environment = EnvGuard::set(&[("UEMULATOR_HOME", Some(&home_text))]);
        let reason = crate::execute(parse_cli(resume).unwrap()).unwrap();
        let Some(uemulator::ExitReason::ResumeFailed(why)) = reason else {
            panic!("{reason:?}");
        };
        assert!(why.contains("it comes from another build"), "{why}");
        assert!(fs::read(disk).unwrap() == now, "the disk was replaced");
        assert_eq!(fs::read(&nvram).unwrap(), b"written since");
    }

    #[test]
    fn a_checkpoints_overlay_is_looked_at_over_the_machines_base() {
        let directory = TempDir::new("machines-overlay-copy");
        let path = |name: &str| directory.path().join(name);
        fs::write(path("base.img"), vec![1u8; 1 << 20]).unwrap();
        let overlay = path("overlay.udisk");
        images::create_udisk(&overlay, None, Some("base.img"), None).unwrap();
        fs::create_dir(path("checkpoints")).unwrap();
        let copy = path("checkpoints").join("0001.disk-0");
        fs::copy(&overlay, &copy).unwrap();
        assert!(!disk_is_blank(&copy, &overlay).unwrap());
    }

    #[test]
    fn auto_looks_at_the_first_disk_after_this_boots_overrides() {
        let home = TempDir::new("machines-first-disk");
        let machine = create_machine(home.path(), &[]);
        finish_install(&machine);
        let blank = home.path().join("blank.img");
        fs::write(&blank, vec![0u8; 4096]).unwrap();
        let blank_arg = blank.to_string_lossy().into_owned();
        // Detach the installed disk and attach a blank one: nothing is installed any more.
        let (hardware, linux, remove) = boot_args(&["--remove-disk", "0", "--disk", &blank_arg]);
        let fetcher = FakeFetcher::new();
        let launch = prepare_boot(&machine, &hardware, &linux, &remove, None, None, |u, d| {
            fetcher.fetch(u, d)
        })
        .unwrap();
        assert_eq!(launch.source, BootSource::Installer);
    }

    #[test]
    fn installer_ignores_an_install_and_disk_needs_a_disk() {
        let home = TempDir::new("machines-force");
        let machine = create_machine(home.path(), &[]);
        assert_eq!(
            launch(&machine, Some(BootSource::Disk)).unwrap().source,
            BootSource::Disk,
            "the BIOS reports an empty disk itself"
        );
        finish_install(&machine);
        assert_eq!(
            launch(&machine, Some(BootSource::Installer))
                .unwrap()
                .source,
            BootSource::Installer
        );

        let (hardware, linux, _) = boot_args(&[]);
        let remove_all = RemoveArgs {
            remove_disk: vec![0],
            ..RemoveArgs::default()
        };
        let fetcher = FakeFetcher::new();
        let error = prepare_boot(
            &machine,
            &hardware,
            &linux,
            &remove_all,
            Some(BootSource::Disk),
            None,
            |u, d| fetcher.fetch(u, d),
        )
        .err()
        .unwrap();
        assert_eq!(error, "the machine has no disk to boot");
    }

    #[test]
    fn the_saved_boot_source_is_used_and_an_override_is_not_saved() {
        let home = TempDir::new("machines-saved-source");
        let machine = create_machine(home.path(), &[]);
        finish_install(&machine);
        let (hardware, linux, remove) = edit_args(&[]);
        edit(
            home.path(),
            "m",
            &hardware,
            &linux,
            &remove,
            Some(BootSource::Installer),
            None,
        )
        .unwrap();
        let saved = load(home.path(), "m").unwrap();
        assert_eq!(saved.boot_from, BootSource::Installer);
        assert_eq!(launch(&saved, None).unwrap().source, BootSource::Installer);
        assert_eq!(
            launch(&saved, Some(BootSource::Disk)).unwrap().source,
            BootSource::Disk
        );
        assert_eq!(
            load(home.path(), "m").unwrap().boot_from,
            BootSource::Installer
        );
        edit(home.path(), "m", &hardware, &linux, &remove, None, None).unwrap();
        assert_eq!(
            load(home.path(), "m").unwrap().boot_from,
            BootSource::Installer
        );
    }

    #[test]
    fn a_machine_file_from_before_boot_from_existed_means_auto() {
        let home = TempDir::new("machines-old-file");
        create_machine(home.path(), &[]);
        let path = home.path().join("machines/m/machine.toml");
        let text = fs::read_to_string(&path).unwrap();
        let without: String = text
            .lines()
            .filter(|l| !l.starts_with("boot_from"))
            .map(|l| format!("{l}\n"))
            .collect();
        assert!(text.contains("boot_from = \"auto\""), "{text}");
        fs::write(&path, without).unwrap();
        assert_eq!(load(home.path(), "m").unwrap().boot_from, BootSource::Auto);
    }

    #[test]
    fn reinstall_goes_back_to_the_installer_and_says_so() {
        let home = TempDir::new("machines-reinstall-source");
        let machine = create_machine(home.path(), &[]);
        finish_install(&machine);
        let fetcher = FakeFetcher::new();
        let reinstalled =
            reinstall(home.path(), "m", None, None, |u, d| fetcher.fetch(u, d)).unwrap();
        assert_eq!(reinstalled.boot_from, BootSource::Installer);
        assert_eq!(
            load(home.path(), "m").unwrap().boot_from,
            BootSource::Installer
        );
        assert_eq!(
            launch(&reinstalled, None).unwrap().source,
            BootSource::Installer
        );
    }

    #[test]
    fn create_can_choose_the_boot_source() {
        let home = TempDir::new("machines-create-source");
        let (hardware, linux) = create_args(&[]);
        let machine = create(
            home.path(),
            "m",
            Some(Distro::Alpine),
            &hardware,
            &linux,
            Some(BootSource::Disk),
            None,
            None,
        )
        .unwrap();
        assert_eq!(machine.boot_from, BootSource::Disk);
        assert!(describe(&machine).contains("boots     disk"));
    }

    #[test]
    fn a_boot_override_cannot_create_a_disk() {
        // The parser does not offer `--create-disk` on `quick boot`; this is the library-level
        // guard behind it.
        let steps = [DiskStep::Create { mib: 1 }];
        assert!(attach_only(&steps).is_err());
    }

    #[test]
    fn distro_defaults_put_the_distro_arguments_before_the_users() {
        let none = with_distro_defaults(Settings::default(), Distro::Debian);
        assert_eq!(none.append, None);
        assert_eq!(none.memory, Some(Distro::Debian.default_memory_mib()));
        let user = Settings {
            append: Some("console=ttyS0".into()),
            memory: Some(1024),
            ..Settings::default()
        };
        let fedora = with_distro_defaults(user, Distro::Fedora);
        assert_eq!(
            fedora.append,
            Some(format!("{} console=ttyS0", Distro::Fedora.cmdline()))
        );
        assert_eq!(fedora.memory, Some(1024));
        assert_eq!(
            with_distro_defaults(Settings::default(), Distro::Alpine)
                .append
                .as_deref(),
            Some(Distro::Alpine.cmdline())
        );
    }

    #[test]
    fn reinstall_replaces_the_artifacts_and_keeps_the_disk_and_settings() {
        let home = TempDir::new("machines-reinstall");
        let machine = create_machine(home.path(), &["--memory", "700"]);
        let fetcher = FakeFetcher::new();
        fetch_artifacts(&machine, |u, d| fetcher.fetch(u, d)).unwrap();
        let disk = machine.settings.disks[0].path.clone();
        let mut image = images::open_disk(&images::Location::File(disk.clone()), false).unwrap();
        image.write_at(0, b"guest data").unwrap();
        image.flush().unwrap();
        drop(image);
        let disk_file = fs::read(&disk).unwrap();

        let reinstalled = reinstall(home.path(), "m", Some(Distro::Debian), None, |u, d| {
            fetcher.fetch(u, d)
        })
        .unwrap();
        assert_eq!(reinstalled.install, Some(Distro::Debian));
        assert_eq!(
            load(home.path(), "m").unwrap().install,
            Some(Distro::Debian)
        );
        assert_eq!(load(home.path(), "m").unwrap().settings.memory, Some(700));
        assert_eq!(fs::read(&disk).unwrap(), disk_file);
        let artifacts = home.path().join("machines/m/artifacts");
        assert!(artifacts.join("linux").is_file());
        assert!(artifacts.join("initrd.gz").is_file());
        assert!(
            !artifacts.join("vmlinuz-virt").exists(),
            "the old kernel is jettisoned"
        );
        assert_eq!(fetcher.count(), 4);
    }

    #[test]
    fn reinstall_without_a_distro_refetches_the_same_one() {
        let home = TempDir::new("machines-reinstall-same");
        let machine = create_machine(home.path(), &[]);
        let fetcher = FakeFetcher::new();
        fetch_artifacts(&machine, |u, d| fetcher.fetch(u, d)).unwrap();
        let reinstalled =
            reinstall(home.path(), "m", None, None, |u, d| fetcher.fetch(u, d)).unwrap();
        assert_eq!(reinstalled.install, Some(Distro::Alpine));
        assert_eq!(fetcher.count(), 4);
    }

    #[test]
    fn reinstall_works_before_anything_was_fetched() {
        let home = TempDir::new("machines-reinstall-fresh");
        create_machine(home.path(), &[]);
        let fetcher = FakeFetcher::new();
        reinstall(home.path(), "m", None, None, |u, d| fetcher.fetch(u, d)).unwrap();
        assert_eq!(fetcher.count(), 2);
    }

    #[test]
    fn update_artifacts_refetches_everything_and_swaps_it_in() {
        let home = TempDir::new("machines-update");
        let machine = create_machine(home.path(), &[]);
        let fetcher = FakeFetcher::new();
        fetch_artifacts(&machine, |u, d| fetcher.fetch(u, d)).unwrap();
        let kernel = home.path().join("machines/m/artifacts/vmlinuz-virt");
        fs::write(&kernel, b"stale").unwrap();
        update_artifacts(home.path(), "m", |u, d| fetcher.fetch(u, d)).unwrap();
        assert_eq!(fetcher.count(), 4);
        assert_eq!(
            fs::read_to_string(&kernel).unwrap(),
            Distro::Alpine.source_urls().0
        );
        assert!(!home.path().join("machines/m").join(STAGING_DIR).exists());
    }

    #[test]
    fn a_failed_update_keeps_the_old_pair_together() {
        let home = TempDir::new("machines-update-fail");
        let machine = create_machine(home.path(), &[]);
        let fetcher = FakeFetcher::new();
        fetch_artifacts(&machine, |u, d| fetcher.fetch(u, d)).unwrap();
        let mut failing = FakeFetcher::new();
        failing.fail_on = Some("initramfs-virt");
        let error = update_artifacts(home.path(), "m", |u, d| failing.fetch(u, d))
            .err()
            .unwrap();
        assert!(error.contains("injected"), "{error}");
        let artifacts = home.path().join("machines/m/artifacts");
        let (kernel_url, initramfs_url) = Distro::Alpine.source_urls();
        let initramfs_url = initramfs_url.unwrap();
        assert_eq!(
            fs::read_to_string(artifacts.join("vmlinuz-virt")).unwrap(),
            kernel_url
        );
        assert_eq!(
            fs::read_to_string(artifacts.join("initramfs-virt")).unwrap(),
            initramfs_url
        );
        assert!(!home.path().join("machines/m").join(STAGING_DIR).exists());
    }

    #[test]
    fn a_new_disk_has_the_requested_size_without_taking_the_space() {
        let dir = TempDir::new("machines-sparse");
        let path = dir.path().join("nested").join("deeper").join("disk.udisk");
        create_disk_image(&path, 2048).unwrap();
        assert_eq!(disk_size(&path), 2048 * MIB);
        assert!(
            fs::metadata(&path).unwrap().len() < MIB,
            "header and map only"
        );
    }

    #[test]
    fn sparse_disk_creation_reports_the_path_on_failure_and_rejects_overflow() {
        let dir = TempDir::new("machines-sparse-fail");
        let blocker = dir.path().join("file");
        fs::write(&blocker, b"x").unwrap();
        let error = create_disk_image(&blocker.join("disk.udisk"), 1).unwrap_err();
        assert!(error.starts_with("create "), "{error}");
        let error = create_disk_image(&dir.path().join("big.udisk"), u64::MAX).unwrap_err();
        assert!(error.contains("too large"), "{error}");
        assert!(!dir.path().join("big.udisk").exists());
    }

    #[test]
    fn a_framebuffer_display_is_saved_with_the_machine_and_shown() {
        let home = TempDir::new("machines-display");
        let machine = create_machine(home.path(), &["--display", "framebuffer"]);
        let saved = std::fs::read_to_string(home.path().join("machines/m/machine.toml")).unwrap();
        assert!(saved.contains("display = \"framebuffer\""), "{saved}");
        let loaded = load(home.path(), "m").unwrap();
        assert_eq!(loaded.settings.display, Some(DisplayArg::Framebuffer));
        assert!(describe(&machine).contains("display   framebuffer (the console)"));
        assert!(
            !describe(&machine).contains("input"),
            "input follows the screen"
        );
        let plain = create_machine(&home.path().join("other"), &[]);
        assert!(!describe(&plain).contains("display   "));
    }

    #[test]
    fn a_screen_beside_the_terminal_and_input_alone_are_saved_and_shown() {
        let home = TempDir::new("machines-display-both");
        let both = create_machine(home.path(), &["--display", "both", "--input=false"]);
        let text = describe(&both);
        assert!(
            text.contains("display   framebuffer (the terminal is the console)"),
            "{text}"
        );
        assert!(text.contains("input     none"), "{text}");
        let input_only = create_machine(&home.path().join("other"), &["--input"]);
        let text = describe(&input_only);
        assert!(!text.contains("display   "), "{text}");
        assert!(text.contains("input     keyboard and tablet"), "{text}");
    }

    #[test]
    fn describe_numbers_every_device_for_the_remove_options() {
        let home = TempDir::new("machines-describe");
        let machine = create_machine(
            home.path(),
            &[
                "--network",
                "virtio",
                "--network-link-loop",
                "--network",
                "virtio",
                "--console",
                "virtio",
                "--console",
                "serial",
            ],
        );
        let text = describe(&machine);
        assert!(text.contains("machine m (installs alpine)"), "{text}");
        assert!(text.contains("disk 0    vda "), "{text}");
        assert!(text.contains("network 0 virtio, link loop"), "{text}");
        assert!(text.contains("network 1 virtio, no link"), "{text}");
        assert!(text.contains("console 0 virtio"), "{text}");
        assert!(text.contains("console 1 serial"), "{text}");
        assert!(text.contains("2048 MiB"), "{text}");
    }

    #[test]
    fn list_is_empty_without_a_machines_directory() {
        let home = TempDir::new("machines-list-none");
        assert!(list(home.path()).unwrap().is_empty());
        assert_eq!(format_list(&[]), "");
    }

    #[test]
    fn list_sorts_by_name_and_skips_what_is_not_a_machine() {
        let home = TempDir::new("machines-list");
        for name in ["zeta", "alpha"] {
            let (hardware, linux) = create_args(&[]);
            create(
                home.path(),
                name,
                Some(Distro::Debian),
                &hardware,
                &linux,
                None,
                None,
                None,
            )
            .unwrap();
        }
        fs::create_dir_all(home.path().join("machines/stray")).unwrap();
        fs::write(home.path().join("machines/file"), b"x").unwrap();
        let names: Vec<String> = list(home.path())
            .unwrap()
            .into_iter()
            .map(|(n, _)| n)
            .collect();
        assert_eq!(names, ["alpha", "zeta"]);
    }

    #[test]
    fn list_keeps_its_columns_aligned_for_the_longest_distro_name() {
        let home = TempDir::new("machines-list-aligned");
        for (name, distro) in [("a", Distro::Debian), ("b", Distro::NetbootXyz)] {
            let (hardware, linux) = create_args(&[]);
            create(
                home.path(),
                name,
                Some(distro),
                &hardware,
                &linux,
                None,
                None,
                None,
            )
            .unwrap();
        }
        let text = format_list(&list(home.path()).unwrap());
        // Distro names hold no digit, so the first one is where the memory column starts.
        let columns: Vec<usize> = text
            .lines()
            .map(|l| l.find(|c: char| c.is_ascii_digit()).unwrap())
            .collect();
        assert_eq!(columns[0], columns[1], "{text}");
    }

    #[test]
    fn a_broken_machine_is_listed_with_its_error_instead_of_hiding_the_rest() {
        let home = TempDir::new("machines-list-broken");
        create_machine(home.path(), &[]);
        let (hardware, linux) = create_args(&[]);
        create(
            home.path(),
            "good",
            Some(Distro::Fedora),
            &hardware,
            &linux,
            None,
            None,
            None,
        )
        .unwrap();
        fs::write(home.path().join("machines/m/machine.toml"), "install = 5").unwrap();
        let text = format_list(&list(home.path()).unwrap());
        assert!(text.contains("good  fedora"), "{text}");
        assert!(text.contains("4096 MiB, 1 disk(s), 1 network(s)"), "{text}");
        assert!(
            text.lines().any(|l| l.starts_with("m     unreadable: ")),
            "{text}"
        );
    }

    #[test]
    fn show_says_where_the_machine_lives_and_whether_it_has_artifacts() {
        let home = TempDir::new("machines-show");
        let machine = create_machine(home.path(), &[]);
        let text = show(&machine);
        assert!(text.contains("disk 0    vda "), "{text}");
        assert!(
            text.contains(&format!("directory {}", machine.dir.display())),
            "{text}"
        );
        assert!(text.contains("artifacts missing"), "{text}");
        let fetcher = FakeFetcher::new();
        fetch_artifacts(&machine, |u, d| fetcher.fetch(u, d)).unwrap();
        assert!(show(&machine).contains("artifacts fetched"));
    }

    #[test]
    fn delete_removes_the_directory_and_its_disks_but_not_attached_images() {
        let home = TempDir::new("machines-delete");
        let attached = home.path().join("mine.img");
        fs::write(&attached, b"keep me").unwrap();
        let attached_arg = attached.to_string_lossy().into_owned();
        create_machine(
            home.path(),
            &["--create-disk", "1", "--disk", &attached_arg],
        );
        let plan = removal(home.path(), "m").unwrap();
        assert_eq!(plan.dir, home.path().join("machines/m"));
        assert_eq!(plan.created_disks, vec![plan.dir.join("disk-0.udisk")]);
        delete(&plan).unwrap();
        assert!(!plan.dir.exists());
        assert_eq!(fs::read(&attached).unwrap(), b"keep me");
        assert!(list(home.path()).unwrap().is_empty());
    }

    #[test]
    fn delete_counts_detached_images_still_in_the_directory() {
        let home = TempDir::new("machines-delete-detached");
        create_machine(home.path(), &[]);
        let (hardware, linux, remove) = edit_args(&["--remove-disk", "0", "--create-disk", "1"]);
        edit(home.path(), "m", &hardware, &linux, &remove, None, None).unwrap();
        assert_eq!(removal(home.path(), "m").unwrap().created_disks.len(), 2);
    }

    #[test]
    fn delete_only_ever_targets_a_machine_directory() {
        let home = TempDir::new("machines-delete-guard");
        fs::create_dir_all(home.path().join("machines/stray")).unwrap();
        fs::write(home.path().join("machines/stray/precious"), b"x").unwrap();
        assert!(
            removal(home.path(), "stray")
                .unwrap_err()
                .contains("no machine named stray")
        );
        assert!(removal(home.path(), "missing").is_err());
        for bad in ["..", "../machines", "a/b", ""] {
            assert!(removal(home.path(), bad).is_err(), "{bad:?}");
        }
        assert!(home.path().join("machines/stray/precious").exists());
    }

    #[test]
    fn the_saved_file_is_plain_toml_a_person_can_read() {
        let home = TempDir::new("machines-toml");
        create_machine(home.path(), &["--memory", "300"]);
        let text = fs::read_to_string(home.path().join("machines/m/machine.toml")).unwrap();
        assert!(text.contains("install = \"alpine\""), "{text}");
        assert!(text.contains("memory = 300"), "{text}");
        assert!(text.contains("[[disks]]"), "{text}");
    }

    /// Machines saved while shadow stacks were a choice (`--shadow-stacks`) have a
    /// `shadow_stacks` key. The CPU always has them now; the key is ignored, either value.
    #[test]
    fn an_old_file_with_a_shadow_stacks_key_still_loads() {
        let home = TempDir::new("machines-shadow-stacks");
        let machine = create_machine(home.path(), &["--memory", "300"]);
        let path = home.path().join("machines/m/machine.toml");
        let text = fs::read_to_string(&path).unwrap();
        for value in ["true", "false"] {
            fs::write(&path, format!("shadow_stacks = {value}\n{text}")).unwrap();
            let loaded = load(home.path(), "m").unwrap();
            assert_eq!(loaded.settings, machine.settings, "shadow_stacks = {value}");
        }
    }

    #[test]
    fn firmware_defaults_to_uefi_and_old_files_without_it_load_as_uefi() {
        let home = TempDir::new("machines-firmware-serde");
        let machine = create_machine(home.path(), &[]);
        assert_eq!(machine.firmware, Firmware::Uefi);
        let path = home.path().join("machines/m/machine.toml");
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("firmware = \"uefi\""), "{text}");
        let without_key: String = text
            .lines()
            .filter(|l| !l.starts_with("firmware"))
            .map(|l| format!("{l}\n"))
            .collect();
        fs::write(&path, &without_key).unwrap();
        assert_eq!(load(home.path(), "m").unwrap().firmware, Firmware::Uefi);
        for (written, want) in [("bios", Firmware::Bios), ("none", Firmware::None)] {
            fs::write(&path, format!("firmware = \"{written}\"\n{without_key}")).unwrap();
            assert_eq!(load(home.path(), "m").unwrap().firmware, want);
        }
    }

    fn bootstrap_record() -> BootstrapRecord {
        BootstrapRecord {
            user: "alex".into(),
            hostname: "box".into(),
            ssh_keys: vec!["ssh-ed25519 AAAAkey alex@laptop".into()],
            timezone: "Europe/Berlin".into(),
            locale: "de_DE.UTF-8".into(),
            keymap: "de".into(),
            packages: vec!["vim".into(), "git".into()],
            root_password: true,
        }
    }

    #[test]
    fn reinstall_saves_a_new_record_and_keeps_the_old_one_without() {
        let home = TempDir::new("machines-reinstall-record");
        create_machine(home.path(), &[]);
        let fetcher = FakeFetcher::new();
        let record = bootstrap_record();
        let reinstalled = reinstall(home.path(), "m", None, Some(record.clone()), |u, d| {
            fetcher.fetch(u, d)
        })
        .unwrap();
        assert_eq!(reinstalled.bootstrap.as_ref(), Some(&record));
        assert_eq!(load(home.path(), "m").unwrap().bootstrap, Some(record));
        reinstall(home.path(), "m", None, None, |u, d| fetcher.fetch(u, d)).unwrap();
        assert_eq!(
            load(home.path(), "m").unwrap().bootstrap,
            Some(bootstrap_record())
        );
    }

    #[test]
    fn machine_toml_bootstrap_round_trip() {
        let home = TempDir::new("machines-bootstrap-record");
        let (hardware, linux) = create_args(&[]);
        let record = bootstrap_record();
        let machine = create(
            home.path(),
            "m",
            Some(Distro::Fedora),
            &hardware,
            &linux,
            None,
            None,
            Some(record.clone()),
        )
        .unwrap();
        assert_eq!(machine.bootstrap.as_ref(), Some(&record));
        let text = fs::read_to_string(home.path().join("machines/m/machine.toml")).unwrap();
        assert!(text.contains("[bootstrap]"), "{text}");
        assert!(text.contains("user = \"alex\""), "{text}");
        assert!(!text.contains("$6$"), "{text}");
        let password_lines: Vec<&str> = text
            .lines()
            .filter(|line| line.to_lowercase().contains("password"))
            .collect();
        assert_eq!(password_lines, ["root_password = true"], "{text}");
        let loaded = load(home.path(), "m").unwrap();
        assert_eq!(loaded.bootstrap, Some(record));
        assert_eq!(loaded.settings, machine.settings);
        // Saving again (as `edit` does) keeps it.
        let (hardware, linux, remove) = edit_args(&["--memory", "4096"]);
        edit(home.path(), "m", &hardware, &linux, &remove, None, None).unwrap();
        assert_eq!(
            load(home.path(), "m").unwrap().bootstrap,
            Some(bootstrap_record())
        );
    }

    #[test]
    fn old_machine_toml_without_bootstrap_loads_with_none() {
        let home = TempDir::new("machines-bootstrap-old");
        let machine = create_machine(home.path(), &[]);
        assert_eq!(machine.bootstrap, None);
        let path = home.path().join("machines/m/machine.toml");
        let text = fs::read_to_string(&path).unwrap();
        assert!(!text.contains("[bootstrap]"), "{text}");
        fs::write(&path, "install = \"alpine\"\nmemory = 1024\n").unwrap();
        let loaded = load(home.path(), "m").unwrap();
        assert_eq!(loaded.bootstrap, None);
        assert_eq!(loaded.settings.memory, Some(1024));
    }

    fn bootstrap_answers() -> Answers {
        Answers {
            user: "alex".into(),
            password_hash: "$6$testsalt$fakeuserhash".into(),
            root_password_hash: None,
            hostname: "box".into(),
            ssh_keys: Vec::new(),
            timezone: "UTC".into(),
            locale: "en_US.UTF-8".into(),
            keymap: "us".into(),
            packages: Vec::new(),
            disk: InstallDisk::Virtio,
        }
    }

    fn contains(haystack: &[u8], needle: &[u8]) -> bool {
        haystack
            .windows(needle.len())
            .any(|window| window == needle)
    }

    #[test]
    fn bootstrap_launch_appends_payload_and_disables_reboot() {
        let home = TempDir::new("machines-bootstrap-launch");
        let (hardware, linux) = create_args(&["--append", "quiet"]);
        let machine = create(
            home.path(),
            "m",
            Some(Distro::Debian),
            &hardware,
            &linux,
            None,
            None,
            None,
        )
        .unwrap();
        let fetcher = FakeFetcher::new();
        let launch =
            bootstrap_launch(&machine, &bootstrap_answers(), |u, d| fetcher.fetch(u, d)).unwrap();
        assert_eq!(launch.source, BootSource::Installer);
        let artifact = Distro::Debian.source_urls().1.unwrap();
        let initramfs = launch.initramfs.unwrap();
        assert!(initramfs.starts_with(artifact.as_bytes()));
        assert!(contains(&initramfs, b"preseed.cfg"));
        assert_eq!(
            launch.settings.append.as_deref(),
            Some("quiet auto=true priority=critical")
        );
        assert!(launch.settings.no_reboot);
        // Nothing of the answers reaches the saved machine or its artifacts.
        let saved = load(home.path(), "m").unwrap();
        assert!(!saved.settings.no_reboot);
        assert_eq!(saved.settings.append.as_deref(), Some("quiet"));
        for entry in fs::read_dir(machine.artifacts_dir()).unwrap() {
            let bytes = fs::read(entry.unwrap().path()).unwrap();
            assert!(!contains(&bytes, b"preseed.cfg"));
        }
    }

    #[test]
    fn bootstrap_launch_puts_the_payload_after_the_distro_arguments() {
        let home = TempDir::new("machines-bootstrap-alpine");
        let machine = create_machine(home.path(), &["--append", "quiet"]);
        let fetcher = FakeFetcher::new();
        let launch =
            bootstrap_launch(&machine, &bootstrap_answers(), |u, d| fetcher.fetch(u, d)).unwrap();
        assert_eq!(
            launch.settings.append,
            Some(format!(
                "{} quiet apkovl=/bootstrap.apkovl.tar.gz",
                Distro::Alpine.cmdline()
            ))
        );
    }

    #[test]
    fn bootstrap_launch_installs_to_the_disk_on_the_machines_bus() {
        for (bus, device) in [("nvme", "nvme0n1"), ("sata", "sda"), ("virtio", "vda")] {
            let home = TempDir::new("machines-bootstrap-bus");
            let (hardware, linux) = create_args(&["--disk-bus", bus]);
            let machine = create(
                home.path(),
                "m",
                Some(Distro::Debian),
                &hardware,
                &linux,
                None,
                None,
                None,
            )
            .unwrap();
            let fetcher = FakeFetcher::new();
            let launch =
                bootstrap_launch(&machine, &bootstrap_answers(), |u, d| fetcher.fetch(u, d))
                    .unwrap();
            let preseed_disk = format!("partman-auto/disk string /dev/{device}\n");
            assert!(
                contains(&launch.initramfs.unwrap(), preseed_disk.as_bytes()),
                "{bus}"
            );
        }
    }

    #[test]
    fn bootstrap_launch_refuses_invalid_answers() {
        let home = TempDir::new("machines-bootstrap-invalid");
        let machine = create_machine(home.path(), &[]);
        let mut answers = bootstrap_answers();
        answers.user = "Not A User".into();
        let fetcher = FakeFetcher::new();
        assert!(bootstrap_launch(&machine, &answers, |u, d| fetcher.fetch(u, d)).is_err());
    }

    #[test]
    fn bootstrap_create_saves_record_without_secrets() {
        let home = TempDir::new("machines-bootstrap-secrets");
        const PASSWORD: &str = "hunter2-user";
        const ROOT_PASSWORD: &str = "hunter2-root";
        let mut argv = vec![
            "uemulator",
            "quick",
            "bootstrap",
            "m",
            "--install",
            "debian",
        ];
        argv.extend_from_slice(&[
            "--user",
            "alex",
            "--password",
            PASSWORD,
            "--root-password",
            ROOT_PASSWORD,
        ]);
        let (hardware, linux, bootstrap_args) = match parse_cli(argv).unwrap().cmd {
            Cmd::Quick {
                cmd:
                    QuickCmd::Bootstrap {
                        hardware,
                        linux,
                        bootstrap,
                        ..
                    },
            } => (hardware, linux, bootstrap),
            _ => unreachable!(),
        };
        let (answers, record) =
            crate::bootstrap::resolve_answers(&bootstrap_args, None, "m", false, |_| {
                unreachable!("no prompt with --password")
            })
            .unwrap();
        let machine = create(
            home.path(),
            "m",
            Some(Distro::Debian),
            &hardware,
            &linux,
            None,
            None,
            Some(record.clone()),
        )
        .unwrap();
        let fetcher = FakeFetcher::new();
        bootstrap_launch(&machine, &answers, |u, d| fetcher.fetch(u, d)).unwrap();
        let mut machine = load(home.path(), "m").unwrap();
        machine.set_boot_from(BootSource::Auto).unwrap();
        assert_eq!(load(home.path(), "m").unwrap().boot_from, BootSource::Auto);
        let mut written = Vec::new();
        let mut directories = vec![machine.dir.clone()];
        while let Some(dir) = directories.pop() {
            for entry in fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    directories.push(path);
                } else {
                    written.push(path);
                }
            }
        }
        for path in written {
            let bytes = fs::read(&path).unwrap();
            for secret in [
                PASSWORD,
                ROOT_PASSWORD,
                "$6$",
                answers.password_hash.as_str(),
            ] {
                assert!(
                    !contains(&bytes, secret.as_bytes()),
                    "{} holds {secret:?}",
                    path.display()
                );
            }
        }
        assert_eq!(load(home.path(), "m").unwrap().bootstrap, Some(record));
    }

    #[test]
    fn firmware_is_saved_by_create_and_changed_by_edit() {
        let home = TempDir::new("machines-firmware-edit");
        let (hardware, linux) = create_args(&["--firmware", "uefi"]);
        create(
            home.path(),
            "m",
            Some(Distro::Alpine),
            &hardware,
            &linux,
            None,
            Some(Firmware::Uefi),
            None,
        )
        .unwrap();
        let text = fs::read_to_string(home.path().join("machines/m/machine.toml")).unwrap();
        assert!(text.contains("firmware = \"uefi\""), "{text}");
        assert_eq!(load(home.path(), "m").unwrap().firmware, Firmware::Uefi);
        let (hardware, linux, remove) = edit_args(&[]);
        edit(home.path(), "m", &hardware, &linux, &remove, None, None).unwrap();
        assert_eq!(load(home.path(), "m").unwrap().firmware, Firmware::Uefi);
        let edited = edit(
            home.path(),
            "m",
            &hardware,
            &linux,
            &remove,
            None,
            Some(Firmware::Bios),
        )
        .unwrap();
        assert_eq!(edited.machine.firmware, Firmware::Bios);
    }

    #[test]
    fn a_uefi_machine_boots_its_disk_with_its_nvram() {
        let home = TempDir::new("machines-firmware-launch");
        let machine = create_machine(home.path(), &[]);
        finish_install(&machine);
        for choice in [None, Some(BootSource::Disk)] {
            let uefi = launch(&machine, choice).unwrap();
            assert_eq!(
                (uefi.source, uefi.firmware),
                (BootSource::Disk, Firmware::Uefi)
            );
            assert_eq!(uefi.nvram, Some(home.path().join("machines/m/nvram.kv")));
        }
    }

    #[test]
    fn an_installer_boot_of_a_uefi_machine_keeps_the_nvram() {
        // grub-install and efibootmgr write Boot#### through efivarfs; the installed system
        // finds its loader through them.
        let home = TempDir::new("machines-firmware-installer");
        let machine = create_machine(home.path(), &[]);
        let installer = launch(&machine, None).unwrap();
        assert_eq!(
            (installer.source, installer.firmware),
            (BootSource::Installer, Firmware::Uefi)
        );
        assert!(!installer.kernel.is_empty());
        assert_eq!(installer.nvram, Some(machine.nvram_path()));
    }

    #[test]
    fn a_bios_machine_still_boots_its_installed_disk_through_the_bios() {
        let home = TempDir::new("machines-firmware-bios");
        let mut machine = create_machine(home.path(), &[]);
        machine.firmware = Firmware::Bios;
        let installer = launch(&machine, None).unwrap();
        assert_eq!(installer.source, BootSource::Installer);
        assert_eq!(installer.nvram, None);
        finish_install(&machine);
        let bios = launch(&machine, None).unwrap();
        assert_eq!(
            (bios.source, bios.firmware, bios.nvram),
            (BootSource::Disk, Firmware::Bios, None)
        );
    }

    #[test]
    fn none_cannot_boot_an_installed_disk() {
        let home = TempDir::new("machines-firmware-none");
        let mut machine = create_machine(home.path(), &[]);
        machine.firmware = Firmware::None;
        let installer = launch(&machine, None).unwrap();
        assert_eq!(
            (installer.source, installer.nvram),
            (BootSource::Installer, None)
        );
        finish_install(&machine);
        let error = launch(&machine, None).err().expect("must be refused");
        assert!(
            error.contains("firmware none cannot boot a disk"),
            "{error}"
        );
    }

    #[test]
    fn show_lists_the_firmware_and_for_uefi_the_nvram() {
        let home = TempDir::new("machines-firmware-show");
        let mut machine = create_machine(home.path(), &[]);
        let nvram = machine.nvram_path();
        let text = show(&machine);
        assert!(text.contains("firmware  uefi"), "{text}");
        assert!(
            text.contains(&format!("nvram     {} not created yet", nvram.display())),
            "{text}"
        );
        fs::write(&nvram, b"").unwrap();
        assert!(show(&machine).contains(&format!("{} present", nvram.display())));
        machine.firmware = Firmware::Bios;
        let text = show(&machine);
        assert!(text.contains("firmware  bios"), "{text}");
        assert!(!text.contains("nvram"), "{text}");
    }

    #[test]
    fn delete_removes_the_nvram_with_the_directory() {
        let home = TempDir::new("machines-delete-nvram");
        let machine = create_machine(home.path(), &[]);
        fs::write(machine.nvram_path(), b"variables").unwrap();
        let plan = removal(home.path(), "m").unwrap();
        assert!(plan.created_disks.iter().all(|d| !d.ends_with("nvram.kv")));
        delete(&plan).unwrap();
        assert!(!machine.nvram_path().exists());
        assert!(!plan.dir.exists());
    }

    /// A file standing in for a hypervisor image; the CLI only copies it.
    fn hypervisor_image(dir: &Path, name: &str, contents: &[u8]) -> String {
        let path = dir.join(name);
        fs::write(&path, contents).unwrap();
        path.to_str().unwrap().to_string()
    }

    fn edit_with(
        home: &Path,
        extra: &[&str],
        firmware: Option<Firmware>,
    ) -> Result<Edited, String> {
        let (hardware, linux, remove) = edit_args(extra);
        edit(home, "m", &hardware, &linux, &remove, None, firmware)
    }

    #[test]
    fn a_hypervisor_is_copied_in_kept_through_edits_and_deleted_by_remove_hypervisor() {
        let home = TempDir::new("machines-hypervisor");
        let source = TempDir::new("machines-hypervisor-source");
        let xen_gz = hypervisor_image(source.path(), "xen.gz", b"gzipped xen");
        let machine = create_machine(
            home.path(),
            &[
                "--hypervisor",
                &xen_gz,
                "--hypervisor-cmdline",
                "console=com1 dom0_mem=1G",
            ],
        );
        let copy = machine.hypervisor_path();
        // The machine keeps its own copy, so the original can change or go away.
        fs::remove_file(&xen_gz).unwrap();
        assert_eq!(fs::read(&copy).unwrap(), b"gzipped xen");
        let text = fs::read_to_string(home.path().join("machines/m/machine.toml")).unwrap();
        assert!(text.contains("hypervisor = \"xen.gz\""), "{text}");
        assert!(
            text.contains("hypervisor_cmdline = \"console=com1 dom0_mem=1G\""),
            "{text}"
        );
        let loaded = load(home.path(), "m").unwrap().hypervisor.unwrap();
        assert_eq!(loaded.source_name, "xen.gz");
        assert_eq!(loaded.cmdline.as_deref(), Some("console=com1 dom0_mem=1G"));
        let description = describe(&load(home.path(), "m").unwrap());
        assert!(
            description.contains("hypervisor xen.gz, with the installer's kernel as dom0"),
            "{description}"
        );
        assert!(
            description.contains("command line console=com1 dom0_mem=1G"),
            "{description}"
        );

        // A new image keeps the saved command line; an empty one clears it.
        let xen_efi = hypervisor_image(source.path(), "xen.efi", b"MZ xen.efi");
        let edited = edit_with(home.path(), &["--hypervisor", &xen_efi], None).unwrap();
        let saved = edited.machine.hypervisor.unwrap();
        assert_eq!(saved.source_name, "xen.efi");
        assert_eq!(saved.cmdline.as_deref(), Some("console=com1 dom0_mem=1G"));
        assert_eq!(fs::read(&copy).unwrap(), b"MZ xen.efi");
        let edited = edit_with(home.path(), &["--hypervisor-cmdline", ""], None).unwrap();
        assert_eq!(edited.machine.hypervisor.unwrap().cmdline, None);
        assert!(copy.is_file());

        let edited = edit_with(home.path(), &["--remove-hypervisor"], None).unwrap();
        assert!(edited.machine.hypervisor.is_none());
        assert!(!copy.exists());
        let text = fs::read_to_string(home.path().join("machines/m/machine.toml")).unwrap();
        assert!(!text.contains("hypervisor ="), "{text}");
        assert!(!text.contains("hypervisor_cmdline"), "{text}");
        assert!(load(home.path(), "m").unwrap().hypervisor.is_none());
        let error = edit_with(home.path(), &["--hypervisor-cmdline", "x"], None)
            .err()
            .expect("a command line without a hypervisor must be refused");
        assert!(error.contains("needs a hypervisor"), "{error}");
    }

    #[test]
    fn a_hypervisor_needs_the_uefi_firmware() {
        let home = TempDir::new("machines-hypervisor-firmware");
        let source = TempDir::new("machines-hypervisor-firmware-source");
        let xen = hypervisor_image(source.path(), "xen.gz", b"xen");
        let (hardware, linux) = create_args(&["--hypervisor", &xen]);
        let error = create(
            home.path(),
            "m",
            Some(Distro::Alpine),
            &hardware,
            &linux,
            None,
            Some(Firmware::Bios),
            None,
        )
        .err()
        .expect("a bios machine cannot boot a hypervisor");
        assert!(error.contains("UEFI firmware"), "{error}");
        assert!(
            !home.path().join("machines/m").exists(),
            "nothing is left behind"
        );

        create_machine(home.path(), &["--hypervisor", &xen]);
        let error = edit_with(home.path(), &["--create-disk", "16"], Some(Firmware::Bios))
            .err()
            .expect("switching to bios must not strand the hypervisor");
        assert!(error.contains("UEFI firmware"), "{error}");
        let unchanged = load(home.path(), "m").unwrap();
        assert_eq!(unchanged.firmware, Firmware::Uefi);
        assert_eq!(unchanged.settings.disks.len(), 1, "no disk was created");
        let edited =
            edit_with(home.path(), &["--remove-hypervisor"], Some(Firmware::Bios)).unwrap();
        assert_eq!(edited.machine.firmware, Firmware::Bios);
        assert!(edited.machine.hypervisor.is_none());
    }

    #[test]
    fn installer_boots_run_under_the_hypervisor_and_an_installed_disk_is_refused() {
        let home = TempDir::new("machines-hypervisor-boot");
        let source = TempDir::new("machines-hypervisor-boot-source");
        let xen = hypervisor_image(source.path(), "xen.gz", b"saved xen");
        let machine = create_machine(
            home.path(),
            &["--hypervisor", &xen, "--hypervisor-cmdline", "console=com1"],
        );
        let installer = launch(&machine, None).unwrap();
        assert_eq!(installer.source, BootSource::Installer);
        let hypervisor = installer.hypervisor.unwrap();
        assert_eq!(hypervisor.image, b"saved xen");
        assert_eq!(hypervisor.cmdline.as_deref(), Some("console=com1"));
        // This run's command line, which is not saved.
        let once = launch_with(&machine, &["--hypervisor-cmdline", "console=com1 x"], None)
            .unwrap()
            .hypervisor
            .unwrap();
        assert_eq!(once.cmdline.as_deref(), Some("console=com1 x"));
        let other = hypervisor_image(source.path(), "other.gz", b"other xen");
        let once = launch_with(&machine, &["--hypervisor", &other], None)
            .unwrap()
            .hypervisor
            .unwrap();
        assert_eq!(
            (once.image.as_slice(), once.cmdline.as_deref()),
            (b"other xen".as_slice(), Some("console=com1"))
        );
        assert!(
            launch_with(&machine, &["--remove-hypervisor"], None)
                .unwrap()
                .hypervisor
                .is_none()
        );

        finish_install(&machine);
        for choice in [None, Some(BootSource::Disk)] {
            let error = launch(&machine, choice).err().expect("must be refused");
            assert!(error.contains("--boot-from installer"), "{error}");
            assert!(
                error.contains("quick edit m --remove-hypervisor"),
                "{error}"
            );
        }
        let disk = launch_with(&machine, &["--remove-hypervisor"], None).unwrap();
        assert_eq!(disk.source, BootSource::Disk);
        assert!(disk.hypervisor.is_none());
        let installer = launch(&machine, Some(BootSource::Installer)).unwrap();
        assert!(installer.hypervisor.is_some());
    }

    #[test]
    fn a_hypervisor_can_be_given_for_one_boot_of_a_machine_without_one() {
        let home = TempDir::new("machines-hypervisor-once");
        let source = TempDir::new("machines-hypervisor-once-source");
        let machine = create_machine(home.path(), &[]);
        let xen = hypervisor_image(source.path(), "xen.gz", b"xen");
        let installer = launch_with(&machine, &["--hypervisor", &xen], None).unwrap();
        let hypervisor = installer.hypervisor.unwrap();
        assert_eq!(
            (hypervisor.image.as_slice(), hypervisor.cmdline),
            (b"xen".as_slice(), None)
        );
        assert!(
            load(home.path(), "m").unwrap().hypervisor.is_none(),
            "not saved"
        );
        assert!(!machine.hypervisor_path().exists());
        let error = launch_with(&machine, &["--hypervisor-cmdline", "x"], None)
            .err()
            .expect("a command line without a hypervisor must be refused");
        assert!(error.contains("needs a hypervisor"), "{error}");
        let mut bios = machine;
        bios.firmware = Firmware::Bios;
        let error = launch_with(&bios, &["--hypervisor", &xen], None)
            .err()
            .expect("a bios machine cannot boot a hypervisor");
        assert!(error.contains("`quick edit m --firmware uefi`"), "{error}");
    }
}
