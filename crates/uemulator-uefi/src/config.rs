use alloc::string::{String, ToString};
use alloc::vec::Vec;

pub const DEFAULT_KERNEL: &str = "\\vmlinuz";
pub const DEFAULT_INITRD: &str = "\\initramfs";
pub const DEFAULT_MEMORY_MIB: usize = 1024;
/// The shared heap every processor allocates from (`heap.rs`); the guest's RAM is not in it.
pub const DEFAULT_HEAP_MIB: usize = 256;
/// Read from the filesystem the application was loaded from.
pub const CONFIG_FILE: &str = "\\uemulator.cfg";
/// Where `jit_cache_size=` keeps the JIT's compiled code between boots, on the same filesystem.
pub const DEFAULT_JIT_CACHE_FILE: &str = "\\uemulator-jit.cache";

/// `initrd=none` boots without an initramfs, `kernel=none` boots the disks through the firmware.
const NONE: &str = "none";
/// Prefix of a `disk=` value that names a whole disk the firmware sees, by its index in the list
/// the application prints, rather than an image file.
const BLOCK_IO_PREFIX: &str = "blockio:";
/// Prefix of a `net=` value: the firmware network card by its index.
const SNP_PREFIX: &str = "snp:";
/// Everything after this word goes to the kernel command line.
const CMDLINE_SEPARATOR: &str = "--";
const COMMENT_PREFIX: char = '#';

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accel {
    /// Hardware virtualization when the CPU offers it, the emulator otherwise.
    Auto,
    /// Hardware virtualization only; an error where unavailable.
    Hardware,
    /// The interpreter, even where hardware virtualization is available.
    Emulator,
}

/// The emulator's code generation; see `uemulator::JitMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jit {
    /// Generated code when the firmware hands out executable memory, the interpreter otherwise.
    /// There is no `on` that fails instead: the library only asks for the memory when it builds
    /// the vCPU, too late for `EmulatedMachine::new` to refuse.
    Auto,
    Off,
}

/// What the guest boots through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Firmware {
    /// Straight into the kernel's 64-bit entry point (`MachineConfig::kernel` alone).
    None,
    /// The embedded x86 UEFI firmware, which boots the kernel through its EFI stub or, with
    /// `kernel=none`, whatever is installed on the disks.
    Uefi,
}

/// A disk for the guest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiskSource {
    /// An image file (raw, or `.udisk`) on the filesystem the application was loaded from.
    File(String),
    /// A whole disk the firmware sees, by its index among them.
    BlockIo(usize),
}

/// A PCI function on the machine: `SSSS:BB:DD.F`, or `BB:DD.F` on segment 0, in hex as `lspci`
/// writes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciLocation {
    pub segment: u16,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

/// A slot number has 5 bits, a function 3.
const MAX_PCI_DEVICE: u8 = 31;
const MAX_PCI_FUNCTION: u8 = 7;

impl PciLocation {
    pub fn parse(text: &str) -> Option<PciLocation> {
        let (rest, function) = text.split_once('.')?;
        let parts: Vec<&str> = rest.split(':').collect();
        let (segment, bus, device) = match parts.as_slice() {
            [segment, bus, device] => (u16::from_str_radix(segment, 16).ok()?, *bus, *device),
            [bus, device] => (0, *bus, *device),
            _ => return None,
        };
        let location = PciLocation {
            segment,
            bus: u8::from_str_radix(bus, 16).ok()?,
            device: u8::from_str_radix(device, 16).ok()?,
            function: u8::from_str_radix(function, 16).ok()?,
        };
        (location.device <= MAX_PCI_DEVICE && location.function <= MAX_PCI_FUNCTION)
            .then_some(location)
    }
}

impl core::fmt::Display for PciLocation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.segment, self.bus, self.device, self.function
        )
    }
}

#[derive(Debug)]
pub struct Config {
    /// Path on the boot filesystem, with `\` separators; `None` boots the disks.
    pub kernel: Option<String>,
    pub initrd: Option<String>,
    pub memory_mib: usize,
    pub accel: Accel,
    pub jit: Jit,
    /// Run the JIT in lockstep with the interpreter and stop at the first block where they
    /// differ (`MachineConfig::verify_jit`).
    pub verify: bool,
    pub firmware: Firmware,
    pub disks: Vec<DiskSource>,
    /// The firmware network card the guest's virtio-net is bridged to, by index; `None` gives the
    /// guest no network card.
    pub net: Option<usize>,
    /// Host PCI functions handed to the guest whole, in order.
    pub passthrough: Vec<PciLocation>,
    /// vCPUs; more than one runs each on another processor of the machine.
    pub cpus: usize,
    pub heap_mib: usize,
    /// Show the guest's screen on the machine's display, with its keyboard as the guest's.
    pub display: bool,
    /// Words appended to the library's default kernel command line.
    pub cmdline_extra: Vec<String>,
    /// The persistent JIT cache's cap in MiB; 0, the default, keeps none. Off by default unlike
    /// the CLI's machines: an ESP is often a few hundred MiB, and a boot writes tens of MiB.
    pub jit_cache_mib: usize,
    /// Its file on the filesystem the application was loaded from.
    pub jit_cache_file: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            kernel: Some(DEFAULT_KERNEL.to_string()),
            initrd: Some(DEFAULT_INITRD.to_string()),
            memory_mib: DEFAULT_MEMORY_MIB,
            accel: Accel::Auto,
            jit: Jit::Auto,
            verify: false,
            firmware: Firmware::None,
            disks: Vec::new(),
            net: None,
            passthrough: Vec::new(),
            display: false,
            cpus: 1,
            heap_mib: DEFAULT_HEAP_MIB,
            cmdline_extra: Vec::new(),
            jit_cache_mib: 0,
            jit_cache_file: DEFAULT_JIT_CACHE_FILE.to_string(),
        }
    }
}

impl Config {
    /// Applies whitespace-separated `key=value` words: `kernel=` (`none` boots the disks through
    /// the firmware), `initrd=` (`none` boots without one), `mem=` (MiB), `cpus=`, `heap=` (MiB),
    /// `accel=auto|hv|emu`,
    /// `firmware=none|uefi`, `disk=PATH` or `disk=blockio:N`, `passthrough=SSSS:BB:DD.F`,
    /// `net=snp:N|none`, `display=on|off`, `jit=auto|off`, `jit_cache_size=` (MiB, 0 off),
    /// `jit_cache=PATH` and `verify=on|off`. Everything after a bare `--` is appended to the kernel command line.
    /// Later calls override earlier ones, so the config file can be overridden by the load
    /// options, except `disk=` and `passthrough=`, which accumulate (one disk per word, in order). Only whole lines
    /// starting with `#` are comments.
    pub fn apply(&mut self, text: &str) -> Result<(), String> {
        let mut rest = false;
        let words = text
            .lines()
            .filter(|line| !line.trim_start().starts_with(COMMENT_PREFIX))
            .flat_map(str::split_whitespace);
        for word in words {
            if rest {
                self.cmdline_extra.push(word.to_string());
            } else if word == CMDLINE_SEPARATOR {
                rest = true;
            } else if let Some((key, value)) = word.split_once('=') {
                match key {
                    "kernel" if value == NONE => self.kernel = None,
                    "kernel" => self.kernel = Some(value.to_string()),
                    "firmware" => {
                        self.firmware = match value {
                            "none" => Firmware::None,
                            "uefi" => Firmware::Uefi,
                            _ => return Err(alloc::format!("bad firmware value {value:?}")),
                        }
                    }
                    "passthrough" => self.passthrough.push(
                        PciLocation::parse(value)
                            .ok_or_else(|| alloc::format!("bad PCI location {value:?}"))?,
                    ),
                    "net" if value == NONE => self.net = None,
                    "net" => {
                        let index = value
                            .strip_prefix(SNP_PREFIX)
                            .ok_or_else(|| alloc::format!("bad net value {value:?}"))?;
                        self.net = Some(
                            index
                                .parse()
                                .map_err(|_| alloc::format!("bad network card index {index:?}"))?,
                        );
                    }
                    "disk" => self.disks.push(match value.strip_prefix(BLOCK_IO_PREFIX) {
                        Some(index) => DiskSource::BlockIo(
                            index
                                .parse()
                                .map_err(|_| alloc::format!("bad disk index {index:?}"))?,
                        ),
                        None if value.is_empty() => return Err("empty disk path".into()),
                        None => DiskSource::File(value.to_string()),
                    }),
                    "initrd" if value == NONE => self.initrd = None,
                    "initrd" => self.initrd = Some(value.to_string()),
                    "accel" => {
                        self.accel = match value {
                            "auto" => Accel::Auto,
                            "hv" => Accel::Hardware,
                            "emu" => Accel::Emulator,
                            _ => return Err(alloc::format!("bad accel value {value:?}")),
                        }
                    }
                    "jit" => {
                        self.jit = match value {
                            "auto" => Jit::Auto,
                            "off" => Jit::Off,
                            _ => return Err(alloc::format!("bad jit value {value:?}")),
                        }
                    }
                    "jit_cache_size" => {
                        self.jit_cache_mib = value
                            .parse()
                            .map_err(|_| alloc::format!("bad jit_cache_size value {value:?}"))?
                    }
                    "jit_cache" if value.is_empty() => return Err("empty jit_cache path".into()),
                    "jit_cache" => self.jit_cache_file = value.to_string(),
                    "display" => {
                        self.display = match value {
                            "on" => true,
                            "off" => false,
                            _ => return Err(alloc::format!("bad display value {value:?}")),
                        }
                    }
                    "verify" => {
                        self.verify = match value {
                            "on" => true,
                            "off" => false,
                            _ => return Err(alloc::format!("bad verify value {value:?}")),
                        }
                    }
                    "cpus" => {
                        self.cpus = match value.parse() {
                            Ok(cpus) if cpus > 0 => cpus,
                            _ => return Err(alloc::format!("bad cpus value {value:?}")),
                        }
                    }
                    "heap" => {
                        self.heap_mib = value
                            .parse()
                            .map_err(|_| alloc::format!("bad heap value {value:?}"))?
                    }
                    "mem" => {
                        self.memory_mib = value
                            .parse()
                            .map_err(|_| alloc::format!("bad mem value {value:?}"))?
                    }
                    _ => return Err(alloc::format!("unknown option {key:?}")),
                }
            } else {
                return Err(alloc::format!("unexpected word {word:?}"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn applied(text: &str) -> Config {
        let mut config = Config::default();
        config.apply(text).unwrap();
        config
    }

    fn error_of(text: &str) -> String {
        Config::default().apply(text).unwrap_err()
    }

    #[test]
    fn defaults_boot_the_conventional_files_with_a_gigabyte() {
        let config = Config::default();
        assert_eq!(config.kernel.as_deref(), Some("\\vmlinuz"));
        assert_eq!(config.initrd.as_deref(), Some("\\initramfs"));
        assert_eq!(config.memory_mib, 1024);
        assert_eq!(config.accel, Accel::Auto);
        assert_eq!(config.jit, Jit::Auto);
        assert!(!config.verify);
        assert!(config.cmdline_extra.is_empty());
        assert_eq!(CONFIG_FILE, "\\uemulator.cfg");
    }

    #[test]
    fn empty_text_changes_nothing() {
        let config = applied("");
        assert_eq!(config.kernel.as_deref(), Some(DEFAULT_KERNEL));
        assert_eq!(config.memory_mib, DEFAULT_MEMORY_MIB);
        let config = applied("   \n\t\n");
        assert_eq!(config.kernel.as_deref(), Some(DEFAULT_KERNEL));
    }

    #[test]
    fn kernel_and_initrd_paths_are_taken_verbatim() {
        let config = applied("kernel=\\boot\\bzImage initrd=\\boot\\rd.img");
        assert_eq!(config.kernel.as_deref(), Some("\\boot\\bzImage"));
        assert_eq!(config.initrd.as_deref(), Some("\\boot\\rd.img"));
    }

    #[test]
    fn value_may_contain_equals_signs() {
        assert_eq!(applied("kernel=a=b").kernel.as_deref(), Some("a=b"));
    }

    #[test]
    fn initrd_none_boots_without_one() {
        assert_eq!(applied("initrd=none").initrd, None);
    }

    #[test]
    fn initrd_none_is_case_sensitive() {
        assert_eq!(applied("initrd=None").initrd.as_deref(), Some("None"));
    }

    #[test]
    fn a_later_initrd_path_replaces_none() {
        assert_eq!(
            applied("initrd=none initrd=\\x").initrd.as_deref(),
            Some("\\x")
        );
    }

    #[test]
    fn memory_is_in_mib() {
        assert_eq!(applied("mem=512").memory_mib, 512);
        assert_eq!(applied("mem=0").memory_mib, 0);
    }

    #[test]
    fn memory_rejects_anything_but_a_number() {
        for bad in ["mem=", "mem=abc", "mem=-1", "mem=1.5", "mem=1G", "mem=0x10"] {
            let message = error_of(bad);
            assert!(message.starts_with("bad mem value"), "{bad}: {message}");
        }
    }

    #[test]
    fn memory_rejects_numbers_too_large_for_usize() {
        assert!(error_of("mem=99999999999999999999999").contains("bad mem value"));
    }

    #[test]
    fn accel_values_map_to_their_modes() {
        assert_eq!(applied("accel=auto").accel, Accel::Auto);
        assert_eq!(applied("accel=hv").accel, Accel::Hardware);
        assert_eq!(applied("accel=emu").accel, Accel::Emulator);
    }

    #[test]
    fn accel_rejects_other_values() {
        for bad in ["accel=", "accel=kvm", "accel=HV", "accel=hardware"] {
            let message = error_of(bad);
            assert!(message.starts_with("bad accel value"), "{bad}: {message}");
        }
    }

    #[test]
    fn unknown_option_is_an_error_naming_it() {
        let message = error_of("colour=red");
        assert!(message.contains("unknown option"));
        assert!(message.contains("colour"));
    }

    #[test]
    fn option_without_a_key_is_unknown() {
        assert!(error_of("=value").contains("unknown option"));
    }

    #[test]
    fn bare_word_before_the_separator_is_an_error() {
        let message = error_of("quiet");
        assert!(message.contains("unexpected word"));
        assert!(message.contains("quiet"));
    }

    #[test]
    fn words_after_the_separator_go_to_the_kernel_command_line() {
        let config = applied("mem=256 -- console=ttyS0 quiet root=/dev/ram0");
        assert_eq!(config.memory_mib, 256);
        assert_eq!(
            config.cmdline_extra,
            vec!["console=ttyS0", "quiet", "root=/dev/ram0"]
        );
    }

    #[test]
    fn options_after_the_separator_are_not_interpreted() {
        let config = applied("-- mem=1 kernel=x accel=hv bogus");
        assert_eq!(config.memory_mib, DEFAULT_MEMORY_MIB);
        assert_eq!(config.kernel.as_deref(), Some(DEFAULT_KERNEL));
        assert_eq!(config.accel, Accel::Auto);
        assert_eq!(
            config.cmdline_extra,
            vec!["mem=1", "kernel=x", "accel=hv", "bogus"]
        );
    }

    #[test]
    fn a_second_separator_is_an_ordinary_command_line_word() {
        assert_eq!(applied("-- a -- b").cmdline_extra, vec!["a", "--", "b"]);
    }

    #[test]
    fn separator_with_nothing_after_it_adds_nothing() {
        assert!(applied("mem=64 --").cmdline_extra.is_empty());
    }

    #[test]
    fn command_line_continues_over_lines() {
        let config = applied("--\nconsole=ttyS0\nquiet\n");
        assert_eq!(config.cmdline_extra, vec!["console=ttyS0", "quiet"]);
    }

    #[test]
    fn options_on_separate_lines_all_apply() {
        let config = applied("kernel=\\k\ninitrd=none\nmem=128\naccel=emu\n");
        assert_eq!(config.kernel.as_deref(), Some("\\k"));
        assert_eq!(config.initrd, None);
        assert_eq!(config.memory_mib, 128);
        assert_eq!(config.accel, Accel::Emulator);
    }

    #[test]
    fn lines_starting_with_a_hash_are_comments() {
        let config = applied("# mem=1\nmem=2\n   # accel=bogus\n\t#kernel=nope\n");
        assert_eq!(config.memory_mib, 2);
        assert_eq!(config.kernel.as_deref(), Some(DEFAULT_KERNEL));
    }

    #[test]
    fn a_hash_in_the_middle_of_a_line_is_not_a_comment() {
        assert_eq!(applied("kernel=a#b").kernel.as_deref(), Some("a#b"));
        assert!(error_of("mem=1 # note").contains("unexpected word"));
    }

    #[test]
    fn comment_lines_inside_the_command_line_are_skipped() {
        let config = applied("-- a\n# b\nc");
        assert_eq!(config.cmdline_extra, vec!["a", "c"]);
    }

    #[test]
    fn whitespace_of_any_kind_separates_words() {
        let config = applied("mem=8\t\tkernel=\\k   accel=emu");
        assert_eq!(config.memory_mib, 8);
        assert_eq!(config.kernel.as_deref(), Some("\\k"));
        assert_eq!(config.accel, Accel::Emulator);
    }

    #[test]
    fn crlf_line_endings_are_fine() {
        let config = applied("mem=32\r\nkernel=\\k\r\n");
        assert_eq!(config.memory_mib, 32);
        assert_eq!(config.kernel.as_deref(), Some("\\k"));
    }

    #[test]
    fn a_later_apply_overrides_an_earlier_one() {
        let mut config = Config::default();
        config
            .apply("mem=64 kernel=\\a initrd=none accel=hv")
            .unwrap();
        config
            .apply("mem=128 kernel=\\b initrd=\\c accel=emu")
            .unwrap();
        assert_eq!(config.memory_mib, 128);
        assert_eq!(config.kernel.as_deref(), Some("\\b"));
        assert_eq!(config.initrd.as_deref(), Some("\\c"));
        assert_eq!(config.accel, Accel::Emulator);
    }

    #[test]
    fn an_apply_keeps_what_it_does_not_mention() {
        let mut config = Config::default();
        config.apply("mem=64").unwrap();
        config.apply("kernel=\\b").unwrap();
        assert_eq!(config.memory_mib, 64);
        assert_eq!(config.kernel.as_deref(), Some("\\b"));
    }

    #[test]
    fn command_line_words_accumulate_over_applies() {
        let mut config = Config::default();
        config.apply("-- one").unwrap();
        config.apply("-- two three").unwrap();
        assert_eq!(config.cmdline_extra, vec!["one", "two", "three"]);
    }

    #[test]
    fn the_separator_state_does_not_carry_into_the_next_apply() {
        let mut config = Config::default();
        config.apply("--").unwrap();
        config.apply("mem=2").unwrap();
        assert_eq!(config.memory_mib, 2);
        assert!(config.cmdline_extra.is_empty());
    }

    #[test]
    fn an_error_stops_before_later_words_but_keeps_earlier_ones() {
        let mut config = Config::default();
        assert!(config.apply("mem=7 bogus=1 mem=9").is_err());
        assert_eq!(config.memory_mib, 7);
    }

    #[test]
    fn empty_value_sets_an_empty_kernel_path() {
        // Nothing rejects it here; reading the file then fails with a clear message.
        assert_eq!(applied("kernel=").kernel.as_deref(), Some(""));
    }

    #[test]
    fn jit_takes_auto_and_off() {
        assert_eq!(applied("jit=off").jit, Jit::Off);
        assert_eq!(Config::default().jit_cache_mib, 0, "off unless asked for");
        assert_eq!(applied("jit_cache_size=64").jit_cache_mib, 64);
        assert_eq!(
            applied("jit_cache_size=64 jit_cache_size=0").jit_cache_mib,
            0
        );
        assert_eq!(
            error_of("jit_cache_size=lots"),
            "bad jit_cache_size value \"lots\""
        );
        assert_eq!(
            Config::default().jit_cache_file,
            DEFAULT_JIT_CACHE_FILE.to_string()
        );
        assert_eq!(
            applied("jit_cache=\\efi\\jit.bin").jit_cache_file,
            "\\efi\\jit.bin"
        );
        assert_eq!(error_of("jit_cache="), "empty jit_cache path");
        assert_eq!(error_of("jit=on"), "bad jit value \"on\"");
        assert_eq!(applied("jit=off jit=auto").jit, Jit::Auto);
        assert_eq!(error_of("jit=yes"), "bad jit value \"yes\"");
    }

    #[test]
    fn verify_takes_on_and_off() {
        assert!(applied("verify=on").verify);
        assert!(!applied("verify=on verify=off").verify);
        assert_eq!(error_of("verify=1"), "bad verify value \"1\"");
    }

    #[test]
    fn kernel_none_boots_the_disks() {
        assert_eq!(applied("kernel=none").kernel, None);
        assert_eq!(
            applied("kernel=none kernel=\\k").kernel.as_deref(),
            Some("\\k")
        );
    }

    #[test]
    fn firmware_is_none_unless_asked_for() {
        assert_eq!(Config::default().firmware, Firmware::None);
        assert_eq!(applied("firmware=uefi").firmware, Firmware::Uefi);
        assert_eq!(
            applied("firmware=uefi firmware=none").firmware,
            Firmware::None
        );
        assert_eq!(error_of("firmware=bios"), "bad firmware value \"bios\"");
    }

    #[test]
    fn disks_accumulate_in_order() {
        let config = applied("disk=\\a.udisk disk=blockio:2\ndisk=\\b.img");
        assert_eq!(
            config.disks,
            vec![
                DiskSource::File("\\a.udisk".into()),
                DiskSource::BlockIo(2),
                DiskSource::File("\\b.img".into()),
            ]
        );
        let mut config = applied("disk=\\a");
        config.apply("disk=\\b").unwrap();
        assert_eq!(config.disks.len(), 2);
    }

    #[test]
    fn a_bad_disk_is_an_error() {
        assert_eq!(error_of("disk="), "empty disk path");
        assert_eq!(error_of("disk=blockio:x"), "bad disk index \"x\"");
        assert_eq!(error_of("disk=blockio:-1"), "bad disk index \"-1\"");
    }

    #[test]
    fn net_names_a_firmware_card_or_none() {
        assert_eq!(Config::default().net, None);
        assert_eq!(applied("net=snp:0").net, Some(0));
        assert_eq!(applied("net=snp:3 net=none").net, None);
        assert_eq!(error_of("net=eth0"), "bad net value \"eth0\"");
        assert_eq!(error_of("net=snp:"), "bad network card index \"\"");
    }

    #[test]
    fn display_is_off_unless_asked_for() {
        assert!(!Config::default().display);
        assert!(applied("display=on").display);
        assert!(!applied("display=on display=off").display);
        assert_eq!(error_of("display=yes"), "bad display value \"yes\"");
    }

    #[test]
    fn cpus_and_heap_take_counts() {
        let config = Config::default();
        assert_eq!((config.cpus, config.heap_mib), (1, DEFAULT_HEAP_MIB));
        let config = applied("cpus=4 heap=512");
        assert_eq!((config.cpus, config.heap_mib), (4, 512));
        assert_eq!(error_of("cpus=0"), "bad cpus value \"0\"");
        assert_eq!(error_of("heap=lots"), "bad heap value \"lots\"");
    }

    #[test]
    fn passthrough_takes_pci_locations_as_lspci_writes_them() {
        let config = applied("passthrough=0000:01:00.0 passthrough=02:1f.7");
        assert_eq!(
            config.passthrough,
            vec![
                PciLocation {
                    segment: 0,
                    bus: 1,
                    device: 0,
                    function: 0
                },
                PciLocation {
                    segment: 0,
                    bus: 2,
                    device: 0x1f,
                    function: 7
                },
            ]
        );
        assert_eq!(config.passthrough[1].to_string(), "0000:02:1f.7");
        assert_eq!(
            PciLocation::parse("000a:ff:00.1"),
            Some(PciLocation {
                segment: 10,
                bus: 0xff,
                device: 0,
                function: 1
            })
        );
    }

    #[test]
    fn a_bad_pci_location_is_an_error() {
        for bad in ["01:00", "01:20.0", "01:00.8", "1:2:3:4.0", "xx:00.0", ""] {
            assert!(
                error_of(&alloc::format!("passthrough={bad}")).contains("bad PCI location"),
                "{bad}"
            );
        }
    }
}
