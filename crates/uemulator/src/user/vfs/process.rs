//! `/proc`: the program's own processes, and what the emulated CPU and memory are. Names that are
//! not here are the host's, except that a number is always a process of ours or nothing.

use alloc::collections::BTreeSet;
use core::fmt::Write;

use super::{LinkTarget, Node, Overlay, device};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex};
use crate::user::address_space::{AddressSpace, Backing};
use crate::user::credentials::{Credentials, Ids, ROOT};
use crate::user::errno::Errno;
use crate::user::exec::{CLOCK_TICKS_PER_SECOND, STACK_TOP};
use crate::user::file::{
    FileObject, FileTable, Generated, GeneratedSource, O_ACCMODE, O_CLOEXEC, O_WRONLY, OpenFile,
};
use crate::user::host::{ClockKind, FileKind, Metadata, OpenOptions};
use crate::user::kernel::Kernel;
use crate::user::memory::PAGE_BYTES;
use crate::user::signal::SignalSet;
use crate::user::syscall::system::{NODE_NAME, RELEASE, VERSION};
use crate::user::task::{
    Filesystem, Process, RLIMIT_CORE, RLIMIT_NOFILE, RLIMIT_STACK, Shared, TaskId, UNLIMITED,
};

const NS_PER_SECOND: u64 = 1_000_000_000;
const KIB: u64 = 1024;
/// `TASK_COMM_LEN` without the zero.
const MAX_COMMAND_NAME: usize = 15;
/// Where `/proc/self/maps` puts the names.
const MAPS_NAME_COLUMN: usize = 73;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ProcessNode {
    /// A directory above the files of `SYSTEM_FILES`, by its path under `/proc`.
    Directory(Vec<u8>),
    System(SystemFile),
    SelfLink,
    ThreadSelfLink,
    MountsLink,
    Task {
        id: TaskId,
        entry: TaskEntry,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SystemFile {
    CpuInfo,
    MemInfo,
    Stat,
    Uptime,
    LoadAverage,
    Version,
    FileSystems,
    CommandLine,
    OsType,
    OsRelease,
    OsVersion,
    HostName,
    DomainName,
    Uuid,
    /// The same text always.
    Fixed(&'static str),
}

const SYSTEM_FILES: &[(&str, SystemFile)] = &[
    ("/cpuinfo", SystemFile::CpuInfo),
    ("/meminfo", SystemFile::MemInfo),
    ("/stat", SystemFile::Stat),
    ("/uptime", SystemFile::Uptime),
    ("/loadavg", SystemFile::LoadAverage),
    ("/version", SystemFile::Version),
    ("/filesystems", SystemFile::FileSystems),
    ("/cmdline", SystemFile::CommandLine),
    ("/sys/kernel/ostype", SystemFile::OsType),
    ("/sys/kernel/osrelease", SystemFile::OsRelease),
    ("/sys/kernel/version", SystemFile::OsVersion),
    ("/sys/kernel/hostname", SystemFile::HostName),
    ("/sys/kernel/domainname", SystemFile::DomainName),
    ("/sys/kernel/random/uuid", SystemFile::Uuid),
    (
        "/sys/kernel/random/entropy_avail",
        SystemFile::Fixed("256\n"),
    ),
    ("/sys/kernel/pid_max", SystemFile::Fixed("4194304\n")),
    ("/sys/kernel/threads-max", SystemFile::Fixed("4194304\n")),
    ("/sys/kernel/ngroups_max", SystemFile::Fixed("65536\n")),
    ("/sys/kernel/cap_last_cap", SystemFile::Fixed("40\n")),
    ("/sys/kernel/overflowuid", SystemFile::Fixed("65534\n")),
    ("/sys/kernel/overflowgid", SystemFile::Fixed("65534\n")),
    (
        "/sys/fs/file-max",
        SystemFile::Fixed("9223372036854775807\n"),
    ),
    ("/sys/fs/nr_open", SystemFile::Fixed("1048576\n")),
    ("/sys/fs/pipe-max-size", SystemFile::Fixed("1048576\n")),
    ("/sys/vm/max_map_count", SystemFile::Fixed("65530\n")),
    ("/sys/vm/mmap_min_addr", SystemFile::Fixed("65536\n")),
    ("/sys/vm/overcommit_memory", SystemFile::Fixed("0\n")),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TaskEntry {
    Directory,
    Descriptors,
    DescriptorInfos,
    Tasks,
    Descriptor(u32),
    DescriptorInfo(u32),
    Executable,
    WorkingDirectory,
    Root,
    CommandLine,
    Environment,
    Name,
    Maps,
    Status,
    Stat,
    MemoryPages,
    Mounts,
    MountInfo,
    Limits,
    ControlGroup,
    OutOfMemoryScore,
}

const TASK_ENTRIES: &[(&str, TaskEntry, FileKind)] = &[
    ("fd", TaskEntry::Descriptors, FileKind::Directory),
    ("fdinfo", TaskEntry::DescriptorInfos, FileKind::Directory),
    ("task", TaskEntry::Tasks, FileKind::Directory),
    ("exe", TaskEntry::Executable, FileKind::Symlink),
    ("cwd", TaskEntry::WorkingDirectory, FileKind::Symlink),
    ("root", TaskEntry::Root, FileKind::Symlink),
    ("cmdline", TaskEntry::CommandLine, FileKind::Regular),
    ("environ", TaskEntry::Environment, FileKind::Regular),
    ("comm", TaskEntry::Name, FileKind::Regular),
    ("maps", TaskEntry::Maps, FileKind::Regular),
    ("status", TaskEntry::Status, FileKind::Regular),
    ("stat", TaskEntry::Stat, FileKind::Regular),
    ("statm", TaskEntry::MemoryPages, FileKind::Regular),
    ("mounts", TaskEntry::Mounts, FileKind::Regular),
    ("mountinfo", TaskEntry::MountInfo, FileKind::Regular),
    ("limits", TaskEntry::Limits, FileKind::Regular),
    ("cgroup", TaskEntry::ControlGroup, FileKind::Regular),
    (
        "oom_score_adj",
        TaskEntry::OutOfMemoryScore,
        FileKind::Regular,
    ),
];

/// What `/proc` shows of a task, wherever it is held.
struct TaskView {
    process: TaskId,
    files: Shared<FileTable>,
    address_space: Shared<AddressSpace>,
    filesystem: Shared<Filesystem>,
    credentials: Credentials,
    /// `None` for the task that runs, whose mask only its handler can see.
    blocked: Option<SignalSet>,
    sleeping: bool,
}

/// Bytes, in pages that are there and in all.
struct MemoryUse {
    size: u64,
    resident: u64,
}

fn number(text: &[u8]) -> Option<u32> {
    // No sign and no leading zero, which `parse` would take.
    if text.is_empty()
        || !text.iter().all(u8::is_ascii_digit)
        || (text.len() > 1 && text[0] == b'0')
    {
        return None;
    }
    core::str::from_utf8(text).ok()?.parse().ok()
}

impl Kernel {
    /// By what follows `/proc` in the path.
    pub(super) fn process_node(&mut self, rest: &[u8]) -> Overlay {
        let node = |node| Overlay::Node(Node::Process(node));
        match rest {
            b"" => return node(ProcessNode::Directory(Vec::new())),
            b"/self" => return node(ProcessNode::SelfLink),
            b"/thread-self" => return node(ProcessNode::ThreadSelfLink),
            b"/mounts" => return node(ProcessNode::MountsLink),
            _ => {}
        }
        for (path, file) in SYSTEM_FILES {
            if path.as_bytes() == rest {
                return node(ProcessNode::System(*file));
            }
            let below = path.as_bytes().strip_prefix(rest);
            if below.is_some_and(|below| below.starts_with(b"/")) {
                return node(ProcessNode::Directory(rest.to_vec()));
            }
        }
        let mut names = rest[1..].split(|&byte| byte == b'/');
        let first = names.next().unwrap_or_default();
        if !first.iter().all(u8::is_ascii_digit) {
            return Overlay::None;
        }
        let names: Vec<&[u8]> = names.collect();
        match self.task_node(first, &names) {
            Some((id, entry)) => node(ProcessNode::Task { id, entry }),
            None => Overlay::Absent,
        }
    }

    fn task_node(&self, id: &[u8], names: &[&[u8]]) -> Option<(TaskId, TaskEntry)> {
        let id = number(id)?;
        let view = self.task_view(id)?;
        let entry = match names {
            [] => TaskEntry::Directory,
            [name] => {
                TASK_ENTRIES
                    .iter()
                    .find(|(known, _, _)| known.as_bytes() == *name)?
                    .1
            }
            [b"task", task, rest @ ..] => {
                let process = self.processes.get(&view.process)?;
                if !process.tasks.contains(&number(task)?) {
                    return None;
                }
                return self.task_node(task, rest);
            }
            [directory @ (b"fd" | b"fdinfo"), descriptor] => {
                let descriptor = number(descriptor)?;
                view.files.lock().unwrap().get(descriptor).ok()?;
                if *directory == b"fd" {
                    TaskEntry::Descriptor(descriptor)
                } else {
                    TaskEntry::DescriptorInfo(descriptor)
                }
            }
            _ => return None,
        };
        Some((id, entry))
    }

    fn task_view(&self, id: TaskId) -> Option<TaskView> {
        let caller = &self.caller;
        if caller.task == id {
            return Some(TaskView {
                process: caller.process,
                files: caller.files.upgrade()?,
                address_space: caller.address_space.upgrade()?,
                filesystem: caller.filesystem.upgrade()?,
                credentials: caller.credentials.clone()?,
                blocked: None,
                sleeping: false,
            });
        }
        let task = self.tasks.get(&id)?;
        Some(TaskView {
            process: task.process,
            files: task.files.clone(),
            address_space: task.address_space.clone(),
            filesystem: task.filesystem.clone(),
            credentials: task.credentials.clone(),
            blocked: Some(task.blocked_signals),
            sleeping: task.wait.is_some(),
        })
    }

    fn descriptor(&self, id: TaskId, number: u32) -> Result<Arc<OpenFile>, Errno> {
        let view = self.task_view(id).ok_or(Errno::ENOENT)?;
        let files = view.files.lock().unwrap();
        files.get(number).map_err(|_| Errno::ENOENT)
    }

    pub(super) fn process_metadata(&self, node: &ProcessNode) -> Metadata {
        let (kind, permissions) = match node {
            ProcessNode::Directory(_) => (FileKind::Directory, 0o555),
            ProcessNode::System(_) => (FileKind::Regular, 0o444),
            ProcessNode::SelfLink | ProcessNode::ThreadSelfLink | ProcessNode::MountsLink => {
                (FileKind::Symlink, 0o777)
            }
            ProcessNode::Task { id, entry } => match entry {
                TaskEntry::Directory
                | TaskEntry::Descriptors
                | TaskEntry::DescriptorInfos
                | TaskEntry::Tasks => (FileKind::Directory, 0o555),
                TaskEntry::Descriptor(number) => {
                    let access = self
                        .descriptor(*id, *number)
                        .map_or(0, |file| file.flags() & O_ACCMODE);
                    let permissions = match access {
                        0 => 0o500,
                        O_WRONLY => 0o300,
                        _ => 0o700,
                    };
                    (FileKind::Symlink, permissions)
                }
                TaskEntry::Executable | TaskEntry::WorkingDirectory | TaskEntry::Root => {
                    (FileKind::Symlink, 0o777)
                }
                TaskEntry::Environment => (FileKind::Regular, 0o400),
                _ => (FileKind::Regular, 0o444),
            },
        };
        let now = self.host.now_ns(ClockKind::Realtime) as i64;
        let view = match node {
            ProcessNode::Task { id, .. } => self.task_view(*id),
            _ => None,
        };
        let (user, group) = view.map_or((ROOT, ROOT), |view| {
            let Credentials { user, group, .. } = view.credentials;
            (user.effective, group.effective)
        });
        Metadata {
            kind,
            permissions,
            links: 1 + (kind == FileKind::Directory) as u64,
            user,
            group,
            accessed_ns: now,
            modified_ns: now,
            changed_ns: now,
            ..Default::default()
        }
    }

    pub(super) fn process_link(&mut self, node: &ProcessNode) -> Result<LinkTarget, Errno> {
        let caller = &self.caller;
        let path = match node {
            // Nobody asks: the first program is being loaded.
            ProcessNode::SelfLink | ProcessNode::ThreadSelfLink if caller.task == 0 => {
                return Err(Errno::ENOENT);
            }
            ProcessNode::SelfLink => format!("{}", caller.process).into_bytes(),
            ProcessNode::ThreadSelfLink => {
                format!("{}/task/{}", caller.process, caller.task).into_bytes()
            }
            ProcessNode::MountsLink => b"self/mounts".to_vec(),
            ProcessNode::Task { id, entry } => {
                let view = self.task_view(*id).ok_or(Errno::ENOENT)?;
                match entry {
                    TaskEntry::Root => b"/".to_vec(),
                    TaskEntry::WorkingDirectory => {
                        view.filesystem.lock().unwrap().working_directory.clone()
                    }
                    TaskEntry::Executable => {
                        let process = self.processes.get(&view.process).ok_or(Errno::ENOENT)?;
                        let path = process.executable.clone();
                        // It may have been started through a link.
                        self.resolve_existing(b"/", &path, super::Lookup::FOLLOW)
                            .map_or(path, |(path, _)| path)
                    }
                    TaskEntry::Descriptor(number) => {
                        let file = self.descriptor(*id, *number)?;
                        return Ok(LinkTarget {
                            path: descriptor_text(&file),
                            file: Some(file),
                        });
                    }
                    _ => return Err(Errno::EINVAL),
                }
            }
            _ => return Err(Errno::EINVAL),
        };
        Ok(LinkTarget { path, file: None })
    }

    pub(super) fn process_names(
        &mut self,
        node: &ProcessNode,
    ) -> Result<Vec<(Vec<u8>, FileKind)>, Errno> {
        let decimal = |number: u32| format!("{number}").into_bytes();
        match node {
            ProcessNode::Directory(directory) => {
                let mut names = BTreeSet::new();
                for (path, _) in SYSTEM_FILES {
                    let Some(below) = path.as_bytes().strip_prefix(directory.as_slice()) else {
                        continue;
                    };
                    let mut parts = below[1..].split(|&byte| byte == b'/');
                    let name = parts.next().unwrap_or_default().to_vec();
                    names.insert((name, parts.next().is_some()));
                }
                let mut names: Vec<_> = names
                    .into_iter()
                    .map(|(name, is_directory)| {
                        let kind = if is_directory {
                            FileKind::Directory
                        } else {
                            FileKind::Regular
                        };
                        (name, kind)
                    })
                    .collect();
                if directory.is_empty() {
                    for name in [&b"self"[..], b"thread-self", b"mounts"] {
                        names.push((name.to_vec(), FileKind::Symlink));
                    }
                    // A zombie has no task to show anything of.
                    let living = |(_, process): &(&TaskId, &Process)| !process.tasks.is_empty();
                    let processes = self.processes.iter().filter(living);
                    names.extend(processes.map(|(&id, _)| (decimal(id), FileKind::Directory)));
                }
                Ok(names)
            }
            ProcessNode::Task { id, entry } => {
                let view = self.task_view(*id).ok_or(Errno::ENOENT)?;
                let files = view.files.lock().unwrap();
                Ok(match entry {
                    TaskEntry::Directory => TASK_ENTRIES
                        .iter()
                        .map(|(name, _, kind)| (name.as_bytes().to_vec(), *kind))
                        .collect(),
                    TaskEntry::Descriptors => files
                        .numbers()
                        .map(|number| (decimal(number), FileKind::Symlink))
                        .collect(),
                    TaskEntry::DescriptorInfos => files
                        .numbers()
                        .map(|number| (decimal(number), FileKind::Regular))
                        .collect(),
                    TaskEntry::Tasks => self
                        .processes
                        .get(&view.process)
                        .ok_or(Errno::ENOENT)?
                        .tasks
                        .iter()
                        .map(|&task| (decimal(task), FileKind::Directory))
                        .collect(),
                    _ => return Err(Errno::ENOTDIR),
                })
            }
            _ => Err(Errno::ENOTDIR),
        }
    }

    pub(super) fn open_process_node(
        &mut self,
        node: &ProcessNode,
        writes: bool,
    ) -> Result<Box<dyn FileObject>, Errno> {
        // TODO(process): `comm` and `oom_score_adj` can be written on Linux.
        if writes {
            return Err(Errno::EACCES);
        }
        Ok(Box::new(ProcessFile {
            metadata: self.process_metadata(node),
            generated: Generated {
                source: GeneratedSource::Process(node.clone()),
                contents: Mutex::default(),
            },
        }))
    }

    pub(super) fn process_text(&mut self, node: &ProcessNode) -> Result<Vec<u8>, Errno> {
        match node {
            ProcessNode::System(file) => Ok(self.system_text(*file)),
            ProcessNode::Task { id, entry } => self.task_text(*id, *entry),
            _ => Err(Errno::EINVAL),
        }
    }

    fn system_text(&mut self, file: SystemFile) -> Vec<u8> {
        let line = |text: &[u8]| [text, b"\n"].concat();
        let uptime = self.now_ns();
        let seconds = uptime / NS_PER_SECOND;
        let mut text = String::new();
        match file {
            SystemFile::CpuInfo => self.cpu_info(&mut text),
            SystemFile::MemInfo => {
                let (free, total) = self.memory.free_and_total_pages();
                for (name, pages) in [
                    ("MemTotal", total),
                    ("MemFree", free),
                    ("MemAvailable", free),
                    ("Buffers", 0),
                    ("Cached", 0),
                    ("SwapCached", 0),
                    ("Active", total - free),
                    ("Inactive", 0),
                    ("SwapTotal", 0),
                    ("SwapFree", 0),
                    ("Dirty", 0),
                    ("Writeback", 0),
                    ("AnonPages", total - free),
                    ("Mapped", 0),
                    ("Shmem", 0),
                    ("Slab", 0),
                    ("SReclaimable", 0),
                    ("SUnreclaim", 0),
                    ("CommitLimit", total),
                    ("Committed_AS", total - free),
                ] {
                    let name = format!("{name}:");
                    let _ = writeln!(text, "{name:<15} {:>8} kB", pages * PAGE_BYTES / KIB);
                }
            }
            // Nobody counts processor time here.
            SystemFile::Stat => {
                let ticks = seconds * CLOCK_TICKS_PER_SECOND;
                let booted = self.host.now_ns(ClockKind::Realtime) / NS_PER_SECOND - seconds;
                let last = self.processes.keys().next_back().copied().unwrap_or(0);
                let _ = write!(
                    text,
                    "cpu  {ticks} 0 0 0 0 0 0 0 0 0\ncpu0 {ticks} 0 0 0 0 0 0 0 0 0\nintr 0\n\
                     ctxt 0\nbtime {booted}\nprocesses {last}\nprocs_running 1\nprocs_blocked 0\n"
                );
            }
            SystemFile::Uptime => {
                let hundredths = uptime % NS_PER_SECOND / 10_000_000;
                let _ = writeln!(text, "{seconds}.{hundredths:02} 0.00");
            }
            SystemFile::LoadAverage => {
                let last = self.processes.keys().next_back().copied().unwrap_or(0);
                let _ = writeln!(
                    text,
                    "0.00 0.00 0.00 1/{} {last}",
                    self.processes.len().max(1)
                );
            }
            SystemFile::Version => {
                return [b"Linux version ", RELEASE, b" (uemulator) ", VERSION, b"\n"].concat();
            }
            SystemFile::FileSystems => {
                text.push_str(
                    "nodev\ttmpfs\nnodev\tproc\nnodev\tdevtmpfs\nnodev\tpipefs\n\text4\n",
                );
            }
            SystemFile::CommandLine => text.push('\n'),
            SystemFile::OsType => text.push_str("Linux\n"),
            SystemFile::OsRelease => return line(RELEASE),
            SystemFile::OsVersion => return line(VERSION),
            SystemFile::HostName => return line(NODE_NAME),
            SystemFile::DomainName => text.push_str("(none)\n"),
            SystemFile::Uuid => {
                let mut bytes = [0; 16];
                self.host.random(&mut bytes);
                // Version 4, variant 1 (RFC 9562).
                bytes[6] = bytes[6] & 0x0f | 0x40;
                bytes[8] = bytes[8] & 0x3f | 0x80;
                for (index, byte) in bytes.iter().enumerate() {
                    if matches!(index, 4 | 6 | 8 | 10) {
                        text.push('-');
                    }
                    let _ = write!(text, "{byte:02x}");
                }
                text.push('\n');
            }
            SystemFile::Fixed(fixed) => text.push_str(fixed),
        }
        text.into_bytes()
    }

    fn cpu_info(&self, text: &mut String) {
        let cpu = &self.memory.cpu;
        let leaf = |leaf| {
            let (eax, ebx, ecx, edx) = cpu.cpuid_leaf(leaf, 0);
            [eax, ebx, ecx, edx]
        };
        let ascii = |words: &[u32]| -> String {
            words
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .take_while(|&byte| byte != 0)
                .map(char::from)
                .collect()
        };
        let [highest, b, c, d] = leaf(0);
        let vendor = ascii(&[b, d, c]);
        let [signature, ..] = leaf(1);
        // The extended fields count only for base family 0xf, which every AMD part since has.
        let family = (signature >> 8 & 0xf) + (signature >> 20 & 0xff);
        let model = (signature >> 4 & 0xf) | (signature >> 16 & 0xf) << 4;
        let brand: Vec<u32> = (0x8000_0002..=0x8000_0004).flat_map(leaf).collect();
        let [l2, sizes] = [leaf(0x8000_0006)[2], leaf(0x8000_0008)[0]];
        let mut flags = String::new();
        for (number, register, names) in CPU_FLAGS {
            let bits = leaf(*number)[*register];
            for (bit, name) in names.split(' ').enumerate() {
                if bits >> bit & 1 != 0 && name != "-" {
                    flags.push(' ');
                    flags.push_str(name);
                }
            }
        }
        let _ = write!(
            text,
            "processor\t: 0\nvendor_id\t: {vendor}\ncpu family\t: {family}\nmodel\t\t: {model}\n\
             model name\t: {}\nstepping\t: {}\ncpu MHz\t\t: 1000.000\ncache size\t: {} KB\n\
             physical id\t: 0\nsiblings\t: 1\ncore id\t\t: 0\ncpu cores\t: 1\napicid\t\t: 0\n\
             initial apicid\t: 0\nfpu\t\t: yes\nfpu_exception\t: yes\ncpuid level\t: {highest}\n\
             wp\t\t: yes\nflags\t\t:{flags}\nbugs\t\t:\nbogomips\t: 2000.00\n\
             clflush size\t: 64\ncache_alignment\t: 64\n\
             address sizes\t: {} bits physical, {} bits virtual\npower management:\n\n",
            ascii(&brand).trim(),
            signature & 0xf,
            l2 >> 16,
            sizes & 0xff,
            sizes >> 8 & 0xff,
        );
    }

    fn task_text(&mut self, id: TaskId, entry: TaskEntry) -> Result<Vec<u8>, Errno> {
        // ESRCH: the file was opened while the task still lived.
        let view = self.task_view(id).ok_or(Errno::ESRCH)?;
        let mut text = String::new();
        match entry {
            TaskEntry::CommandLine | TaskEntry::Environment => {
                let mut space = view.address_space.lock().unwrap();
                let range = if entry == TaskEntry::CommandLine {
                    space.arguments.clone()
                } else {
                    space.environment.clone()
                };
                let mut bytes = vec![0; range.end.saturating_sub(range.start) as usize];
                // The program may have unmapped it.
                if space
                    .read(&mut self.memory, range.start, &mut bytes)
                    .is_err()
                {
                    bytes.clear();
                }
                return Ok(bytes);
            }
            TaskEntry::Name => {
                return Ok([self.command_name(view.process), b"\n"].concat());
            }
            TaskEntry::Maps => maps_text(&view.address_space.lock().unwrap(), &mut text),
            TaskEntry::Status => self.status_text(id, &view, &mut text)?,
            TaskEntry::Stat => self.stat_text(id, &view, &mut text)?,
            TaskEntry::MemoryPages => {
                let memory = self.memory_use(&view.address_space);
                let pages = memory.size / PAGE_BYTES;
                let _ = writeln!(
                    text,
                    "{pages} {} 0 0 0 {pages} 0",
                    memory.resident / PAGE_BYTES
                );
            }
            TaskEntry::Mounts => {
                if let Some(text) = self.host_text(b"/proc/self/mounts") {
                    return Ok(text);
                }
                text.push_str(
                    "/dev/root / ext4 rw,relatime 0 0\nproc /proc proc rw,relatime 0 0\n\
                     devtmpfs /dev devtmpfs rw,relatime 0 0\n",
                );
            }
            TaskEntry::MountInfo => {
                if let Some(text) = self.host_text(b"/proc/self/mountinfo") {
                    return Ok(text);
                }
                text.push_str(
                    "1 0 8:1 / / rw,relatime - ext4 /dev/root rw\n\
                     2 1 0:225 / /proc rw,relatime - proc proc rw\n\
                     3 1 0:224 / /dev rw,relatime - devtmpfs devtmpfs rw\n",
                );
            }
            TaskEntry::Limits => {
                let _ = writeln!(
                    text,
                    "{:<26}{:<21}{:<21}{:<10}",
                    "Limit", "Soft Limit", "Hard Limit", "Units"
                );
                let limits = self
                    .processes
                    .get(&view.process)
                    .ok_or(Errno::ESRCH)?
                    .limits;
                let value = |limit| match limit {
                    UNLIMITED => "unlimited".into(),
                    limit => format!("{limit}"),
                };
                for (name, resource, units) in [
                    ("Max stack size", RLIMIT_STACK, "bytes"),
                    ("Max core file size", RLIMIT_CORE, "bytes"),
                    ("Max open files", RLIMIT_NOFILE, "files"),
                ] {
                    let limit = limits.0[resource];
                    let (soft, hard) = (value(limit.soft), value(limit.hard));
                    let _ = writeln!(text, "{name:<26}{soft:<21}{hard:<21}{units:<10}");
                }
            }
            TaskEntry::ControlGroup => text.push_str("0::/\n"),
            TaskEntry::OutOfMemoryScore => text.push_str("0\n"),
            TaskEntry::DescriptorInfo(number) => {
                let files = view.files.lock().unwrap();
                let descriptor = files.descriptor(number).map_err(|_| Errno::ENOENT)?;
                let mut flags = descriptor.file.flags();
                if descriptor.close_on_exec {
                    flags |= O_CLOEXEC;
                }
                let inode = descriptor.file.object.metadata().map_or(0, |m| m.inode);
                let _ = write!(
                    text,
                    "pos:\t{}\nflags:\t0{flags:o}\nmnt_id:\t1\nino:\t{inode}\n",
                    descriptor.file.position()
                );
            }
            _ => return Err(Errno::EINVAL),
        }
        Ok(text.into_bytes())
    }

    /// The whole of a file of the host's, if there is one.
    fn host_text(&mut self, path: &[u8]) -> Option<Vec<u8>> {
        const CHUNK: usize = 4096;
        const MOST: usize = 1 << 20;
        let options = OpenOptions {
            read: true,
            ..Default::default()
        };
        let file = self.host.open(path, &options).ok()?;
        let mut text = Vec::new();
        while text.len() < MOST {
            let mut chunk = [0; CHUNK];
            let count = file.read_at(&mut chunk, text.len() as u64).ok()?;
            if count == 0 {
                break;
            }
            text.extend_from_slice(&chunk[..count]);
        }
        Some(text)
    }

    fn command_name(&self, process: TaskId) -> &[u8] {
        let name = self
            .processes
            .get(&process)
            .map_or(&[][..], |process| &process.name);
        &name[..name.len().min(MAX_COMMAND_NAME)]
    }

    fn memory_use(&mut self, space: &Mutex<AddressSpace>) -> MemoryUse {
        let space = space.lock().unwrap();
        let mut memory = MemoryUse {
            size: 0,
            resident: 0,
        };
        for (&start, area) in &space.areas {
            memory.size += area.end - start;
            let pages = self.memory.mapped_pages(space.root, start, area.end);
            memory.resident += pages.len() as u64 * PAGE_BYTES;
        }
        memory
    }

    fn status_text(&mut self, id: TaskId, view: &TaskView, text: &mut String) -> Result<(), Errno> {
        let process = self.processes.get(&view.process).ok_or(Errno::ESRCH)?;
        let (parent, threads) = (process.parent, process.tasks.len());
        let pending = process.signals.pending.lock().unwrap();
        let (own_pending, shared_pending) = (pending.set(Some(id)), pending.set(None));
        drop(pending);
        let name = String::from_utf8_lossy(self.command_name(view.process)).into_owned();
        let memory = self.memory_use(&view.address_space);
        let (size, resident) = (memory.size / KIB, memory.resident / KIB);
        let state = if view.sleeping {
            "S (sleeping)"
        } else {
            "R (running)"
        };
        let umask = view.filesystem.lock().unwrap().umask;
        let Credentials {
            user,
            group,
            groups,
            no_new_privileges,
            ..
        } = &view.credentials;
        let no_new_privileges = *no_new_privileges;
        let four = |ids: &Ids| {
            format!(
                "{}\t{}\t{}\t{}",
                ids.real, ids.effective, ids.saved, ids.filesystem
            )
        };
        let groups: Vec<_> = groups.iter().map(|id| format!("{id}")).collect();
        let groups = groups.join(" ");
        let descriptors = view.files.lock().unwrap().numbers().last().unwrap_or(0);
        let descriptors = (descriptors + 1).next_multiple_of(u64::BITS);
        let _ = write!(
            text,
            "Name:\t{name}\nUmask:\t{umask:04o}\nState:\t{state}\nTgid:\t{}\nNgid:\t0\nPid:\t{id}\n\
             PPid:\t{parent}\nTracerPid:\t0\n\
             Uid:\t{}\nGid:\t{}\nFDSize:\t{descriptors}\nGroups:\t{groups} \n\
             VmPeak:\t{size:>8} kB\nVmSize:\t{size:>8} kB\nVmLck:\t       0 kB\n\
             VmPin:\t       0 kB\nVmHWM:\t{resident:>8} kB\nVmRSS:\t{resident:>8} kB\n\
             VmSwap:\t       0 kB\nThreads:\t{threads}\n",
            view.process,
            four(user),
            four(group),
        );
        let _ = write!(
            text,
            "SigPnd:\t{:016x}\nShdPnd:\t{:016x}\n",
            own_pending.0, shared_pending.0
        );
        if let Some(blocked) = view.blocked {
            let _ = writeln!(text, "SigBlk:\t{:016x}", blocked.0);
        }
        let _ = write!(
            text,
            "NoNewPrivs:\t{}\nSeccomp:\t0\nCpus_allowed:\t1\nCpus_allowed_list:\t0\n",
            no_new_privileges as u8
        );
        Ok(())
    }

    /// The 52 fields of proc_pid_stat(5). What nobody counts is 0.
    fn stat_text(&mut self, id: TaskId, view: &TaskView, text: &mut String) -> Result<(), Errno> {
        let process = self.processes.get(&view.process).ok_or(Errno::ESRCH)?;
        let (parent, group, session) = (process.parent, process.group, process.session);
        let threads = process.tasks.len();
        let name = String::from_utf8_lossy(self.command_name(view.process)).into_owned();
        let memory = self.memory_use(&view.address_space);
        let resident = memory.resident / PAGE_BYTES;
        let state = if view.sleeping { 'S' } else { 'R' };
        let space = view.address_space.lock().unwrap();
        let _ = writeln!(
            text,
            "{id} ({name}) {state} {parent} {group} {session} 0 -1 0 0 0 0 0 0 0 0 0 20 0 \
             {threads} 0 0 {} {resident} {} 0 0 {} 0 0 0 0 0 0 0 0 0 17 0 0 0 0 0 0 0 0 {} \
             {} {} {} {} 0",
            memory.size,
            u64::MAX,
            space.arguments.start,
            space.break_start,
            space.arguments.start,
            space.arguments.end,
            space.environment.start,
            space.environment.end,
        );
        Ok(())
    }
}

/// What a descriptor's link in `/proc` reads as.
fn descriptor_text(file: &OpenFile) -> Vec<u8> {
    let path = file.shown_path();
    if !path.is_empty() {
        return path;
    }
    let metadata = file.object.metadata().unwrap_or_default();
    let inode = metadata.inode;
    match metadata.kind {
        FileKind::Fifo => format!("pipe:[{inode}]").into_bytes(),
        FileKind::Socket => format!("socket:[{inode}]").into_bytes(),
        _ if device::is_terminal(&metadata) => b"/dev/tty".to_vec(),
        _ => b"anon_inode:[file]".to_vec(),
    }
}

fn maps_text(space: &AddressSpace, text: &mut String) {
    for (&start, area) in &space.areas {
        let flag = |set, letter| if set { letter } else { '-' };
        let (mut offset, mut device, mut inode) = (0, 0, 0);
        let mut name = String::new();
        match &area.backing {
            Backing::File {
                file,
                offset: in_file,
            } => {
                let metadata = file.object.metadata().unwrap_or_default();
                (offset, device, inode) = (*in_file, metadata.device, metadata.inode);
                name = String::from_utf8_lossy(&file.shown_path()).into_owned();
            }
            Backing::Anonymous if area.end == STACK_TOP => name.push_str("[stack]"),
            Backing::Anonymous
                if start >= space.break_start && start < space.break_end.max(space.break_start) =>
            {
                name.push_str("[heap]");
            }
            Backing::Anonymous => {}
        }
        // Linux's encoding of a device number: 12 bits of major between two parts of the minor.
        let (major, minor) = (device >> 8 & 0xfff, device & 0xff | device >> 12 & 0xfff00);
        let line = format!(
            "{start:08x}-{:08x} {}{}{}{} {offset:08x} {major:02x}:{minor:02x} {inode} ",
            area.end,
            flag(area.protection.read, 'r'),
            flag(area.protection.write, 'w'),
            flag(area.protection.execute, 'x'),
            if area.shared { 's' } else { 'p' },
        );
        if name.is_empty() {
            let _ = writeln!(text, "{line}");
        } else {
            let _ = writeln!(text, "{line:<MAPS_NAME_COLUMN$}{name}");
        }
    }
}

struct ProcessFile {
    metadata: Metadata,
    generated: Generated,
}

impl FileObject for ProcessFile {
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        let contents = self.generated.contents.lock().unwrap();
        let text = contents.as_ref().map_or(&[][..], |contents| &contents.text);
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let rest = text.get(start..).unwrap_or_default();
        let count = rest.len().min(buffer.len());
        buffer[..count].copy_from_slice(&rest[..count]);
        Ok(count)
    }
    fn is_seekable(&self) -> bool {
        true
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(self.metadata)
    }
    fn generated(&self) -> Option<&Generated> {
        Some(&self.generated)
    }
}

/// Linux's names (cpufeatures.h) for the bits of a CPUID leaf's register (0 is EAX), from bit 0 on.
/// `-` has no name there or is nothing a program can use.
const CPU_FLAGS: &[(u32, usize, &str)] = &[
    (
        1,
        3,
        "fpu vme de pse tsc msr pae mce cx8 apic - sep mtrr pge mca cmov pat pse36 - clflush \
         - - - mmx fxsr sse sse2 - ht",
    ),
    (
        0x8000_0001,
        3,
        "- - - - - - - - - - - syscall - - - - - - - - nx - mmxext - - fxsr_opt pdpe1gb \
         rdtscp - lm",
    ),
    (
        1,
        2,
        "pni pclmulqdq - - - - - - - ssse3 - - fma cx16 - - - - - sse4_1 sse4_2 - movbe \
         popcnt - aes xsave - avx f16c rdrand",
    ),
    (
        0x8000_0001,
        2,
        "lahf_lm - - - cr8_legacy abm sse4a misalignsse 3dnowprefetch",
    ),
    (
        7,
        1,
        "fsgsbase - - bmi1 - avx2 - smep bmi2 erms invpcid - - - - - avx512f avx512dq rdseed \
         adx smap avx512ifma - clflushopt clwb - - - avx512cd sha_ni avx512bw avx512vl",
    ),
    (
        7,
        2,
        "- avx512vbmi umip pku - - avx512_vbmi2 - gfni vaes vpclmulqdq avx512_vnni \
         avx512_bitalg - avx512_vpopcntdq - - - - - - - rdpid - - - - movdiri movdir64b",
    ),
];
