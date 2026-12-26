//! Paths. The kernel resolves them itself, one component at a time, and the host only ever sees
//! absolute paths without `.`, `..` or links in them. So a program cannot leave the root the
//! embedder gave it, absolute links lead back into it, and `/dev` and `/proc` can lie over the
//! host's directories.

pub(crate) mod device;
pub(crate) mod process;
#[cfg(test)]
mod tests;

use alloc::collections::VecDeque;

use super::address_space::AddressSpace;
use super::credentials::Credentials;
use super::errno::Errno;
use super::file::{
    FileObject, FileTable, Generated, GeneratedContents, GeneratedSource, O_ACCMODE, O_CREAT,
    O_DIRECTORY, O_EXCL, O_NOFOLLOW, O_PATH, O_TMPFILE, O_TRUNC, O_WRONLY, OpenFile, path_below,
};
use super::host::{
    DirectoryEntry, FileKind, FilesystemStatistics, HostFile, Metadata, OpenOptions,
};
use super::kernel::Kernel;
use super::task::{Filesystem, Shared, Task, TaskId};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, Weak};
use device::Device;
use process::ProcessNode;

const MAX_LINKS: u32 = 40;
const MAX_NAME: usize = 255;
pub(crate) const DEVICE_DIRECTORY: &[u8] = b"/dev";
const PSEUDO_TERMINAL_DIRECTORY: &[u8] = b"/dev/pts";
pub(crate) const PROCESS_DIRECTORY: &[u8] = b"/proc";
/// `st_dev` of the kernel's own file systems: major 0, as Linux has for those without a disk.
const SYNTHETIC_DEVICE: u64 = 0xe0;
const PROCESS_DEVICE: u64 = 0xe1;
const TMPFS_MAGIC: u64 = 0x0102_1994;
const PROC_SUPER_MAGIC: u64 = 0x9fa0;
const BLOCK_BYTES: u64 = 4096;

/// The task whose system call runs: it is not in `Kernel::tasks`. Weak, so that a pipe's end goes
/// away with the last descriptor and not at some later system call.
#[derive(Default)]
pub(crate) struct Caller {
    pub process: TaskId,
    pub task: TaskId,
    pub files: Weak<Mutex<FileTable>>,
    pub address_space: Weak<Mutex<AddressSpace>>,
    pub filesystem: Weak<Mutex<Filesystem>>,
    pub credentials: Option<Credentials>,
}

impl Caller {
    pub fn update(&mut self, task: &Task) {
        fn refresh<T>(kept: &mut Weak<Mutex<T>>, current: &Shared<T>) {
            // Every system call comes through here, and counting is atomic.
            if kept.as_ptr() != Arc::as_ptr(current) {
                *kept = Arc::downgrade(current);
            }
        }
        self.process = task.process;
        self.task = task.id;
        refresh(&mut self.files, &task.files);
        refresh(&mut self.address_space, &task.address_space);
        refresh(&mut self.filesystem, &task.filesystem);
        if self.credentials.as_ref() != Some(&task.credentials) {
            self.credentials = Some(task.credentials.clone());
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Lookup {
    /// Follow a symbolic link that is the last component.
    pub follow: bool,
    /// For the calls that change the name itself: even a slash behind it does not follow a link,
    /// and whether it is a directory is theirs to ask.
    pub is_name: bool,
    /// What `openat2` can ask for.
    pub no_links: bool,
    pub no_magic_links: bool,
    /// EXDEV on the way out of the directory the path starts in.
    pub beneath: bool,
    /// The directory the path starts in is `/`.
    pub in_root: bool,
}

impl Lookup {
    pub const FOLLOW: Lookup = Lookup {
        follow: true,
        is_name: false,
        no_links: false,
        no_magic_links: false,
        beneath: false,
        in_root: false,
    };
    pub const NO_FOLLOW: Lookup = Lookup {
        follow: false,
        ..Lookup::FOLLOW
    };

    pub const NAME: Lookup = Lookup {
        is_name: true,
        ..Lookup::NO_FOLLOW
    };

    pub fn new(follow: bool) -> Self {
        Lookup {
            follow,
            ..Lookup::FOLLOW
        }
    }
}

#[derive(Clone)]
pub(crate) enum Node {
    Host,
    Device(Device),
    Process(ProcessNode),
    /// One of ours, `/dev/ptmx`, or `/dev/pts` where the host has none.
    PseudoTerminal,
    /// Reached through a descriptor's link in `/proc` and without a name of its own.
    Open(Arc<OpenFile>),
}

#[derive(Clone)]
pub(crate) struct Found {
    pub node: Node,
    pub metadata: Metadata,
}

/// Where a path leads. Everything above the last component exists.
pub(crate) struct Resolved {
    pub path: Vec<u8>,
    /// `None`: nothing there yet.
    pub found: Option<Found>,
    pub trailing_slash: bool,
}

impl Resolved {
    pub fn existing(&self) -> Result<&Found, Errno> {
        self.found.as_ref().ok_or(Errno::ENOENT)
    }

    /// The path, if the host's file system can change what is there.
    pub fn changeable(&self) -> Result<&[u8], Errno> {
        if path_below(&self.path, PROCESS_DIRECTORY).is_some() {
            return Err(match self.found {
                Some(_) => Errno::EPERM,
                None => Errno::ENOENT,
            });
        }
        match self.found {
            None
            | Some(Found {
                node: Node::Host, ..
            }) => Ok(&self.path),
            _ => Err(Errno::EPERM),
        }
    }
}

/// What a symbolic link contains, and for a descriptor's link in `/proc` the file itself.
struct LinkTarget {
    path: Vec<u8>,
    file: Option<Arc<OpenFile>>,
}

enum Overlay {
    Node(Node),
    /// Nothing there, whatever the host has.
    Absent,
    /// The host's.
    None,
}

pub(crate) fn join(directory: &[u8], name: &[u8]) -> Vec<u8> {
    let separator: &[u8] = if directory.ends_with(b"/") { b"" } else { b"/" };
    [directory, separator, name].concat()
}

/// The directory `path`, which is resolved, is in.
pub(crate) fn parent(path: &[u8]) -> &[u8] {
    match path.iter().rposition(|&byte| byte == b'/') {
        None | Some(0) => b"/",
        Some(slash) => &path[..slash],
    }
}

fn components(path: &[u8]) -> impl DoubleEndedIterator<Item = Vec<u8>> + '_ {
    path.split(|&byte| byte == b'/')
        .filter(|name| !name.is_empty() && *name != b".")
        .map(<[u8]>::to_vec)
}

/// `.` at the end asks for a directory as a slash does.
fn wants_directory(path: &[u8]) -> bool {
    matches!(path.rsplit(|&byte| byte == b'/').next(), Some(b"" | b"."))
}

/// An inode number for a file the kernel makes up: FNV-1a of its path.
fn synthetic_inode(path: &[u8]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x100_0000_01b3;
    let hash = path.iter().fold(OFFSET, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(PRIME)
    });
    hash >> 32 | 1
}

impl Kernel {
    /// `base` is a resolved directory and may be empty only for an absolute `path`.
    pub fn resolve(&mut self, base: &[u8], path: &[u8], lookup: Lookup) -> Result<Resolved, Errno> {
        if path.is_empty() {
            return Err(Errno::ENOENT);
        }
        let confined = lookup.beneath || lookup.in_root;
        let root = if confined { base } else { b"/" };
        if path[0] == b'/' && lookup.beneath {
            return Err(Errno::EXDEV);
        }
        let mut current = if path[0] == b'/' { root } else { base }.to_vec();
        if current.is_empty() {
            return Err(Errno::ENOENT);
        }
        // What is known about `current`, once something is.
        let mut found: Option<Found> = None;
        let trailing_slash = wants_directory(path);
        let mut pending: VecDeque<Vec<u8>> = components(path).collect();
        let mut links = 0;
        while let Some(name) = pending.pop_front() {
            if name == b".." {
                if current != root {
                    current = parent(&current).to_vec();
                } else if lookup.beneath {
                    return Err(Errno::EXDEV);
                }
                found = None;
                continue;
            }
            if name == b"." {
                check_directory(self.find(&current)?.as_ref())?;
                continue;
            }
            if name.len() > MAX_NAME {
                return Err(Errno::ENAMETOOLONG);
            }
            let candidate = join(&current, &name);
            let is_last = pending.is_empty();
            let Some(next) = self.find(&candidate)? else {
                if !is_last {
                    return Err(Errno::ENOENT);
                }
                return Ok(Resolved {
                    path: candidate,
                    found: None,
                    trailing_slash,
                });
            };
            if next.metadata.kind == FileKind::Symlink
                && (!is_last || lookup.follow || (trailing_slash && !lookup.is_name))
            {
                links += 1;
                if links > MAX_LINKS || lookup.no_links {
                    return Err(Errno::ELOOP);
                }
                let target = self.link_target(&candidate, &next.node)?;
                if let Some(file) = target.file {
                    if lookup.no_magic_links {
                        return Err(Errno::ELOOP);
                    }
                    if confined {
                        return Err(Errno::EXDEV);
                    }
                    let path = file.path();
                    // Opening a terminal by its name would not give what descriptor 0 to 2 are.
                    let is_terminal = is_last
                        && file
                            .object
                            .metadata()
                            .is_ok_and(|metadata| device::is_terminal(&metadata));
                    if !path.is_empty() && !is_terminal {
                        // Its own last component is not followed again: it may be a link that was
                        // opened with O_PATH.
                        found = self.find(&path)?;
                        current = path;
                        if found.is_none() {
                            return Err(Errno::ENOENT);
                        }
                    } else if is_last {
                        let metadata = file.object.metadata()?;
                        current = target.path;
                        found = Some(Found {
                            node: Node::Open(file),
                            metadata,
                        });
                    } else {
                        return Err(Errno::ENOENT);
                    }
                    if !is_last {
                        check_directory(found.as_ref())?;
                    }
                    continue;
                }
                if target.path.is_empty() {
                    return Err(Errno::ENOENT);
                }
                if target.path[0] == b'/' {
                    if lookup.beneath {
                        return Err(Errno::EXDEV);
                    }
                    current = root.to_vec();
                }
                found = None;
                if wants_directory(&target.path) {
                    // `link -> file/` must fail as `file/` does. Only this makes a `.` component.
                    pending.push_front(b".".to_vec());
                }
                for name in components(&target.path).rev() {
                    pending.push_front(name);
                }
                continue;
            }
            if !is_last {
                check_directory(Some(&next))?;
            }
            current = candidate;
            found = Some(next);
        }
        if found.is_none() {
            found = self.find(&current)?;
            if found.is_none() {
                return Err(Errno::ENOENT);
            }
        }
        if trailing_slash && !lookup.is_name {
            check_directory(found.as_ref())?;
        }
        Ok(Resolved {
            path: current,
            found,
            trailing_slash,
        })
    }

    /// `resolve` for something that has to be there.
    pub fn resolve_existing(
        &mut self,
        base: &[u8],
        path: &[u8],
        lookup: Lookup,
    ) -> Result<(Vec<u8>, Found), Errno> {
        let resolved = self.resolve(base, path, lookup)?;
        let found = resolved.found.ok_or(Errno::ENOENT)?;
        Ok((resolved.path, found))
    }

    fn overlay(&mut self, path: &[u8]) -> Overlay {
        if let Some(rest) = path_below(path, DEVICE_DIRECTORY) {
            return match Device::by_path(rest) {
                Some(device) => Overlay::Node(Node::Device(device)),
                None => Overlay::None,
            };
        }
        if let Some(rest) = path_below(path, PROCESS_DIRECTORY) {
            return self.process_node(rest);
        }
        Overlay::None
    }

    /// What is at a path whose directories are resolved, without following it.
    pub fn find(&mut self, path: &[u8]) -> Result<Option<Found>, Errno> {
        // A number that is not ours is a terminal of the host.
        if let Some(Ok(metadata)) = self.terminal_metadata(path) {
            return Ok(Some(Found {
                node: Node::PseudoTerminal,
                metadata,
            }));
        }
        let node = match self.overlay(path) {
            Overlay::Absent => return Ok(None),
            Overlay::Node(node) => node,
            Overlay::None => {
                return match self.host.metadata(path, false) {
                    Ok(metadata) => Ok(Some(Found {
                        node: Node::Host,
                        metadata,
                    })),
                    // Not every host has it, and what is in it is ours.
                    Err(Errno::ENOENT) if path == PSEUDO_TERMINAL_DIRECTORY => Ok(Some(Found {
                        node: Node::PseudoTerminal,
                        metadata: Metadata {
                            kind: FileKind::Directory,
                            permissions: 0o755,
                            links: 2,
                            device: SYNTHETIC_DEVICE,
                            inode: synthetic_inode(path),
                            ..Default::default()
                        },
                    })),
                    Err(Errno::ENOENT) => Ok(None),
                    Err(errno) => Err(errno),
                };
            }
        };
        let mut metadata = match &node {
            Node::Device(device) => {
                let own = device::metadata(*device);
                // The host's, if it has the same, whose times and inode are real.
                if let Ok(metadata) = self.host.metadata(path, false)
                    && metadata.kind == own.kind
                    && metadata.special_device == own.special_device
                {
                    return Ok(Some(Found { node, metadata }));
                }
                own
            }
            Node::Process(node) => self.process_metadata(node),
            Node::Host | Node::PseudoTerminal | Node::Open(_) => unreachable!("not in the overlay"),
        };
        metadata.inode = synthetic_inode(path);
        metadata.device = match node {
            Node::Process(_) => PROCESS_DEVICE,
            _ => SYNTHETIC_DEVICE,
        };
        Ok(Some(Found { node, metadata }))
    }

    fn link_target(&mut self, path: &[u8], node: &Node) -> Result<LinkTarget, Errno> {
        let plain = |path| LinkTarget { path, file: None };
        match node {
            Node::Host => Ok(plain(self.host.read_link(path)?)),
            Node::Device(device) => Ok(plain(device.link().ok_or(Errno::EINVAL)?.to_vec())),
            Node::Process(node) => self.process_link(node),
            Node::PseudoTerminal | Node::Open(_) => Err(Errno::EINVAL),
        }
    }

    pub fn read_link(&mut self, path: &[u8], found: &Found) -> Result<Vec<u8>, Errno> {
        if found.metadata.kind != FileKind::Symlink {
            return Err(Errno::EINVAL);
        }
        Ok(self.link_target(path, &found.node)?.path)
    }

    /// `open` with Linux's flags. The umask is already applied to `permissions`.
    #[cfg(test)]
    pub fn open_path(
        &mut self,
        base: &[u8],
        path: &[u8],
        flags: u32,
        permissions: u16,
        lookup: Lookup,
    ) -> Result<Arc<OpenFile>, Errno> {
        let resolved = self.resolve_for_open(base, path, flags, lookup)?;
        self.open_resolved(resolved, flags, permissions)
    }

    pub fn resolve_for_open(
        &mut self,
        base: &[u8],
        path: &[u8],
        flags: u32,
        lookup: Lookup,
    ) -> Result<Resolved, Errno> {
        const MAKE_NEW: u32 = O_CREAT | O_EXCL;
        let is_only_path = flags & O_PATH != 0;
        let is_unnamed = flags & O_TMPFILE == O_TMPFILE;
        if !is_only_path
            && (is_unnamed && flags & O_ACCMODE == 0
                || !is_unnamed && flags & O_CREAT != 0 && flags & O_DIRECTORY != 0)
        {
            return Err(Errno::EINVAL);
        }
        let makes_new = !is_only_path && !is_unnamed && flags & MAKE_NEW == MAKE_NEW;
        let lookup = Lookup {
            follow: flags & O_NOFOLLOW == 0 && !makes_new,
            ..lookup
        };
        self.resolve(base, path, lookup)
    }

    /// Opens what `resolve_for_open` found. A FIFO's other end, a pseudo-terminal and the session's
    /// terminal need the task that opens them, and are not for here.
    pub fn open_resolved(
        &mut self,
        resolved: Resolved,
        flags: u32,
        permissions: u16,
    ) -> Result<Arc<OpenFile>, Errno> {
        let access = flags & O_ACCMODE;
        let writes = access != 0;
        if flags & O_PATH != 0 {
            let kept = flags & (O_PATH | O_DIRECTORY | O_NOFOLLOW);
            let path = resolved.path;
            let found = resolved.found.ok_or(Errno::ENOENT)?;
            if flags & O_DIRECTORY != 0 {
                check_directory(Some(&found))?;
            }
            let object = PathOnly {
                metadata: found.metadata,
            };
            return Ok(OpenFile::new(Box::new(object), &path, kept));
        }
        let unnamed = flags & O_TMPFILE == O_TMPFILE;
        let create = flags & O_CREAT != 0 && !unnamed;
        let exclusive = flags & O_EXCL != 0;
        let options = OpenOptions {
            read: access != O_WRONLY,
            write: writes,
            create,
            exclusive,
            truncate: flags & O_TRUNC != 0,
            directory: flags & O_DIRECTORY != 0,
            no_follow: true,
            unnamed,
            permissions,
        };
        // What `F_GETFL` shows: not how the file was made.
        const MOMENTARY: u32 = O_CREAT | O_EXCL | O_TRUNC | super::file::O_CLOEXEC;
        let flags = (flags & !MOMENTARY) | super::file::O_LARGEFILE;
        let Some(found) = &resolved.found else {
            if !create {
                return Err(Errno::ENOENT);
            }
            if resolved.trailing_slash {
                return Err(Errno::EISDIR);
            }
            let file = self.host.open(resolved.changeable()?, &options)?;
            return Ok(OpenFile::new(Box::new(file), &resolved.path, flags));
        };
        if create && exclusive {
            return Err(Errno::EEXIST);
        }
        if unnamed {
            check_directory(Some(found))?;
            let file = self.host.open(resolved.changeable()?, &options)?;
            let file = OpenFile::new(Box::new(file), &resolved.path, flags);
            file.renamed(&resolved.path, None);
            return Ok(file);
        }
        if options.directory {
            check_directory(Some(found))?;
        }
        match found.metadata.kind {
            FileKind::Directory => {
                if writes || create || options.truncate {
                    return Err(Errno::EISDIR);
                }
                let host = match found.node {
                    Node::Host => Some(self.host.open(&resolved.path, &options)?),
                    _ => None,
                };
                let object = OpenDirectory {
                    host,
                    metadata: found.metadata,
                    generated: Generated {
                        source: GeneratedSource::Directory,
                        contents: Mutex::default(),
                    },
                };
                return Ok(OpenFile::new(Box::new(object), &resolved.path, flags));
            }
            FileKind::Symlink => return Err(Errno::ELOOP),
            FileKind::Socket if !matches!(found.node, Node::Open(_)) => return Err(Errno::ENXIO),
            _ => {}
        }
        let object: Box<dyn FileObject> = match &found.node {
            Node::Host => {
                let options = OpenOptions {
                    create: false,
                    ..options
                };
                Box::new(self.host.open(&resolved.path, &options)?)
            }
            Node::Device(Device::Terminal) => return self.standard_terminal(),
            Node::PseudoTerminal => return Err(Errno::ENXIO),
            Node::Device(device) => self.open_device(*device, found.metadata)?,
            Node::Process(node) => self.open_process_node(node, writes)?,
            Node::Open(file) => match file.object.host_file().map(|host| host.reopen(&options)) {
                Some(Ok(host)) => {
                    let reopened = OpenFile::new(Box::new(host), &file.shown_path(), flags);
                    return Ok(reopened);
                }
                // A pipe or a terminal has no position to have a second one of, so the same
                // description does.
                _ => return Ok(file.clone()),
            },
        };
        Ok(OpenFile::new(object, &resolved.path, flags))
    }

    /// For `execve` and the ELF interpreter.
    pub fn open_executable(&mut self, path: &[u8]) -> Result<Arc<OpenFile>, Errno> {
        const EXECUTE_PERMISSIONS: u16 = 0o111;
        let resolved = self.resolve(b"/", path, Lookup::FOLLOW)?;
        // Before opening it: that has effects on some devices, and waits for a writer on a FIFO.
        let metadata = &resolved.existing()?.metadata;
        if metadata.kind != FileKind::Regular || metadata.permissions & EXECUTE_PERMISSIONS == 0 {
            return Err(Errno::EACCES);
        }
        self.open_resolved(resolved, 0, 0)
    }

    /// The one that the program was started on.
    pub fn standard_terminal(&mut self) -> Result<Arc<OpenFile>, Errno> {
        const STANDARD_STREAMS: u32 = 3;
        let files = self.caller.files.upgrade().ok_or(Errno::ENXIO)?;
        let files = files.lock().unwrap();
        (0..STANDARD_STREAMS)
            .filter_map(|number| files.get(number).ok())
            .find(|file| {
                file.object
                    .metadata()
                    .is_ok_and(|metadata| device::is_terminal(&metadata))
            })
            .ok_or(Errno::ENXIO)
    }

    /// Makes the contents of a directory or a file in `/proc` again. Before a read, because the
    /// objects themselves cannot see the kernel.
    pub fn refresh_generated(&mut self, file: &OpenFile, position: u64) -> Result<(), Errno> {
        let Some(generated) = file.object.generated() else {
            return Ok(());
        };
        if position != 0 && generated.contents.lock().unwrap().is_some() {
            return Ok(());
        }
        let mut contents = GeneratedContents::default();
        match &generated.source {
            GeneratedSource::Directory => {
                let path = file.path();
                if path.is_empty() {
                    return Err(Errno::ENOENT);
                }
                contents.entries = self.list(&path)?;
            }
            GeneratedSource::Process(node) => contents.text = self.process_text(node)?,
        }
        *generated.contents.lock().unwrap() = Some(contents);
        Ok(())
    }

    fn list(&mut self, path: &[u8]) -> Result<Vec<DirectoryEntry>, Errno> {
        let own = self.find(path)?.ok_or(Errno::ENOENT)?;
        let above = self.find(parent(path))?.ok_or(Errno::ENOENT)?;
        let mut entries: Vec<DirectoryEntry> = [(&b"."[..], &own), (b"..", &above)]
            .iter()
            .map(|(name, found)| DirectoryEntry {
                name: name.to_vec(),
                kind: FileKind::Directory,
                inode: found.metadata.inode,
            })
            .collect();
        let mut names: Vec<(Vec<u8>, FileKind)> = match &own.node {
            Node::Device(_) => device::names().collect(),
            Node::Process(node) => self.process_names(node)?,
            Node::PseudoTerminal => self
                .terminals
                .open_ptys()
                .map(|pty| {
                    (
                        format!("{}", pty.number()).into_bytes(),
                        FileKind::CharacterDevice,
                    )
                })
                .collect(),
            _ if path == b"/" => [DEVICE_DIRECTORY, PROCESS_DIRECTORY]
                .iter()
                .map(|path| (path[1..].to_vec(), FileKind::Directory))
                .collect(),
            _ => Vec::new(),
        };
        let from_host = match &own.node {
            Node::Host => self.host.read_directory(path)?,
            Node::Device(_) => self.host.read_directory(path).unwrap_or_default(),
            Node::Process(ProcessNode::Directory(_)) => {
                let mut entries = self.host.read_directory(path).unwrap_or_default();
                // The host's processes are not ours.
                entries.retain(|entry| !entry.name.iter().all(u8::is_ascii_digit));
                entries
            }
            _ => Vec::new(),
        };
        for entry in from_host {
            names.retain(|(name, _)| *name != entry.name);
            entries.push(entry);
        }
        entries.extend(names.into_iter().map(|(name, kind)| DirectoryEntry {
            inode: synthetic_inode(&join(path, &name)),
            name,
            kind,
        }));
        Ok(entries)
    }

    pub fn statistics(
        &mut self,
        path: &[u8],
        found: &Found,
    ) -> Result<FilesystemStatistics, Errno> {
        match &found.node {
            Node::Host => self.host.statistics(path),
            Node::Open(file) => file.object.host_file().ok_or(Errno::ENOSYS)?.statistics(),
            Node::Device(_) | Node::PseudoTerminal => Ok(self
                .host
                .statistics(DEVICE_DIRECTORY)
                .unwrap_or_else(|_| synthetic_statistics(TMPFS_MAGIC))),
            Node::Process(_) => Ok(synthetic_statistics(PROC_SUPER_MAGIC)),
        }
    }

    /// Open files, working directories and mappings follow a rename, as they do on Linux where
    /// they hold the file and not its name. `None`: it was deleted.
    pub fn path_changed(&mut self, from: &[u8], to: Option<&[u8]>) {
        let change = |files: &Mutex<FileTable>, space: &Mutex<AddressSpace>| {
            space
                .lock()
                .unwrap()
                .mapped_files()
                .for_each(|file| file.renamed(from, to));
            files
                .lock()
                .unwrap()
                .files()
                .for_each(|file| file.renamed(from, to));
        };
        let change_directory = |filesystem: &Mutex<Filesystem>| {
            let directory = &mut filesystem.lock().unwrap().working_directory;
            if let Some(rest) = path_below(directory, from) {
                *directory = to.map_or_else(Vec::new, |to| [to, rest].concat());
            }
        };
        for task in self.tasks.values() {
            change(&task.files, &task.address_space);
            change_directory(&task.filesystem);
        }
        if let (Some(files), Some(space)) = (
            self.caller.files.upgrade(),
            self.caller.address_space.upgrade(),
        ) {
            change(&files, &space);
        }
        if let Some(filesystem) = self.caller.filesystem.upgrade() {
            change_directory(&filesystem);
        }
    }
}

fn synthetic_statistics(kind: u64) -> FilesystemStatistics {
    FilesystemStatistics {
        kind,
        block_bytes: BLOCK_BYTES,
        longest_name: MAX_NAME as u64,
        ..Default::default()
    }
}

pub(crate) fn check_directory(found: Option<&Found>) -> Result<(), Errno> {
    match found {
        Some(found) if found.metadata.kind != FileKind::Directory => Err(Errno::ENOTDIR),
        _ => Ok(()),
    }
}

/// A file opened with O_PATH: only a place.
struct PathOnly {
    /// As of `open`; `fstat` looks again while the file has a path.
    metadata: Metadata,
}

impl FileObject for PathOnly {
    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(self.metadata)
    }
    fn is_seekable(&self) -> bool {
        true
    }
}

struct OpenDirectory {
    host: Option<Box<dyn HostFile>>,
    metadata: Metadata,
    generated: Generated,
}

impl FileObject for OpenDirectory {
    fn read_at(&self, _buffer: &mut [u8], _offset: u64) -> Result<usize, Errno> {
        Err(Errno::EISDIR)
    }
    /// The position counts entries.
    fn is_seekable(&self) -> bool {
        true
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        match &self.host {
            Some(host) => host.metadata(),
            None => Ok(self.metadata),
        }
    }
    fn sync(&self) -> Result<(), Errno> {
        self.host
            .as_ref()
            .map_or(Err(Errno::EINVAL), |host| host.sync())
    }
    fn host_file(&self) -> Option<&dyn HostFile> {
        self.host.as_deref()
    }
    fn generated(&self) -> Option<&Generated> {
        Some(&self.generated)
    }
}
