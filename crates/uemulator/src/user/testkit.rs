//! Test support: a one-segment ELF around hand-assembled code, and a host whose files are in
//! memory and whose clock moves only when the program sleeps.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};

use super::errno::Errno;
use super::host::{
    ClockKind, DirectoryEntry, FileKind, HostFile, Metadata, OpenOptions, PollRequest, RenameMode,
    UserHost,
};
use super::memory_network::MemoryNetwork;
use super::network::{HostSocket, SocketFamily, SocketKind};
use super::{UserConfig, UserExit, run_user_program};
use crate::JitMode;

pub(crate) const PROGRAM_BASE: u64 = 0x40_0000;
/// Headers come first in the segment; the code is right behind them.
const CODE_OFFSET: u64 = 0x78;
const TEST_MEMORY_MIB: u32 = 32;
/// 2020-01-01.
const TEST_EPOCH_NS: u64 = 1_577_836_800_000_000_000;

const TEST_DEVICE: u64 = 0x801;

type Contents = Arc<Mutex<Vec<u8>>>;

/// A static executable whose entry point is `code`, in one readable, writable and executable
/// segment with `bss` zero bytes behind it.
pub(crate) fn elf_program(code: &[u8], bss: u64) -> Vec<u8> {
    let size = CODE_OFFSET + code.len() as u64;
    let mut file = Vec::new();
    file.extend_from_slice(b"\x7fELF\x02\x01\x01\0\0\0\0\0\0\0\0\0");
    file.extend_from_slice(&[2, 0, 62, 0, 1, 0, 0, 0]);
    for word in [PROGRAM_BASE + CODE_OFFSET, 64, 0] {
        file.extend_from_slice(&word.to_le_bytes());
    }
    file.extend_from_slice(&[0, 0, 0, 0, 64, 0, 56, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    file.extend_from_slice(&[1, 0, 0, 0, 7, 0, 0, 0]);
    for word in [0, PROGRAM_BASE, PROGRAM_BASE, size, size + bss, 0x1000] {
        file.extend_from_slice(&word.to_le_bytes());
    }
    file.extend_from_slice(code);
    file
}

struct MemoryFile {
    contents: Contents,
    stream: bool,
    write_error: Option<Errno>,
}

impl HostFile for MemoryFile {
    fn read(&self, _buffer: &mut [u8]) -> Result<usize, Errno> {
        Ok(0)
    }
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        if let Some(errno) = self.write_error {
            return Err(errno);
        }
        self.contents.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        let contents = self.contents.lock().unwrap();
        let rest = contents.get(offset as usize..).unwrap_or_default();
        let count = rest.len().min(buffer.len());
        buffer[..count].copy_from_slice(&rest[..count]);
        Ok(count)
    }
    fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        let mut contents = self.contents.lock().unwrap();
        let end = offset as usize + bytes.len();
        let length = contents.len().max(end);
        contents.resize(length, 0);
        contents[offset as usize..end].copy_from_slice(bytes);
        Ok(bytes.len())
    }
    fn is_seekable(&self) -> bool {
        !self.stream
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(Metadata {
            kind: if self.stream {
                FileKind::Fifo
            } else {
                FileKind::Regular
            },
            permissions: 0o755,
            device: TEST_DEVICE,
            // Two names of one file share the contents.
            inode: Arc::as_ptr(&self.contents) as u64,
            links: 1,
            size: self.contents.lock().unwrap().len() as u64,
            ..Default::default()
        })
    }
    fn set_size(&self, size: u64) -> Result<(), Errno> {
        self.contents.lock().unwrap().resize(size as usize, 0);
        Ok(())
    }
}

struct MemoryDirectory;

impl HostFile for MemoryDirectory {
    fn read(&self, _buffer: &mut [u8]) -> Result<usize, Errno> {
        Err(Errno::EISDIR)
    }
    fn write(&self, _bytes: &[u8]) -> Result<usize, Errno> {
        Err(Errno::EBADF)
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(Metadata {
            kind: FileKind::Directory,
            permissions: 0o755,
            device: TEST_DEVICE,
            inode: 2,
            links: 2,
            ..Default::default()
        })
    }
}

/// Clones share everything, so a test keeps one to look at afterwards.
#[derive(Clone)]
pub(crate) struct MemoryHost {
    pub files: Arc<Mutex<BTreeMap<Vec<u8>, Contents>>>,
    /// Those of `files` need no mention.
    pub directories: Arc<Mutex<BTreeSet<Vec<u8>>>>,
    pub links: Arc<Mutex<BTreeMap<Vec<u8>, Vec<u8>>>>,
    /// Paths of socket files; the index is the inode.
    sockets: Arc<Mutex<Vec<Vec<u8>>>>,
    /// What went to descriptors 1 and 2.
    pub output: Contents,
    /// What writing there fails with.
    pub output_error: Arc<Mutex<Option<Errno>>>,
    /// What each `take_signal` returns; they come about once per turn.
    pub signals: Arc<Mutex<VecDeque<Option<u8>>>>,
    pub log: Arc<Mutex<Vec<String>>>,
    slept_ns: Arc<Mutex<u64>>,
    network: MemoryNetwork,
    pub has_network: Arc<Mutex<bool>>,
}

impl Default for MemoryHost {
    fn default() -> Self {
        MemoryHost {
            files: Default::default(),
            directories: Default::default(),
            links: Default::default(),
            sockets: Default::default(),
            output: Default::default(),
            output_error: Default::default(),
            signals: Default::default(),
            log: Default::default(),
            slept_ns: Default::default(),
            network: Default::default(),
            has_network: Arc::new(Mutex::new(true)),
        }
    }
}

impl MemoryHost {
    pub fn add_file(&self, path: &str, contents: &[u8]) {
        let contents = Arc::new(Mutex::new(contents.to_vec()));
        let mut files = self.files.lock().unwrap();
        files.insert(path.as_bytes().to_vec(), contents);
    }

    pub fn add_directory(&self, path: &str) {
        let mut directories = self.directories.lock().unwrap();
        directories.insert(path.as_bytes().to_vec());
    }

    pub fn add_link(&self, path: &str, target: &str) {
        let mut links = self.links.lock().unwrap();
        links.insert(path.into(), target.into());
    }

    fn paths(&self) -> Vec<Vec<u8>> {
        let files = self.files.lock().unwrap();
        let links = self.links.lock().unwrap();
        let directories = self.directories.lock().unwrap();
        let all = files.keys().chain(links.keys()).chain(directories.iter());
        all.cloned().collect()
    }

    /// The first component of every path below the directory `path`.
    fn names_in(&self, path: &[u8]) -> BTreeSet<Vec<u8>> {
        let prefix = super::vfs::join(path, b"");
        let below = |each: &Vec<u8>| each.strip_prefix(&prefix[..]).map(<[u8]>::to_vec);
        self.paths()
            .iter()
            .filter_map(below)
            .filter_map(|rest| rest.split(|&byte| byte == b'/').next().map(<[u8]>::to_vec))
            .filter(|name| !name.is_empty())
            .collect()
    }

    fn is_directory(&self, path: &[u8]) -> bool {
        path == b"/"
            || self.directories.lock().unwrap().contains(path)
            || !self.names_in(path).is_empty()
    }

    pub fn output(&self) -> String {
        String::from_utf8_lossy(&self.output.lock().unwrap()).into_owned()
    }
}

impl UserHost for MemoryHost {
    fn now_ns(&self, clock: ClockKind) -> u64 {
        let slept = *self.slept_ns.lock().unwrap();
        match clock {
            ClockKind::Realtime => TEST_EPOCH_NS + slept,
            ClockKind::Monotonic => slept,
        }
    }
    fn random(&mut self, buffer: &mut [u8]) {
        buffer.fill(0x5a);
    }
    fn standard_stream(&mut self, _number: u32) -> Option<Box<dyn HostFile>> {
        Some(Box::new(MemoryFile {
            contents: self.output.clone(),
            stream: true,
            write_error: *self.output_error.lock().unwrap(),
        }))
    }
    fn open(&mut self, path: &[u8], options: &OpenOptions) -> Result<Box<dyn HostFile>, Errno> {
        if self.is_directory(path) {
            return Ok(Box::new(MemoryDirectory));
        }
        if options.create && !self.is_directory(super::vfs::parent(path)) {
            return Err(Errno::ENOENT);
        }
        let mut files = self.files.lock().unwrap();
        let contents = match files.get(path) {
            Some(_) if options.create && options.exclusive => return Err(Errno::EEXIST),
            Some(contents) => contents.clone(),
            None if options.create => files.entry(path.to_vec()).or_default().clone(),
            None => return Err(Errno::ENOENT),
        };
        if options.truncate {
            contents.lock().unwrap().clear();
        }
        Ok(Box::new(MemoryFile {
            contents,
            stream: false,
            write_error: None,
        }))
    }
    fn metadata(&mut self, path: &[u8], _follow: bool) -> Result<Metadata, Errno> {
        if let Some(target) = self.links.lock().unwrap().get(path) {
            return Ok(Metadata {
                kind: FileKind::Symlink,
                device: TEST_DEVICE,
                size: target.len() as u64,
                ..Default::default()
            });
        }
        let sockets = self.sockets.lock().unwrap();
        if let Some(index) = sockets.iter().position(|socket| socket == path) {
            return Ok(Metadata {
                kind: FileKind::Socket,
                inode: index as u64 + 1,
                ..Default::default()
            });
        }
        drop(sockets);
        self.open(path, &OpenOptions::default())?.metadata()
    }
    fn read_link(&mut self, path: &[u8]) -> Result<Vec<u8>, Errno> {
        let links = self.links.lock().unwrap();
        links.get(path).cloned().ok_or(Errno::EINVAL)
    }
    fn read_directory(&mut self, path: &[u8]) -> Result<Vec<DirectoryEntry>, Errno> {
        if !self.is_directory(path) {
            return Err(Errno::ENOENT);
        }
        let names = self.names_in(path).into_iter();
        names
            .map(|name| {
                let metadata = self.metadata(&super::vfs::join(path, &name), false)?;
                Ok(DirectoryEntry {
                    name,
                    kind: metadata.kind,
                    inode: metadata.inode,
                })
            })
            .collect()
    }
    fn create_directory(&mut self, path: &[u8], _permissions: u16) -> Result<(), Errno> {
        if !self.is_directory(super::vfs::parent(path)) {
            return Err(Errno::ENOENT);
        }
        self.directories.lock().unwrap().insert(path.to_vec());
        Ok(())
    }
    fn remove_directory(&mut self, path: &[u8]) -> Result<(), Errno> {
        if !self.names_in(path).is_empty() {
            return Err(Errno::ENOTEMPTY);
        }
        let removed = self.directories.lock().unwrap().remove(path);
        removed.then_some(()).ok_or(Errno::ENOENT)
    }
    fn remove_file(&mut self, path: &[u8]) -> Result<(), Errno> {
        // Statements of their own: both locks are never held together.
        let file = self.files.lock().unwrap().remove(path).is_some();
        let link = self.links.lock().unwrap().remove(path).is_some();
        (file || link).then_some(()).ok_or(Errno::ENOENT)
    }
    fn rename(&mut self, from: &[u8], to: &[u8], mode: RenameMode) -> Result<(), Errno> {
        fn move_all<T>(map: &mut BTreeMap<Vec<u8>, T>, renamed: impl Fn(&[u8]) -> Vec<u8>) {
            let old = std::mem::take(map);
            map.extend(old.into_iter().map(|(path, value)| (renamed(&path), value)));
        }
        if mode != RenameMode::Exchange && from != to {
            let _ = self.remove_file(to);
        }
        let renamed = |path: &[u8]| -> Vec<u8> {
            let swaps = [(from, to), (to, from)];
            let pairs = if mode == RenameMode::Exchange { 2 } else { 1 };
            let moved = swaps[..pairs].iter().find_map(|(old, new)| {
                super::file::path_below(path, old).map(|rest| [new, rest].concat())
            });
            moved.unwrap_or_else(|| path.to_vec())
        };
        move_all(&mut self.files.lock().unwrap(), renamed);
        move_all(&mut self.links.lock().unwrap(), renamed);
        let mut directories = self.directories.lock().unwrap();
        *directories = directories.iter().map(|path| renamed(path)).collect();
        Ok(())
    }
    fn link(&mut self, from: &[u8], to: &[u8]) -> Result<(), Errno> {
        let mut files = self.files.lock().unwrap();
        let contents = files.get(from).cloned().ok_or(Errno::ENOENT)?;
        files.insert(to.to_vec(), contents);
        Ok(())
    }
    fn create_symlink(&mut self, target: &[u8], path: &[u8]) -> Result<(), Errno> {
        let mut links = self.links.lock().unwrap();
        links.insert(path.to_vec(), target.to_vec());
        Ok(())
    }
    fn socket(
        &mut self,
        _family: SocketFamily,
        kind: SocketKind,
    ) -> Result<Box<dyn HostSocket>, Errno> {
        if !*self.has_network.lock().unwrap() {
            return Err(Errno::EAFNOSUPPORT);
        }
        Ok(self.network.open(kind))
    }
    fn create_socket_file(&mut self, path: &[u8], _permissions: u16) -> Result<(), Errno> {
        if self.metadata(path, false).is_ok() {
            return Err(Errno::EEXIST);
        }
        self.sockets.lock().unwrap().push(path.to_vec());
        Ok(())
    }
    fn wait(&mut self, _requests: &[PollRequest], timeout_ns: Option<u64>) {
        *self.slept_ns.lock().unwrap() += timeout_ns.unwrap_or(0);
    }
    fn take_signal(&mut self) -> Option<u8> {
        self.signals.lock().unwrap().pop_front().flatten()
    }
    fn log(&mut self, message: &str) {
        self.log.lock().unwrap().push(message.into());
    }
}

/// Runs `code` as `/program` with `arguments` behind its name, on the interpreter and then on the
/// JIT, each on a fresh copy of what `prepare` sets up, and checks that they agree.
pub(crate) fn run_code(
    code: &[u8],
    arguments: &[&str],
    prepare: impl Fn(&MemoryHost),
) -> (UserExit, MemoryHost) {
    let run = |jit, cold_runs| {
        let host = MemoryHost::default();
        host.add_file("/program", &elf_program(code, 0x2000));
        prepare(&host);
        let mut all = vec![b"/program".to_vec()];
        all.extend(arguments.iter().map(|text| text.as_bytes().to_vec()));
        let mut config = UserConfig::new(Box::new(host.clone()), b"/program", all)
            .memory_mib(TEST_MEMORY_MIB)
            .jit(jit);
        config.cold_runs = cold_runs;
        let exit = run_user_program(config).expect("the program loads");
        (exit, host)
    };
    let interpreted = run(JitMode::Off, 0);
    // All code compiled, and code that is compiled once it has run a few times.
    for cold_runs in [0, 3] {
        let compiled = run(JitMode::Auto, cold_runs);
        assert_eq!(interpreted.0, compiled.0);
        assert_eq!(interpreted.1.output(), compiled.1.output());
    }
    interpreted
}
