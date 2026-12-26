//! Open files and descriptor tables.

use alloc::collections::BTreeMap;
use core::any::Any;

use super::errno::Errno;
use super::host::{
    DirectoryEntry, HostFile, HostToken, Metadata, PollEvents, PollRequest, SeekOrigin, Terminal,
};
use super::page_cache::FileIdentity;
use super::signalfd::SignalFile;
use super::vfs::process::ProcessNode;
use super::wait_queue::{Changes, WaitQueue, Watcher};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex};

pub(crate) const O_ACCMODE: u32 = 0o3;
pub(crate) const O_RDONLY: u32 = 0;
pub(crate) const O_WRONLY: u32 = 0o1;
pub(crate) const O_RDWR: u32 = 0o2;
pub(crate) const O_CREAT: u32 = 0o100;
pub(crate) const O_EXCL: u32 = 0o200;
pub(crate) const O_NOCTTY: u32 = 0o400;
pub(crate) const O_TRUNC: u32 = 0o1000;
pub(crate) const O_APPEND: u32 = 0o2000;
pub(crate) const O_NONBLOCK: u32 = 0o4000;
pub(crate) const O_DIRECTORY: u32 = 0o200000;
pub(crate) const O_NOFOLLOW: u32 = 0o400000;
pub(crate) const O_CLOEXEC: u32 = 0o2000000;
/// Linux adds it to every file a 64-bit program opens.
pub(crate) const O_LARGEFILE: u32 = 0o100000;
pub(crate) const O_PATH: u32 = 0o10000000;
/// Its own bit and O_DIRECTORY's, so that old kernels refuse it.
pub(crate) const O_TMPFILE: u32 = 0o20000000 | O_DIRECTORY;

/// What a descriptor leads to: a host file, a pipe, a socket, something synthetic. No method
/// blocks: EAGAIN means "not now", and the system call waits for `poll` to say otherwise.
/// Methods take `&self` because descriptions are shared between processes.
pub(crate) trait FileObject: Send + Sync {
    fn read(&self, _buffer: &mut [u8]) -> Result<usize, Errno> {
        Err(Errno::EINVAL)
    }
    fn write(&self, _bytes: &[u8]) -> Result<usize, Errno> {
        Err(Errno::EINVAL)
    }
    fn read_at(&self, _buffer: &mut [u8], _offset: u64) -> Result<usize, Errno> {
        Err(Errno::ESPIPE)
    }
    fn write_at(&self, _bytes: &[u8], _offset: u64) -> Result<usize, Errno> {
        Err(Errno::ESPIPE)
    }
    /// Whether the position is `OpenFile::position` and I/O goes through `read_at`/`write_at`.
    fn is_seekable(&self) -> bool {
        false
    }
    fn metadata(&self) -> Result<Metadata, Errno>;
    fn set_size(&self, _size: u64) -> Result<(), Errno> {
        Err(Errno::EINVAL)
    }
    fn sync(&self) -> Result<(), Errno> {
        Err(Errno::EINVAL)
    }
    /// `F_GET_SEALS`; only files that exist in memory have them.
    fn seals(&self) -> Result<u32, Errno> {
        Err(Errno::EINVAL)
    }
    fn add_seals(&self, _seals: u32) -> Result<(), Errno> {
        Err(Errno::EINVAL)
    }
    fn poll(&self) -> PollEvents {
        PollEvents::IN | PollEvents::OUT
    }
    /// What the host can wait for on this object's behalf. `None`: only another task can change
    /// what `poll` says.
    fn host_token(&self) -> Option<HostToken> {
        None
    }
    /// Moves a position that is not `OpenFile::position`.
    fn seek(&self, _offset: i64, _from: SeekOrigin) -> Result<u64, Errno> {
        Err(Errno::ESPIPE)
    }
    /// The host's file, if it is one, for what only those have (owners, times, holes).
    fn host_file(&self) -> Option<&dyn HostFile> {
        None
    }
    /// Contents that the kernel makes when they are read, and again when read from the start.
    fn generated(&self) -> Option<&Generated> {
        None
    }
    /// The process it stands for, if it is a PID file descriptor.
    fn process(&self) -> Option<u32> {
        None
    }
    /// Itself, if it is a `signalfd`, which can be given another mask.
    fn signal_file(&self) -> Option<&SignalFile> {
        None
    }
    /// The same for an object that stands for several (epoll).
    fn host_requests(&self, events: PollEvents, requests: &mut Vec<PollRequest>) {
        if let Some(token) = self.host_token() {
            requests.push(PollRequest { token, events });
        }
    }
    /// Whether every change of what `poll` says is told to those who `watch`. If not, a task that
    /// sleeps on it has to be looked at over and over.
    fn notifies(&self) -> bool {
        false
    }
    fn watch(&self, _watcher: &Watcher) {}
    /// Counts of new input and new room for output, for edge-triggered epoll. `None`: the object
    /// cannot tell, and `OpenFile::transfers` stands in.
    fn changes(&self) -> Option<Changes> {
        None
    }
    /// Bytes a read could take now (FIONREAD).
    fn available(&self) -> Result<usize, Errno> {
        Err(Errno::ENOTTY)
    }
    fn terminal(&self) -> Option<&dyn Terminal> {
        None
    }
    /// For the calls that only one kind of object has.
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
}

impl FileObject for Box<dyn HostFile> {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        (**self).read(buffer)
    }
    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        (**self).write(bytes)
    }
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        (**self).read_at(buffer, offset)
    }
    fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        (**self).write_at(bytes, offset)
    }
    fn is_seekable(&self) -> bool {
        (**self).is_seekable()
    }
    fn metadata(&self) -> Result<Metadata, Errno> {
        (**self).metadata()
    }
    fn set_size(&self, size: u64) -> Result<(), Errno> {
        (**self).set_size(size)
    }
    fn sync(&self) -> Result<(), Errno> {
        (**self).sync()
    }
    fn poll(&self) -> PollEvents {
        (**self).poll()
    }
    fn host_token(&self) -> Option<HostToken> {
        (**self).token()
    }
    fn seek(&self, offset: i64, from: SeekOrigin) -> Result<u64, Errno> {
        (**self).seek(offset, from)
    }
    fn host_file(&self) -> Option<&dyn HostFile> {
        Some(&**self)
    }
    fn available(&self) -> Result<usize, Errno> {
        (**self).available()
    }
    fn terminal(&self) -> Option<&dyn Terminal> {
        (**self).terminal()
    }
}

/// Contents made by the kernel (`Kernel::refresh_generated`).
pub(crate) struct Generated {
    pub source: GeneratedSource,
    /// `None` until something reads it.
    pub contents: Mutex<Option<GeneratedContents>>,
}

pub(crate) enum GeneratedSource {
    Directory,
    Process(ProcessNode),
}

#[derive(Default)]
pub(crate) struct GeneratedContents {
    pub text: Vec<u8>,
    pub entries: Vec<DirectoryEntry>,
}

const DELETED_SUFFIX: &[u8] = b" (deleted)";

/// An open file description: what `dup` and `fork` share.
pub(crate) struct OpenFile {
    pub object: Box<dyn FileObject>,
    name: Mutex<OpenName>,
    /// Told of each transfer the program tries on it. After one, whatever the object is ready for
    /// counts as new: a host file cannot say when more arrived.
    pub transfers: WaitQueue,
    state: Mutex<OpenState>,
}

struct OpenName {
    path: Vec<u8>,
    deleted: bool,
}

struct OpenState {
    position: u64,
    /// The access mode and the status flags `fcntl(F_SETFL)` changes.
    flags: u32,
    /// Set when the page cache first asks (`PageCache::identity`).
    identity: Option<FileIdentity>,
}

impl OpenFile {
    pub fn new(object: Box<dyn FileObject>, path: &[u8], flags: u32) -> Arc<OpenFile> {
        Arc::new(OpenFile {
            object,
            name: Mutex::new(OpenName {
                path: path.to_vec(),
                deleted: false,
            }),
            transfers: WaitQueue::default(),
            state: Mutex::new(OpenState {
                position: 0,
                flags,
                identity: None,
            }),
        })
    }

    /// Its path, resolved, for `/proc/self/fd`, `fchdir` and the `*at` calls. Empty if it never had
    /// one, or was deleted, or has only a name like `pipe:[1]`.
    pub fn path(&self) -> Vec<u8> {
        let name = self.name.lock().unwrap();
        if name.deleted || !name.path.starts_with(b"/") {
            Vec::new()
        } else {
            name.path.clone()
        }
    }

    /// The path as `/proc` shows it. Empty if it never had one.
    pub fn shown_path(&self) -> Vec<u8> {
        let name = self.name.lock().unwrap();
        let mut path = name.path.clone();
        if name.deleted {
            path.extend_from_slice(DELETED_SUFFIX);
        }
        path
    }

    /// The file `from`, or everything under the directory `from`, is called `to` now, or nothing.
    pub fn renamed(&self, from: &[u8], to: Option<&[u8]>) {
        let mut name = self.name.lock().unwrap();
        if name.deleted {
            return;
        }
        match to {
            Some(to) => {
                if let Some(rest) = path_below(&name.path, from) {
                    name.path = [to, rest].concat();
                }
            }
            None => name.deleted = name.path == from,
        }
    }

    pub fn object_as<T: Any>(&self) -> Option<&T> {
        self.object.as_any()?.downcast_ref()
    }

    pub fn identity(&self) -> Option<FileIdentity> {
        self.state.lock().unwrap().identity
    }

    pub fn set_identity(&self, identity: FileIdentity) {
        self.state.lock().unwrap().identity = Some(identity);
    }

    pub fn flags(&self) -> u32 {
        self.state.lock().unwrap().flags
    }

    pub fn set_flags(&self, flags: u32) {
        self.state.lock().unwrap().flags = flags;
    }

    pub fn is_nonblocking(&self) -> bool {
        self.flags() & O_NONBLOCK != 0
    }

    pub fn position(&self) -> u64 {
        self.state.lock().unwrap().position
    }

    pub fn set_position(&self, position: u64) {
        self.state.lock().unwrap().position = position;
    }

    pub fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        let mut state = self.state.lock().unwrap();
        state.check_readable()?;
        if !self.object.is_seekable() {
            drop(state);
            return self.object.read(buffer);
        }
        let count = self.object.read_at(buffer, state.position)?;
        state.position += count as u64;
        Ok(count)
    }

    pub fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        let mut state = self.state.lock().unwrap();
        state.check_writable()?;
        if !self.object.is_seekable() {
            drop(state);
            return self.object.write(bytes);
        }
        if state.flags & O_APPEND != 0 {
            state.position = self.object.metadata()?.size;
        }
        let count = self.object.write_at(bytes, state.position)?;
        state.position += count as u64;
        Ok(count)
    }

    pub fn read_at(&self, buffer: &mut [u8], offset: u64) -> Result<usize, Errno> {
        self.state.lock().unwrap().check_readable()?;
        self.object.read_at(buffer, offset)
    }

    /// Linux appends with O_APPEND here too, whatever the offset.
    pub fn write_at(&self, bytes: &[u8], offset: u64) -> Result<usize, Errno> {
        let state = self.state.lock().unwrap();
        state.check_writable()?;
        let offset = if state.flags & O_APPEND != 0 && self.object.is_seekable() {
            self.object.metadata()?.size
        } else {
            offset
        };
        self.object.write_at(bytes, offset)
    }
}

impl OpenState {
    fn check_readable(&self) -> Result<(), Errno> {
        if self.flags & O_ACCMODE == O_WRONLY || self.flags & O_PATH != 0 {
            return Err(Errno::EBADF);
        }
        Ok(())
    }

    fn check_writable(&self) -> Result<(), Errno> {
        if self.flags & O_ACCMODE == 0 || self.flags & O_PATH != 0 {
            return Err(Errno::EBADF);
        }
        Ok(())
    }
}

/// What follows `directory` in `path`: empty if they are the same, else from the slash on.
pub(crate) fn path_below<'a>(path: &'a [u8], directory: &[u8]) -> Option<&'a [u8]> {
    path.strip_prefix(directory)
        .filter(|rest| rest.is_empty() || rest[0] == b'/')
}

#[derive(Clone)]
pub(crate) struct Descriptor {
    pub file: Arc<OpenFile>,
    pub close_on_exec: bool,
}

/// `fs.nr_open`: nobody gets more descriptors, not even root.
pub(crate) const MOST_DESCRIPTORS: u64 = 1 << 20;

#[derive(Clone)]
#[cfg_attr(test, derive(Default))]
pub(crate) struct FileTable {
    descriptors: BTreeMap<u32, Descriptor>,
    /// The process's soft RLIMIT_NOFILE: new numbers are below it. It is here because threads that
    /// add files hold only this lock; `sys_prlimit64` keeps it up to date.
    pub limit: u32,
}

impl FileTable {
    pub fn new(limit: u32) -> Self {
        FileTable {
            descriptors: BTreeMap::new(),
            limit,
        }
    }

    pub fn get(&self, number: u32) -> Result<Arc<OpenFile>, Errno> {
        Ok(self.descriptor(number)?.file.clone())
    }

    pub fn descriptor(&self, number: u32) -> Result<&Descriptor, Errno> {
        self.descriptors.get(&number).ok_or(Errno::EBADF)
    }

    pub fn descriptor_mut(&mut self, number: u32) -> Result<&mut Descriptor, Errno> {
        self.descriptors.get_mut(&number).ok_or(Errno::EBADF)
    }

    /// Puts `file` at the lowest free number from `lowest` on.
    pub fn insert(
        &mut self,
        file: Arc<OpenFile>,
        close_on_exec: bool,
        lowest: u32,
    ) -> Result<u32, Errno> {
        let used = self.descriptors.range(lowest..).map(|(&number, _)| number);
        let number = (lowest..)
            .zip(used.map(Some).chain(core::iter::repeat(None)))
            .find_map(|(number, used)| (used != Some(number)).then_some(number))
            .filter(|&number| number < self.limit)
            .ok_or(Errno::EMFILE)?;
        self.replace(number, file, close_on_exec);
        Ok(number)
    }

    /// Puts `file` at `number`, closing what is there.
    pub fn replace(&mut self, number: u32, file: Arc<OpenFile>, close_on_exec: bool) {
        self.descriptors.insert(
            number,
            Descriptor {
                file,
                close_on_exec,
            },
        );
    }

    pub fn close(&mut self, number: u32) -> Result<(), Errno> {
        self.descriptors
            .remove(&number)
            .map(drop)
            .ok_or(Errno::EBADF)
    }

    pub fn close_on_exec(&mut self) {
        self.descriptors
            .retain(|_, descriptor| !descriptor.close_on_exec);
    }

    pub fn files(&self) -> impl Iterator<Item = &Arc<OpenFile>> {
        self.descriptors.values().map(|descriptor| &descriptor.file)
    }

    pub fn numbers(&self) -> impl Iterator<Item = u32> + '_ {
        self.descriptors.keys().copied()
    }
}
