//! Open files and descriptor tables.

use alloc::collections::BTreeMap;

use super::errno::Errno;
use super::host::{HostFile, HostToken, Metadata, PollEvents};
use super::page_cache::FileIdentity;
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex};

pub(crate) const O_ACCMODE: u32 = 0o3;
pub(crate) const O_WRONLY: u32 = 0o1;
pub(crate) const O_RDWR: u32 = 0o2;
pub(crate) const O_CREAT: u32 = 0o100;
pub(crate) const O_EXCL: u32 = 0o200;
pub(crate) const O_TRUNC: u32 = 0o1000;
pub(crate) const O_APPEND: u32 = 0o2000;
pub(crate) const O_NONBLOCK: u32 = 0o4000;
pub(crate) const O_DIRECTORY: u32 = 0o200000;
pub(crate) const O_NOFOLLOW: u32 = 0o400000;
pub(crate) const O_CLOEXEC: u32 = 0o2000000;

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
}

/// An open file description: what `dup` and `fork` share.
pub(crate) struct OpenFile {
    pub object: Box<dyn FileObject>,
    /// The path it was opened by, for `/proc/self/fd` and `fchdir`. Empty if it has none.
    pub path: Vec<u8>,
    state: Mutex<OpenState>,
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
            path: path.to_vec(),
            state: Mutex::new(OpenState {
                position: 0,
                flags,
                identity: None,
            }),
        })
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
        if state.flags & O_ACCMODE == O_WRONLY {
            return Err(Errno::EBADF);
        }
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
        if state.flags & O_ACCMODE == 0 {
            return Err(Errno::EBADF);
        }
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
}

#[derive(Clone)]
pub(crate) struct Descriptor {
    pub file: Arc<OpenFile>,
    pub close_on_exec: bool,
}

/// The default of `RLIMIT_NOFILE`'s soft limit.
pub(crate) const MAX_DESCRIPTORS: u32 = 1024;

#[derive(Clone, Default)]
pub(crate) struct FileTable {
    descriptors: BTreeMap<u32, Descriptor>,
}

impl FileTable {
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
        let number = (lowest..MAX_DESCRIPTORS)
            .find(|number| !self.descriptors.contains_key(number))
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

    pub fn numbers(&self) -> impl Iterator<Item = u32> + '_ {
        self.descriptors.keys().copied()
    }
}
