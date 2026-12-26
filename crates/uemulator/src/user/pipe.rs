//! Pipes and FIFOs.

use alloc::collections::{BTreeMap, VecDeque};
use core::any::Any;

use super::errno::Errno;
use super::file::{FileObject, O_ACCMODE, O_RDONLY, O_WRONLY};
use super::host::{FileKind, Metadata, PollEvents};
use super::wait_queue::{Changes, WaitQueue, Watcher};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, Weak};

const DEFAULT_CAPACITY: usize = 64 << 10;
/// Writes up to this size go in whole or not at all, and a pipe counts as writable while this
/// much is free (Linux: while one of its pages is).
pub(crate) const PIPE_BUF: usize = 4096;
/// The default of /proc/sys/fs/pipe-max-size.
const MAX_CAPACITY: usize = 1 << 20;

struct PipeState {
    data: VecDeque<u8>,
    capacity: usize,
    readers: usize,
    writers: usize,
    /// How often an end was opened, ever: a FIFO's `open` waits for the other end to have been
    /// opened, even if it is closed again by the time the waiter runs.
    reader_openings: u64,
    writer_openings: u64,
}

pub(crate) struct Pipe {
    state: Mutex<PipeState>,
    queue: WaitQueue,
    metadata: Metadata,
}

impl Pipe {
    pub fn new(metadata: Metadata) -> Arc<Pipe> {
        Arc::new(Pipe {
            state: Mutex::new(PipeState {
                data: VecDeque::new(),
                capacity: DEFAULT_CAPACITY,
                readers: 0,
                writers: 0,
                reader_openings: 0,
                writer_openings: 0,
            }),
            queue: WaitQueue::default(),
            metadata: Metadata {
                kind: FileKind::Fifo,
                size: 0,
                ..metadata
            },
        })
    }

    /// The two ends of an anonymous pipe, the reading one first.
    pub fn pair(metadata: Metadata) -> (PipeEnd, PipeEnd) {
        let pipe = Pipe::new(metadata);
        let (reader, writer) = (pipe.open(O_RDONLY), pipe.open(O_WRONLY));
        (reader, writer)
    }

    /// An end, or for O_RDWR both in one.
    pub fn open(self: &Arc<Self>, flags: u32) -> PipeEnd {
        let access = flags & O_ACCMODE;
        let (reads, writes) = (access != O_WRONLY, access != O_RDONLY);
        let mut state = self.state.lock().unwrap();
        let end = PipeEnd {
            pipe: self.clone(),
            reads,
            writes,
            reader_openings: (state.readers == 0).then_some(state.reader_openings),
            writer_openings: (state.writers == 0).then_some(state.writer_openings),
        };
        state.readers += reads as usize;
        state.writers += writes as usize;
        state.reader_openings += reads as u64;
        state.writer_openings += writes as u64;
        drop(state);
        // A FIFO's other end may be waiting for this in `open`.
        self.queue.notify(PollEvents::default());
        end
    }
}

/// One description's end of a pipe. Its lifetime is the reference count that end of file and
/// EPIPE come from.
pub(crate) struct PipeEnd {
    pipe: Arc<Pipe>,
    reads: bool,
    writes: bool,
    /// The pipe's counts just before this end was opened, of a side that had nobody then.
    reader_openings: Option<u64>,
    writer_openings: Option<u64>,
}

impl PipeEnd {
    /// Whether both sides are, or since this end was opened were, there. What a FIFO's `open`
    /// waits for.
    pub fn has_met_peer(&self) -> bool {
        let state = self.pipe.state.lock().unwrap();
        (state.readers > 0 || self.has_met_reader(&state))
            && (state.writers > 0 || self.has_met_writer(&state))
    }

    fn has_met_reader(&self, state: &PipeState) -> bool {
        self.reader_openings != Some(state.reader_openings)
    }

    fn has_met_writer(&self, state: &PipeState) -> bool {
        self.writer_openings != Some(state.writer_openings)
    }

    pub fn is_same_pipe(&self, other: &PipeEnd) -> bool {
        Arc::ptr_eq(&self.pipe, &other.pipe)
    }

    pub fn reads(&self) -> bool {
        self.reads
    }

    pub fn writes(&self) -> bool {
        self.writes
    }

    pub fn capacity(&self) -> usize {
        self.pipe.state.lock().unwrap().capacity
    }

    pub fn free_space(&self) -> usize {
        let state = self.pipe.state.lock().unwrap();
        state.capacity - state.data.len()
    }

    /// F_SETPIPE_SZ. Returns the capacity it got.
    pub fn set_capacity(&self, capacity: u64) -> Result<usize, Errno> {
        if capacity > 1 << 31 {
            return Err(Errno::EINVAL);
        }
        let capacity = (capacity as usize).max(PIPE_BUF).next_power_of_two();
        if capacity > MAX_CAPACITY {
            return Err(Errno::EPERM);
        }
        let mut state = self.pipe.state.lock().unwrap();
        if capacity < state.data.len() {
            return Err(Errno::EBUSY);
        }
        state.capacity = capacity;
        drop(state);
        self.pipe.queue.notify(PollEvents::OUT);
        Ok(capacity)
    }

    /// Reads without taking: `tee`, and the first half of `splice`. EAGAIN and end of file are as
    /// in `read`.
    pub fn peek(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        if !self.reads {
            return Err(Errno::EBADF);
        }
        let state = self.pipe.state.lock().unwrap();
        if state.data.is_empty() && state.writers > 0 && !buffer.is_empty() {
            return Err(Errno::EAGAIN);
        }
        let count = state.data.len().min(buffer.len());
        let (front, back) = state.data.as_slices();
        let split = count.min(front.len());
        buffer[..split].copy_from_slice(&front[..split]);
        buffer[split..count].copy_from_slice(&back[..count - split]);
        Ok(count)
    }

    /// Takes the first `count` bytes, which `peek` has returned.
    pub fn consume(&self, count: usize) {
        let mut state = self.pipe.state.lock().unwrap();
        let was_writable = state.is_writable();
        let count = count.min(state.data.len());
        state.data.drain(..count);
        let became_writable = !was_writable && state.is_writable();
        drop(state);
        if became_writable {
            self.pipe.queue.notify(PollEvents::OUT);
        }
    }
}

impl PipeState {
    fn is_writable(&self) -> bool {
        self.capacity - self.data.len() >= PIPE_BUF
    }
}

impl FileObject for PipeEnd {
    fn read(&self, buffer: &mut [u8]) -> Result<usize, Errno> {
        let count = self.peek(buffer)?;
        self.consume(count);
        Ok(count)
    }

    fn write(&self, bytes: &[u8]) -> Result<usize, Errno> {
        if !self.writes {
            return Err(Errno::EBADF);
        }
        if bytes.is_empty() {
            return Ok(0);
        }
        let mut state = self.pipe.state.lock().unwrap();
        if state.readers == 0 {
            return Err(Errno::EPIPE);
        }
        let free = state.capacity - state.data.len();
        if free < bytes.len().min(PIPE_BUF) {
            return Err(Errno::EAGAIN);
        }
        let count = bytes.len().min(free);
        state.data.extend(&bytes[..count]);
        drop(state);
        self.pipe.queue.notify(PollEvents::IN);
        Ok(count)
    }

    fn metadata(&self) -> Result<Metadata, Errno> {
        Ok(self.pipe.metadata)
    }

    fn poll(&self) -> PollEvents {
        let state = self.pipe.state.lock().unwrap();
        let mut events = PollEvents::default();
        if self.reads {
            if !state.data.is_empty() {
                events = events | PollEvents::IN;
            }
            // Not on a FIFO that no writer has opened since this end was: its `open` may still wait,
            // and these end every wait.
            if state.writers == 0 && self.has_met_writer(&state) {
                events = events | PollEvents::HUP;
            }
        }
        if self.writes {
            if state.is_writable() {
                events = events | PollEvents::OUT;
            }
            if state.readers == 0 && self.has_met_reader(&state) {
                events = events | PollEvents::ERR;
            }
        }
        drop(state);
        if self.has_met_peer() {
            events = events | PollEvents::PEER;
        }
        events
    }

    fn available(&self) -> Result<usize, Errno> {
        Ok(self.pipe.state.lock().unwrap().data.len())
    }

    fn notifies(&self) -> bool {
        true
    }

    fn watch(&self, watcher: &Watcher) {
        self.pipe.queue.watch(watcher);
    }

    fn changes(&self) -> Option<Changes> {
        Some(self.pipe.queue.changes())
    }

    fn as_any(&self) -> Option<&dyn Any> {
        Some(self)
    }
}

impl Drop for PipeEnd {
    fn drop(&mut self) {
        let mut state = self.pipe.state.lock().unwrap();
        state.readers -= self.reads as usize;
        state.writers -= self.writes as usize;
        // A FIFO's data does not outlive its last end; an anonymous pipe is gone then anyway.
        if state.readers == 0 && state.writers == 0 {
            state.data.clear();
        }
        drop(state);
        self.pipe.queue.notify(PollEvents::IN | PollEvents::OUT);
    }
}

/// The pipes that FIFOs in the filesystem lead to while someone has them open, and the numbers
/// that `fstat` tells anonymous ones apart by.
#[derive(Default)]
pub(crate) struct PipeRegistry {
    /// By device and inode.
    fifos: BTreeMap<(u64, u64), Weak<Pipe>>,
    last_inode: u64,
}

impl PipeRegistry {
    pub fn next_inode(&mut self) -> u64 {
        self.last_inode += 1;
        self.last_inode
    }

    pub fn fifo(&mut self, metadata: &Metadata) -> Arc<Pipe> {
        self.fifos.retain(|_, pipe| pipe.strong_count() > 0);
        let key = (metadata.device, metadata.inode);
        if let Some(pipe) = self.fifos.get(&key).and_then(Weak::upgrade) {
            return pipe;
        }
        let pipe = Pipe::new(*metadata);
        self.fifos.insert(key, Arc::downgrade(&pipe));
        pipe
    }
}
