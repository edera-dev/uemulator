//! Pipes and FIFOs, moving data between them and files, and the writing half of `write`.

use super::file::{MAX_TRANSFER, or_wait};
use super::{SyscallEnd, SyscallResult, number};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::Arc;
use crate::user::errno::Errno;
use crate::user::file::{
    O_ACCMODE, O_APPEND, O_CLOEXEC, O_CREAT, O_EXCL, O_NONBLOCK, O_PATH, O_RDONLY, O_WRONLY,
    OpenFile,
};
use crate::user::host::{FileKind, Metadata, PollEvents};
use crate::user::kernel::Kernel;
use crate::user::memory::Memory;
use crate::user::pipe::{Pipe, PipeEnd};
use crate::user::task::{Task, Wait};

/// The device number of Linux's pipefs is whatever was free at boot.
const PIPE_DEVICE: u64 = 14;
const PIPE_PERMISSIONS: u16 = 0o600;

const PIPE_CHUNK: u64 = 128 << 10;

const SPLICE_F_MOVE: u64 = 1;
const SPLICE_F_NONBLOCK: u64 = 2;
const SPLICE_F_MORE: u64 = 4;
const SPLICE_F_GIFT: u64 = 8;
const SPLICE_FLAGS: u64 = SPLICE_F_MOVE | SPLICE_F_NONBLOCK | SPLICE_F_MORE | SPLICE_F_GIFT;

pub(super) fn pipe_end(file: &OpenFile) -> Result<&PipeEnd, Errno> {
    file.object_as::<PipeEnd>().ok_or(Errno::EBADF)
}

fn sleep_for(files: Vec<(Arc<OpenFile>, PollEvents)>) -> SyscallEnd {
    SyscallEnd::Sleep(Wait {
        files,
        deadline_ns: None,
    })
}

/// Writes `bytes` in as many pieces as the file wants and counts them in `moved`, up to an error
/// or a wait. Returns whether the file took nothing, which ends the call.
fn write_all(
    memory: &mut Memory,
    file: &Arc<OpenFile>,
    bytes: &[u8],
    moved: &mut u64,
) -> Result<bool, SyscallEnd> {
    let mut rest = bytes;
    loop {
        let count = or_wait(memory.write_file(file, rest), file, PollEvents::OUT)?;
        *moved += count as u64;
        rest = &rest[count.min(rest.len())..];
        if rest.is_empty() || count == 0 {
            return Ok(count == 0);
        }
    }
}

/// One side of a `splice`: a pipe, or a file with where in it, which came from the call's
/// argument or is the file's own position.
struct SpliceSide {
    file: Arc<OpenFile>,
    /// The argument's address and value.
    offset: Option<(u64, u64)>,
}

impl SpliceSide {
    fn read(&self, memory: &mut Memory, buffer: &mut [u8]) -> Result<usize, Errno> {
        match self.offset {
            Some((_, offset)) => memory.read_file_at(&self.file, buffer, offset),
            None => memory.read_file(&self.file, buffer),
        }
    }

    fn write(&self, memory: &mut Memory, bytes: &[u8]) -> Result<usize, Errno> {
        match self.offset {
            Some((_, offset)) => memory.write_file_at(&self.file, bytes, offset),
            None => memory.write_file(&self.file, bytes),
        }
    }
}

impl Kernel {
    pub(super) fn sys_pipe2(&mut self, task: &Task, at: u64, flags: u64) -> SyscallResult {
        // TODO(pipe): O_DIRECT's packets.
        if flags & !u64::from(O_CLOEXEC | O_NONBLOCK) != 0 {
            return Err(Errno::EINVAL.into());
        }
        let now = self.host.now_ns(crate::user::host::ClockKind::Realtime) as i64;
        let (reader, writer) = Pipe::pair(Metadata {
            permissions: PIPE_PERMISSIONS,
            device: PIPE_DEVICE,
            inode: self.pipes.next_inode(),
            links: 1,
            user: task.credentials.user.filesystem,
            group: task.credentials.group.filesystem,
            accessed_ns: now,
            modified_ns: now,
            changed_ns: now,
            ..Default::default()
        });
        let status = flags as u32 & O_NONBLOCK;
        let close_on_exec = flags as u32 & O_CLOEXEC != 0;
        let mut files = task.files.lock().unwrap();
        let mut insert = |end, access| {
            let file = OpenFile::new(Box::new(end), b"", access | status);
            files.insert(file, close_on_exec, 0)
        };
        let first = insert(reader, O_RDONLY)?;
        let second = match insert(writer, O_WRONLY) {
            Ok(number) => number,
            Err(errno) => {
                files.close(first)?;
                return Err(errno.into());
            }
        };
        drop(files);
        let numbers = u64::from(first) | u64::from(second) << 32;
        if let Err(errno) = self.write(task, at, &numbers.to_le_bytes()) {
            let mut files = task.files.lock().unwrap();
            files.close(first)?;
            files.close(second)?;
            return Err(errno.into());
        }
        Ok(0)
    }

    /// `open` of a FIFO, which leads to a pipe of ours: `None` if `path` is something else.
    /// Programs outside do not share it.
    pub(super) fn open_fifo(
        &mut self,
        task: &mut Task,
        path: &[u8],
        flags: u32,
    ) -> Option<SyscallResult> {
        if flags & (O_CREAT | O_EXCL) == O_CREAT | O_EXCL || flags & O_PATH != 0 {
            return None;
        }
        let file = match task.opened_fifo.take() {
            Some(file) => file,
            None => {
                let metadata = self.host.metadata(path, true).ok()?;
                if metadata.kind != FileKind::Fifo {
                    return None;
                }
                let end = self.pipes.fifo(&metadata).open(flags);
                let status = flags & (O_ACCMODE | O_APPEND | O_NONBLOCK);
                OpenFile::new(Box::new(end), path, status)
            }
        };
        let is_met = pipe_end(&file).is_ok_and(PipeEnd::has_met_peer);
        if !is_met && flags & O_NONBLOCK == 0 {
            // The end stays open meanwhile: the other side's `open` is waiting to see it.
            task.opened_fifo = Some(file.clone());
            return Some(Err(sleep_for(vec![(file, PollEvents::PEER)])));
        }
        if !is_met && flags & O_ACCMODE == O_WRONLY {
            return Some(Err(Errno::ENXIO.into()));
        }
        let mut files = task.files.lock().unwrap();
        let number = files.insert(file, flags & O_CLOEXEC != 0, 0);
        Some(number.map(u64::from).map_err(SyscallEnd::from))
    }

    /// Up to `limit` bytes of what `vectors` point to, from `skip` bytes on. A bad address after
    /// the first bytes ends them early.
    pub(super) fn gather(
        &mut self,
        task: &Task,
        vectors: &[(u64, u64)],
        mut skip: u64,
        limit: u64,
    ) -> Result<Vec<u8>, Errno> {
        let mut bytes = Vec::new();
        for &(at, size) in vectors {
            let skipped = skip.min(size);
            skip -= skipped;
            let count = (size - skipped).min(limit - bytes.len() as u64) as usize;
            if count == 0 {
                continue;
            }
            let start = bytes.len();
            bytes.resize(start + count, 0);
            if let Err(errno) = self.read(task, at.wrapping_add(skipped), &mut bytes[start..]) {
                bytes.truncate(start);
                if start == 0 {
                    return Err(errno);
                }
                break;
            }
        }
        Ok(bytes)
    }

    /// `write` and `writev`. A blocking descriptor takes everything, however often the call has
    /// to sleep for it.
    pub(super) fn write_vectors(
        &mut self,
        task: &mut Task,
        fd: u64,
        vectors: &[(u64, u64)],
    ) -> SyscallResult {
        /// Linux's MAX_RW_COUNT.
        const LONGEST: u64 = 0x7fff_f000;
        let file = self.file(task, fd)?;
        self.check_foreground(task, &file, true)?;
        let total = vectors
            .iter()
            .fold(0, |sum: u64, &(_, size)| sum.saturating_add(size))
            .min(LONGEST);
        // A sleeping write copies what it has not moved again: not much more than a pipe takes.
        let chunk = if file.object_as::<PipeEnd>().is_some() {
            PIPE_CHUNK
        } else {
            MAX_TRANSFER
        };
        let mut moved = task.transferred;
        loop {
            let result = self
                .gather(task, vectors, moved, (total - moved).min(chunk))
                .map_err(SyscallEnd::from)
                .and_then(|bytes| write_all(&mut self.memory, &file, &bytes, &mut moved));
            match result {
                Ok(is_done) => {
                    if is_done || moved >= total {
                        return Ok(moved);
                    }
                }
                Err(SyscallEnd::Sleep(wait)) => {
                    task.transferred = moved;
                    return Err(SyscallEnd::Sleep(wait));
                }
                Err(end) if moved > 0 => {
                    if matches!(end, SyscallEnd::Error(Errno::EPIPE)) {
                        self.raise_broken_pipe(task, number::WRITE);
                    }
                    return Ok(moved);
                }
                Err(end) => return Err(end),
            }
        }
    }

    fn splice_side(
        &mut self,
        task: &Task,
        fd: u64,
        offset_at: u64,
    ) -> Result<SpliceSide, SyscallEnd> {
        let file = self.file(task, fd)?;
        let offset = if offset_at == 0 {
            None
        } else if file.object.is_seekable() {
            Some((offset_at, self.read_u64(task, offset_at)?))
        } else {
            return Err(Errno::ESPIPE.into());
        };
        Ok(SpliceSide { file, offset })
    }

    fn advance_side(&mut self, task: &Task, side: &SpliceSide, count: usize) -> Result<(), Errno> {
        match side.offset {
            Some((at, offset)) => {
                self.write(task, at, &offset.wrapping_add(count as u64).to_le_bytes())
            }
            None => Ok(()),
        }
    }

    /// `arguments`: from, its offset's address, to, its offset's address, size, flags.
    pub(super) fn sys_splice(&mut self, task: &Task, arguments: [u64; 6]) -> SyscallResult {
        let [from, from_offset, to, to_offset, size, flags] = arguments;
        if flags & !SPLICE_FLAGS != 0 {
            return Err(Errno::EINVAL.into());
        }
        if size == 0 {
            return Ok(0);
        }
        let from = self.splice_side(task, from, from_offset)?;
        let to = self.splice_side(task, to, to_offset)?;
        let source = from.file.object_as::<PipeEnd>();
        let sink = to.file.object_as::<PipeEnd>();
        if from.file.flags() & O_ACCMODE == O_WRONLY || to.file.flags() & O_ACCMODE == O_RDONLY {
            return Err(Errno::EBADF.into());
        }
        let is_loop = matches!((source, sink), (Some(one), Some(other)) if one.is_same_pipe(other));
        if source.is_none() && sink.is_none() || is_loop || to.file.flags() & O_APPEND != 0 {
            return Err(Errno::EINVAL.into());
        }
        let may_wait = flags & SPLICE_F_NONBLOCK == 0;
        let blocked = |side: &SpliceSide, events| {
            if may_wait && !side.file.is_nonblocking() {
                sleep_for(vec![(side.file.clone(), events)])
            } else {
                Errno::EAGAIN.into()
            }
        };
        let mut limit = size.min(MAX_TRANSFER) as usize;
        if let Some(sink) = sink {
            // Read no more than fits: what a file or a socket gave cannot be put back.
            let is_writable = to.file.object.poll();
            if is_writable.intersects(PollEvents::ERR) {
                return Err(Errno::EPIPE.into());
            }
            if !is_writable.intersects(PollEvents::OUT) {
                return Err(blocked(&to, PollEvents::OUT));
            }
            limit = limit.min(sink.free_space());
        }
        let mut buffer = vec![0; limit];
        let count = match source {
            Some(source) => source.peek(&mut buffer),
            None => from.read(&mut self.memory, &mut buffer),
        };
        let count = match count {
            Err(Errno::EAGAIN) => return Err(blocked(&from, PollEvents::IN)),
            other => other?,
        };
        let mut moved = 0;
        while moved < count {
            match to.write(&mut self.memory, &buffer[moved..count]) {
                Ok(0) => break,
                // Only the first piece goes to an offset of its own.
                Ok(written) => {
                    moved += written;
                    if to.offset.is_some() {
                        break;
                    }
                }
                Err(_) if moved > 0 => break,
                Err(Errno::EAGAIN) => return Err(blocked(&to, PollEvents::OUT)),
                Err(errno) => return Err(errno.into()),
            }
        }
        if let Some(source) = source {
            source.consume(moved);
        }
        self.advance_side(task, &from, moved)?;
        self.advance_side(task, &to, moved)?;
        Ok(moved as u64)
    }

    pub(super) fn sys_tee(
        &mut self,
        task: &Task,
        from: u64,
        to: u64,
        size: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags & !SPLICE_FLAGS != 0 {
            return Err(Errno::EINVAL.into());
        }
        let (from, to) = (self.file(task, from)?, self.file(task, to)?);
        let ends = (from.object_as::<PipeEnd>(), to.object_as::<PipeEnd>());
        let (Some(source), Some(sink)) = ends else {
            return Err(Errno::EINVAL.into());
        };
        if source.is_same_pipe(sink) {
            return Err(Errno::EINVAL.into());
        }
        let blocked = |file: &Arc<OpenFile>, events| {
            if flags & SPLICE_F_NONBLOCK == 0 {
                sleep_for(vec![(file.clone(), events)])
            } else {
                Errno::EAGAIN.into()
            }
        };
        let mut buffer = vec![0; size.min(MAX_TRANSFER).min(sink.free_space() as u64) as usize];
        if buffer.is_empty() && size > 0 {
            return Err(blocked(&to, PollEvents::OUT));
        }
        let count = match source.peek(&mut buffer) {
            Err(Errno::EAGAIN) => return Err(blocked(&from, PollEvents::IN)),
            other => other?,
        };
        match to.write(&buffer[..count]) {
            Err(Errno::EAGAIN) => Err(blocked(&to, PollEvents::OUT)),
            other => Ok(other? as u64),
        }
    }

    /// The pages are copied, which a program cannot tell from the gift it makes of them.
    pub(super) fn sys_vmsplice(
        &mut self,
        task: &mut Task,
        fd: u64,
        vectors: u64,
        count: u64,
        flags: u64,
    ) -> SyscallResult {
        if flags & !SPLICE_FLAGS != 0 {
            return Err(Errno::EINVAL.into());
        }
        let file = self.file(task, fd)?;
        let end = pipe_end(&file)?;
        let must_not_wait = flags & SPLICE_F_NONBLOCK != 0;
        let events = file.object.poll();
        if end.writes() {
            if must_not_wait && !events.intersects(PollEvents::OUT | PollEvents::ERR) {
                return Err(Errno::EAGAIN.into());
            }
            return self.sys_writev(task, fd, vectors, count);
        }
        if must_not_wait && !events.intersects(PollEvents::IN | PollEvents::HUP) {
            return Err(Errno::EAGAIN.into());
        }
        self.sys_readv(task, fd, vectors, count)
    }
}
