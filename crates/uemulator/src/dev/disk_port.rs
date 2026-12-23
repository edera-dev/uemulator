//! A disk controller's way to its disk: at once, on the thread that rang the doorbell once it has
//! let go of the device lock, or on a worker thread of the disk's own.
//!
//! A doorbell is served under the device lock, so host I/O done there stops every vCPU that needs
//! a device, its own local APIC included. With a thread per vCPU none is:
//!
//! - A flush goes to the worker: `F_FULLFSYNC` takes milliseconds, which the vCPU that asked for
//!   it can use too. So does everything that arrives while the worker has the disk, and the device
//!   thread completes them (`Devices::tick`).
//! - Reads and writes that go to the host's drive take tens of microseconds, about what waking
//!   another thread does. The vCPU whose doorbell brought them runs them itself, between two holds
//!   of the lock: it collects them under the first and completes them under the second
//!   (`DoorbellCaller`, `Cpu::phys_write`).
//! - One the host has cached takes a microsecond or two, and the second hold would cost more than
//!   it saves. It is served in place, for as long as the disk's requests stay that quick
//!   (`SLOW_REQUEST`).
//!
//! `docs/plans/23-guest-io-perf.md`, rounds 6 and 7, has what each was worth. Without threads
//! everything runs in place.

use crate::disk::{BlockBackend, Disk};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, MutexGuard};
use alloc::collections::VecDeque;
use core::sync::atomic::{AtomicBool, Ordering};
use core::time::Duration;

#[cfg(not(freestanding))]
use std::sync::mpsc::{Receiver, Sender, channel};

/// Data waiting for the worker or for its completion, at most: past it the submitter waits for
/// the worker instead, so a guest cannot make the host hold a copy of every ring's worth of
/// maximal writes.
const MAX_QUEUED_BYTES: usize = 64 << 20;
/// The same for jobs without data: nothing else bounds the flushes of a guest that reuses its
/// descriptors without waiting for the completions.
const MAX_QUEUED_JOBS: usize = 1024;
/// Data one doorbell leaves for its vCPU to move off the lock, at most. What a longer batch has
/// beyond it is served in place, through one buffer.
const MAX_CALLER_BYTES: usize = 4 << 20;

/// A request that takes this long is worth a second hold of the device lock (a few tenths of a
/// microsecond). A cached 4 KiB takes 1 to 2 us, the same from an SSD about 80.
const SLOW_REQUEST: Duration = Duration::from_micros(10);
/// How many requests leave the lock after a slow one, should they all be quick.
const REQUESTS_AFTER_SLOW: u32 = 16;

/// Transfer buffers kept for the next requests: a fresh zeroed one per request cost as much host
/// time as the read or write it carried. Larger ones than any driver's usual request are let go.
const KEPT_BUFFERS: usize = 8;
const KEPT_BUFFER_BYTES: usize = 2 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DiskOperation {
    /// Fills `DiskJob::data`.
    Read,
    Write,
    /// A write that is durable when it completes: NVMe's Force Unit Access.
    DurableWrite,
    Flush,
}

impl DiskOperation {
    /// Fills `data` for a read, stores it for a write.
    pub fn run(
        self,
        backend: &mut dyn BlockBackend,
        offset: u64,
        data: &mut [u8],
    ) -> crate::disk::io::Result<()> {
        match self {
            DiskOperation::Read => backend.read_at(offset, data),
            DiskOperation::Write => backend.write_at(offset, data),
            DiskOperation::DurableWrite => {
                backend.write_at(offset, data)?;
                backend.flush()
            }
            DiskOperation::Flush => backend.flush(),
        }
    }

    pub fn is_write(self) -> bool {
        matches!(self, DiskOperation::Write | DiskOperation::DurableWrite)
    }

    fn flushes(self) -> bool {
        matches!(self, DiskOperation::Flush | DiskOperation::DurableWrite)
    }
}

/// One request, from the controller to the worker and back. `request` is what the controller
/// needs to complete it.
pub(crate) struct DiskJob<T> {
    pub operation: DiskOperation,
    pub offset: u64,
    /// At least `length` bytes; a kept buffer may be longer.
    pub data: Vec<u8>,
    pub length: usize,
    pub succeeded: bool,
    /// How long the disk took.
    duration: Duration,
    pub request: T,
}

impl<T> DiskJob<T> {
    pub fn new(operation: DiskOperation, offset: u64, data: Vec<u8>, request: T) -> Self {
        DiskJob {
            operation,
            offset,
            length: data.len(),
            data,
            succeeded: false,
            duration: Duration::ZERO,
            request,
        }
    }

    /// Only the first `length` bytes of the buffer are the request's.
    pub fn with_length(mut self, length: usize) -> Self {
        self.length = length;
        self
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data[..self.length]
    }

    fn run(&mut self, disk: &mut Disk) {
        let data = &mut self.data[..self.length];
        let (result, duration) =
            timed(|| self.operation.run(disk.backend.as_mut(), self.offset, data));
        self.succeeded = result.is_ok();
        self.duration = duration;
    }

    /// `run` on a thread that has to live on. The disk may be the embedder's code: a panic there
    /// fails the request, where ending the thread would leave the guest waiting for it for good.
    fn run_contained(&mut self, disk: &Mutex<Disk>) {
        #[cfg(not(freestanding))]
        let _ =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run(&mut lock(disk))));
        #[cfg(freestanding)]
        self.run(&mut lock(disk));
    }
}

/// A freestanding host has no clock here: every request counts as quick and stays in place.
fn timed<R>(run: impl FnOnce() -> R) -> (R, Duration) {
    #[cfg(not(freestanding))]
    let started = std::time::Instant::now();
    let result = run();
    #[cfg(not(freestanding))]
    let duration = started.elapsed();
    #[cfg(freestanding)]
    let duration = Duration::ZERO;
    (result, duration)
}

/// Jobs a vCPU has taken out from under the device lock. It must call this, without the lock, and
/// then complete them (`Devices::complete_disk_jobs`): `DiskPort::settle` waits for it.
pub(crate) type CallerJobs = Box<dyn FnOnce() + Send>;

/// Whether the doorbell being served comes from a vCPU that runs the disk jobs it brings itself,
/// and whether it brought some. One for all of a machine's disks; only used under the device lock,
/// so the atomics are for sharing it, not for ordering.
#[derive(Default)]
pub(crate) struct DoorbellCaller {
    runs_jobs: AtomicBool,
    has_jobs: AtomicBool,
}

impl DoorbellCaller {
    pub fn set_runs_jobs(&self, runs_jobs: bool) {
        self.runs_jobs.store(runs_jobs, Ordering::Relaxed);
    }

    /// Whether a disk has kept jobs for the vCPU since the last call.
    pub fn take_has_jobs(&self) -> bool {
        self.has_jobs.load(Ordering::Relaxed) && self.has_jobs.swap(false, Ordering::Relaxed)
    }
}

/// Called on the worker thread after each job, to have `take_finished` called soon.
pub(crate) type JobNotifier = Arc<dyn Fn() + Send + Sync>;

#[cfg(not(freestanding))]
struct Worker<T> {
    /// `None` only while dropping: closing the channel ends the thread, once it has run
    /// everything it was given.
    jobs: Option<Sender<DiskJob<T>>>,
    finished: Receiver<DiskJob<T>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(not(freestanding))]
impl<T> Drop for Worker<T> {
    fn drop(&mut self) {
        self.jobs = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(crate) struct DiskPort<T> {
    disk: Arc<Mutex<Disk>>,
    /// Fixed for the disk's life, and asked for without the disk.
    capacity: u64,
    read_only: bool,
    /// Whether jobs may leave the lock: `Some` while the machine runs a thread per vCPU.
    notifier: Option<JobNotifier>,
    #[cfg(not(freestanding))]
    worker: Option<Worker<T>>,
    /// Jobs the worker has and has not handed back.
    outstanding: usize,
    caller: Arc<DoorbellCaller>,
    /// Counts down from `REQUESTS_AFTER_SLOW`; at zero reads and writes are served in place.
    leave_lock: u32,
    /// What the doorbell being served has brought for its vCPU, and how much data that is. Empty
    /// whenever the lock is free.
    for_caller: Vec<DiskJob<T>>,
    for_caller_bytes: usize,
    /// Jobs vCPUs have and have not handed back, and where they put them.
    with_callers: usize,
    from_callers: Arc<Mutex<Vec<DiskJob<T>>>>,
    /// Handed back, or run in place for want of a worker, and not yet taken by the controller.
    finished: VecDeque<DiskJob<T>>,
    /// `DiskJob::data` of both.
    queued_bytes: usize,
    buffers: Vec<Vec<u8>>,
}

impl<T: Send + 'static> DiskPort<T> {
    pub fn new(disk: Disk) -> Self {
        DiskPort {
            capacity: disk.backend.len(),
            read_only: disk.backend.read_only(),
            disk: Arc::new(Mutex::new(disk)),
            notifier: None,
            #[cfg(not(freestanding))]
            worker: None,
            outstanding: 0,
            caller: Arc::default(),
            leave_lock: 0,
            for_caller: Vec::new(),
            for_caller_bytes: 0,
            with_callers: 0,
            from_callers: Arc::default(),
            finished: VecDeque::new(),
            queued_bytes: 0,
            buffers: Vec::new(),
        }
    }

    pub fn set_doorbell_caller(&mut self, caller: Arc<DoorbellCaller>) {
        self.caller = caller;
    }

    /// A buffer of at least `length` bytes, with whatever it last held.
    pub fn take_buffer(&mut self, length: usize) -> Vec<u8> {
        let mut buffer = self.buffers.pop().unwrap_or_default();
        if buffer.len() < length {
            buffer.resize(length, 0);
        }
        buffer
    }

    pub fn keep_buffer(&mut self, buffer: Vec<u8>) {
        if self.buffers.len() < KEPT_BUFFERS && buffer.len() <= KEPT_BUFFER_BYTES {
            self.buffers.push(buffer);
        }
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn read_only(&self) -> bool {
        self.read_only
    }

    /// The disk, for I/O in place. Waits for the job another thread is on, if any.
    pub fn disk(&self) -> MutexGuard<'_, Disk> {
        lock(&self.disk)
    }

    /// Runs a request here and now, under the device lock. For one `queues` did not want.
    pub fn run_in_place(
        &mut self,
        operation: DiskOperation,
        offset: u64,
        data: &mut [u8],
    ) -> crate::disk::io::Result<()> {
        if self.notifier.is_none() {
            return operation.run(self.disk().backend.as_mut(), offset, data);
        }
        let (result, duration) = {
            let mut disk = self.disk();
            timed(|| operation.run(disk.backend.as_mut(), offset, data))
        };
        self.note_duration(duration);
        result
    }

    /// As after a slow request, which only a clock can tell.
    #[cfg(test)]
    pub fn have_been_slow(&mut self) {
        self.note_duration(SLOW_REQUEST);
    }

    fn note_duration(&mut self, duration: Duration) {
        self.leave_lock = match duration >= SLOW_REQUEST {
            true => REQUESTS_AFTER_SLOW,
            false => self.leave_lock.saturating_sub(1),
        };
    }

    /// The disk by unique reference, for the BIOS, which holds on to it across calls. `None`
    /// while a worker shares it; a machine with a BIOS has no vCPU threads.
    #[cfg(not(freestanding))]
    pub fn backend_mut(&mut self) -> Option<&mut dyn BlockBackend> {
        let disk = Arc::get_mut(&mut self.disk)?;
        let disk = disk
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some(disk.backend.as_mut())
    }

    /// Whether `operation` with `bytes` of data is to be `submit`ted, not run in place: it is slow,
    /// or the worker has the disk and running it here would wait for that, or the disk's requests
    /// have been slow and the vCPU can run it.
    pub fn queues(&mut self, operation: DiskOperation, bytes: usize) -> bool {
        if self.notifier.is_none() {
            return false;
        }
        self.collect();
        if !operation.flushes() && self.outstanding == 0 {
            return self.caller_takes(bytes);
        }
        if self.queued_bytes.saturating_add(bytes) > MAX_QUEUED_BYTES
            || self.outstanding + self.finished.len() >= MAX_QUEUED_JOBS
        {
            self.settle();
            return false;
        }
        true
    }

    fn caller_takes(&self, bytes: usize) -> bool {
        self.leave_lock != 0
            && self.caller.runs_jobs.load(Ordering::Relaxed)
            && self.for_caller_bytes.saturating_add(bytes) <= MAX_CALLER_BYTES
    }

    /// Hands `job` to the vCPU or to the worker. It comes back through `take_finished`, from the
    /// worker after the notifier ran.
    pub fn submit(&mut self, job: DiskJob<T>) {
        self.queued_bytes += job.data.len();
        if !job.operation.flushes() && self.outstanding == 0 && self.caller_takes(job.length) {
            self.for_caller_bytes += job.length;
            self.for_caller.push(job);
            self.caller.has_jobs.store(true, Ordering::Relaxed);
            return;
        }
        #[cfg(not(freestanding))]
        let job = match self.send(job) {
            Ok(()) => {
                self.outstanding += 1;
                return;
            }
            Err(job) => job,
        };
        // No thread to be had: run it here, and let the controller complete it as usual.
        let mut job = job;
        job.run(&mut self.disk());
        self.finished.push_back(job);
        if let Some(notifier) = &self.notifier {
            notifier();
        }
    }

    #[cfg(not(freestanding))]
    fn send(&mut self, job: DiskJob<T>) -> Result<(), DiskJob<T>> {
        if self.worker.is_none() {
            self.worker = self
                .notifier
                .clone()
                .and_then(|notifier| start_worker(self.disk.clone(), notifier));
        }
        match self.worker.as_ref().and_then(|worker| worker.jobs.as_ref()) {
            Some(jobs) => jobs.send(job).map_err(|refused| refused.0),
            None => Err(job),
        }
    }

    /// What the doorbell just served has brought for its vCPU.
    pub fn take_caller_jobs(&mut self) -> Option<CallerJobs> {
        if self.for_caller.is_empty() {
            return None;
        }
        let mut jobs = core::mem::take(&mut self.for_caller);
        self.for_caller_bytes = 0;
        self.with_callers += jobs.len();
        let disk = self.disk.clone();
        let from_callers = self.from_callers.clone();
        Some(Box::new(move || {
            for job in &mut jobs {
                job.run_contained(&disk);
            }
            from_callers.lock().unwrap().append(&mut jobs);
        }))
    }

    /// Moves what the worker and the vCPUs have finished to `finished`, without waiting.
    fn collect(&mut self) {
        if self.with_callers != 0 {
            let returned = core::mem::take(&mut *self.from_callers.lock().unwrap());
            self.with_callers -= returned.len();
            for job in returned {
                self.note_duration(job.duration);
                self.finished.push_back(job);
            }
        }
        #[cfg(not(freestanding))]
        if let Some(worker) = &self.worker {
            while let Ok(job) = worker.finished.try_recv() {
                self.outstanding -= 1;
                self.finished.push_back(job);
            }
        }
    }

    fn collect_outstanding(&mut self) {
        if self.outstanding != 0 || self.with_callers != 0 {
            self.collect();
        }
    }

    /// Whether `take_finished` has something.
    pub fn collects_finished(&mut self) -> bool {
        self.collect_outstanding();
        self.has_finished()
    }

    /// The next job that has run and has to be completed.
    pub fn take_finished(&mut self) -> Option<DiskJob<T>> {
        self.collect_outstanding();
        let job = self.finished.pop_front()?;
        self.queued_bytes -= job.data.len();
        Some(job)
    }

    /// Whether a job that has run waits for `take_finished`.
    pub fn has_finished(&self) -> bool {
        !self.finished.is_empty()
    }

    /// Puts back a job that could not be completed yet, ahead of the others.
    pub fn untake(&mut self, job: DiskJob<T>) {
        self.queued_bytes += job.data.len();
        self.finished.push_front(job);
    }

    /// Forgets the finished jobs `belongs` picks, whose completions have nobody to go to.
    pub fn forget_finished(&mut self, belongs: impl Fn(&T) -> bool) {
        let queued_bytes = &mut self.queued_bytes;
        self.finished.retain(|job| {
            let forgotten = belongs(&job.request);
            if forgotten {
                *queued_bytes -= job.data.len();
            }
            !forgotten
        });
    }

    /// Waits until the worker and the vCPUs have run everything they were given. The jobs still
    /// have to be completed (`take_finished`). A vCPU runs its jobs without needing the device
    /// lock, which the caller of this holds.
    pub fn settle(&mut self) {
        self.for_caller_bytes = 0;
        for mut job in core::mem::take(&mut self.for_caller) {
            job.run(&mut self.disk());
            self.finished.push_back(job);
        }
        while self.with_callers != 0 {
            self.collect();
            if self.with_callers != 0 {
                crate::sync::yield_now();
            }
        }
        #[cfg(not(freestanding))]
        if let Some(worker) = &self.worker {
            while self.outstanding != 0 {
                let Ok(job) = worker.finished.recv() else {
                    // The thread is gone, which only a panic outside a job could do.
                    self.outstanding = 0;
                    break;
                };
                self.outstanding -= 1;
                self.finished.push_back(job);
            }
        }
    }

    /// Settles and forgets: the driver reset the device, and must see neither a completion nor
    /// a late write to the disk or its memory after that.
    pub fn abandon(&mut self) {
        self.settle();
        self.finished.clear();
        self.queued_bytes = 0;
    }

    /// Lets jobs run off the device lock from now on (`Some`), or ends that and the worker after
    /// everything given out has run (`None`).
    pub fn set_notifier(&mut self, notifier: Option<JobNotifier>) {
        self.settle();
        #[cfg(not(freestanding))]
        {
            self.worker = None;
        }
        self.notifier = notifier;
    }

    pub fn into_disk(mut self) -> Option<Disk> {
        self.set_notifier(None);
        #[cfg(not(freestanding))]
        let disk = Arc::into_inner(self.disk)?
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        #[cfg(freestanding)]
        let disk = Arc::into_inner(self.disk)?.into_inner();
        Some(disk)
    }
}

/// A backend that panicked in the middle of a call is no reason to lose the disk: the job it was
/// on has failed, and the next one finds out for itself.
fn lock(disk: &Mutex<Disk>) -> MutexGuard<'_, Disk> {
    #[cfg(not(freestanding))]
    return disk
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    #[cfg(freestanding)]
    return disk.lock().unwrap();
}

#[cfg(not(freestanding))]
fn start_worker<T: Send + 'static>(
    disk: Arc<Mutex<Disk>>,
    notifier: JobNotifier,
) -> Option<Worker<T>> {
    let (jobs, incoming) = channel::<DiskJob<T>>();
    let (outgoing, finished) = channel();
    let thread = std::thread::Builder::new()
        .name("uemulator-disk".into())
        .spawn(move || {
            for mut job in incoming {
                job.run_contained(&disk);
                if outgoing.send(job).is_err() {
                    break;
                }
                notifier();
            }
        })
        .ok()?;
    Some(Worker {
        jobs: Some(jobs),
        finished,
        thread: Some(thread),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A disk whose flush waits until the test lets it go, and which logs what reached it.
    pub(crate) struct Gated {
        data: Vec<u8>,
        gate: std::sync::mpsc::Receiver<()>,
        log: Arc<Mutex<Vec<DiskOperation>>>,
    }

    impl BlockBackend for Gated {
        fn len(&self) -> u64 {
            self.data.len() as u64
        }
        fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
            self.log.lock().unwrap().push(DiskOperation::Read);
            let start = offset as usize;
            buf.copy_from_slice(&self.data[start..start + buf.len()]);
            Ok(())
        }
        fn write_at(&mut self, offset: u64, data: &[u8]) -> io::Result<()> {
            self.log.lock().unwrap().push(DiskOperation::Write);
            let start = offset as usize;
            self.data[start..start + data.len()].copy_from_slice(data);
            Ok(())
        }
        fn flush(&mut self) -> io::Result<()> {
            self.gate.recv().expect("the test ended without a flush");
            self.log.lock().unwrap().push(DiskOperation::Flush);
            Ok(())
        }
    }

    /// A `Gated` disk of `bytes`, the sender that lets one flush go, and the log.
    pub(crate) fn gated_disk(
        bytes: usize,
    ) -> (
        Disk,
        std::sync::mpsc::Sender<()>,
        Arc<Mutex<Vec<DiskOperation>>>,
    ) {
        let (gate, wait) = channel();
        let log = Arc::new(Mutex::new(Vec::new()));
        let disk = Disk::from_backend(Gated {
            data: vec![0; bytes],
            gate: wait,
            log: log.clone(),
        });
        (disk, gate, log)
    }

    struct Rig {
        /// Dropped first: the port's drop waits for a flush, which ends when the gate is gone, so a
        /// failing test fails instead of hanging.
        gate: std::sync::mpsc::Sender<()>,
        port: DiskPort<u32>,
        log: Arc<Mutex<Vec<DiskOperation>>>,
        notified: Arc<AtomicUsize>,
    }

    fn rig() -> Rig {
        let (disk, gate, log) = gated_disk(4096);
        let mut port = DiskPort::new(disk);
        let notified = Arc::new(AtomicUsize::new(0));
        let count = notified.clone();
        port.set_notifier(Some(Arc::new(move || {
            count.fetch_add(1, Ordering::SeqCst);
        })));
        Rig {
            port,
            gate,
            log,
            notified,
        }
    }

    #[test]
    #[cfg_attr(target_os = "wasi", ignore = "needs threads")]
    fn a_flush_does_not_hold_the_submitter_and_later_jobs_follow_it() {
        let mut rig = rig();
        assert!(!rig.port.queues(DiskOperation::Write, 512));
        assert!(rig.port.queues(DiskOperation::Flush, 0));
        rig.port
            .submit(DiskJob::new(DiskOperation::Flush, 0, Vec::new(), 1));
        // The disk is the worker's until the flush is over, so a write goes the same way.
        assert!(rig.port.queues(DiskOperation::Write, 512));
        rig.port
            .submit(DiskJob::new(DiskOperation::Write, 0, vec![7; 512], 2));
        assert!(rig.port.take_finished().is_none());
        rig.gate.send(()).unwrap();
        rig.port.settle();
        assert_eq!(
            *rig.log.lock().unwrap(),
            [DiskOperation::Flush, DiskOperation::Write]
        );
        for request in [1, 2] {
            let job = rig.port.take_finished().unwrap();
            assert!(job.succeeded);
            assert_eq!(job.request, request);
        }
        assert!(!rig.port.queues(DiskOperation::Read, 512));
        rig.port.set_notifier(None);
        assert_eq!(rig.notified.load(Ordering::SeqCst), 2);
        let mut back = [0; 512];
        let mut disk = rig.port.into_disk().unwrap();
        disk.backend.read_at(0, &mut back).unwrap();
        assert_eq!(back, [7; 512]);
    }

    #[test]
    fn without_threads_nothing_wants_the_worker() {
        let mut port = DiskPort::<u32>::new(Disk::memory(vec![0; 4096]));
        assert!(!port.queues(DiskOperation::Flush, 0));
    }

    /// `rig` in the middle of a doorbell of a vCPU that runs its own jobs.
    fn rig_with_a_caller() -> (Rig, Arc<DoorbellCaller>) {
        let mut rig = rig();
        let caller = Arc::new(DoorbellCaller::default());
        rig.port.set_doorbell_caller(caller.clone());
        caller.set_runs_jobs(true);
        rig.port.have_been_slow();
        (rig, caller)
    }

    fn write_job(request: u32) -> DiskJob<u32> {
        // A longer buffer than the request, as a kept one can be.
        DiskJob::new(DiskOperation::Write, 0, vec![7; 1024], request).with_length(512)
    }

    #[test]
    fn a_doorbells_vcpu_gets_its_reads_and_writes_and_runs_them_when_it_likes() {
        let (mut rig, caller) = rig_with_a_caller();
        assert!(!caller.take_has_jobs());
        assert!(rig.port.queues(DiskOperation::Write, 512));
        rig.port.submit(write_job(1));
        let read = DiskJob::new(DiskOperation::Read, 0, vec![1; 1024], 2);
        rig.port.submit(read);
        assert!(caller.take_has_jobs());
        assert!(!caller.take_has_jobs());
        let run = rig.port.take_caller_jobs().unwrap();
        assert!(rig.port.take_caller_jobs().is_none());
        assert!(!rig.port.collects_finished());
        assert!(rig.log.lock().unwrap().is_empty());
        run();
        assert!(rig.port.collects_finished());
        assert_eq!(rig.port.take_finished().unwrap().request, 1);
        let read = rig.port.take_finished().unwrap();
        assert!(read.succeeded);
        assert_eq!(read.bytes()[..512], [7; 512]);
        assert_eq!(read.bytes()[512..], [0; 512], "written past the request");
        assert!(rig.port.take_finished().is_none());
        assert_eq!(rig.notified.load(Ordering::SeqCst), 0);
        // Any other caller has its reads and writes served in place.
        caller.set_runs_jobs(false);
        assert!(!rig.port.queues(DiskOperation::Read, 512));
    }

    /// A second hold of the device lock costs a cached read more than it saves.
    #[test]
    fn requests_leave_the_lock_only_after_a_slow_one() {
        const QUICK: Duration = Duration::from_micros(2);
        let (mut rig, _caller) = rig_with_a_caller();
        for _ in 0..REQUESTS_AFTER_SLOW {
            assert!(rig.port.queues(DiskOperation::Read, 512));
            rig.port.note_duration(QUICK);
        }
        assert!(!rig.port.queues(DiskOperation::Read, 512));
        rig.port.note_duration(QUICK);
        assert!(!rig.port.queues(DiskOperation::Read, 512));
        rig.port.note_duration(SLOW_REQUEST);
        assert!(rig.port.queues(DiskOperation::Read, 512));
    }

    /// Both ways a request can run say how long it took.
    #[test]
    fn slow_requests_keep_leaving_the_lock() {
        struct Slow;
        impl BlockBackend for Slow {
            fn len(&self) -> u64 {
                4096
            }
            fn read_at(&mut self, _: u64, _: &mut [u8]) -> io::Result<()> {
                std::thread::sleep(SLOW_REQUEST);
                Ok(())
            }
            fn write_at(&mut self, _: u64, _: &[u8]) -> io::Result<()> {
                Ok(())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let mut port = DiskPort::new(Disk::from_backend(Slow));
        let caller = Arc::new(DoorbellCaller::default());
        port.set_notifier(Some(Arc::new(|| {})));
        port.set_doorbell_caller(caller.clone());
        caller.set_runs_jobs(true);
        assert!(!port.queues(DiskOperation::Read, 512));
        port.run_in_place(DiskOperation::Read, 0, &mut [0; 512])
            .unwrap();
        for request in 0..2 * REQUESTS_AFTER_SLOW {
            assert!(port.queues(DiskOperation::Read, 512));
            port.submit(DiskJob::new(DiskOperation::Read, 0, vec![0; 512], request));
            port.take_caller_jobs().unwrap()();
            assert!(port.take_finished().unwrap().succeeded);
        }
    }

    #[test]
    fn a_disk_that_is_quick_again_is_served_in_place_again() {
        // The host can stall any one of them for longer than `SLOW_REQUEST`, but not so many.
        const PLENTY: u32 = 100_000;
        let mut port = DiskPort::new(Disk::memory(vec![0; 4096]));
        let caller = Arc::new(DoorbellCaller::default());
        port.set_notifier(Some(Arc::new(|| {})));
        port.set_doorbell_caller(caller.clone());
        port.have_been_slow();
        caller.set_runs_jobs(true);
        let in_place_again = (0..PLENTY).any(|request| {
            if !port.queues(DiskOperation::Read, 512) {
                return true;
            }
            port.submit(DiskJob::new(DiskOperation::Read, 0, vec![0; 512], request));
            port.take_caller_jobs().unwrap()();
            port.take_finished().unwrap();
            false
        });
        assert!(in_place_again);
    }

    #[test]
    #[cfg_attr(target_os = "wasi", ignore = "needs threads")]
    fn a_vcpu_gets_no_flush_and_nothing_that_would_wait_for_the_worker() {
        let (mut rig, caller) = rig_with_a_caller();
        assert!(rig.port.queues(DiskOperation::DurableWrite, 512));
        rig.port
            .submit(DiskJob::new(DiskOperation::Flush, 0, Vec::new(), 1));
        assert!(rig.port.queues(DiskOperation::Write, 512));
        rig.port.submit(write_job(2));
        assert!(!caller.take_has_jobs());
        assert!(rig.port.take_caller_jobs().is_none());
        rig.gate.send(()).unwrap();
        rig.port.settle();
        assert_eq!(rig.log.lock().unwrap().len(), 2);
    }

    /// A flush covers the writes that had completed when it was submitted (virtio 1.2, 5.2.6.2;
    /// NVMe's Flush says the same), so it does not wait for one that is still with its vCPU.
    #[test]
    #[cfg_attr(target_os = "wasi", ignore = "needs threads")]
    fn a_flush_passes_a_write_that_has_not_completed_and_the_next_one_covers_it() {
        let (mut rig, _caller) = rig_with_a_caller();
        rig.port.submit(write_job(1));
        let run = rig.port.take_caller_jobs().unwrap();
        let flush = |request| DiskJob::new(DiskOperation::Flush, 0, Vec::new(), request);
        rig.port.submit(flush(2));
        rig.gate.send(()).unwrap();
        let passed = std::iter::from_fn(|| {
            std::thread::yield_now();
            Some(rig.port.take_finished())
        });
        assert_eq!(passed.flatten().next().unwrap().request, 2);
        run();
        rig.port.submit(flush(3));
        rig.gate.send(()).unwrap();
        rig.port.settle();
        assert_eq!(
            *rig.log.lock().unwrap(),
            [
                DiskOperation::Flush,
                DiskOperation::Write,
                DiskOperation::Flush
            ]
        );
    }

    /// Fails or panics on its first request and serves the others.
    pub(crate) struct FailsOnce {
        pub panics: bool,
        pub failed: bool,
    }

    impl FailsOnce {
        fn serve(&mut self) -> io::Result<()> {
            if core::mem::replace(&mut self.failed, true) {
                return Ok(());
            }
            assert!(!self.panics, "the embedder's bug");
            Err(io::Error::other("injected"))
        }
    }

    impl BlockBackend for FailsOnce {
        fn len(&self) -> u64 {
            1 << 16
        }
        fn read_at(&mut self, _: u64, _: &mut [u8]) -> io::Result<()> {
            self.serve()
        }
        fn write_at(&mut self, _: u64, _: &[u8]) -> io::Result<()> {
            self.serve()
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    #[cfg_attr(target_os = "wasi", ignore = "needs unwinding")]
    fn a_panic_under_a_vcpu_fails_the_one_request() {
        let mut port = DiskPort::new(Disk::from_backend(FailsOnce {
            panics: true,
            failed: false,
        }));
        let caller = Arc::new(DoorbellCaller::default());
        port.set_notifier(Some(Arc::new(|| {})));
        port.set_doorbell_caller(caller.clone());
        port.have_been_slow();
        caller.set_runs_jobs(true);
        port.submit(write_job(1));
        port.submit(write_job(2));
        port.take_caller_jobs().unwrap()();
        assert!(!port.take_finished().unwrap().succeeded);
        assert!(port.take_finished().unwrap().succeeded);
    }

    #[test]
    fn a_doorbell_leaves_its_vcpu_only_so_much_data() {
        let (mut rig, _caller) = rig_with_a_caller();
        let job = DiskJob::new(DiskOperation::Read, 0, vec![0; MAX_CALLER_BYTES], 1);
        assert!(rig.port.queues(DiskOperation::Read, MAX_CALLER_BYTES));
        rig.port.submit(job.with_length(512));
        assert!(rig.port.queues(DiskOperation::Read, MAX_CALLER_BYTES - 512));
        assert!(!rig.port.queues(DiskOperation::Read, MAX_CALLER_BYTES));
    }

    /// What a device reset relies on: no late write to the disk or to guest memory.
    #[test]
    #[cfg_attr(target_os = "wasi", ignore = "needs threads")]
    fn settling_waits_for_the_jobs_a_vcpu_has_taken_and_runs_those_it_has_not() {
        let (mut rig, _caller) = rig_with_a_caller();
        rig.port.submit(write_job(1));
        let run = rig.port.take_caller_jobs().unwrap();
        rig.port.submit(write_job(2));
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(20));
                run();
            });
            rig.port.settle();
        });
        assert_eq!(rig.log.lock().unwrap().len(), 2);
        assert!(rig.port.take_caller_jobs().is_none());
        assert!(rig.port.take_finished().is_some());
        assert!(rig.port.take_finished().is_some());
        assert!(rig.port.take_finished().is_none());
    }

    #[test]
    #[cfg_attr(target_os = "wasi", ignore = "needs threads")]
    fn an_abandoned_job_has_run_but_is_never_handed_back() {
        let mut rig = rig();
        rig.port
            .submit(DiskJob::new(DiskOperation::Flush, 0, Vec::new(), 1));
        rig.port
            .submit(DiskJob::new(DiskOperation::Write, 0, vec![7; 512], 2));
        rig.gate.send(()).unwrap();
        rig.port.abandon();
        assert_eq!(rig.log.lock().unwrap().len(), 2, "both ran before");
        assert!(rig.port.take_finished().is_none());
    }

    #[test]
    #[cfg_attr(target_os = "wasi", ignore = "needs threads")]
    fn dropping_the_port_first_runs_what_it_was_given() {
        let mut rig = rig();
        rig.port
            .submit(DiskJob::new(DiskOperation::Flush, 0, Vec::new(), 1));
        rig.port
            .submit(DiskJob::new(DiskOperation::Write, 0, vec![7; 512], 2));
        rig.gate.send(()).unwrap();
        drop(rig.port);
        assert_eq!(rig.log.lock().unwrap().len(), 2);
    }

    #[test]
    #[cfg_attr(target_os = "wasi", ignore = "needs threads")]
    fn more_data_than_the_limit_waits_for_the_worker_instead_of_queueing() {
        let mut rig = rig();
        rig.port
            .submit(DiskJob::new(DiskOperation::Flush, 0, Vec::new(), 1));
        rig.gate.send(()).unwrap();
        assert!(!rig.port.queues(DiskOperation::Write, MAX_QUEUED_BYTES + 1));
        assert_eq!(*rig.log.lock().unwrap(), [DiskOperation::Flush]);
        assert!(rig.port.take_finished().is_some(), "still to be completed");
    }

    #[test]
    fn a_guest_that_keeps_flushing_does_not_grow_the_queue_without_bound() {
        const FLUSHES: usize = 5000;
        const PLENTY: usize = 2048;
        let mut rig = rig();
        let mut waiting = 0;
        for request in 0..FLUSHES {
            rig.gate.send(()).unwrap();
            if rig.port.queues(DiskOperation::Flush, 0) {
                rig.port.submit(DiskJob::new(
                    DiskOperation::Flush,
                    0,
                    Vec::new(),
                    request as u32,
                ));
                waiting += 1;
            }
        }
        assert!(waiting < PLENTY, "{waiting} jobs waiting");
        rig.port.settle();
        let taken = core::iter::from_fn(|| rig.port.take_finished()).count();
        assert_eq!(taken, waiting);
    }

    #[test]
    #[cfg_attr(target_os = "wasi", ignore = "needs unwinding")]
    fn a_backend_that_panics_fails_the_job_and_the_next_one_runs() {
        struct Panics;
        impl BlockBackend for Panics {
            fn len(&self) -> u64 {
                4096
            }
            fn read_at(&mut self, _: u64, buf: &mut [u8]) -> io::Result<()> {
                buf.fill(3);
                Ok(())
            }
            fn write_at(&mut self, _: u64, _: &[u8]) -> io::Result<()> {
                Ok(())
            }
            fn flush(&mut self) -> io::Result<()> {
                panic!("the embedder's bug");
            }
        }
        let mut port = DiskPort::new(Disk::from_backend(Panics));
        port.set_notifier(Some(Arc::new(|| {})));
        port.submit(DiskJob::new(DiskOperation::Flush, 0, Vec::new(), 1));
        port.submit(DiskJob::new(DiskOperation::Read, 0, vec![0; 512], 2));
        port.settle();
        assert!(!port.take_finished().unwrap().succeeded);
        let read = port.take_finished().unwrap();
        assert!(read.succeeded);
        assert_eq!(read.data, [3; 512]);
    }
}
