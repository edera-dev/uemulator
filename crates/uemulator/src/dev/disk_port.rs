//! A disk controller's way to its disk: at once, on the thread that rang the doorbell, or on a
//! worker thread of the disk's own.
//!
//! A doorbell is served under the device lock, so host I/O done there stops every vCPU that needs
//! a device, its own local APIC included. A cached 4 KiB read takes about a microsecond and is
//! best done in place. A flush does not: `F_FULLFSYNC` takes milliseconds, and a guest that
//! called fsync in a loop on one vCPU ran the others at a third to a tenth of their speed
//! (`docs/plans/23-guest-io-perf.md`, round 6). So with a thread per vCPU a flush goes to the
//! worker, and so does everything that arrives while the worker has the disk; the device thread
//! completes them (`Devices::tick`). Without threads everything runs in place.

use crate::disk::{BlockBackend, Disk};
#[cfg(freestanding)]
use crate::prelude::*;
use crate::sync::{Arc, Mutex, MutexGuard};
use alloc::collections::VecDeque;

#[cfg(not(freestanding))]
use std::sync::mpsc::{Receiver, Sender, channel};

/// Data waiting for the worker or for its completion, at most: past it the submitter waits for
/// the worker instead, so a guest cannot make the host hold a copy of every ring's worth of
/// maximal writes.
const MAX_QUEUED_BYTES: usize = 64 << 20;
/// The same for jobs without data: nothing else bounds the flushes of a guest that reuses its
/// descriptors without waiting for the completions.
const MAX_QUEUED_JOBS: usize = 1024;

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
    pub data: Vec<u8>,
    pub succeeded: bool,
    pub request: T,
}

impl<T> DiskJob<T> {
    pub fn new(operation: DiskOperation, offset: u64, data: Vec<u8>, request: T) -> Self {
        DiskJob {
            operation,
            offset,
            data,
            succeeded: false,
            request,
        }
    }

    fn run(&mut self, disk: &mut Disk) {
        self.succeeded = self
            .operation
            .run(disk.backend.as_mut(), self.offset, &mut self.data)
            .is_ok();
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
    /// Whether slow jobs go to a worker: `Some` while the machine runs a thread per vCPU.
    notifier: Option<JobNotifier>,
    #[cfg(not(freestanding))]
    worker: Option<Worker<T>>,
    /// Jobs the worker has and has not handed back.
    outstanding: usize,
    /// Handed back, or run in place for want of a worker, and not yet taken by the controller.
    finished: VecDeque<DiskJob<T>>,
    /// `DiskJob::data` of both.
    queued_bytes: usize,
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
            finished: VecDeque::new(),
            queued_bytes: 0,
        }
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    pub fn read_only(&self) -> bool {
        self.read_only
    }

    /// The disk, for I/O in place. Waits for the job the worker is on, if any.
    pub fn disk(&self) -> MutexGuard<'_, Disk> {
        lock(&self.disk)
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

    /// Whether `operation` with `bytes` of data belongs on the worker: it is slow, or the worker
    /// has the disk and running it here would wait for that.
    pub fn wants_worker(&mut self, operation: DiskOperation, bytes: usize) -> bool {
        if self.notifier.is_none() {
            return false;
        }
        self.collect();
        if !operation.flushes() && self.outstanding == 0 {
            return false;
        }
        if self.queued_bytes.saturating_add(bytes) > MAX_QUEUED_BYTES
            || self.outstanding + self.finished.len() >= MAX_QUEUED_JOBS
        {
            self.settle();
            return false;
        }
        true
    }

    /// Hands `job` to the worker. It comes back through `take_finished`, after the notifier ran.
    pub fn submit(&mut self, job: DiskJob<T>) {
        self.queued_bytes += job.data.len();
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

    /// Moves what the worker has finished to `finished`, without waiting.
    fn collect(&mut self) {
        #[cfg(not(freestanding))]
        if let Some(worker) = &self.worker {
            while let Ok(job) = worker.finished.try_recv() {
                self.outstanding -= 1;
                self.finished.push_back(job);
            }
        }
    }

    /// The next job that has run and has to be completed.
    pub fn take_finished(&mut self) -> Option<DiskJob<T>> {
        if self.outstanding != 0 {
            self.collect();
        }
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

    /// Waits until the worker has run everything it was given. The jobs still have to be
    /// completed (`take_finished`).
    pub fn settle(&mut self) {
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

    /// Lets slow jobs run on a worker from now on (`Some`), or ends the worker after everything
    /// it was given has run (`None`).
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
                // The disk may be the embedder's code. A panic there fails the request; letting
                // it end this thread would leave the guest waiting for it for good.
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    job.run(&mut lock(&disk));
                }));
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
        port: DiskPort<u32>,
        gate: std::sync::mpsc::Sender<()>,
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
    fn a_flush_does_not_hold_the_submitter_and_later_jobs_follow_it() {
        let mut rig = rig();
        assert!(!rig.port.wants_worker(DiskOperation::Write, 512));
        assert!(rig.port.wants_worker(DiskOperation::Flush, 0));
        rig.port
            .submit(DiskJob::new(DiskOperation::Flush, 0, Vec::new(), 1));
        // The disk is the worker's until the flush is over, so a write goes the same way.
        assert!(rig.port.wants_worker(DiskOperation::Write, 512));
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
        assert!(!rig.port.wants_worker(DiskOperation::Read, 512));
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
        assert!(!port.wants_worker(DiskOperation::Flush, 0));
    }

    #[test]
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
    fn more_data_than_the_limit_waits_for_the_worker_instead_of_queueing() {
        let mut rig = rig();
        rig.port
            .submit(DiskJob::new(DiskOperation::Flush, 0, Vec::new(), 1));
        rig.gate.send(()).unwrap();
        assert!(
            !rig.port
                .wants_worker(DiskOperation::Write, MAX_QUEUED_BYTES + 1)
        );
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
            if rig.port.wants_worker(DiskOperation::Flush, 0) {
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
