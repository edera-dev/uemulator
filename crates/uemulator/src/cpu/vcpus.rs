//! One host thread per vCPU. The design is in `docs/plans/22-smp-threads.md`; this is the machinery.
//!
//! Every vCPU is a `Cpu` owned by its own thread, with a private soft TLB, decode cache and JIT.
//! What they share is RAM and the code-page flags (`ram.rs`), the devices behind the device lock
//! (`dev/handle.rs`), and a `VcpuLinks`: one atomic word per vCPU that others poke to get its
//! attention, an exclusive section that stops the world for the rare operation that needs it, and
//! a log of pages whose translated code is stale.
//!
//! A vCPU only ever looks at its own `attention` word, at block boundaries (`before_step`), so
//! no thread touches another's `Cpu` except inside an exclusive section, when every other vCPU is
//! parked at such a boundary or halted.
//!
//! Guest time is the host clock (`ClockMode::Realtime`), so the TSC agrees between vCPUs; devices
//! are ticked by one more thread, the device thread, which runs on the thread that started the
//! machine.

use super::*;
use crate::sync::{Arc, Mutex};
use alloc::collections::VecDeque;
use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize};
use core::time::Duration;
#[cfg(not(freestanding))]
use std::thread::Thread;

/// A deliverable interrupt is waiting in the local APIC (or, for vCPU 0, in the PIC). The device
/// model recomputes the three device bits every time the device lock is released.
pub(crate) const ATTENTION_IRQ: u32 = 1 << 0;
pub(crate) const ATTENTION_NMI: u32 = 1 << 1;
/// An INIT or start-up IPI is waiting.
pub(crate) const ATTENTION_START: u32 = 1 << 2;
pub(crate) const ATTENTION_DEVICE_MASK: u32 = ATTENTION_IRQ | ATTENTION_NMI | ATTENTION_START;
/// Another vCPU wants the world stopped (`Cpu::with_exclusive`).
const ATTENTION_EXCLUSIVE: u32 = 1 << 3;
/// Translated code for some pages is stale (`VcpuLinks::publish_invalidation`).
const ATTENTION_INVALIDATE: u32 = 1 << 4;
/// The machine is ending.
const ATTENTION_EXIT: u32 = 1 << 5;
/// Another vCPU waits until no generated code is in use (`VcpuLinks::code_replacers`).
#[cfg_attr(not(feature = "jit"), allow(dead_code))]
const ATTENTION_REPLACE_CODE: u32 = 1 << 6;
/// The AVIC doorbell: the SVM guest here may have an interrupt in its APIC backing page, which a
/// halted vCPU would not look at again on its own.
const ATTENTION_DOORBELL: u32 = 1 << 7;

/// How long a thread sleeps between looks at something that comes without a wake-up: a store to
/// the line `mwait` watches, a debugger, an embedder's poll hook.
const MAX_SLEEP: Duration = Duration::from_millis(1);
/// How long the thread that runs the devices sleeps at most when it has no timer to fire. Host
/// input, a stop and the vCPUs' device writes all wake it; what it does look for by itself are the
/// framebuffers' changes (`bootfb::SCAN_INTERVAL_NS`, `vga::MIRROR_INTERVAL_NS`), which bound
/// this from above. Every look costs a wake-up of an otherwise idle host CPU.
const DEVICE_SLEEP: Duration = Duration::from_millis(10);
/// How long a halted vCPU sleeps before looking again when nothing it waits for needs polling;
/// every real wake-up comes with an explicit one, so this is only a safety net.
const HALTED_SLEEP: Duration = Duration::from_millis(100);
/// Halt polling, as KVM's `halt_poll_ns`: a halted vCPU spins this long at most before it parks,
/// because a park and unpark costs microseconds (a wake-up round trip 3.2 us on an M-series Mac
/// against 0.08 us spinning) and an IPI ping-pong pays it twice. The window adapts per vCPU
/// (`next_halt_poll_ns`): it grows while halts end soon after the window and drops to nothing
/// after a long one, so an idle guest, whose halts last milliseconds, does not spin.
#[cfg(not(freestanding))]
const HALT_POLL_MAX_NS: u32 = 50_000;
/// The first window after a halt that polling would have caught.
#[cfg(not(freestanding))]
const HALT_POLL_START_NS: u32 = 10_000;
/// Invalidations kept for vCPUs that have not looked yet; one that falls further behind throws
/// all its translations away instead.
const INVALIDATION_LOG_CAPACITY: usize = 4096;
/// Waiting iterations before a thread offers its time slice to others instead of just spinning.
const SPINS_BEFORE_YIELD: u32 = 64;
/// Waiting iterations before a thread waiting out a debugger stop sleeps between looks: the
/// stop lasts as long as the person at the debugger takes, and every other vCPU waits it out.
const SPINS_BEFORE_SLEEP: u32 = 1024;

/// How long the thread that runs the devices may sleep when their next timer is due in
/// `until_timer`. Short of the timer when that is far off, for the reason `TIMER_PARK_PART` gives:
/// the last stretch is slept in a wait too short to end late by much.
pub(super) fn device_sleep(until_timer: Option<Duration>, polled: bool) -> Duration {
    let longest = if polled { MAX_SLEEP } else { DEVICE_SLEEP };
    match until_timer {
        None => longest,
        Some(until) if until <= MAX_SLEEP => until,
        Some(until) => {
            let nanos = u64::try_from(until.as_nanos()).unwrap_or(u64::MAX);
            Duration::from_nanos(nanos / TIMER_PARK_PART.1 * TIMER_PARK_PART.0)
                .clamp(MAX_SLEEP, longest)
        }
    }
}

/// Lets one thread wake another that sleeps with a timeout. Hosted: `park`/`unpark`. A
/// freestanding host has no scheduler, so a wait is a spin and a wake is a no-op.
#[derive(Default)]
pub(crate) struct Waker {
    #[cfg(not(freestanding))]
    thread: Mutex<Option<Thread>>,
}

impl Waker {
    /// Makes the calling thread the one `wake` unparks.
    pub fn register_current(&self) {
        #[cfg(not(freestanding))]
        {
            *self.thread.lock().unwrap() = Some(std::thread::current());
        }
    }

    pub fn wake(&self) {
        #[cfg(not(freestanding))]
        if let Some(thread) = &*self.thread.lock().unwrap() {
            thread.unpark();
        }
    }

    /// Sleeps for up to `timeout`, or until woken. Callers re-check what they wait for.
    pub fn wait(timeout: Duration) {
        #[cfg(not(freestanding))]
        std::thread::park_timeout(timeout);
        #[cfg(freestanding)]
        {
            let _ = timeout;
            core::hint::spin_loop();
        }
    }
}

/// What one vCPU publishes about itself, and how others reach it.
pub(crate) struct VcpuLink {
    /// `ATTENTION_*` bits. Anyone sets them; the owning vCPU clears the non-device ones when it
    /// handles them, and the device model owns the device bits.
    pub attention: AtomicU32,
    /// The vCPU's `Cpu`, for the owner of an exclusive section. Null until its thread starts.
    cpu: AtomicPtr<Cpu>,
    /// Waiting in `wait_for_wake`.
    halted: AtomicBool,
    /// An interrupt could wake it from that wait: it is not waiting for a start-up IPI and has
    /// interrupts enabled. A machine whose vCPUs are all halted and none could wake ends.
    wakeable: AtomicBool,
    waker: Waker,
    /// The halt-polling window in nanoseconds (`HALT_POLL_MAX_NS`); only the owner touches it.
    /// A freestanding host has no clock to poll by, and its waits spin anyway.
    #[cfg(not(freestanding))]
    halt_poll_ns: AtomicU32,
    /// When this vCPU's local APIC timer fires next, in device nanoseconds (`NO_TIMER_DEADLINE`
    /// for none), as of the last release of the device lock (`Devices::publish_wake_hints`). The
    /// vCPU fires its own timer by it (`Cpu::fire_own_timer`) instead of waiting for the device
    /// thread to tick and wake it; only the owner reads it.
    timer_deadline_ns: AtomicU64,
}

/// A halted vCPU whose own timer is due within this spins for it instead of parking.
const TIMER_SPIN_NS: u64 = 20_000;
/// The part of the time left until its timer a halted vCPU parks for (numerator, denominator):
/// short enough that a park woken a quarter late still wakes before the deadline.
const TIMER_PARK_PART: (u64, u64) = (3, 4);

/// `VcpuLink::timer_deadline_ns` when the timer is not armed.
const NO_TIMER_DEADLINE: u64 = u64::MAX;

/// The next halt-polling window after a halt of `halted_ns` that polled for `window_ns`: kept when
/// the poll caught the wake-up, doubled when the halt ended within `HALT_POLL_MAX_NS` (a longer
/// poll would have caught it), and cleared when it did not.
#[cfg(not(freestanding))]
fn next_halt_poll_ns(window_ns: u32, halted_ns: u64) -> u32 {
    if halted_ns <= window_ns as u64 {
        window_ns
    } else if halted_ns <= HALT_POLL_MAX_NS as u64 {
        (window_ns * 2).clamp(HALT_POLL_START_NS, HALT_POLL_MAX_NS)
    } else {
        0
    }
}

struct InvalidationLog {
    /// Sequence number of `pages[0]`.
    first_sequence: u64,
    pages: VecDeque<u32>,
}

impl InvalidationLog {
    fn next_sequence(&self) -> u64 {
        self.first_sequence + self.pages.len() as u64
    }
}

/// Everything the vCPU threads of one machine share besides RAM and the devices.
pub(crate) struct VcpuLinks {
    links: Vec<VcpuLink>,
    /// A vCPU wants the world stopped; the others park until it is false again.
    exclusive_requested: AtomicBool,
    /// Of the vCPUs parked for the exclusive section, those that wait in a helper generated code
    /// called: they return into that code (`Cpu::with_generated_code_unused`).
    parked_in_generated_code: AtomicUsize,
    /// vCPUs in `Cpu::with_generated_code_unused` that found some of the others inside a block.
    /// Until they are done no vCPU told so (`ATTENTION_REPLACE_CODE`) enters another block: two
    /// that keep waiting for each other in helpers would hold them up for good.
    code_replacers: AtomicUsize,
    /// Held by the vCPU running an exclusive section.
    exclusive_owner: AtomicBool,
    /// vCPUs executing guest code, or on their way to or from parking. Halted, parked and
    /// finished vCPUs are not counted, so an exclusive section waits only for those that run.
    running: AtomicUsize,
    invalidations: Mutex<InvalidationLog>,
    exit: Mutex<Option<ExitReason>>,
    exiting: AtomicBool,
    finished: AtomicUsize,
    /// The device thread, for work a vCPU just handed the devices.
    device_waker: Waker,
    device_sleeping: AtomicBool,
    /// Device writers (the device thread's tick, a vCPU's MMIO write) that have written a page
    /// holding translated code and not yet invalidated it. `GuestMem` raises it at the first such
    /// write, before the device can publish a used-ring entry after it; whoever drains
    /// `code_pages_written` lowers it once the invalidations are visible. A vCPU that saw the
    /// completion therefore sees the count or the invalidation. Raising it for every tick instead
    /// would stall every vCPU at every block boundary for the length of every tick.
    pub(super) dma_in_flight: AtomicUsize,
    /// The exclusive section in progress is a debugger stop (`run_thread`): those waiting for it
    /// sleep instead of spinning.
    debugger_stop: AtomicBool,
    #[cfg(test)]
    dma_wait_observed: AtomicBool,
}

impl VcpuLinks {
    pub fn new(count: usize) -> Arc<Self> {
        Arc::new(VcpuLinks {
            links: (0..count)
                .map(|_| VcpuLink {
                    attention: AtomicU32::new(0),
                    cpu: AtomicPtr::new(core::ptr::null_mut()),
                    halted: AtomicBool::new(false),
                    wakeable: AtomicBool::new(false),
                    waker: Waker::default(),
                    #[cfg(not(freestanding))]
                    halt_poll_ns: AtomicU32::new(0),
                    timer_deadline_ns: AtomicU64::new(NO_TIMER_DEADLINE),
                })
                .collect(),
            exclusive_requested: AtomicBool::new(false),
            parked_in_generated_code: AtomicUsize::new(0),
            code_replacers: AtomicUsize::new(0),
            exclusive_owner: AtomicBool::new(false),
            running: AtomicUsize::new(count),
            invalidations: Mutex::new(InvalidationLog {
                first_sequence: 0,
                pages: VecDeque::new(),
            }),
            exit: Mutex::new(None),
            exiting: AtomicBool::new(false),
            finished: AtomicUsize::new(0),
            device_waker: Waker::default(),
            device_sleeping: AtomicBool::new(false),
            dma_in_flight: AtomicUsize::new(0),
            debugger_stop: AtomicBool::new(false),
            #[cfg(test)]
            dma_wait_observed: AtomicBool::new(false),
        })
    }

    /// Replaces the device bits of vCPU `index` with `bits`; true if one is new and the vCPU has
    /// to be woken (`wake_vcpu`), which the caller does after releasing the device lock it calls
    /// this under.
    #[must_use]
    pub fn publish_device_bits(&self, index: usize, bits: u32) -> bool {
        let link = &self.links[index];
        let mut current = link.attention.load(Ordering::Relaxed);
        loop {
            let updated = (current & !ATTENTION_DEVICE_MASK) | bits;
            if updated == current {
                return false;
            }
            match link.attention.compare_exchange_weak(
                current,
                updated,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(seen) => current = seen,
            }
        }
        bits & !(current & ATTENTION_DEVICE_MASK) != 0
    }

    pub fn wake_vcpu(&self, index: usize) {
        self.links[index].waker.wake();
    }

    /// Records when vCPU `index`'s local APIC timer fires next. Called from the device model
    /// under the device lock; relaxed, because only that vCPU reads it and it does so after
    /// taking and releasing the lock itself (or late, and then the device thread's tick covers it).
    pub fn publish_timer_deadline(&self, index: usize, deadline: Option<u64>) {
        self.links[index]
            .timer_deadline_ns
            .store(deadline.unwrap_or(NO_TIMER_DEADLINE), Ordering::Relaxed);
    }

    /// When vCPU `index`'s local APIC timer fires next, as last published.
    pub fn timer_deadline(&self, index: usize) -> Option<u64> {
        let deadline = self.links[index].timer_deadline_ns.load(Ordering::Relaxed);
        (deadline != NO_TIMER_DEADLINE).then_some(deadline)
    }

    /// Wakes the device thread if it is asleep: a vCPU just did something that may need the
    /// devices' attention (a notify, a write to the PIT or HPET).
    pub fn poke_device_thread(&self) {
        if self.device_sleeping.load(Ordering::Relaxed)
            && self.device_sleeping.swap(false, Ordering::AcqRel)
        {
            self.device_waker.wake();
        }
    }

    /// Makes the device thread tick again now, or as soon as it is done with the tick it is on: a
    /// disk's worker has something for it to complete. Not `poke_device_thread`, which does
    /// nothing in the second case.
    pub fn wake_device_thread(&self) {
        self.device_waker.wake();
    }

    #[cfg(test)]
    pub fn register_device_thread(&self) {
        self.device_waker.register_current();
    }

    /// The device thread's tick, after which it sleeps unless there is work by then. The flag goes
    /// up before the tick, not after it: what a vCPU gives the devices once the tick has let go of
    /// their lock finds it up, and its wake-up ends the sleep before it starts.
    pub fn tick_before_sleep(
        &self,
        devices: &crate::dev::handle::DevHandle,
        now: u64,
        mem: &mut GuestMem,
    ) {
        self.device_sleeping.store(true, Ordering::SeqCst);
        devices.lock().tick(now, mem);
    }

    #[cfg(test)]
    pub fn set_device_sleeping(&self) {
        self.device_sleeping.store(true, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub fn device_is_sleeping(&self) -> bool {
        self.device_sleeping.load(Ordering::SeqCst)
    }

    /// Records that the machine ends with `reason` (the first reason wins) and tells everyone.
    pub fn request_exit(&self, reason: ExitReason) {
        {
            let mut slot = self.exit.lock().unwrap();
            if slot.is_none() {
                *slot = Some(reason);
            }
        }
        self.exiting.store(true, Ordering::SeqCst);
        for link in &self.links {
            link.attention.fetch_or(ATTENTION_EXIT, Ordering::SeqCst);
            link.waker.wake();
        }
        self.device_waker.wake();
    }

    pub fn exiting(&self) -> bool {
        self.exiting.load(Ordering::Acquire)
    }

    pub fn exit_reason(&self) -> ExitReason {
        self.exit
            .lock()
            .unwrap()
            .clone()
            .unwrap_or(ExitReason::Stopped)
    }

    /// Tells every vCPU but `except` (which has dropped its own) that `page` held code that is
    /// stale, so they drop their decode caches. It leaves the page's code flag alone: whoever
    /// invalidated the page clears it, and for the JIT that has to happen under the cache's lock
    /// (`Jit::invalidate_page`); clearing it again here, outside it, would let a translation flag,
    /// decode and register a block in between and lose its stores to `code_written` for good.
    /// `except` is `None` for a write by a device.
    pub fn publish_invalidation(&self, except: Option<usize>, page: usize) {
        {
            let mut log = self.invalidations.lock().unwrap();
            if log.pages.len() == INVALIDATION_LOG_CAPACITY {
                log.pages.pop_front();
                log.first_sequence += 1;
            }
            log.pages.push_back(page as u32);
        }
        for (index, link) in self.links.iter().enumerate() {
            if Some(index) != except {
                link.attention
                    .fetch_or(ATTENTION_INVALIDATE, Ordering::SeqCst);
            }
        }
    }

    fn finish_device_writes(
        &self,
        pages: Vec<usize>,
        jit: Option<&crate::jit::Jit>,
        flags: &CodePages,
    ) {
        // Non-empty exactly when `GuestMem` raised the barrier for this writer.
        if pages.is_empty() {
            return;
        }
        for page in pages {
            invalidate_for_device_write(self, jit, flags, page);
        }
        self.dma_in_flight.fetch_sub(1, Ordering::SeqCst);
    }

    /// Every vCPU is halted and none could be woken by an interrupt: the guest is dead, which is
    /// how a `cli; hlt` poweroff ends.
    ///
    /// `wakeable` is kept by each vCPU's own thread, so it lags behind what the device model just
    /// published: a start-up IPI for a parked vCPU sets `ATTENTION_START` before that thread has
    /// looked at it, and a bootstrap processor that goes straight to `cli; hlt` after sending it
    /// would otherwise end the machine before the others ever run.
    pub fn all_dead(&self) -> bool {
        self.links.iter().all(|link| {
            link.halted.load(Ordering::SeqCst)
                && !link.wakeable.load(Ordering::SeqCst)
                && link.attention.load(Ordering::SeqCst)
                    & (ATTENTION_NMI | ATTENTION_START | ATTENTION_DOORBELL)
                    == 0
        })
    }

    pub fn all_finished(&self) -> bool {
        self.finished.load(Ordering::SeqCst) == self.links.len()
    }

    fn leave_running(&self) {
        self.running.fetch_sub(1, Ordering::SeqCst);
    }

    /// Becomes running again, waiting first for any exclusive section in progress to end. The
    /// increment comes before the check so the requester, which sets its flag and then reads the
    /// count, cannot miss both.
    fn enter_running(&self) {
        loop {
            self.running.fetch_add(1, Ordering::SeqCst);
            if !self.exclusive_requested.load(Ordering::SeqCst) {
                return;
            }
            self.running.fetch_sub(1, Ordering::SeqCst);
            let mut spins = 0u32;
            while self.exclusive_requested.load(Ordering::SeqCst) {
                self.spin_or_yield(&mut spins);
            }
        }
    }

    fn wait_while_exclusive(&self) {
        let mut spins = 0u32;
        while self.exclusive_requested.load(Ordering::SeqCst) {
            self.spin_or_yield(&mut spins);
        }
    }

    fn spin_or_yield(&self, spins: &mut u32) {
        if *spins >= SPINS_BEFORE_SLEEP && self.debugger_stop.load(Ordering::Relaxed) {
            Waker::wait(MAX_SLEEP);
            return;
        }
        spin_or_yield(spins);
    }
}

fn spin_or_yield(spins: &mut u32) {
    *spins = spins.saturating_add(1);
    if *spins < SPINS_BEFORE_YIELD {
        core::hint::spin_loop();
    } else {
        crate::sync::yield_now();
    }
}

/// A vCPU's view of the shared machinery.
pub(crate) struct ThreadRuntime {
    pub links: Arc<VcpuLinks>,
    /// This vCPU's `attention` word, for the check every block boundary makes.
    attention: *const AtomicU32,
}

// `attention` points into `links`, which the runtime keeps alive.
unsafe impl Send for ThreadRuntime {}

impl Cpu {
    pub(crate) fn attach_threads(&mut self, links: Arc<VcpuLinks>) {
        let attention = &links.links[self.cpu_index as usize].attention as *const AtomicU32;
        self.threads = Some(ThreadRuntime { links, attention });
        self.ordered_memory = true;
        if let Some(jit) = &mut self.jit {
            jit.set_ordered_memory(true);
        }
    }

    fn links(&self) -> Arc<VcpuLinks> {
        self.threads
            .as_ref()
            .expect("a threaded vCPU")
            .links
            .clone()
    }

    /// The `ATTENTION_*` bits set for this vCPU right now.
    pub(super) fn attention(&self) -> u32 {
        match &self.threads {
            Some(runtime) => unsafe { (*runtime.attention).load(Ordering::SeqCst) },
            None => 0,
        }
    }

    /// Per-vCPU caches a thread owns: the JIT and the decode cache the scheduler would
    /// otherwise lend it.
    pub(crate) fn give_private_caches(&mut self, jit: Option<Box<crate::jit::Jit>>) {
        self.jit = jit;
        if let Some(jit) = &mut self.jit {
            jit.set_ordered_memory(true);
        }
        if self.decode_cache.is_empty() {
            self.decode_cache = vec![
                DecodeCacheEntry {
                    gpa: 0,
                    generation: 0,
                    insn: Insn::default(),
                };
                DECODE_CACHE_ENTRIES
            ];
        }
    }

    /// The vCPU thread's body: runs until the machine ends, then reports.
    pub(crate) fn run_thread(&mut self) -> ExitReason {
        let links = self.links();
        let link = &links.links[self.cpu_index as usize];
        link.waker.register_current();
        link.cpu.store(self as *mut Cpu, Ordering::SeqCst);
        // Everyone is counted as running from the start, so an exclusive request waits for the
        // threads that have not got here yet; being here means being a parked-or-running vCPU.
        if let Some(debugger) = self.debugger.clone() {
            // Breakpoints set before this thread published its `Cpu` did not reach it.
            self.attach_debugger(Some(debugger));
        }
        let reason = loop {
            match self.run_slice() {
                Slice::Exit(reason) => break reason,
                Slice::Debug(event) => {
                    let debugger = self.debugger.clone().expect("a debugger stop");
                    let stopped = self.with_exclusive(|cpu| {
                        let links = cpu.links();
                        links.debugger_stop.store(true, Ordering::SeqCst);
                        let reason = debugger.serve(&mut super::gdb::ThreadVcpus(cpu), event);
                        links.debugger_stop.store(false, Ordering::SeqCst);
                        reason
                    });
                    if let Some(reason) = stopped {
                        break reason;
                    }
                }
                Slice::Yield | Slice::Halted => {
                    break ExitReason::Internal("a threaded vCPU asked for a scheduler".into());
                }
            }
        };
        // A hypervisor may tie a vCPU to its thread, which ends here.
        #[cfg(host_mmu)]
        self.release_host_mmu();
        link.cpu.store(core::ptr::null_mut(), Ordering::SeqCst);
        links.leave_running();
        links.request_exit(reason.clone());
        reason
    }

    /// The per-block-boundary work of a threaded vCPU: the machine ending, an exclusive section
    /// to park for, stale translations to drop. `Some` ends this vCPU's run.
    pub(super) fn thread_attention(&mut self) -> Option<ExitReason> {
        let dma_in_flight = self
            .threads
            .as_ref()
            .expect("a threaded vCPU")
            .links
            .dma_in_flight
            .load(Ordering::SeqCst)
            != 0;
        // Read the marker first: if the writer just finished, its invalidation attention was
        // published before it cleared the marker. The reverse order can miss both.
        let mut attention = self.attention();
        if attention & !ATTENTION_DEVICE_MASK == 0 && !dma_in_flight {
            return None;
        }
        let links = self.links();
        // Cleared before `svm_before_step` reads the backing page: a later interrupt rings again.
        if attention & ATTENTION_DOORBELL != 0 {
            self.clear_attention(ATTENTION_DOORBELL);
        }
        // Cleared before the count is read: a replacer that comes later sets it again.
        let mut code_is_replaced = attention & ATTENTION_REPLACE_CODE != 0;
        if code_is_replaced {
            self.clear_attention(ATTENTION_REPLACE_CODE);
        }
        // Device DMA can publish a completion before the device thread releases its lock and
        // invalidates code pages. Still honor exclusive requests while waiting: their owner
        // cannot finish until every running vCPU parks.
        loop {
            if attention & ATTENTION_EXIT != 0 {
                return Some(links.exit_reason());
            }
            if attention & ATTENTION_EXCLUSIVE != 0 {
                self.park_for_exclusive(&links);
            }
            code_is_replaced = code_is_replaced && links.code_replacers.load(Ordering::SeqCst) != 0;
            let dma_in_flight = links.dma_in_flight.load(Ordering::SeqCst) != 0;
            if !dma_in_flight && !code_is_replaced {
                break;
            }
            #[cfg(test)]
            if dma_in_flight {
                links.dma_wait_observed.store(true, Ordering::SeqCst);
            }
            crate::sync::yield_now();
            attention = self.attention();
        }
        attention = self.attention();
        if attention & ATTENTION_INVALIDATE != 0 {
            self.drain_invalidations(&links);
        }
        None
    }

    fn clear_attention(&self, bits: u32) {
        if let Some(runtime) = &self.threads {
            unsafe { (*runtime.attention).fetch_and(!bits, Ordering::SeqCst) };
        }
    }

    fn park_for_exclusive(&mut self, links: &VcpuLinks) {
        // Cleared before parking: a request that arrives after this sets it again.
        self.clear_attention(ATTENTION_EXCLUSIVE);
        // Counted before this vCPU stops counting as running, and until it runs again, so that no
        // owner of the section can miss it.
        let in_generated_code = self.in_generated_code as usize;
        links
            .parked_in_generated_code
            .fetch_add(in_generated_code, Ordering::SeqCst);
        links.leave_running();
        links.wait_while_exclusive();
        links.enter_running();
        links
            .parked_in_generated_code
            .fetch_sub(in_generated_code, Ordering::SeqCst);
    }

    /// Catches this vCPU up with the code other vCPUs and devices wrote since it last looked: its
    /// decode cache goes. The JIT needs nothing here: the cache is shared, so the writer dropped
    /// the blocks of the page for every vCPU at once (`Jit::invalidate_page`), and the
    /// jump-cache entries that named them fail the validity check.
    fn drain_invalidations(&mut self, links: &VcpuLinks) {
        self.clear_attention(ATTENTION_INVALIDATE);
        self.invalidation_seen = links.invalidations.lock().unwrap().next_sequence();
        self.decode_cache_generation = self.decode_cache_generation.wrapping_add(1);
    }

    /// `with_exclusive` for what replaces generated code: also waits until none of the others is
    /// in a block. One that wants the exclusive section itself, for a split lock say, parks inside
    /// the helper that asked, and returns into its block and that block's instructions.
    #[cfg(all(feature = "jit", not(target_arch = "wasm32")))]
    pub(crate) fn with_generated_code_unused(&mut self, mut f: impl FnMut()) {
        debug_assert!(!self.in_exclusive && !self.in_generated_code);
        let mut counted = false;
        loop {
            let done = self.with_exclusive(|cpu| {
                let Some(runtime) = &cpu.threads else {
                    f();
                    return true;
                };
                let links = runtime.links.clone();
                let unused = links.parked_in_generated_code.load(Ordering::SeqCst) == 0;
                if unused {
                    f();
                } else {
                    if !counted {
                        links.code_replacers.fetch_add(1, Ordering::SeqCst);
                        counted = true;
                    }
                    let own_index = cpu.cpu_index as usize;
                    for (index, link) in links.links.iter().enumerate() {
                        if index != own_index {
                            link.attention
                                .fetch_or(ATTENTION_REPLACE_CODE, Ordering::SeqCst);
                        }
                    }
                    cpu.for_each_other_cpu(|other| other.block_exit_requested = true);
                }
                unused
            });
            if done {
                break;
            }
            // Let them have the section first: taking it again at once would park them again.
            let links = self.links();
            let mut spins = 0u32;
            while links.parked_in_generated_code.load(Ordering::SeqCst) != 0 {
                if links.exclusive_requested.load(Ordering::SeqCst) {
                    self.park_for_exclusive(&links);
                }
                links.spin_or_yield(&mut spins);
            }
        }
        if counted {
            self.links().code_replacers.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Runs `f` with every other vCPU stopped: parked at a block boundary, waiting in a helper for
    /// an exclusive section of its own, or halted. For what cannot be done to memory another vCPU
    /// may be using, or to another vCPU's state: flagging a page as code (which revokes write tags
    /// in every TLB), a locked access no host atomic covers. Never call it with the device lock held: the others could be waiting for it.
    pub(crate) fn with_exclusive<R>(&mut self, f: impl FnOnce(&mut Cpu) -> R) -> R {
        let Some(runtime) = &self.threads else {
            return f(self);
        };
        if self.in_exclusive {
            // Already the only vCPU running: asking again would wait for ourselves.
            return f(self);
        }
        let links = runtime.links.clone();
        // One exclusive section at a time. While waiting for the owner, stay parkable: the owner
        // is waiting for us.
        let mut spins = 0u32;
        while links
            .exclusive_owner
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            if links.exclusive_requested.load(Ordering::SeqCst) {
                self.park_for_exclusive(&links);
            }
            links.spin_or_yield(&mut spins);
        }
        links.exclusive_requested.store(true, Ordering::SeqCst);
        links.leave_running();
        for (index, link) in links.links.iter().enumerate() {
            if index != self.cpu_index as usize {
                link.attention
                    .fetch_or(ATTENTION_EXCLUSIVE, Ordering::SeqCst);
            }
        }
        let mut spins = 0u32;
        while links.running.load(Ordering::SeqCst) != 0 {
            spin_or_yield(&mut spins);
        }
        self.in_exclusive = true;
        let result = f(self);
        self.in_exclusive = false;
        links.exclusive_requested.store(false, Ordering::SeqCst);
        links.enter_running();
        links.exclusive_owner.store(false, Ordering::Release);
        result
    }

    /// vCPU `index`'s `Cpu`, if its thread has published it. Only valid inside `with_exclusive`,
    /// and only `index != self.cpu_index`.
    pub(super) fn other_cpu(&mut self, index: usize) -> Option<&mut Cpu> {
        let links = self.links();
        let link = links.links.get(index)?;
        // The exclusive section stops that thread (parked, halted, or held by the debugger) for
        // as long as `self` is borrowed.
        unsafe { link.cpu.load(Ordering::SeqCst).as_mut() }
    }

    /// A vCPU the debugger holds while the others run (`gdb.rs`): out of the running count, so
    /// exclusive sections (the next debugger stop among them) need not wait for it, until the
    /// next resume releases it or the machine ends.
    pub(super) fn wait_while_held(&mut self) -> BeforeStep {
        let links = self.links();
        let debugger = self.debugger.clone().expect("held by a debugger");
        let index = self.cpu_index as usize;
        links.leave_running();
        let exit = loop {
            if self.stop.load(Ordering::Relaxed) {
                break Some(ExitReason::Stopped);
            }
            if links.exiting() {
                break Some(links.exit_reason());
            }
            // A pause is answered by any vCPU that sees it, a held one too: the others may all be
            // halted for good, or waiting for a start-up IPI that never comes.
            if !debugger.is_held(index) || debugger.pause_pending() {
                break None;
            }
            Waker::wait(MAX_SLEEP);
        };
        links.enter_running();
        match exit {
            Some(reason) => BeforeStep::Exit(reason),
            None => BeforeStep::Idled,
        }
    }

    /// Every vCPU's `Cpu` but this one. Only valid inside `with_exclusive`.
    pub(super) fn for_each_other_cpu(&mut self, mut f: impl FnMut(&mut Cpu)) {
        let links = self.links();
        for (index, link) in links.links.iter().enumerate() {
            if index == self.cpu_index as usize {
                continue;
            }
            if let Some(other) = unsafe { link.cpu.load(Ordering::SeqCst).as_mut() } {
                f(other);
            }
        }
    }

    /// Flags `page` as holding translated code on behalf of all vCPUs. The flag is set first,
    /// then the write tags go, and the caller reads the guest bytes only afterwards: a store that
    /// ran before the revocation is visible to that read, and one that runs after it takes the
    /// slow path, sees the flag and invalidates.
    pub(super) fn flag_code_page_for_all(&mut self, page: usize) {
        if self.page_has_code.get(page) != 0 {
            return;
        }
        self.page_has_code.set(page, 1);
        fence(Ordering::SeqCst);
        self.revoke_write_tags_for(page);
        self.for_each_other_cpu(|other| other.revoke_write_tags_for(page));
    }

    /// What `mfence`, a locked instruction and a serializing one do to the accesses around them: a
    /// store before it is visible before a load after it is made. The accesses themselves do not
    /// give that: scalar loads in generated code are `ldapr`, vector and misaligned accesses are
    /// plain ones next to a fence that orders less (`cpu/atomic.rs`), so without this
    /// `smp_litmus` sees loads overtake the stores.
    #[inline]
    pub(crate) fn full_barrier(&self) {
        if self.ordered_memory {
            fence(Ordering::SeqCst);
        }
    }

    /// A serializing instruction (SDM vol. 3, 9.3: `cpuid`, `iretq`, a move to a control register
    /// but CR8, `wrmsr`, `invlpg`, `lldt`, `wbinvd` and so on) on a threaded vCPU. Its earlier
    /// stores are visible before anything after it (`full_barrier`), and code another vCPU just
    /// wrote must be what runs next (SDM vol. 3, 8.1.3, cross-modifying code). Instructions already
    /// translated are only dropped at a block boundary, so ask the running block to end there.
    pub(super) fn serialize(&mut self) {
        self.full_barrier();
        let dma_in_flight = self
            .threads
            .as_ref()
            .is_some_and(|runtime| runtime.links.dma_in_flight.load(Ordering::SeqCst) != 0);
        if dma_in_flight || self.attention() & ATTENTION_INVALIDATE != 0 {
            self.block_exit_requested = true;
        }
    }

    /// Lowers the barrier that a `GuestMem` built with `with_code_write_barrier` raised, once
    /// the pages it listed have gone through `code_written`. Only for a non-empty
    /// `code_pages_written`: an empty one never raised it.
    pub(super) fn lower_code_write_barrier(&self) {
        if let Some(runtime) = &self.threads {
            runtime.links.dma_in_flight.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// The AVIC doorbell of the vCPU with host APIC id `apic_id`, after the interrupt is in the
    /// backing page. Without threads there is nothing to tell: `Smp::runnable` looks at the page.
    pub(super) fn ring_avic_doorbell(&self, apic_id: u64) {
        let Some(runtime) = &self.threads else {
            return;
        };
        if let Some(link) = runtime.links.links.get(apic_id as usize) {
            link.attention
                .fetch_or(ATTENTION_DOORBELL, Ordering::SeqCst);
            link.waker.wake();
        }
    }

    /// Whether a halted vCPU has something to wake it, from the device bits and local state.
    pub(super) fn wake_condition(&mut self, attention: u32) -> bool {
        // An exclusive section or stale translations do not wake a halted vCPU: it is not
        // running, and it deals with both before it executes anything (`thread_attention`).
        if attention & ATTENTION_EXIT != 0 {
            return true;
        }
        if attention & ATTENTION_DOORBELL != 0 {
            if self.avic_page_open_to_interrupts().is_some() {
                return true;
            }
            // Lost on a vCPU that takes no virtual interrupts; kept, it would count as a wake-up
            // to come (`all_dead`).
            self.clear_attention(ATTENTION_DOORBELL);
        }
        // An INIT held while GIF is clear does not wake the vCPU: it would only halt again.
        if attention & ATTENTION_START != 0 && (self.svm.gif || self.wait_for_sipi) {
            return true;
        }
        if self.wait_for_sipi {
            return false;
        }
        if attention & ATTENTION_NMI != 0 {
            return true;
        }
        if attention & ATTENTION_IRQ != 0 && self.physical_interrupts_enabled() && self.svm.gif {
            return true;
        }
        self.mwait_watch.is_some_and(|(line, contents)| {
            let line = line as usize;
            self.ram
                .get(line..line + MONITOR_WATCH_BYTES)
                .is_some_and(|now| now != contents)
        })
    }

    /// A halted threaded vCPU: sleeps until an interrupt, an NMI, a start-up IPI, a store to the
    /// line `mwait` watches, or the machine ending. Returns `Some` only for the last.
    pub(super) fn wait_for_wake(&mut self) -> Option<ExitReason> {
        let links = self.links();
        let link = &links.links[self.cpu_index as usize];
        link.wakeable.store(
            !self.wait_for_sipi && self.physical_interrupts_enabled() && self.svm.gif,
            Ordering::SeqCst,
        );
        link.halted.store(true, Ordering::SeqCst);
        links.leave_running();
        let debugger = self.debugger.clone();
        let mut debugger_pause = false;
        // No polling under a debugger: a stop can last minutes and is polled for anyway.
        #[cfg(not(freestanding))]
        let halt_began = std::time::Instant::now();
        #[cfg(not(freestanding))]
        let poll_window_ns = if debugger.is_none() {
            link.halt_poll_ns.load(Ordering::Relaxed)
        } else {
            0
        };
        let exit = loop {
            if self.stop.load(Ordering::Relaxed) {
                break Some(ExitReason::Stopped);
            }
            if let Some(debugger) = &debugger {
                // The debugger may be writing this `Cpu` while the machine is stopped: read
                // nothing of it until the stop ends.
                if debugger.is_stopped() {
                    Waker::wait(MAX_SLEEP);
                    continue;
                }
                // A pause for the debugger: `before_step` stops (or finds another vCPU did).
                if debugger.pause_pending() && !self.wait_for_sipi {
                    debugger_pause = true;
                    break None;
                }
            }
            let timer_deadline = self.fire_own_timer();
            let attention = link.attention.load(Ordering::SeqCst);
            if self.wake_condition(attention) {
                break None;
            }
            #[cfg(not(freestanding))]
            if poll_window_ns != 0 && halt_began.elapsed().as_nanos() < poll_window_ns as u128 {
                core::hint::spin_loop();
                continue;
            }
            // Everything that can end the wait comes with a wake-up, except a store to the line
            // `mwait` watches, which has to be polled for.
            // Nothing wakes a halted vCPU for a debugger pause: poll for it.
            let sleep = if self.mwait_watch.is_some()
                || debugger.as_ref().is_some_and(|d| d.wants_polling())
            {
                MAX_SLEEP
            } else {
                HALTED_SLEEP
            };
            // Up to this vCPU's own timer, which the next pass fires. macOS wakes a timed park
            // late by about a quarter of the timeout (timer leeway: 1 ms parks take 1.25 ms on an
            // M-series Mac), so park for part of the time left and spin the last stretch.
            let until_timer = timer_deadline.map(|at| at.saturating_sub(self.now_ns()));
            match until_timer {
                Some(until) if until < TIMER_SPIN_NS => core::hint::spin_loop(),
                Some(until) => {
                    // The deadline is the guest's raw value: widen so it cannot overflow.
                    let park = u128::from(until) * u128::from(TIMER_PARK_PART.0)
                        / u128::from(TIMER_PARK_PART.1);
                    let park = Duration::from_nanos(u64::try_from(park).unwrap_or(u64::MAX));
                    Waker::wait(park.min(sleep))
                }
                None => Waker::wait(sleep),
            }
        };
        #[cfg(not(freestanding))]
        if debugger.is_none() {
            let halted_ns = u64::try_from(halt_began.elapsed().as_nanos()).unwrap_or(u64::MAX);
            link.halt_poll_ns.store(
                next_halt_poll_ns(poll_window_ns, halted_ns),
                Ordering::Relaxed,
            );
        }
        links.enter_running();
        link.halted.store(false, Ordering::SeqCst);
        if exit.is_none() && !debugger_pause && self.mwait_watch.take().is_some() {
            self.halted = false;
        }
        exit
    }

    /// Fires this vCPU's local APIC timer if it is due, and returns when it is due next (`None`:
    /// not armed, or not on threads). On threads each vCPU fires its own timer, from the run loop
    /// (`service_events`, every `EVENT_INTERVAL` instructions) and while halted (`wait_for_wake`
    /// sleeps until the deadline), so a timer interrupt costs no wake-up of the device thread and
    /// no second one of the vCPU (CH-43 of `docs/plans/38-qemu-fork-lessons.md`). The device
    /// thread's tick still fires every timer it finds due, which covers a vCPU that is parked
    /// for an exclusive section or busy in a long helper; whichever comes first fires it, under
    /// the device lock, and the other finds it no longer due.
    pub(super) fn fire_own_timer(&mut self) -> Option<u64> {
        let index = self.cpu_index as usize;
        let deadline = self.threads.as_ref()?.links.timer_deadline(index)?;
        let now = self.now_ns();
        if now < deadline {
            return Some(deadline);
        }
        // Releasing the lock publishes the interrupt (this vCPU's IRQ bit) and the next deadline.
        self.dev.lock().tick_lapic_timer(index, now);
        self.threads.as_ref()?.links.timer_deadline(index)
    }

    /// Acts on INIT and start-up IPIs other vCPUs sent this one (time-sharing runs it when the
    /// scheduler enters the vCPU, threads when the device bit says so).
    ///
    /// INIT is held pending while GIF is clear, and a guest that intercepts it exits instead
    /// (which clears GIF), so the hypervisor sees the exit before the reset (APM 15.17). With
    /// VM_CR.R_INIT it is #SX instead of a reset (APM 15.29), which a guest may intercept like
    /// any exception. `Some` only when that #SX ends the run (a triple fault).
    pub(super) fn apply_start_signals(&mut self) -> Option<ExitReason> {
        let index = self.cpu_index as usize;
        if self.svm_init_exit() {
            return None;
        }
        let hold_init = !self.svm.gif;
        let redirect_init = self.svm.vm_cr & super::svm::VM_CR_R_INIT != 0;
        let (init, startup) = {
            let mut devices = self.dev.lock();
            let lapic = devices.lapic_of(index);
            if !lapic.start_signal_pending() {
                return None;
            }
            let init = !hold_init && lapic.take_init();
            let startup = lapic.take_startup();
            if init && !redirect_init {
                lapic.init_reset();
            }
            (init, startup)
        };
        if init && redirect_init {
            self.halted = false;
            let redirected = Exception::fault(
                super::svm::VECTOR_SECURITY_EXCEPTION,
                Some(super::svm::SX_INIT_REDIRECTED),
            );
            if let Some(reason) = self.after_step(Err(redirected)) {
                return Some(reason);
            }
        } else if init {
            self.init();
        }
        // A start-up IPI to a vCPU that is already running is ignored (SDM 10.4.7.3).
        if let Some(vector) = startup
            && self.wait_for_sipi
        {
            self.start_at(vector);
        }
        None
    }

    /// `pause` on a threaded vCPU: tell the host core it is spinning, and offer the slice now and
    /// then, because the vCPU it waits for may be a thread that is not running at all when there
    /// are more vCPUs than host cores.
    pub(super) fn pause_threaded(&mut self) {
        const PAUSES_PER_YIELD: u32 = 128;
        self.pause_count = self.pause_count.wrapping_add(1);
        if self.pause_count.is_multiple_of(PAUSES_PER_YIELD) {
            crate::sync::yield_now();
        } else {
            core::hint::spin_loop();
        }
    }
}

/// How the machine starts a thread. The default (hosted) is `std::thread`; a freestanding embedder
/// supplies its own with `MachineConfig::thread_spawner`.
pub(crate) type ThreadSpawner = Arc<dyn Fn(Box<dyn FnOnce() + Send + 'static>) + Send + Sync>;

#[cfg(not(freestanding))]
pub(crate) fn std_thread_spawner() -> ThreadSpawner {
    Arc::new(|body| {
        std::thread::spawn(body);
    })
}

/// Seeds `rdrand` differently per vCPU: with one seed they would all produce the same stream.
fn vcpu_seed(seed: u64, index: u64) -> u64 {
    const GOLDEN_RATIO: u64 = 0x9e37_79b9_7f4a_7c15;
    seed ^ index.wrapping_mul(GOLDEN_RATIO)
}

/// Marks a vCPU thread finished when it ends, including by a panic (which would otherwise leave
/// the machine waiting for it forever).
struct ThreadGuard {
    links: Arc<VcpuLinks>,
    index: usize,
    done: bool,
}

impl Drop for ThreadGuard {
    fn drop(&mut self) {
        if !self.done {
            let link = &self.links.links[self.index];
            link.cpu.store(core::ptr::null_mut(), Ordering::SeqCst);
            // A vCPU that panicked inside an exclusive section would leave every other vCPU
            // parked for good.
            self.links
                .exclusive_requested
                .store(false, Ordering::SeqCst);
            self.links.exclusive_owner.store(false, Ordering::SeqCst);
            self.links.leave_running();
            self.links.request_exit(ExitReason::Internal(format!(
                "vCPU {} panicked",
                self.index
            )));
            self.links.finished.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// A device (DMA) wrote `page`, which held translated code: the blocks go for every vCPU, the
/// flag is cleared, and the vCPUs are told to drop their decode caches. A vCPU's own write does
/// the same from `Cpu::code_written`; this is the device thread's, which no exclusive section
/// waits for, so it has to go through the cache's lock like any other writer.
fn invalidate_for_device_write(
    links: &VcpuLinks,
    jit: Option<&crate::jit::Jit>,
    flags: &CodePages,
    page: usize,
) {
    match jit {
        Some(jit) => jit.invalidate_page(page as u64, flags),
        None => flags.set(page, 0),
    }
    links.publish_invalidation(None, page);
}

/// Runs the machine with one thread per vCPU and returns why it ended, with every vCPU in index
/// order (the bootstrap processor first; empty when every thread panicked) and a line per vCPU.
///
/// The calling thread becomes the device thread: it ticks the devices until every vCPU thread has
/// finished. `make_jit` builds a handle on the shared code cache for each secondary vCPU and for
/// the device thread.
pub(crate) fn run_threaded(
    mut cpus: Vec<Cpu>,
    spawner: &ThreadSpawner,
    make_jit: &dyn Fn() -> Option<Box<crate::jit::Jit>>,
) -> (ExitReason, Vec<Cpu>, String) {
    let count = cpus.len();
    let links = VcpuLinks::new(count);
    let device_handle = cpus[0].dev.for_cpu(0);
    let stop = cpus[0].stop.clone();
    let poll = cpus[0].poll.take();
    let mut ram = cpus[0].ram.clone();
    let flags = cpus[0].page_has_code.clone();
    let wall = cpus[0].wall_clock.clone();
    let debugger = cpus[0].debugger.clone();
    device_handle.lock().attach_links(links.clone());
    device_handle.set_locking(true);
    let base_seed = cpus[0].rng_state;
    for (index, cpu) in cpus.iter_mut().enumerate() {
        cpu.rng_state = vcpu_seed(base_seed, index as u64);
        cpu.attach_threads(links.clone());
        if index > 0 {
            cpu.give_private_caches(make_jit());
        }
    }
    // Publish what the device model already has pending (the PIC may be asserting a line).
    drop(device_handle.lock());
    let results: Arc<Mutex<Vec<Option<Box<Cpu>>>>> =
        Arc::new(Mutex::new((0..count).map(|_| None).collect()));
    for (index, cpu) in cpus.drain(..).enumerate() {
        let links = links.clone();
        let results = results.clone();
        let mut cpu = Box::new(cpu);
        spawner(Box::new(move || {
            let mut guard = ThreadGuard {
                links: links.clone(),
                index,
                done: false,
            };
            cpu.run_thread();
            guard.done = true;
            results.lock().unwrap()[index] = Some(cpu);
            links.finished.fetch_add(1, Ordering::SeqCst);
        }));
    }
    links.device_waker.register_current();
    // The device thread is not a vCPU, so nothing else drops the blocks of a page a device wrote.
    let device_jit = make_jit();
    while !links.all_finished() {
        if stop.load(Ordering::Relaxed) {
            links.request_exit(ExitReason::Stopped);
        }
        if let Some(poll) = &poll {
            poll(false);
        }
        // While the debugger has the machine stopped, devices and guest time stand still: no
        // tick and no clock read, so the clock cuts the whole stop out (`MAX_HOST_GAP_NS`)
        // instead of firing every timer that came due during it.
        if debugger
            .as_ref()
            .is_some_and(|debugger| debugger.is_stopped())
        {
            Waker::wait(MAX_SLEEP);
            continue;
        }
        let now = wall.as_ref().map_or(0, WallClock::elapsed_ns);
        // A device can write code and then publish a used-ring entry in this tick. The barrier
        // stays up until the JIT and decode invalidations are visible, even though the device
        // lock is released before the JIT cache lock is taken.
        let written_code_pages = {
            let mut mem = GuestMem::for_pages(&mut ram, &flags)
                .with_code_write_barrier(Some(&links.dma_in_flight));
            links.tick_before_sleep(&device_handle, now, &mut mem);
            mem.code_pages_written
        };
        links.finish_device_writes(written_code_pages, device_jit.as_deref(), &flags);
        let (reset, shutdown, deadline) = {
            let devices = device_handle.lock();
            (
                devices.reset_requested,
                devices.shutdown_requested(),
                devices.next_device_deadline(now),
            )
        };
        if reset {
            links.request_exit(ExitReason::Reset);
        } else if shutdown || links.all_dead() {
            links.request_exit(ExitReason::Shutdown);
        }
        let sleep = device_sleep(
            deadline.map(|at| Duration::from_nanos(at.saturating_sub(now))),
            poll.is_some() || debugger.is_some(),
        );
        if !links.exiting() {
            // A freestanding host cannot sleep a thread, but its poll hook can wait for it (the
            // same hook the single-threaded idle loop uses); without one, spin politely.
            #[cfg(freestanding)]
            match &poll {
                Some(poll) => poll(true),
                None => Waker::wait(sleep),
            }
            #[cfg(not(freestanding))]
            Waker::wait(sleep);
        }
        links.device_sleeping.store(false, Ordering::SeqCst);
    }
    let reason = links.exit_reason();
    // Disk requests still on a worker finish now, completions and all: the guest may be suspended
    // here and has to find them when it runs again.
    device_handle.lock().settle_disks();
    let now = wall.as_ref().map_or(0, WallClock::elapsed_ns);
    let written_code_pages = {
        let mut mem = GuestMem::for_pages(&mut ram, &flags)
            .with_code_write_barrier(Some(&links.dma_in_flight));
        device_handle.lock().tick(now, &mut mem);
        mem.code_pages_written
    };
    links.finish_device_writes(written_code_pages, device_jit.as_deref(), &flags);
    device_handle.lock().detach_links();
    let mut results = results.lock().unwrap();
    let mut finished: Vec<Cpu> = results.drain(..).flatten().map(|cpu| *cpu).collect();
    // Back where it came from: a checkpoint runs the vCPUs again (`Vcpu::run_vcpus`).
    if let Some(first) = finished.iter_mut().find(|cpu| cpu.cpu_index == 0) {
        first.poll = poll;
    }
    let summary = finished
        .iter()
        .map(|cpu| {
            format!(
                "cpu{}: rip={:016x} cpl={} halted={} wait_for_sipi={} if={}\n",
                cpu.cpu_index,
                cpu.rip,
                cpu.cpl,
                cpu.halted,
                cpu.wait_for_sipi,
                cpu.eflags & flags::IF != 0
            )
        })
        .collect();
    (reason, finished, summary)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_halt_poll_window_grows_on_short_halts_and_clears_on_long_ones() {
        use super::{HALT_POLL_MAX_NS, HALT_POLL_START_NS, next_halt_poll_ns};
        // A short halt with no window starts one; more short halts double it up to the cap.
        assert_eq!(next_halt_poll_ns(0, 3_000), HALT_POLL_START_NS);
        assert_eq!(
            next_halt_poll_ns(HALT_POLL_START_NS, 15_000),
            2 * HALT_POLL_START_NS
        );
        assert_eq!(next_halt_poll_ns(40_000, 45_000), HALT_POLL_MAX_NS);
        // Caught by the poll: kept.
        assert_eq!(next_halt_poll_ns(20_000, 5_000), 20_000);
        // An idle halt: no more spinning.
        assert_eq!(next_halt_poll_ns(HALT_POLL_MAX_NS, 1_000_000), 0);
        assert_eq!(next_halt_poll_ns(0, 1_000_000), 0);
    }

    use super::*;

    /// A vCPU on threads whose clock the test moves, with its x2APIC timer one-shot at
    /// `TIMER_VECTOR`, due `TIMER_TICKS` bus clocks after time 0.
    fn threaded_vcpu_with_a_timer() -> (crate::testkit::Harness, Arc<VcpuLinks>, Arc<AtomicU64>) {
        const MSR_APIC_BASE: u32 = 0x1b;
        const APIC_BASE_ENABLED_X2APIC: u64 = 0xfee0_0000 | 1 << 11 | 1 << 10;
        const MSR_SVR: u32 = 0x80f;
        const SVR_ENABLED: u64 = 0x1ff;
        const MSR_LVT_TIMER: u32 = 0x832;
        const MSR_TIMER_DIVIDE: u32 = 0x83e;
        const DIVIDE_BY_ONE: u64 = 0b1011;
        const MSR_TIMER_INITIAL: u32 = 0x838;
        let mut harness = crate::testkit::Harness::new(&[0xf4]);
        let now = Arc::new(AtomicU64::new(0));
        let clock = now.clone();
        harness.cpu.wall_clock = Some(WallClock::new(Arc::new(move || {
            clock.load(Ordering::SeqCst)
        })));
        let links = VcpuLinks::new(1);
        harness.cpu.dev.lock().attach_links(links.clone());
        harness.cpu.dev.set_locking(true);
        harness.cpu.attach_threads(links.clone());
        for (msr, value) in [
            (MSR_APIC_BASE, APIC_BASE_ENABLED_X2APIC),
            (MSR_SVR, SVR_ENABLED),
            (MSR_LVT_TIMER, TIMER_VECTOR as u64),
            (MSR_TIMER_DIVIDE, DIVIDE_BY_ONE),
            (MSR_TIMER_INITIAL, TIMER_TICKS),
        ] {
            harness.cpu.wrmsr(msr, value).unwrap();
        }
        (harness, links, now)
    }
    const TIMER_VECTOR: u8 = 0x40;
    const TIMER_TICKS: u64 = 1000;
    /// `apic.rs`'s bus clock: 100 MHz.
    const TIMER_DUE_NS: u64 = TIMER_TICKS * 10;

    #[test]
    fn a_threaded_vcpu_fires_its_own_lapic_timer_once_it_is_due() {
        let (mut harness, links, now) = threaded_vcpu_with_a_timer();
        // Published by the release of the device lock after the write that armed it.
        assert_eq!(links.timer_deadline(0), Some(TIMER_DUE_NS));
        assert_eq!(harness.cpu.fire_own_timer(), Some(TIMER_DUE_NS));
        assert_eq!(harness.cpu.attention() & ATTENTION_IRQ, 0);
        now.store(TIMER_DUE_NS, Ordering::SeqCst);
        assert_eq!(
            harness.cpu.fire_own_timer(),
            None,
            "one-shot: nothing more armed"
        );
        assert_eq!(links.timer_deadline(0), None);
        assert_ne!(
            harness.cpu.attention() & ATTENTION_IRQ,
            0,
            "the interrupt is published without a device thread"
        );
        assert_eq!(
            harness.cpu.dev.lock().lapic_of(0).pending_vector(),
            Some(TIMER_VECTOR)
        );
    }

    #[test]
    fn a_halted_vcpu_wakes_for_its_own_lapic_timer_without_a_device_thread() {
        const GIVE_UP: Duration = Duration::from_secs(10);
        let (mut harness, links, now) = threaded_vcpu_with_a_timer();
        harness.cpu.eflags |= flags::IF;
        harness.cpu.halted = true;
        let (woken, wait_for_wake) = std::sync::mpsc::channel::<()>();
        // Nothing else ticks the devices or wakes the vCPU: only its own deadline ends the wait,
        // or, when that is broken, the exit this thread asks for instead of hanging the test.
        let mover = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            now.store(TIMER_DUE_NS, Ordering::SeqCst);
            if wait_for_wake.recv_timeout(GIVE_UP).is_err() {
                links.request_exit(ExitReason::Stopped);
            }
        });
        let exit = harness.cpu.wait_for_wake();
        woken.send(()).unwrap();
        mover.join().unwrap();
        assert!(exit.is_none(), "never woke for its timer");
        assert_ne!(harness.cpu.attention() & ATTENTION_IRQ, 0);
    }

    #[test]
    fn a_halt_with_a_far_future_tsc_deadline_does_not_overflow_the_park_time() {
        const MSR_LVT_TIMER: u32 = 0x832;
        const MSR_TSC_DEADLINE: u32 = 0x6e0;
        const LVT_TSC_DEADLINE: u64 = 2 << 17;
        let (mut harness, links, _now) = threaded_vcpu_with_a_timer();
        harness
            .cpu
            .wrmsr(MSR_LVT_TIMER, TIMER_VECTOR as u64 | LVT_TSC_DEADLINE)
            .unwrap();
        harness
            .cpu
            .wrmsr(MSR_TSC_DEADLINE, 0x7fff_ffff_ffff_fffe)
            .unwrap();
        assert_eq!(links.timer_deadline(0), Some(0x7fff_ffff_ffff_fffe));
        harness.cpu.eflags |= flags::IF;
        harness.cpu.halted = true;
        let stopper = std::thread::spawn({
            let links = links.clone();
            move || {
                std::thread::sleep(Duration::from_millis(50));
                links.request_exit(ExitReason::Stopped);
            }
        });
        let began = std::time::Instant::now();
        // Panics in a build with overflow checks when the park time is computed in a u64.
        harness.cpu.wait_for_wake();
        stopper.join().unwrap();
        assert!(began.elapsed() >= Duration::from_millis(40), "woke early");
    }

    /// The run would get there without the wake-up too, a `HALTED_SLEEP` later, so nothing but
    /// this notices a lost one.
    #[test]
    fn releasing_the_device_lock_wakes_the_halted_vcpu_it_has_an_interrupt_for() {
        const FAR_LONGER_THAN_A_WAKE_UP: Duration = Duration::from_secs(20);
        let (harness, links, now) = threaded_vcpu_with_a_timer();
        let (parked, ready) = std::sync::mpsc::channel();
        let halted = std::thread::spawn({
            let links = links.clone();
            move || {
                links.links[0].waker.register_current();
                parked.send(()).unwrap();
                let began = std::time::Instant::now();
                while links.links[0].attention.load(Ordering::SeqCst) & ATTENTION_IRQ == 0 {
                    Waker::wait(FAR_LONGER_THAN_A_WAKE_UP);
                }
                began.elapsed()
            }
        });
        ready.recv().unwrap();
        // Most likely parked by now; if not, the wake-up has to stick until it is.
        std::thread::sleep(Duration::from_millis(20));
        let due = links.timer_deadline(0).expect("armed");
        now.store(due, Ordering::SeqCst);
        harness.cpu.dev.lock().tick_lapic_timer(0, due);
        assert!(halted.join().unwrap() < FAR_LONGER_THAN_A_WAKE_UP);
    }

    #[test]
    fn the_device_sleep_ends_short_of_a_far_timer_and_looks_often_only_when_it_must() {
        let ms = Duration::from_millis;
        assert_eq!(device_sleep(None, false), DEVICE_SLEEP);
        assert_eq!(device_sleep(None, true), MAX_SLEEP);
        assert_eq!(device_sleep(Some(ms(8)), false), ms(6));
        assert_eq!(device_sleep(Some(ms(8)), true), MAX_SLEEP);
        assert_eq!(device_sleep(Some(ms(1000)), false), DEVICE_SLEEP);
        assert_eq!(device_sleep(Some(Duration::MAX), false), DEVICE_SLEEP);
        for until in [Duration::ZERO, Duration::from_micros(300), ms(1)] {
            assert_eq!(device_sleep(Some(until), false), until);
        }
    }

    #[test]
    fn local_apic_accesses_leave_the_device_thread_asleep_and_port_accesses_wake_it() {
        let (mut harness, links, _now) = threaded_vcpu_with_a_timer();
        const MSR_TIMER_INITIAL: u32 = 0x838;
        const POST_CODE_PORT: u16 = 0x80;
        links.device_sleeping.store(true, Ordering::SeqCst);
        harness
            .cpu
            .wrmsr(MSR_TIMER_INITIAL, TIMER_TICKS * 2)
            .unwrap();
        assert!(links.device_sleeping.load(Ordering::SeqCst));
        harness.cpu.dev.lock().io_out(POST_CODE_PORT, 1, 0, 0);
        assert!(!links.device_sleeping.load(Ordering::SeqCst));
    }

    fn all_halted(links: &VcpuLinks) {
        for link in &links.links {
            link.halted.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn halted_vcpus_that_cannot_wake_are_a_dead_guest() {
        let links = VcpuLinks::new(2);
        all_halted(&links);
        assert!(links.all_dead());
    }

    #[test]
    fn a_pending_startup_ipi_is_not_a_dead_guest_even_before_its_vcpu_notices() {
        let links = VcpuLinks::new(2);
        all_halted(&links);
        assert!(links.publish_device_bits(1, ATTENTION_START));
        assert!(!links.all_dead(), "the parked vCPU is about to start");
    }

    /// A harness CPU whose JIT has translated the block at `CODE_BASE`, and that block's page.
    fn translated_block() -> Option<(crate::testkit::Harness, Box<crate::jit::Jit>, usize)> {
        use crate::testkit::{CODE_BASE, Harness};
        let mut harness = Harness::new(&[0x90, 0xf4]);
        if !harness.enable_jit() {
            return None;
        }
        let mut jit = harness.cpu.jit.take().unwrap();
        jit.translate(&mut harness.cpu, CODE_BASE, CODE_BASE)
            .unwrap();
        let page = (CODE_BASE >> PAGE_SHIFT) as usize;
        assert_eq!(harness.cpu.page_has_code.get(page), 1);
        Some((harness, jit, page))
    }

    #[test]
    fn a_device_write_to_a_code_page_drops_its_blocks_clears_its_flag_and_tells_the_vcpus() {
        let Some((harness, mut jit, page)) = translated_block() else {
            return;
        };
        let links = VcpuLinks::new(2);
        invalidate_for_device_write(&links, Some(&jit), &harness.cpu.page_has_code, page);
        assert_eq!(harness.cpu.page_has_code.get(page), 0);
        assert_eq!(
            jit.lookup(crate::testkit::CODE_BASE, crate::testkit::CODE_BASE),
            None,
            "the block of a page a device wrote stayed valid"
        );
        for link in &links.links {
            assert_ne!(
                link.attention.load(Ordering::SeqCst) & ATTENTION_INVALIDATE,
                0
            );
        }
    }

    #[test]
    fn a_device_write_without_a_jit_still_clears_the_flag() {
        let Some((harness, _jit, page)) = translated_block() else {
            return;
        };
        let links = VcpuLinks::new(1);
        invalidate_for_device_write(&links, None, &harness.cpu.page_has_code, page);
        assert_eq!(harness.cpu.page_has_code.get(page), 0);
    }

    #[test]
    fn overlapping_device_writers_keep_the_barrier_until_both_finish() {
        const CODE_PAGE: usize = 5;
        let mut harness = crate::testkit::Harness::new(&[0xf4]);
        let links = VcpuLinks::new(1);
        harness.cpu.attach_threads(links.clone());
        let flags = harness.cpu.page_has_code.clone();
        flags.set(CODE_PAGE, 1);
        let address = (CODE_PAGE << PAGE_SHIFT) as u64;
        let mut ram = harness.cpu.ram.clone();
        let mut write_code = || {
            let mut mem = GuestMem::new(&mut ram, flags.as_bytes())
                .with_code_write_barrier(Some(&links.dma_in_flight));
            assert!(mem.write_raw(address, &[0x90]));
            assert!(
                mem.write_raw(address + 1, &[0x90]),
                "raised once per writer"
            );
            mem.code_pages_written
        };
        let first = write_code();
        let second = write_code();
        assert_eq!(links.dma_in_flight.load(Ordering::SeqCst), 2);
        links.finish_device_writes(first, None, &flags);
        assert_eq!(links.dma_in_flight.load(Ordering::SeqCst), 1);
        harness.cpu.serialize();
        assert!(harness.cpu.block_exit_requested);
        links.finish_device_writes(second, None, &flags);
        assert_eq!(links.dma_in_flight.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn device_writes_that_miss_code_pages_raise_no_barrier() {
        let mut harness = crate::testkit::Harness::new(&[0xf4]);
        let links = VcpuLinks::new(1);
        harness.cpu.attach_threads(links.clone());
        let flags = harness.cpu.page_has_code.clone();
        let mut ram = harness.cpu.ram.clone();
        let written = {
            let mut mem = GuestMem::new(&mut ram, flags.as_bytes())
                .with_code_write_barrier(Some(&links.dma_in_flight));
            assert!(mem.write_raw(crate::testkit::SCRATCH, &[1, 2, 3, 4]));
            mem.code_pages_written
        };
        assert!(written.is_empty());
        assert_eq!(links.dma_in_flight.load(Ordering::SeqCst), 0);
        links.finish_device_writes(written, None, &flags);
        assert_eq!(links.dma_in_flight.load(Ordering::SeqCst), 0);
        harness.cpu.block_exit_requested = false;
        harness.cpu.serialize();
        assert!(!harness.cpu.block_exit_requested, "no stall without code");
        assert!(harness.cpu.thread_attention().is_none());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn dma_completion_makes_cpuid_exit_before_its_code_invalidation() {
        use crate::testkit::{CODE_BASE, Harness, RAX, SCRATCH, Stop};

        // mov r12d,[SCRATCH]; xor eax,eax; cpuid; mov eax,1; hlt
        let code = [
            0x44, 0x8b, 0x24, 0x25, 0x00, 0x00, 0x40, 0x00, 0x31, 0xc0, 0x0f, 0xa2, 0xb8, 1, 0, 0,
            0, 0xf4,
        ];
        let mut harness = Harness::new(&code);
        if !harness.enable_jit() {
            return;
        }
        let links = VcpuLinks::new(1);
        harness.cpu.attach_threads(links.clone());
        assert_eq!(harness.run(100), Stop::Halted);
        assert_eq!(harness.cpu.gpr[RAX], 1);

        let device_jit = harness.cpu.jit.as_ref().unwrap().sibling();
        let flags = harness.cpu.page_has_code.clone();
        let page = (CODE_BASE >> PAGE_SHIFT) as usize;
        let mut ram = harness.cpu.ram.clone();
        let written = {
            let mut mem = GuestMem::new(&mut ram, flags.as_bytes())
                .with_code_write_barrier(Some(&links.dma_in_flight));
            assert!(mem.write_raw(CODE_BASE + 13, &2u32.to_le_bytes()));
            // The used-ring entry becomes visible before the device lock is released.
            assert!(mem.write_raw(SCRATCH, &2u32.to_le_bytes()));
            mem.code_pages_written
        };
        assert_eq!(written, [page]);
        assert_eq!(harness.cpu.ram[SCRATCH as usize], 2);
        assert_eq!(links.links[0].attention.load(Ordering::SeqCst), 0);
        harness.cpu.block_exit_requested = false;
        harness.cpu.serialize();
        assert!(
            harness.cpu.block_exit_requested,
            "CPUID after a DMA completion must leave the stale block"
        );

        harness.cpu.block_exit_requested = false;
        std::thread::scope(|scope| {
            let worker_links = links.clone();
            let worker = scope.spawn(move || {
                let deadline = std::time::Instant::now() + Duration::from_secs(2);
                while !worker_links.dma_wait_observed.load(Ordering::SeqCst)
                    && std::time::Instant::now() < deadline
                {
                    std::thread::yield_now();
                }
                let waited = worker_links.dma_wait_observed.load(Ordering::SeqCst);
                if waited {
                    // An exclusive owner must still be able to park this vCPU during the wait.
                    worker_links
                        .exclusive_requested
                        .store(true, Ordering::SeqCst);
                    worker_links.links[0]
                        .attention
                        .fetch_or(ATTENTION_EXCLUSIVE, Ordering::SeqCst);
                    while worker_links.running.load(Ordering::SeqCst) != 0
                        && std::time::Instant::now() < deadline
                    {
                        std::thread::yield_now();
                    }
                }
                let parked = waited && worker_links.running.load(Ordering::SeqCst) == 0;
                worker_links
                    .exclusive_requested
                    .store(false, Ordering::SeqCst);
                worker_links.finish_device_writes(written, Some(&device_jit), &flags);
                (waited, parked)
            });
            harness.cpu.halted = false;
            harness.cpu.rip = CODE_BASE;
            assert!(harness.cpu.thread_attention().is_none());
            assert_eq!(harness.run(100), Stop::Halted);
            let (waited, parked) = worker.join().unwrap();
            assert!(waited, "vCPU skipped the in-flight DMA barrier");
            assert!(
                parked,
                "an exclusive request could not park the waiting vCPU"
            );
            assert_eq!(harness.cpu.gpr[12], 2);
            assert_eq!(harness.cpu.gpr[RAX], 2);
        });
    }

    /// The flag is cleared under the cache's lock by whoever invalidates the page. Telling the
    /// vCPUs about it must not clear it again: a translation that flagged the page in between
    /// would lose it.
    #[test]
    fn publishing_an_invalidation_leaves_the_code_flag_alone() {
        let Some((harness, _jit, page)) = translated_block() else {
            return;
        };
        let links = VcpuLinks::new(2);
        links.publish_invalidation(None, page);
        assert_eq!(harness.cpu.page_has_code.get(page), 1);
    }

    #[test]
    fn a_pending_nmi_is_not_a_dead_guest() {
        let links = VcpuLinks::new(2);
        all_halted(&links);
        assert!(links.publish_device_bits(0, ATTENTION_NMI));
        assert!(!links.all_dead());
    }
}
