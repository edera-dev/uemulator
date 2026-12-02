//! vCPU threads on the machine's other processors, through the firmware's
//! `EFI_MP_SERVICES_PROTOCOL` (EDK2 on arm64: `ArmPsciMpServicesDxe`; on x86: `MpInitLib`).
//!
//! Each thread is one `StartupThisAP` call in non-blocking mode: the processor runs `ap_entry`
//! and is the firmware's again when it returns. Code on those processors must not call the
//! firmware, which is why the heap is `heap.rs`'s and the devices' work stays on the boot
//! processor (`MachineConfig::deferred_device_kicks`). The firmware gives an AP a small stack
//! of its own, so `ap_entry` moves to one of `STACK_BYTES` first, one per processor, kept for
//! the life of the application: freeing it would mean freeing the stack the thread runs on.

use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::time::Duration;

use uefi::Status;
use uefi::boot::{self, EventType, ScopedProtocol, Tpl};
use uefi::proto::pi::mp::MpServices;

/// The vCPU loop, the JIT's translator and the interpreter's deeper paths need far more than
/// the 8 to 64 KiB firmware gives an AP.
const STACK_BYTES: usize = 4 << 20;
/// The AAPCS64 and the Windows x64 convention both want the stack 16-byte aligned at a call.
const STACK_ALIGNMENT: usize = 16;
/// How long a spawn waits for a processor the firmware has not yet seen finish its last run
/// (it notices from its timer on the boot processor), before giving up on it.
const BUSY_RETRY: Duration = Duration::from_micros(100);
const BUSY_RETRIES: usize = 20_000;

struct Processor {
    number: usize,
    /// The top of this processor's stack; the memory is never freed.
    stack_top: usize,
}

/// What `ap_entry` gets: the thread's body. Boxed twice so it fits in one pointer.
type Body = Box<dyn FnOnce() + Send + 'static>;

/// Where vCPU threads run: the firmware's MP services, or on arm64 without them, cores this
/// application starts itself (`psci.rs`).
pub enum Processors {
    Firmware(FirmwareProcessors),
    #[cfg(target_arch = "aarch64")]
    Psci(crate::psci::Cores),
}

impl Processors {
    pub fn find() -> Option<Processors> {
        if let Some(firmware) = FirmwareProcessors::find() {
            return Some(Processors::Firmware(firmware));
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(cores) = crate::psci::Cores::find(crate::heap::processor_id()) {
            return Some(Processors::Psci(cores));
        }
        None
    }

    pub fn count(&self) -> usize {
        match self {
            Processors::Firmware(firmware) => firmware.count(),
            #[cfg(target_arch = "aarch64")]
            Processors::Psci(cores) => cores.count(),
        }
    }

    pub fn describe(&self) -> &'static str {
        match self {
            Processors::Firmware(_) => "MP services",
            #[cfg(target_arch = "aarch64")]
            Processors::Psci(_) => "PSCI",
        }
    }

    fn spawn(&mut self, body: Body) -> bool {
        match self {
            Processors::Firmware(firmware) => firmware.spawn(body).is_ok(),
            #[cfg(target_arch = "aarch64")]
            Processors::Psci(cores) => cores.spawn(body).is_ok(),
        }
    }

    /// Before returning to the firmware: cores it never started must not keep running code it
    /// is about to reuse. MP services' processors are the firmware's own and need nothing.
    pub fn shutdown(&self) {
        #[cfg(target_arch = "aarch64")]
        if let Processors::Psci(cores) = self {
            cores.shutdown();
        }
    }
}

pub struct FirmwareProcessors {
    mp: ScopedProtocol<MpServices>,
    processors: Vec<Processor>,
    /// Where the next spawn starts looking, so consecutive vCPUs land on different processors.
    next: usize,
}

// Only the boot processor spawns (the library starts vCPU threads from the thread that calls
// `EmulatedMachine::start`, which is the application's).
unsafe impl Send for FirmwareProcessors {}

impl FirmwareProcessors {
    /// The processors other than this one that the firmware reports enabled, or `None` without
    /// MP services.
    fn find() -> Option<FirmwareProcessors> {
        let handle = boot::get_handle_for_protocol::<MpServices>().ok()?;
        let mp = boot::open_protocol_exclusive::<MpServices>(handle).ok()?;
        let count = mp.get_number_of_processors().ok()?;
        let me = mp.who_am_i().ok()?;
        let mut processors = Vec::new();
        for number in 0..count.total {
            if number == me {
                continue;
            }
            let Ok(info) = mp.get_processor_info(number) else {
                continue;
            };
            if !info.is_enabled() {
                continue;
            }
            processors.push(Processor {
                number,
                stack_top: 0,
            });
        }
        Some(FirmwareProcessors {
            mp,
            processors,
            next: 0,
        })
    }

    fn count(&self) -> usize {
        self.processors.len()
    }

    /// Runs `body` on a free processor, waiting a while for one the firmware still counts as
    /// busy. A body that cannot be started is dropped and the failure reported.
    fn spawn(&mut self, body: Body) -> Result<(), Status> {
        if self.processors.is_empty() {
            return Err(Status::NOT_FOUND);
        }
        let start = Box::into_raw(Box::new(Start {
            body: Some(body),
            stack_top: 0,
        }));
        for _ in 0..BUSY_RETRIES {
            for _ in 0..self.processors.len() {
                let index = self.next;
                self.next = (self.next + 1) % self.processors.len();
                let processor = &mut self.processors[index];
                if processor.stack_top == 0 {
                    let stack = alloc::vec![0u8; STACK_BYTES].leak();
                    let end = stack.as_mut_ptr() as usize + STACK_BYTES;
                    processor.stack_top = end & !(STACK_ALIGNMENT - 1);
                }
                unsafe { (*start).stack_top = processor.stack_top };
                // The event only makes the call non-blocking; nothing waits on it. It is never
                // closed: the firmware signals it when the AP returns, after this function.
                let event =
                    unsafe { boot::create_event(EventType::empty(), Tpl::CALLBACK, None, None) }
                        .map_err(|e| e.status())?;
                // Busy (NOT_READY) or anything else: try the next processor.
                if self
                    .mp
                    .startup_this_ap(processor.number, ap_entry, start.cast(), Some(event), None)
                    .is_ok()
                {
                    return Ok(());
                }
            }
            boot::stall(BUSY_RETRY);
        }
        drop(unsafe { Box::from_raw(start) });
        Err(Status::NOT_READY)
    }
}

struct Start {
    body: Option<Body>,
    stack_top: usize,
}

/// Runs on the AP, on the firmware's stack: enables the FPU if needed, moves to the processor's
/// own stack and runs the body there.
extern "efiapi" fn ap_entry(argument: *mut c_void) {
    let start = argument.cast::<Start>();
    let stack_top = unsafe { (*start).stack_top };
    unsafe { enable_fpu() };
    unsafe { call_on_stack(argument, stack_top) };
}

/// Called on the new stack. Frees the `Start` (not the stack) and runs the body.
extern "C" fn run_body(argument: *mut c_void) {
    let mut start = unsafe { Box::from_raw(argument.cast::<Start>()) };
    if let Some(body) = start.body.take() {
        drop(start);
        body();
    }
}

/// Firmware may leave the FP/SIMD unit trapped on an AP; Rust code (and the JIT's generated
/// code) uses it freely. At EL1 that is `CPACR_EL1.FPEN` (Arm ARM D23.2.33); at EL2 the
/// firmware runs with it on, since its own code is compiled the same way.
#[cfg(target_arch = "aarch64")]
unsafe fn enable_fpu() {
    const CURRENT_EL_SHIFT: u64 = 2;
    const EL1: u64 = 1;
    const CPACR_FPEN_NO_TRAPS: u64 = 0b11 << 20;
    let current_el: u64;
    unsafe {
        core::arch::asm!("mrs {}, CurrentEL", out(reg) current_el, options(nomem, nostack, preserves_flags));
    }
    if (current_el >> CURRENT_EL_SHIFT) & 0b11 == EL1 {
        unsafe {
            core::arch::asm!(
                "mrs {tmp}, cpacr_el1",
                "orr {tmp}, {tmp}, {fpen}",
                "msr cpacr_el1, {tmp}",
                "isb",
                tmp = out(reg) _,
                fpen = in(reg) CPACR_FPEN_NO_TRAPS,
                options(nostack, preserves_flags),
            );
        }
    }
}

/// x86 firmware brings its APs up with SSE on (`MpInitLib` copies the BSP's CR0 and CR4).
#[cfg(target_arch = "x86_64")]
unsafe fn enable_fpu() {}

/// Calls `run_body(argument)` with the stack pointer at `stack_top`, and comes back to the
/// firmware's stack. The old stack pointer is kept on the new stack; x9-x11 are scratch in the
/// AAPCS64 and named explicitly so no operand can share them.
#[cfg(target_arch = "aarch64")]
unsafe fn call_on_stack(argument: *mut c_void, stack_top: usize) {
    unsafe {
        core::arch::asm!(
            "mov x9, sp",
            "mov sp, x10",
            "sub sp, sp, #16",
            "str x9, [sp]",
            "blr x11",
            "ldr x9, [sp]",
            "mov sp, x9",
            in("x10") stack_top,
            in("x11") run_body as *const () as usize,
            in("x0") argument,
            clobber_abi("C"),
        );
    }
}

/// The same for the Windows x64 convention UEFI uses: the argument in rcx, 32 bytes of shadow
/// space above the return address, rsp 16-byte aligned before the `call`.
#[cfg(target_arch = "x86_64")]
unsafe fn call_on_stack(argument: *mut c_void, stack_top: usize) {
    unsafe {
        core::arch::asm!(
            "mov rax, rsp",
            "mov rsp, r10",
            "push rax",
            "sub rsp, 40",
            "call r11",
            "add rsp, 40",
            "pop rsp",
            in("r10") stack_top,
            in("r11") run_body as *const () as usize,
            in("rcx") argument,
            clobber_abi("C"),
        );
    }
}

/// The library's `thread_spawner`, over `processors`. A spawn that fails runs nothing; the
/// machine then waits for a vCPU that never starts, so callers ask for no more vCPUs than
/// `Processors::count`.
pub fn spawner(processors: Arc<spin::Mutex<Processors>>) -> impl Fn(Body) + Send + Sync + 'static {
    move |body| {
        processors.lock().spawn(body);
    }
}

/// Monotonic nanoseconds from the architectural counter (`CNTVCT_EL0` at `CNTFRQ_EL0`), the same
/// on every processor.
#[cfg(target_arch = "aarch64")]
pub fn host_clock() -> impl Fn() -> u64 + Send + Sync + 'static {
    const NANOS_PER_SECOND: u128 = 1_000_000_000;
    let frequency: u64;
    unsafe {
        core::arch::asm!("mrs {}, cntfrq_el0", out(reg) frequency, options(nomem, nostack, preserves_flags));
    }
    let frequency = frequency.max(1) as u128;
    move || {
        let count: u64;
        unsafe {
            core::arch::asm!("isb", "mrs {}, cntvct_el0", out(reg) count, options(nomem, nostack, preserves_flags));
        }
        (count as u128 * NANOS_PER_SECOND / frequency) as u64
    }
}

/// Monotonic nanoseconds from the TSC, calibrated once against the firmware's `Stall`. Assumes an
/// invariant TSC, synchronized across processors, as on every x86 the emulator targets.
#[cfg(target_arch = "x86_64")]
pub fn host_clock() -> impl Fn() -> u64 + Send + Sync + 'static {
    const NANOS_PER_SECOND: u128 = 1_000_000_000;
    const CALIBRATION: Duration = Duration::from_millis(50);
    let before = unsafe { core::arch::x86_64::_rdtsc() };
    boot::stall(CALIBRATION);
    let ticks = unsafe { core::arch::x86_64::_rdtsc() } - before;
    let frequency = (ticks as u128 * NANOS_PER_SECOND / CALIBRATION.as_nanos()).max(1);
    move || {
        let count = unsafe { core::arch::x86_64::_rdtsc() };
        (count as u128 * NANOS_PER_SECOND / frequency) as u64
    }
}
