//! Starting the machine's other cores ourselves, for arm64 firmware without MP services (EDK2's
//! ArmVirtQemu as Ubuntu builds it, and some servers): PSCI `CPU_ON` (Arm DEN0022) with the cores
//! the ACPI MADT lists and the conduit its FADT names.
//!
//! A core starts at `uemulator_ap_start` with its MMU and caches off, at the exception level the
//! firmware runs at. The trampoline loads this processor's translation and system registers from
//! an `ApBoot` block (UEFI identity-maps memory, so the same tables are valid there and the
//! instruction after the MMU goes on is where it was), takes its stack and enters `core_main`,
//! which then serves `Core::mailbox` for good: a vCPU body at a time, and a reboot reuses the
//! core. The firmware never learns of these cores, so they must stay out of it (`heap.rs`,
//! `MachineConfig::deferred_device_kicks`) and be turned off before the application returns
//! (`Cores::shutdown`).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::acpi::{self, Conduit};

/// PSCI function ids (DEN0022, 5.1): the 32-bit `PSCI_VERSION` and `CPU_OFF`, the 64-bit
/// `CPU_ON` (target MPIDR, entry point and context id are 64-bit).
const PSCI_VERSION: u64 = 0x8400_0000;
const PSCI_CPU_OFF: u64 = 0x8400_0002;
const PSCI_CPU_ON_64: u64 = 0xc400_0003;
const PSCI_SUCCESS: i64 = 0;
/// `NOT_SUPPORTED`, what a missing function returns.
const PSCI_NOT_SUPPORTED: i64 = -1;

const STACK_BYTES: usize = 4 << 20;
const STACK_ALIGNMENT: usize = 16;
/// `CTR_EL0.DminLine`: log2 of the smallest data cache line in 4-byte words.
const CTR_DMINLINE_SHIFT: u64 = 16;
const CTR_DMINLINE_MASK: u64 = 0xf;
const CTR_LINE_UNIT_BYTES: usize = 4;
const CURRENT_EL_SHIFT: u64 = 2;
const EL2: u64 = 2;

type Body = Box<dyn FnOnce() + Send + 'static>;

/// What the trampoline reads, MMU off. The offsets are the trampoline's: change both together.
#[repr(C)]
struct ApBoot {
    exception_level: u64, // 0
    mair: u64,            // 8
    tcr: u64,             // 16
    ttbr0: u64,           // 24
    ttbr1: u64,           // 32
    sctlr: u64,           // 40
    /// `CPACR_EL1` at EL1, `CPTR_EL2` at EL2: the FP/SIMD traps.
    fp_traps: u64, // 48
    vbar: u64,            // 56
    hcr: u64,             // 64
    stack_top: u64,       // 72
    entry: u64,           // 80
    argument: u64,        // 88
}

core::arch::global_asm!(
    ".pushsection .text.uemulator_ap_start, \"ax\"",
    ".balign 64",
    ".global uemulator_ap_start",
    "uemulator_ap_start:",
    "ldr x1, [x0, #0]",
    "cmp x1, #2",
    "b.eq 2f",
    "ldr x1, [x0, #8]",
    "msr mair_el1, x1",
    "ldr x1, [x0, #16]",
    "msr tcr_el1, x1",
    "ldr x1, [x0, #24]",
    "msr ttbr0_el1, x1",
    "ldr x1, [x0, #32]",
    "msr ttbr1_el1, x1",
    "ldr x1, [x0, #48]",
    "msr cpacr_el1, x1",
    "ldr x1, [x0, #56]",
    "msr vbar_el1, x1",
    "isb",
    "tlbi vmalle1",
    "dsb nsh",
    "isb",
    "ldr x1, [x0, #40]",
    "msr sctlr_el1, x1",
    "isb",
    "b 3f",
    "2:",
    "ldr x1, [x0, #64]",
    "msr hcr_el2, x1",
    "isb",
    "ldr x1, [x0, #8]",
    "msr mair_el2, x1",
    "ldr x1, [x0, #16]",
    "msr tcr_el2, x1",
    "ldr x1, [x0, #24]",
    "msr ttbr0_el2, x1",
    "ldr x1, [x0, #48]",
    "msr cptr_el2, x1",
    "ldr x1, [x0, #56]",
    "msr vbar_el2, x1",
    "isb",
    "tlbi alle2",
    "dsb nsh",
    "isb",
    "ldr x1, [x0, #40]",
    "msr sctlr_el2, x1",
    "isb",
    "3:",
    "ldr x1, [x0, #72]",
    "mov sp, x1",
    "ldr x2, [x0, #80]",
    "ldr x0, [x0, #88]",
    "br x2",
    ".global uemulator_ap_start_end",
    "uemulator_ap_start_end:",
    ".popsection",
);

unsafe extern "C" {
    fn uemulator_ap_start();
    fn uemulator_ap_start_end();
}

struct Core {
    mpidr: u64,
    conduit: Conduit,
    shutting_down: &'static AtomicBool,
    /// A `Box<Body>` turned into an address, 0 when empty. Written by the spawner, taken by the
    /// core.
    mailbox: AtomicUsize,
    /// Set by the spawner when it hands the core a body, cleared by the core when the body
    /// returns: only an idle core may be given another.
    busy: AtomicBool,
    started: AtomicBool,
    boot: ApBoot,
}

pub struct Cores {
    conduit: Conduit,
    /// Boxed so a core's address (its `CPU_ON` context) never moves; never freed while a core
    /// might run, which is until `shutdown`.
    cores: Vec<&'static Core>,
    shutting_down: &'static AtomicBool,
    next: usize,
}

fn psci_call(conduit: Conduit, function: u64, first: u64, second: u64, third: u64) -> i64 {
    let result: i64;
    unsafe {
        match conduit {
            Conduit::Hvc => core::arch::asm!(
                "hvc #0",
                inlateout("x0") function as i64 => result,
                in("x1") first,
                in("x2") second,
                in("x3") third,
                clobber_abi("C"),
            ),
            Conduit::Smc => core::arch::asm!(
                "smc #0",
                inlateout("x0") function as i64 => result,
                in("x1") first,
                in("x2") second,
                in("x3") third,
                clobber_abi("C"),
            ),
        }
    }
    result
}

macro_rules! read_register {
    ($name:literal) => {{
        let value: u64;
        unsafe {
            core::arch::asm!(concat!("mrs {}, ", $name), out(reg) value, options(nomem, nostack, preserves_flags));
        }
        value
    }};
}

fn current_exception_level() -> u64 {
    (read_register!("CurrentEL") >> CURRENT_EL_SHIFT) & 0b11
}

/// Cleans `start..start + len` to the point of coherency: a core with its caches off reads
/// memory, not this core's caches.
pub(crate) fn clean_to_coherency(start: usize, len: usize) {
    let line = CTR_LINE_UNIT_BYTES
        << ((read_register!("ctr_el0") >> CTR_DMINLINE_SHIFT) & CTR_DMINLINE_MASK);
    let mut address = start & !(line - 1);
    while address < start + len {
        unsafe {
            core::arch::asm!("dc cvac, {}", in(reg) address, options(nostack, preserves_flags));
        }
        address += line;
    }
    unsafe {
        core::arch::asm!("dsb sy", options(nostack, preserves_flags));
    }
}

/// This processor's registers, which every started core takes over.
fn boot_block(stack_top: u64, argument: u64) -> ApBoot {
    let mut boot = ApBoot {
        exception_level: current_exception_level(),
        mair: 0,
        tcr: 0,
        ttbr0: 0,
        ttbr1: 0,
        sctlr: 0,
        fp_traps: 0,
        vbar: 0,
        hcr: 0,
        stack_top,
        entry: core_main as *const () as u64,
        argument,
    };
    if boot.exception_level == EL2 {
        boot.mair = read_register!("mair_el2");
        boot.tcr = read_register!("tcr_el2");
        boot.ttbr0 = read_register!("ttbr0_el2");
        boot.sctlr = read_register!("sctlr_el2");
        boot.fp_traps = read_register!("cptr_el2");
        boot.vbar = read_register!("vbar_el2");
        boot.hcr = read_register!("hcr_el2");
    } else {
        boot.mair = read_register!("mair_el1");
        boot.tcr = read_register!("tcr_el1");
        boot.ttbr0 = read_register!("ttbr0_el1");
        boot.ttbr1 = read_register!("ttbr1_el1");
        boot.sctlr = read_register!("sctlr_el1");
        boot.fp_traps = read_register!("cpacr_el1");
        boot.vbar = read_register!("vbar_el1");
    }
    boot
}

/// A started core, forever: run what the mailbox holds, wait for more, turn off when told.
extern "C" fn core_main(core: &'static Core) -> ! {
    core.started.store(true, Ordering::Release);
    loop {
        let work = core.mailbox.swap(0, Ordering::Acquire);
        if work != 0 {
            let body = unsafe { Box::from_raw(work as *mut Body) };
            body();
            core.busy.store(false, Ordering::Release);
            continue;
        }
        if core.shutting_down.load(Ordering::Acquire) {
            // Never returns on success; on failure there is nothing better than waiting.
            psci_call(core.conduit, PSCI_CPU_OFF, 0, 0, 0);
        }
        // Woken by the spawner's `sev`; a missed one only costs the next event.
        unsafe { core::arch::asm!("wfe", options(nomem, nostack, preserves_flags)) };
    }
}

/// The ACPI table with `signature`, from the firmware's configuration table.
pub(crate) fn find_table(signature: &[u8; 4]) -> Option<&'static [u8]> {
    let rsdp = uefi::system::with_config_table(|entries| {
        entries
            .iter()
            .find(|entry| entry.guid == uefi::table::cfg::ConfigTableEntry::ACPI2_GUID)
            .map(|entry| entry.address as usize)
    })?;
    // UEFI identity-maps memory: the tables' physical addresses can be read directly.
    let rsdp = unsafe { core::slice::from_raw_parts(rsdp as *const u8, 36) };
    let xsdt = acpi::xsdt_address(rsdp)? as usize;
    let table_at = |address: usize| -> Option<&'static [u8]> {
        let header = unsafe { core::slice::from_raw_parts(address as *const u8, 36) };
        let length = acpi::table_length(header)?;
        Some(unsafe { core::slice::from_raw_parts(address as *const u8, length) })
    };
    let xsdt = table_at(xsdt)?;
    acpi::xsdt_entries(xsdt)
        .into_iter()
        .filter_map(|address| table_at(address as usize))
        .find(|table| acpi::signature(table) == Some(&signature[..]))
}

impl Cores {
    /// The cores other than this one, when the ACPI tables describe PSCI the way this module can
    /// use it.
    pub fn find(this_core: u64) -> Option<Cores> {
        let conduit = acpi::psci_conduit(find_table(acpi::FADT_SIGNATURE)?)?;
        if psci_call(conduit, PSCI_VERSION, 0, 0, 0) == PSCI_NOT_SUPPORTED {
            return None;
        }
        let shutting_down: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
        let mut cores = Vec::new();
        for mpidr in acpi::core_mpidrs(find_table(acpi::MADT_SIGNATURE)?) {
            if mpidr == this_core {
                continue;
            }
            let stack = alloc::vec![0u8; STACK_BYTES].leak();
            let stack_top = (stack.as_mut_ptr() as usize + STACK_BYTES) & !(STACK_ALIGNMENT - 1);
            let core: &'static mut Core = Box::leak(Box::new(Core {
                mpidr,
                conduit,
                shutting_down,
                mailbox: AtomicUsize::new(0),
                busy: AtomicBool::new(false),
                started: AtomicBool::new(false),
                boot: boot_block(stack_top as u64, 0),
            }));
            // The trampoline hands `argument` to `core_main` in x0.
            core.boot.argument = core as *const Core as u64;
            cores.push(&*core);
        }
        Some(Cores {
            conduit,
            cores,
            shutting_down,
            next: 0,
        })
    }

    pub fn count(&self) -> usize {
        self.cores.len()
    }

    /// Hands `body` to an idle core, starting the core first if it has never run. The body comes
    /// back when every core is busy or a start fails.
    pub fn spawn(&mut self, body: Body) -> Result<(), Body> {
        for _ in 0..self.cores.len() {
            let core = self.cores[self.next];
            self.next = (self.next + 1) % self.cores.len();
            if core.busy.swap(true, Ordering::AcqRel) {
                continue;
            }
            let work = Box::into_raw(Box::new(body)) as usize;
            core.mailbox.store(work, Ordering::Release);
            if !core.started.load(Ordering::Acquire) && !self.start(core) {
                let body =
                    *unsafe { Box::from_raw(core.mailbox.swap(0, Ordering::AcqRel) as *mut Body) };
                core.busy.store(false, Ordering::Release);
                return Err(body);
            }
            unsafe { core::arch::asm!("sev", options(nomem, nostack, preserves_flags)) };
            return Ok(());
        }
        Err(body)
    }

    fn start(&self, core: &'static Core) -> bool {
        clean_to_coherency(core as *const Core as usize, core::mem::size_of::<Core>());
        let trampoline = uemulator_ap_start as *const () as usize;
        let trampoline_end = uemulator_ap_start_end as *const () as usize;
        clean_to_coherency(trampoline, trampoline_end - trampoline);
        let boot = &core.boot as *const ApBoot as u64;
        psci_call(
            self.conduit,
            PSCI_CPU_ON_64,
            core.mpidr,
            trampoline as u64,
            boot,
        ) == PSCI_SUCCESS
    }

    /// Turns the started cores off; none may be running a body. They are gone for good: the
    /// application returns to the firmware, which may reuse their code and stacks.
    pub fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::Release);
        unsafe { core::arch::asm!("dsb sy", "sev", options(nostack, preserves_flags)) };
    }
}
