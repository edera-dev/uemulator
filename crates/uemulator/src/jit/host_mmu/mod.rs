//! Runs generated code inside a small VM so that the host's MMU translates guest addresses:
//! `docs/plans/53-host-mmu-vm.md` has the design, and the words used here (soft and direct tier,
//! mailbox, doorbell, recover).
//!
//! The VM runs nothing but generated code and the monitor (`monitor_*.rs`), at the host CPU's
//! kernel privilege level, on the vCPU's own thread. A guest address with bit 63 clear is itself
//! there; the library's memory is at `HOST_BIAS`. **Every guest access in a direct block must
//! check bit 63 first**: the check is all that keeps the guest out of the emulator's memory.

#[cfg(target_os = "macos")]
mod hvf;
#[cfg(target_os = "linux")]
mod kvm;
#[cfg_attr(target_arch = "x86_64", path = "monitor_x64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "monitor_a64.rs")]
mod monitor;
mod policy;
mod tables;
// Its tests run against a fake hypervisor, on any host.
#[cfg(any(windows, test))]
#[cfg_attr(not(windows), allow(dead_code))]
mod whp;

#[cfg(target_os = "macos")]
use hvf as platform;
#[cfg(target_os = "linux")]
use kvm as platform;
#[cfg(windows)]
use whp as platform;

pub(crate) use monitor::{VcpuState, emit_call};
pub(crate) use policy::Policy;
pub(crate) use tables::Tables;

/// What `biased` flips in a host address: every bit above the canonical half's own, and on arm64
/// one more. **Apply it with exclusive or, never or**, and take it off the same way.
///
/// The arm64 upper half has 48 bits, and so do Linux's user addresses there: the kernel puts the
/// stack and every `mmap` within some 2 GiB of 2^48 by default, so setting the high bits would
/// leave the library's memory where `BIAS_GUARD` allows none. Flipping bits 46 and 47 as well
/// puts the ends of the biased half at the host addresses 3 << 46 (the first) and 1 << 46 (the
/// last), where no operating system places anything. User addresses on x86-64 have 47 bits and
/// stay further from their end, except without address space randomization (under a debugger):
/// memory in the guard is then refused.
#[cfg(target_arch = "x86_64")]
pub(crate) const HOST_BIAS: u64 = 0xffff_8000_0000_0000;
#[cfg(target_arch = "aarch64")]
pub(crate) const HOST_BIAS: u64 = 0xffff_c000_0000_0000;

/// The address the library's memory at `host` has inside the VM.
pub(crate) const fn biased(host: u64) -> u64 {
    host ^ HOST_BIAS
}

/// The host address of a biased one; any other value (bit 63 clear) is returned as it is.
pub(crate) const fn unbiased(address: u64) -> u64 {
    if address >> 63 != 0 {
        address ^ HOST_BIAS
    } else {
        address
    }
}

/// Nothing is mapped this close to either end of the biased half, so an address whose base has
/// bit 63 clear cannot reach a mapping through a 32-bit displacement.
pub(crate) const BIAS_GUARD: u64 = 1 << 31;

/// Guest linear addresses the tables can hold are below this; the rest always recover.
pub(crate) const GUEST_LINEAR_LIMIT: u64 = 1 << 47;

/// Why the VM cannot be had, for the machine's log.
#[derive(Debug)]
pub(crate) struct Unavailable(pub String);

/// Host memory the VM sees. Its address in the VM is `biased(host)` unless it is guest RAM
/// mapped only for the guest's half (`biased` false).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    /// Aligned to `Platform::MAP_GRANULE`, as is `length`.
    pub host: u64,
    pub length: u64,
    /// Where in the VM's physical space. Equal to `host` modulo 2 MiB, so large pages can map it.
    pub physical: u64,
    pub writable: bool,
    pub executable: bool,
}

/// One hypervisor interface: a VM with one vCPU. Made, run and dropped on one thread
/// (Hypervisor.framework requires it).
pub(crate) trait Platform: Sized {
    /// Alignment of the regions `map` takes, a multiple of the host's page size.
    const MAP_GRANULE: u64;

    /// How the monitor rings on this platform.
    #[cfg(target_arch = "aarch64")]
    const DOORBELL: monitor::Doorbell;

    /// Whether the hypervisor is there and usable by this process, and the bits of physical
    /// address its VMs have. Asked before anything is built.
    fn physical_bits() -> Result<u32, Unavailable>;

    /// A VM with one vCPU in the architectural state `state`, about to run at its entry point.
    /// Nothing is mapped yet.
    fn new(state: &VcpuState) -> Result<Self, Unavailable>;

    /// Maps `region` into the VM's physical space.
    fn map(&mut self, region: &Region) -> Result<(), Unavailable>;

    fn unmap(&mut self, region: &Region) -> Result<(), Unavailable>;

    /// Runs the vCPU until it rings the doorbell, whose instruction is then complete: the next
    /// `run` goes on after it. Interruptions by the host (signals) are not returned. An error is
    /// any other exit: a bug in the monitor or something the hypervisor cannot do.
    fn run(&mut self) -> Result<(), String>;
}

/// Host code of a block, as offsets into it: an access that faults in `start..end` goes on at
/// `recovery` if the page cannot be mapped (`Jit::recovery_for`). What the slow path expects of
/// the registers is what the code between `start` and `end` must leave alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FaultSite {
    pub start: u32,
    pub end: u32,
    pub recovery: u32,
}

/// Why the VM rang (`Mailbox::reason`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reason {
    /// The monitor's idle loop: `result` is the exit code of the last run, if there was one. The
    /// library fills `enter` before it lets the VM go on.
    Idle = 0,
    /// A helper call: `function` with `arguments`; the library puts what it returns in `result`.
    Call = 1,
    /// An exception: `fault_*`. The library may change `fault_pc`, where the VM goes on.
    Fault = 2,
}

/// The page the VM and the library share. The monitor addresses it through a register no
/// generated code uses otherwise (the GS base, or TPIDR_EL1), by `offset_of!`. Only one side runs
/// at a time, on one thread, so nothing here is atomic; every access from Rust is volatile.
#[repr(C, align(4096))]
pub(crate) struct Mailbox {
    pub reason: u32,
    /// Set by the library when it removed or narrowed a mapping of the VM's: the monitor drops
    /// the VM's TLB and clears this before it goes on, after every kind of ring.
    pub flush: u32,
    pub result: u64,
    /// The direct trampoline (biased) and its four arguments (biased where they are pointers).
    pub enter: u64,
    pub enter_arguments: [u64; 4],
    pub function: u64,
    pub arguments: [u64; ARGUMENTS],
    /// The guest's or library's address whose access faulted, if `fault_has_address`.
    pub fault_address: u64,
    pub fault_pc: u64,
    /// The exception vector and error code on x86-64, ESR_EL1 on arm64.
    pub fault_code: u64,
    pub fault_vector: u64,
    /// Registers the monitor puts aside.
    pub scratch: [u64; 16],
}

/// Integer arguments of a helper, by the host's C calling convention.
pub(crate) const ARGUMENTS: usize = 4;

/// What `run` is to enter, as the soft tier passes it (`Cpu::step_block`): host addresses.
#[derive(Clone, Copy)]
pub(crate) struct Entry {
    /// The direct tier's trampoline in the code buffer.
    pub trampoline: u64,
    pub code: u64,
    pub jump_cache: u64,
    pub valid: u64,
}

/// What happened in the VM since the last `take_counts`, for `Policy` and `--debug`.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Counts {
    pub runs: u64,
    pub calls: u64,
    pub faults_mapped: u64,
    pub faults_recovered: u64,
}

/// A vCPU's VM. In `Cpu::host_mmu` for as long as the vCPU has one, also while it runs: the
/// helpers it calls reach `tables` through the `Cpu` to forget translations.
pub(crate) struct HostMmu {
    pub tables: Tables,
    #[allow(dead_code)]
    platform: platform::Platform,
}

impl HostMmu {
    /// Makes the VM, checks it with a few accesses and faults of its own, and returns why not if
    /// anything is off. On the vCPU's thread.
    pub fn new() -> Result<HostMmu, Unavailable> {
        <platform::Platform as Platform>::physical_bits()?;
        Err(Unavailable("not implemented".into()))
    }

    /// The host memory generated code uses, which may change between runs (a `Cpu` that moved,
    /// a new jump cache). Cheap when nothing did.
    pub fn set_regions(&mut self, _regions: &[(HostMemory, u64, u64)]) -> Result<(), Unavailable> {
        unimplemented!()
    }

    /// The VM's physical address of guest physical 0.
    pub fn ram_physical(&self) -> u64 {
        unimplemented!()
    }

    pub fn take_counts(&mut self) -> Counts {
        Counts::default()
    }

    /// Runs direct code as the trampoline's function call does in the soft tier, and returns its
    /// exit code. Helpers run on this thread with `cpu`, whose `host_mmu` this goes through anew
    /// after each.
    ///
    /// # Safety
    /// `cpu` is valid, has a `host_mmu` whose regions are set, and nothing else refers to it.
    pub unsafe fn run(_cpu: *mut crate::cpu::Cpu, _entry: &Entry) -> u64 {
        unimplemented!()
    }
}

/// What a region is, so that `set_regions` can tell a changed one from a new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostMemory {
    Ram,
    Code,
    Cpu,
    Tlb,
    JumpCache,
    Valid,
    Returns,
}
