//! Runs generated code inside a small VM so that the host's MMU translates guest addresses:
//! `docs/plans/53-host-mmu-vm.md` has the design, and the words used here (soft and direct tier,
//! mailbox, doorbell, recover).
//!
//! The VM runs nothing but generated code and the monitor (`monitor_*.rs`), at the host CPU's
//! kernel privilege level, on the vCPU's own thread. A guest address with bit 63 clear is itself
//! there; the library's memory is at `HOST_BIAS`. **Every guest access in a direct block must
//! check bit 63 first**: the check is all that keeps the guest out of the emulator's memory.

#[cfg(any(target_os = "macos", test))]
mod hvf;
#[cfg(target_os = "linux")]
mod kvm;
#[cfg_attr(target_arch = "x86_64", path = "monitor_x64.rs")]
#[cfg_attr(target_arch = "aarch64", path = "monitor_a64.rs")]
mod monitor;
mod physical;
mod policy;
mod self_test;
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
pub(crate) use policy::{MachineStatus, Policy};
use tables::PAGE_BYTES;
pub(crate) use tables::Tables;

use crate::cpu::Cpu;

/// What `biased` flips in a host address. **Apply it with exclusive or, never or**, and take it
/// off the same way.
///
/// The arm64 upper half has 48 bits, and so do Linux's user addresses there: the kernel puts the
/// stack and every `mmap` within some 2 GiB of 2^48 by default, so setting the high bits would
/// leave the library's memory where `BIAS_GUARD` allows none. Flipping bits 46 and 47 as well
/// puts the ends of the biased half at the host addresses 3 << 46 (the first) and 1 << 46 (the
/// last), where no operating system places anything.
///
/// User addresses on x86-64 have 47 bits, so flipping bit 47 always sets it and the result is
/// canonical. Bit 46 is flipped for the same reason as on arm64: without address space
/// randomization `mmap` starts close below 2^47. The biased half begins and ends at the host
/// address 1 << 46.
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

/// Nothing is mapped this close to the end of the biased half, where a small base and a negative
/// 32-bit displacement lead. The other way out of the guest's half, a large base and a positive
/// displacement, leads just past 2^63, far below the biased half.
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
    /// Aligned to `Platform::map_granule`, as is `length`.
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
    /// The least alignment of the regions `map` takes.
    const MAP_GRANULE: u64;

    /// The alignment on this host, a multiple of its page size: arm64 Linux kernels come with 4,
    /// 16 and 64 KiB pages. It limits what a region is, not what the tables map: those have
    /// 4 KiB pages on every host, as the CPU combines them with larger ones of the hypervisor's.
    fn map_granule() -> u64 {
        Self::MAP_GRANULE
    }

    /// How the monitor rings on this platform.
    #[cfg(target_arch = "aarch64")]
    const DOORBELL: monitor::Doorbell;

    /// Hands out the VM's physical addresses. A plain `PhysicalSpace` where each VM has a space of
    /// its own.
    type Space: Space;

    /// The space for a new VM, asked for before anything is built: an error if the hypervisor is
    /// not there or not usable by this process.
    fn space() -> Result<Self::Space, Unavailable>;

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

/// Hands out physical addresses of one VM. `HostMmu` has it from before the platform is made, as
/// the vCPU's first state has physical addresses, until after it is dropped. Dropping it gives
/// back everything it handed out.
pub(crate) trait Space {
    /// A place for `length` bytes at `host` (whole granules), equal to it modulo 2 MiB, which
    /// nothing else has until `release`.
    fn reserve(&mut self, host: u64, length: u64) -> Result<u64, Unavailable>;

    /// Gives back what `reserve` returned, once it is unmapped.
    fn release(&mut self, physical: u64, length: u64);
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

/// An exception of the VM's, as `monitor::fault` reads it from the mailbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fault {
    /// Where the instruction is, in the VM.
    pub pc: u64,
    /// The address it accessed, if the CPU says.
    pub address: Option<u64>,
    pub write: bool,
    /// Whether this is a data access that failed for its address or rights, which a `FaultSite`
    /// may expect. Anything else is a bug.
    pub is_access: bool,
}

/// The self-test's functions in the VM (biased), called like the trampoline.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Probes {
    /// `(address)`: returns the 8 bytes there. Its first instruction is the access.
    pub load: u64,
    /// `(address, value)`: stores, and returns `DONE`. Its first instruction is the access.
    pub store: u64,
    /// `(function, a, b)`: returns what the host's `function(a, b)` does.
    pub call: u64,
    /// Uses every kind of vector register the JIT does; returns `DONE`.
    pub vectors: u64,
    /// Where a probe's fault goes on: returns `RECOVERED`.
    pub recovery: u64,
}

impl Probes {
    pub const DONE: u64 = 0x600d;
    pub const RECOVERED: u64 = 0x4ec0;
}

/// What happened in the VM since the last `take_counts`, for `Policy` and `--debug`.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct Counts {
    pub runs: u64,
    pub calls: u64,
    pub faults_mapped: u64,
    pub faults_recovered: u64,
}

/// Why the VM rang, with what goes with it.
enum Ring {
    Idle(u64),
    Call(Call),
    Fault(Fault),
}

#[derive(Clone, Copy)]
struct Call {
    function: u64,
    arguments: [u64; ARGUMENTS],
}

impl Call {
    /// # Safety
    /// As calling `function` with these arguments.
    unsafe fn call(self) -> u64 {
        type Function = extern "C" fn(u64, u64, u64, u64) -> u64;
        let [first, second, third, fourth] = self.arguments;
        // SAFETY: the caller's. Helpers with fewer arguments do not look at the others.
        let function: Function = unsafe { core::mem::transmute(self.function as usize) };
        // The first is the `Cpu`, which has a biased address in the VM.
        function(unbiased(first), second, third, fourth)
    }
}

/// How often in a row, with nothing in between, the same access may fault on a page that was just
/// mapped, before it takes its slow path (which always gets on). Once can happen: the translation
/// the VM's TLB has is older than the mapping.
const REPEATED_FAULTS: u32 = 3;

/// Exits after which a run ends as soon as it can. The event deadline counts instructions, and code
/// that calls a helper every few of them would take tens of milliseconds to its next one, with
/// no interrupt taken and `Policy` not told until then. Ending a run is one exit more.
const EXITS_PER_RUN: u32 = 32;

fn map_granule() -> u64 {
    <platform::Platform as Platform>::map_granule()
}

/// Page-aligned zeroed host memory, which costs nothing until it is touched.
pub(crate) struct Memory {
    allocation: *mut u8,
    layout: core::alloc::Layout,
    base: *mut u8,
}

impl Memory {
    fn new(bytes: usize) -> Memory {
        let alignment = map_granule() as usize;
        // The allocator zeroes memory with a larger alignment by hand, which touches it all.
        const ALLOCATION_ALIGNMENT: usize = 16;
        let layout = core::alloc::Layout::from_size_align(
            bytes.next_multiple_of(alignment) + alignment,
            ALLOCATION_ALIGNMENT,
        )
        .expect("a small size");
        // SAFETY: the size is not zero.
        let allocation = unsafe { std::alloc::alloc_zeroed(layout) };
        if allocation.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Memory {
            allocation,
            layout,
            base: allocation.map_addr(|address| address.next_multiple_of(alignment)),
        }
    }

    fn base(&self) -> *mut u8 {
        self.base
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout.
        unsafe { std::alloc::dealloc(self.allocation, self.layout) }
    }
}

/// `region` with a place in the VM's physical space.
fn placed(space: &mut impl Space, region: Region) -> Result<Region, Unavailable> {
    let physical = space.reserve(region.host, region.length)?;
    Ok(Region { physical, ..region })
}

/// The distinct stretches of whole `granule`s that `pieces` are in, in order, each with the
/// rights of all its pieces. `physical` is left 0. Memory from the allocator shares pages.
fn rounded_out(pieces: &[Region], granule: u64) -> Vec<Region> {
    let mut pieces: Vec<Region> = pieces
        .iter()
        .filter(|piece| piece.length != 0)
        .map(|piece| {
            let host = piece.host / granule * granule;
            let end = (piece.host + piece.length).next_multiple_of(granule);
            Region {
                host,
                length: end - host,
                physical: 0,
                ..*piece
            }
        })
        .collect();
    pieces.sort_unstable_by_key(|piece| piece.host);
    let mut merged: Vec<Region> = Vec::with_capacity(pieces.len());
    for piece in pieces {
        match merged.last_mut() {
            Some(last) if piece.host < last.host + last.length => {
                let end = (last.host + last.length).max(piece.host + piece.length);
                last.length = end - last.host;
                last.writable |= piece.writable;
                last.executable |= piece.executable;
            }
            _ => merged.push(piece),
        }
    }
    merged
}

/// A vCPU's VM. In `Cpu::host_mmu` for as long as the vCPU has one, also while it runs: the
/// helpers it calls reach `tables` through the `Cpu` to forget translations.
pub(crate) struct HostMmu {
    // First, so it is dropped before the memory it maps and the space that memory is in.
    // It and `space` are `None` only in `without_vm`.
    platform: Option<platform::Platform>,
    pub tables: Tables,
    /// The monitor's code, descriptors, mailbox and stacks.
    _block: Memory,
    space: Option<<platform::Platform as Platform>::Space>,
    mailbox: *mut Mailbox,
    /// What the last `set_regions` was given.
    given: Vec<(HostMemory, u64, u64)>,
    /// What it mapped: in the platform, by its granule, and in the tables, by page.
    mapped: Vec<Region>,
    pages: Vec<Region>,
    ram_physical: u64,
    /// Whether the monitor waits for something to enter. Not after an error of `run`, or a
    /// helper's panic that unwound out of it: the VM is in the middle of something then, and of no
    /// more use.
    idle: bool,
    /// Fault sites of code that a test wrote itself: where, and the recovery (host addresses).
    #[cfg(test)]
    pub test_sites: Vec<(u64, u64)>,
    /// What a test has the hypervisor say, and after how many more rings.
    #[cfg(test)]
    pub test_failure: Option<(u32, String)>,
    /// The last fault whose page was mapped, and how often in a row.
    last_fault: Option<Fault>,
    repeated: u32,
    counts: Counts,
}

// SAFETY: the pointers are to memory the value owns, and `Platform` is made, run and dropped on
// the vCPU's thread, which takes the `Cpu` along with it.
unsafe impl Send for HostMmu {}

impl HostMmu {
    /// Makes the VM, checks it with a few accesses and faults of its own, and returns why not if
    /// anything is off. On the vCPU's thread.
    pub fn new() -> Result<HostMmu, Unavailable> {
        let mut space = <platform::Platform as Platform>::space()?;
        let mut place = |memory: &Memory, bytes: usize, executable| {
            let piece = Region {
                host: memory.base() as u64,
                length: bytes as u64,
                physical: 0,
                writable: true,
                executable,
            };
            let region = rounded_out(&[piece], map_granule())[0];
            placed(&mut space, region)
        };
        let table_memory = Memory::new(Tables::BYTES);
        let table_place = place(&table_memory, Tables::BYTES, false)?;
        let block = Memory::new(monitor::BLOCK_BYTES);
        let block_place = place(&block, monitor::BLOCK_BYTES, true)?;
        let mut tables = Tables::new(table_memory, table_place.physical);
        // SAFETY: the block has that size, and is zeroed.
        let monitor = unsafe { monitor::build(block.base(), block_place.physical, &mut tables) }?;
        tables.take_flush();
        let mut platform = <platform::Platform as Platform>::new(&monitor.state)?;
        platform.map(&table_place)?;
        platform.map(&block_place)?;
        let mut mmu = HostMmu {
            platform: Some(platform),
            tables,
            _block: block,
            space: Some(space),
            mailbox: monitor.mailbox,
            given: Vec::new(),
            mapped: Vec::new(),
            pages: Vec::new(),
            ram_physical: 0,
            idle: false,
            #[cfg(test)]
            test_sites: Vec::new(),
            #[cfg(test)]
            test_failure: None,
            last_fault: None,
            repeated: 0,
            counts: Counts::default(),
        };
        // The idle loop starts by ringing.
        match mmu.next_ring() {
            Ok(Ring::Idle(_)) => {}
            Ok(_) => return Err(Unavailable(format!("the VM's monitor: {}", mmu.describe()))),
            Err(why) => return Err(Unavailable(why)),
        }
        self_test::run(&mut mmu, &monitor.probes)?;
        mmu.counts = Counts::default();
        Ok(mmu)
    }

    fn platform(&mut self) -> &mut platform::Platform {
        self.platform.as_mut().expect("a VM")
    }

    fn space(&mut self) -> &mut <platform::Platform as Platform>::Space {
        self.space.as_mut().expect("a VM")
    }

    /// Tables to look into, for tests of what goes into them (`cpu/host_mmu_tests.rs`), which
    /// need no hypervisor then. RAM is at `ram_physical`.
    #[cfg(test)]
    pub fn without_vm(ram_physical: u64) -> HostMmu {
        HostMmu {
            platform: None,
            tables: Tables::new(Memory::new(Tables::BYTES), PAGE_BYTES),
            _block: Memory::new(monitor::BLOCK_BYTES),
            space: None,
            mailbox: core::ptr::null_mut(),
            given: Vec::new(),
            mapped: Vec::new(),
            pages: Vec::new(),
            ram_physical,
            idle: false,
            test_sites: Vec::new(),
            test_failure: None,
            last_fault: None,
            repeated: 0,
            counts: Counts::default(),
        }
    }

    /// The host memory generated code uses, which may change between runs (a `Cpu` that moved,
    /// a new jump cache), as `(what, address, bytes)`. Cheap when nothing did. After an error the
    /// VM is of no use.
    pub fn set_regions(&mut self, regions: &[(HostMemory, u64, u64)]) -> Result<(), Unavailable> {
        if self.given == regions {
            return Ok(());
        }
        self.given = regions.to_vec();
        let pieces: Vec<Region> = regions
            .iter()
            .map(|&(what, host, length)| Region {
                host,
                length,
                physical: 0,
                writable: what != HostMemory::Code,
                executable: what == HostMemory::Code,
            })
            .collect();
        let wanted = rounded_out(&pieces, map_granule());
        let is = |mapped: &Region, wanted: &Region| {
            let region = Region {
                physical: 0,
                ..*mapped
            };
            region == *wanted
        };
        for old in core::mem::take(&mut self.mapped) {
            if wanted.iter().any(|region| is(&old, region)) {
                self.mapped.push(old);
            } else {
                self.platform().unmap(&old)?;
                self.space().release(old.physical, old.length);
            }
        }
        for region in &wanted {
            if !self.mapped.iter().any(|old| is(old, region)) {
                let region = placed(self.space(), *region)?;
                self.platform().map(&region)?;
                self.mapped.push(region);
            }
        }
        let physical = |host: u64| {
            let region = self
                .mapped
                .iter()
                .find(|region| (region.host..region.host + region.length).contains(&host))
                .expect("every piece is in one of the regions it was rounded out to");
            region.physical + (host - region.host)
        };
        let mut pages = rounded_out(&pieces, PAGE_BYTES);
        for region in &mut pages {
            region.physical = physical(region.host);
        }
        let ram = regions.iter().find(|region| region.0 == HostMemory::Ram);
        let ram_physical = ram.map_or(0, |&(_, host, _)| physical(host));
        for old in &self.pages {
            if !pages.contains(old) {
                self.tables.unmap_region(old);
            }
        }
        for region in &pages {
            if !self.pages.contains(region) {
                self.tables.map_region(region)?;
            }
        }
        self.pages = pages;
        if ram_physical != self.ram_physical {
            self.ram_physical = ram_physical;
            self.tables.clear_guest();
        }
        Ok(())
    }

    /// The VM's physical address of guest physical 0.
    pub fn ram_physical(&self) -> u64 {
        self.ram_physical
    }

    pub fn take_counts(&mut self) -> Counts {
        core::mem::take(&mut self.counts)
    }

    /// Runs direct code as the trampoline's function call does in the soft tier, and returns its
    /// exit code. Helpers run on this thread with `cpu`, whose `host_mmu` this goes through anew
    /// after each.
    ///
    /// After an error, of the hypervisor or of the generated code, the guest registers the code
    /// had in the host's are lost and an instruction may be half done: neither the VM nor the
    /// guest can go on.
    ///
    /// # Safety
    /// `cpu` is valid, has a `host_mmu` whose regions are set, and nothing else refers to it.
    pub unsafe fn run(cpu: *mut Cpu, entry: &Entry) -> Result<u64, String> {
        // Helpers get the `Cpu` as `&mut` while this runs, so no reference into it, the `HostMmu`
        // included, may live across a call.
        let mmu = || -> &mut HostMmu {
            // SAFETY: the caller's, and every use below ends before the next call or use.
            let mmu = unsafe { (*cpu).host_mmu.as_deref_mut() };
            mmu.expect("the vCPU's VM went away while it ran")
        };
        let arguments = [cpu as u64, entry.code, entry.jump_cache, entry.valid];
        mmu().enter(biased(entry.trampoline), arguments.map(biased));
        // A copy, for the borrow checker: `mmu` borrows through the other.
        let this = cpu;
        let mut exits = 0;
        loop {
            let ring = mmu().next_ring()?;
            exits += 1;
            // SAFETY: as for `mmu`.
            let ends = exits >= EXITS_PER_RUN && unsafe { (*this).end_direct_run() };
            match ring {
                Ring::Idle(exit) => return Ok(exit),
                Ring::Call(call) => {
                    // SAFETY: generated code calls helpers as it would in the soft tier.
                    let result = unsafe { call.call() };
                    mmu().finish_call(result);
                }
                Ring::Fault(fault) => {
                    let pc = unbiased(fault.pc);
                    // SAFETY: as for `mmu`.
                    let recovery = unsafe { &(*cpu).jit }
                        .as_ref()
                        .and_then(|jit| jit.recovery_for(pc));
                    #[cfg(test)]
                    let recovery = recovery.or_else(|| {
                        let sites = &mmu().test_sites;
                        sites.iter().find(|site| site.0 == pc).map(|site| site.1)
                    });
                    let Some(recovery) = recovery.filter(|_| fault.is_access) else {
                        return Err(format!("generated code: {}", mmu().describe()));
                    };
                    let guest = fault
                        .address
                        .filter(|&address| address < GUEST_LINEAR_LIMIT)
                        .filter(|_| mmu().may_retry(&fault));
                    let mapped = guest.is_some_and(|address| {
                        // SAFETY: as for `mmu`.
                        unsafe { &mut *cpu }.host_mmu_map(address, fault.write)
                    });
                    // The code looks at the deadline again only after a helper, which the slow
                    // path calls.
                    let goes_on = mapped && !ends;
                    mmu().finish_fault(&fault, (!goes_on).then_some(biased(recovery)));
                }
            }
        }
    }

    /// Makes the VM call `function` (biased) with `arguments` when it goes on.
    fn enter(&mut self, function: u64, arguments: [u64; 4]) {
        assert!(
            self.idle,
            "the host MMU's VM was left in the middle of a run"
        );
        self.counts.runs += 1;
        self.last_fault = None;
        // SAFETY: `mailbox` is in `_block`, and the VM does not run.
        unsafe {
            (&raw mut (*self.mailbox).enter).write_volatile(function);
            (&raw mut (*self.mailbox).enter_arguments).write_volatile(arguments);
        }
    }

    /// Runs the VM until it rings.
    fn next_ring(&mut self) -> Result<Ring, String> {
        const IDLE: u32 = Reason::Idle as u32;
        const CALL: u32 = Reason::Call as u32;
        const FAULT: u32 = Reason::Fault as u32;
        #[cfg(test)]
        match &mut self.test_failure {
            Some((0, why)) => return Err(core::mem::take(why)),
            Some((rings, _)) => *rings -= 1,
            None => {}
        }
        let mailbox = self.mailbox;
        // SAFETY: as in `enter`, here and below.
        if self.tables.take_flush() {
            unsafe { (&raw mut (*mailbox).flush).write_volatile(1) };
        }
        self.idle = false;
        self.platform().run()?;
        match unsafe { (&raw const (*mailbox).reason).read_volatile() } {
            IDLE => {
                self.idle = true;
                Ok(Ring::Idle(unsafe {
                    (&raw const (*mailbox).result).read_volatile()
                }))
            }
            CALL => Ok(Ring::Call(unsafe {
                Call {
                    function: (&raw const (*mailbox).function).read_volatile(),
                    arguments: (&raw const (*mailbox).arguments).read_volatile(),
                }
            })),
            FAULT => Ok(Ring::Fault(monitor::fault(&unsafe {
                mailbox.read_volatile()
            }))),
            other => Err(format!("rang for no known reason, {other}")),
        }
    }

    fn finish_call(&mut self, result: u64) {
        self.counts.calls += 1;
        self.last_fault = None;
        // SAFETY: as in `enter`.
        unsafe { (&raw mut (*self.mailbox).result).write_volatile(result) };
    }

    /// Whether the access of `fault` may run again if its page can be mapped.
    fn may_retry(&mut self, fault: &Fault) -> bool {
        if self.last_fault == Some(*fault) {
            self.repeated += 1;
        } else {
            self.last_fault = Some(*fault);
            self.repeated = 0;
        }
        self.repeated < REPEATED_FAULTS
    }

    /// Lets the interrupted code go on at `recovery` (biased), or where it was.
    fn finish_fault(&mut self, fault: &Fault, recovery: Option<u64>) {
        match recovery {
            Some(_) => {
                self.counts.faults_recovered += 1;
                self.last_fault = None;
            }
            None => self.counts.faults_mapped += 1,
        }
        let pc = recovery.unwrap_or(fault.pc);
        // SAFETY: as in `enter`.
        unsafe { (&raw mut (*self.mailbox).fault_pc).write_volatile(pc) };
    }

    /// The last exception, for a message.
    fn describe(&self) -> String {
        // SAFETY: as in `enter`.
        monitor::describe(&unsafe { self.mailbox.read_volatile() })
    }
}

/// A vCPU's `HostMmu` as its `Cpu` owns it.
#[cfg(not(test))]
pub(crate) type VcpuVm = Box<HostMmu>;
#[cfg(test)]
pub(crate) use tests::VcpuVm;

/// `HostMmu::new` for a `Cpu`. On the vCPU's thread.
pub(crate) fn for_vcpu() -> Result<VcpuVm, Unavailable> {
    #[cfg(test)]
    if let Some(vm) = VcpuVm::used() {
        return Ok(vm);
    }
    HostMmu::new().map(VcpuVm::from)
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

#[cfg(test)]
pub(crate) mod tests;
