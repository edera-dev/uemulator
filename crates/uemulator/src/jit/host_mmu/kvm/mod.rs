//! The `Platform` of KVM, through the ioctls of `/dev/kvm` (Documentation/virt/kvm/api.rst in the
//! Linux sources; the numbers and structures are those of `linux/kvm.h`). `kvm/{x64,a64}.rs` have
//! what differs by architecture: the vCPU's registers and the size of the physical space.

#[cfg(target_arch = "aarch64")]
mod a64;
#[cfg(target_arch = "x86_64")]
mod x64;

use std::fs::File;
use std::io::Error;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use libc::{c_int, c_ulong};

use super::physical::PhysicalSpace;
use super::{Region, Unavailable, VcpuState};

/// The only version of the interface there has been since Linux 2.6.22.
const API_VERSION: c_int = 12;

const KVM_GET_API_VERSION: c_ulong = 0xae00;
const KVM_CREATE_VM: c_ulong = 0xae01;
const KVM_GET_VCPU_MMAP_SIZE: c_ulong = 0xae04;
const KVM_CREATE_VCPU: c_ulong = 0xae41;
const KVM_SET_USER_MEMORY_REGION: c_ulong = 0x4020_ae46;
const KVM_RUN: c_ulong = 0xae80;

#[cfg(target_arch = "x86_64")]
const KVM_EXIT_IO: u32 = 2;
#[cfg(target_arch = "aarch64")]
const KVM_EXIT_MMIO: u32 = 6;

#[repr(C)]
struct UserspaceMemoryRegion {
    slot: u32,
    flags: u32,
    guest_physical: u64,
    bytes: u64,
    host: u64,
}

/// `struct kvm_run` as far as this uses it. `exit` is a union, by `exit_reason`.
#[repr(C)]
struct Run {
    /// `request_interrupt_window`, `immediate_exit` and padding.
    requests: [u8; 8],
    exit_reason: u32,
    /// `ready_for_interrupt_injection`, `if_flag`, `flags`, `cr8` and `apic_base`.
    state: [u8; 20],
    exit: [u64; EXIT_WORDS],
}
/// As much of the union as the doorbell and a message need.
const EXIT_WORDS: usize = 4;
const _: () = assert!(core::mem::offset_of!(Run, exit) == 0x20);

/// An ioctl whose argument is a number, or the address of what it reads and writes.
///
/// # Safety
/// `argument` is what `request` takes.
unsafe fn ioctl(descriptor: c_int, request: c_ulong, argument: u64) -> Result<c_int, Error> {
    // SAFETY: the caller's. The type of a request differs between C libraries.
    let result = unsafe { libc::ioctl(descriptor, request as _, argument) };
    if result < 0 {
        return Err(Error::last_os_error());
    }
    Ok(result)
}

fn failed(what: &str) -> impl FnOnce(Error) -> Unavailable + '_ {
    move |error| Unavailable(format!("{what}: {error}"))
}

/// Opens `/dev/kvm`, close-on-exec, as Rust opens every file. KVM makes its own descriptors so.
fn open() -> Result<File, Unavailable> {
    let kvm = File::options()
        .read(true)
        .write(true)
        .open("/dev/kvm")
        .map_err(failed("/dev/kvm"))?;
    // SAFETY: takes no argument.
    let version = unsafe { ioctl(kvm.as_raw_fd(), KVM_GET_API_VERSION, 0) };
    match version.map_err(failed("KVM_GET_API_VERSION"))? {
        API_VERSION => Ok(kvm),
        other => Err(Unavailable(format!("KVM's interface has version {other}"))),
    }
}

/// The physical address bits of a VM, and `KVM_CREATE_VM`'s argument for them.
fn physical_bits(kvm: &File) -> Result<(u32, c_ulong), Unavailable> {
    #[cfg(target_arch = "aarch64")]
    return Ok(a64::physical_bits(kvm.as_raw_fd()));
    #[cfg(target_arch = "x86_64")]
    x64::physical_bits(kvm.as_raw_fd())
        .map(|bits| (bits, 0))
        .map_err(failed("KVM_GET_SUPPORTED_CPUID"))
}

/// `struct kvm_run`, which the vCPU shares with the process.
struct RunPage {
    address: *mut libc::c_void,
    bytes: usize,
}

impl RunPage {
    fn map(vcpu: &OwnedFd, bytes: usize) -> Result<RunPage, Error> {
        assert!(bytes >= size_of::<Run>());
        // SAFETY: a new mapping.
        let address = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                vcpu.as_raw_fd(),
                0,
            )
        };
        if address == libc::MAP_FAILED {
            return Err(Error::last_os_error());
        }
        Ok(RunPage { address, bytes })
    }

    /// Why the vCPU stopped.
    fn exit(&self) -> (u32, [u64; EXIT_WORDS]) {
        let run = self.address.cast::<Run>();
        // SAFETY: the mapping is large enough, and the vCPU does not run.
        unsafe {
            (
                (&raw const (*run).exit_reason).read_volatile(),
                (&raw const (*run).exit).read_volatile(),
            )
        }
    }
}

impl Drop for RunPage {
    fn drop(&mut self) {
        // SAFETY: mapped by `map`, and nothing refers to it any more.
        unsafe { libc::munmap(self.address, self.bytes) };
    }
}

/// Whether an exit is the doorbell. The next `KVM_RUN` completes the instruction.
fn is_doorbell(reason: u32, exit: &[u64; EXIT_WORDS]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // The `io` member's first word: direction, size, port and count.
        const OUT: u64 = 1;
        let (direction, port) = (exit[0] & 0xff, exit[0] >> 16 & 0xffff);
        reason == KVM_EXIT_IO && direction == OUT && port == super::monitor::DOORBELL_PORT as u64
    }
    #[cfg(target_arch = "aarch64")]
    {
        // The `mmio` member starts with the physical address.
        reason == KVM_EXIT_MMIO && exit[0] == DOORBELL_PHYSICAL
    }
}

/// Where no `PhysicalSpace` places anything.
#[cfg(target_arch = "aarch64")]
const DOORBELL_PHYSICAL: u64 = 0;

pub(crate) struct Platform {
    run: RunPage,
    vcpu: OwnedFd,
    vm: OwnedFd,
    /// What each memory slot has.
    slots: Vec<Option<Region>>,
}

impl Platform {
    fn set_slot(&self, slot: usize, region: &Region, bytes: u64) -> Result<(), Unavailable> {
        let argument = UserspaceMemoryRegion {
            slot: slot as u32,
            // The VM's own tables say what is read-only.
            flags: 0,
            guest_physical: region.physical,
            bytes,
            host: region.host,
        };
        let argument = &raw const argument as u64;
        // SAFETY: the request reads this structure. If the process unmaps the memory, `KVM_RUN`
        // fails when the VM touches it, and nothing worse.
        unsafe { ioctl(self.vm.as_raw_fd(), KVM_SET_USER_MEMORY_REGION, argument) }
            .map(|_| ())
            .map_err(failed("KVM_SET_USER_MEMORY_REGION"))
    }
}

impl super::Platform for Platform {
    const MAP_GRANULE: u64 = 4096;
    // `hvc` would be cheaper to emit, but KVM hands an unknown hypercall to user space only with
    // SMCCC filters (Linux 6.4), and answers it itself before that. A store outside the memory
    // slots is a KVM_EXIT_MMIO on every version.
    #[cfg(target_arch = "aarch64")]
    const DOORBELL: super::monitor::Doorbell = super::monitor::Doorbell::Store(DOORBELL_PHYSICAL);

    fn map_granule() -> u64 {
        // SAFETY: takes a number and touches no memory.
        unsafe { libc::sysconf(libc::_SC_PAGESIZE) as u64 }
    }

    type Space = PhysicalSpace;

    fn space() -> Result<PhysicalSpace, Unavailable> {
        let (bits, _) = physical_bits(&open()?)?;
        Ok(PhysicalSpace::new(bits))
    }

    fn new(state: &VcpuState) -> Result<Self, Unavailable> {
        let kvm = open()?;
        let (_, machine) = physical_bits(&kvm)?;
        // SAFETY: the first two take a number and return a new descriptor, which is ours. The last
        // takes nothing.
        let (vm, vcpu, run_bytes) = unsafe {
            #[allow(clippy::useless_conversion)]
            let machine = u64::from(machine);
            let vm = ioctl(kvm.as_raw_fd(), KVM_CREATE_VM, machine);
            let vm = OwnedFd::from_raw_fd(vm.map_err(failed("KVM_CREATE_VM"))?);
            let vcpu = ioctl(vm.as_raw_fd(), KVM_CREATE_VCPU, 0);
            let vcpu = OwnedFd::from_raw_fd(vcpu.map_err(failed("KVM_CREATE_VCPU"))?);
            let bytes = ioctl(kvm.as_raw_fd(), KVM_GET_VCPU_MMAP_SIZE, 0);
            (vm, vcpu, bytes.map_err(failed("KVM_GET_VCPU_MMAP_SIZE"))?)
        };
        let run = RunPage::map(&vcpu, run_bytes as usize).map_err(failed("the vCPU's mmap"))?;
        #[cfg(target_arch = "x86_64")]
        x64::set_state(kvm.as_raw_fd(), vcpu.as_raw_fd(), state)?;
        #[cfg(target_arch = "aarch64")]
        a64::set_state(vm.as_raw_fd(), vcpu.as_raw_fd(), state)
            .map_err(failed("the vCPU's registers"))?;
        Ok(Platform {
            run,
            vcpu,
            vm,
            slots: Vec::new(),
        })
    }

    fn map(&mut self, region: &Region) -> Result<(), Unavailable> {
        let free = self.slots.iter().position(Option::is_none);
        let slot = free.unwrap_or(self.slots.len());
        self.set_slot(slot, region, region.length)?;
        if slot == self.slots.len() {
            self.slots.push(None);
        }
        self.slots[slot] = Some(*region);
        Ok(())
    }

    fn unmap(&mut self, region: &Region) -> Result<(), Unavailable> {
        let slot = self
            .slots
            .iter()
            .position(|mapped| mapped.as_ref() == Some(region))
            .expect("only what was mapped is unmapped");
        // A slot of no size is deleted.
        self.set_slot(slot, region, 0)?;
        self.slots[slot] = None;
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        // SAFETY: takes no argument. The memory the vCPU writes is what `map` was given.
        while let Err(error) = unsafe { ioctl(self.vcpu.as_raw_fd(), KVM_RUN, 0) } {
            // A signal, whose handler has run. EAGAIN is a passing want of the kernel's.
            if !matches!(error.raw_os_error(), Some(libc::EINTR | libc::EAGAIN)) {
                return Err(format!("KVM_RUN: {error}"));
            }
        }
        let (reason, exit) = self.run.exit();
        if is_doorbell(reason, &exit) {
            return Ok(());
        }
        let error = format!("KVM exit {reason} with {exit:x?}");
        #[cfg(target_arch = "x86_64")]
        let error = error + ", " + &x64::describe(self.vcpu.as_raw_fd());
        Err(error)
    }
}

#[cfg(test)]
mod tests {
    use super::super::HostMemory;
    use super::super::tests::vm_or_skip;

    /// What a slot has is replaced as jump caches and the `Cpu` move; there are only so many.
    #[test]
    fn slots_of_regions_that_went_are_used_again() {
        const PAGE: usize = 1 << 16;
        let Some(mut vm) = vm_or_skip() else { return };
        let memory = super::super::Memory::new(8 * PAGE);
        let mut most = 0;
        for round in 0..100 {
            let host = memory.base() as u64 + (round % 4 * 2 * PAGE as u64);
            let regions = [
                (HostMemory::Cpu, host, 100),
                (HostMemory::Tlb, host + PAGE as u64, 100),
            ];
            vm.set_regions(&regions).unwrap();
            most = most.max(vm.platform().slots.len());
        }
        // The tables, the monitor and the two.
        assert_eq!(most, 4);
    }

    /// Open descriptors of KVM's in this process, other tests' among them.
    fn descriptors() -> usize {
        let entries = std::fs::read_dir("/proc/self/fd").unwrap().flatten();
        entries
            .filter_map(|entry| std::fs::read_link(entry.path()).ok())
            .filter(|target| target.to_string_lossy().contains("kvm"))
            .count()
    }

    #[test]
    fn dropped_vms_close_their_descriptors() {
        /// Far more than other tests' VMs on as many threads as there may be.
        const VMS: usize = 60;
        if vm_or_skip().is_none() {
            return;
        }
        let before = descriptors();
        for _ in 0..VMS {
            drop(vm_or_skip());
        }
        assert!(descriptors() < before + VMS);
        // And a VM does have some, by a name this looks for.
        let vm = vm_or_skip();
        assert!(descriptors() >= 2);
        drop(vm);
    }
}
