//! The process's one VM: who uses it, and what is mapped into it.
//!
//! This is the exception to the library having no global mutable state: Hypervisor.framework's VM
//! belongs to the process, and two machines that know nothing of each other have to share it.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::ffi::{self, Return};
use super::memory::{self, Admission};
use crate::jit::host_mmu::physical::PhysicalSpace;
use crate::jit::host_mmu::{Region, Space as _, Unavailable};
use crate::sys::code_copy::{self, CodeCopy};

struct Process {
    /// `Space`s there are. The VM goes with the last.
    users: usize,
    /// vCPUs that could not be destroyed (`strand_vcpu`), which keep the VM for good.
    stranded: usize,
    vm: Option<Vm>,
}

struct Vm {
    places: PhysicalSpace,
    /// By physical address.
    mapped: BTreeMap<u64, Mapped>,
}

struct Mapped {
    region: Region,
    /// 0 if it could not be unmapped: what is there may be of a machine long gone.
    users: usize,
    /// The kernel's names for the memory (`memory::refusal`).
    objects: Vec<u32>,
    /// Keeps the memory if it is a code buffer's copy.
    _copy: Option<Arc<CodeCopy>>,
}

/// The vCPUs of a machine have one place for memory at least this large (its RAM, the code
/// buffer), or a few would fill the physical space, which has 36 bits on some Macs. Less than this
/// comes and goes with a vCPU, and may be other memory by the time another vCPU has it.
const SHARED_BYTES: u64 = 8 << 20;

static PROCESS: Mutex<Process> = Mutex::new(Process {
    users: 0,
    stranded: 0,
    vm: None,
});

fn process() -> MutexGuard<'static, Process> {
    PROCESS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A call of the framework that has to work.
pub(super) fn check(result: Return, what: &str) -> Result<(), Unavailable> {
    let why = match result {
        ffi::HV_SUCCESS => return Ok(()),
        ffi::HV_DENIED => {
            "the program lacks the com.apple.security.hypervisor entitlement; \
             hack/apple/sign-hypervisor.sh signs a build of uemulator with it"
        }
        ffi::HV_BUSY => "busy",
        ffi::HV_BAD_ARGUMENT => "bad argument",
        ffi::HV_NO_RESOURCES => "no resources",
        ffi::HV_NO_DEVICE => "no hypervisor on this Mac",
        ffi::HV_UNSUPPORTED => "not supported by this Mac",
        ffi::HV_ERROR => "unspecified error",
        _ => "unknown error",
    };
    Err(Unavailable(format!(
        "Hypervisor.framework: {what}: {why} ({:#x})",
        result as u32
    )))
}

fn supported() -> Result<(), Unavailable> {
    // 1 in a process that Rosetta translates; the framework is not there for those.
    if ffi::sysctl(c"sysctl.proc_translated") == Some(1) {
        return Err(Unavailable(
            "an Intel program under Rosetta cannot use Hypervisor.framework".into(),
        ));
    }
    if ffi::sysctl(c"kern.hv_support") != Some(1) {
        return Err(Unavailable(
            "macOS says that this Mac has no hypervisor (sysctl kern.hv_support)".into(),
        ));
    }
    Ok(())
}

/// One user's share of the physical space, and its claim on the VM.
pub(crate) struct Space {
    reserved: Vec<(u64, u64)>,
}

pub(super) fn space() -> Result<Space, Unavailable> {
    let mut process = process();
    if process.vm.is_none() {
        supported()?;
        let (result, address_bits) = create_vm()?;
        if result == ffi::HV_BUSY {
            return Err(Unavailable(
                "the program already has a VM of Hypervisor.framework, and there can be only one"
                    .into(),
            ));
        }
        check(result, "hv_vm_create")?;
        process.vm = Some(Vm {
            places: PhysicalSpace::new(address_bits),
            mapped: BTreeMap::new(),
        });
    }
    process.users += 1;
    Ok(Space {
        reserved: Vec::new(),
    })
}

/// Makes the VM, and says how many bits its physical addresses have.
#[cfg(target_arch = "aarch64")]
fn create_vm() -> Result<(Return, u32), Unavailable> {
    use core::ffi::c_void;
    use core::mem::transmute;

    unsafe extern "C" {
        fn hv_vm_create(configuration: *mut c_void) -> Return;
        fn os_release(object: *mut c_void);
    }
    /// What there is without a configuration, that is, before macOS 13 (`hv_vm_config.h`).
    const DEFAULT_BITS: u32 = 36;
    /// One TiB; more would need nothing but larger tables in the hypervisor.
    const ENOUGH_BITS: u32 = 40;

    let without = || (unsafe { hv_vm_create(core::ptr::null_mut()) }, DEFAULT_BITS);
    let (Some(create), Some(maximum), Some(set)) = (
        ffi::later(c"hv_vm_config_create"),
        ffi::later(c"hv_vm_config_get_max_ipa_size"),
        ffi::later(c"hv_vm_config_set_ipa_size"),
    ) else {
        return Ok(without());
    };
    // SAFETY: the signatures of `hv_vm_config.h`.
    let (create, maximum, set) = unsafe {
        (
            transmute::<*mut c_void, unsafe extern "C" fn() -> *mut c_void>(create),
            transmute::<*mut c_void, unsafe extern "C" fn(*mut u32) -> Return>(maximum),
            transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, u32) -> Return>(set),
        )
    };
    let mut bits = 0;
    // SAFETY: as declared; the configuration is released once.
    unsafe {
        check(maximum(&mut bits), "hv_vm_config_get_max_ipa_size")?;
        let bits = bits.min(ENOUGH_BITS);
        if bits <= DEFAULT_BITS {
            return Ok(without());
        }
        let configuration = create();
        if configuration.is_null() {
            return Ok(without());
        }
        let set = check(set(configuration, bits), "hv_vm_config_set_ipa_size");
        let result = set.map(|()| (hv_vm_create(configuration), bits));
        os_release(configuration);
        result
    }
}

#[cfg(target_arch = "x86_64")]
fn create_vm() -> Result<(Return, u32), Unavailable> {
    unsafe extern "C" {
        fn hv_vm_create(flags: u64) -> Return;
    }
    // The VM's page tables may not name more physical address bits than the CPU has.
    // SAFETY: `HV_VM_DEFAULT`.
    Ok((unsafe { hv_vm_create(0) }, super::x64::address_bits()))
}

impl crate::jit::host_mmu::Space for Space {
    fn reserve(&mut self, host: u64, length: u64) -> Result<u64, Unavailable> {
        let mut process = process();
        let vm = process.vm.as_mut().ok_or_else(no_vm)?;
        let physical = if length >= SHARED_BYTES {
            vm.places.reserve_shared(host, length)?
        } else {
            vm.places.reserve(host, length)?
        };
        self.reserved.push((physical, length));
        Ok(physical)
    }

    fn release(&mut self, physical: u64, length: u64) {
        let reserved = &mut self.reserved;
        if let Some(index) = reserved.iter().position(|&it| it == (physical, length)) {
            reserved.swap_remove(index);
            if let Some(vm) = &mut process().vm {
                vm.release(physical, length);
            }
        }
    }
}

impl Drop for Space {
    fn drop(&mut self) {
        let mut process = process();
        if let Some(vm) = &mut process.vm {
            for (physical, length) in self.reserved.drain(..) {
                vm.release(physical, length);
            }
        }
        process.users -= 1;
        if process.users == 0 && process.stranded == 0 && process.vm.is_some() {
            // SAFETY: every vCPU was destroyed by its `Platform`, which is dropped before this.
            let result = unsafe { ffi::hv_vm_destroy() };
            // If that fails the VM is still there, for whoever is next.
            if result == ffi::HV_SUCCESS {
                process.vm = None;
            }
        }
    }
}

fn no_vm() -> Unavailable {
    Unavailable("Hypervisor.framework: the VM is gone".into())
}

impl Vm {
    fn release(&mut self, physical: u64, length: u64) {
        // Something that could not be unmapped must not meet another mapping there.
        if !self.mapped.contains_key(&physical) || self.places.users(physical) > 1 {
            self.places.release(physical, length);
        }
    }
}

/// One vCPU stays behind in the VM, so the VM does too.
pub(super) fn strand_vcpu() {
    process().stranded += 1;
}

/// Maps `region`, or notes one more user of it: the vCPUs of a machine share its RAM and code.
pub(super) fn map(region: &Region) -> Result<(), Unavailable> {
    let mut process = process();
    let vm = process.vm.as_mut().ok_or_else(no_vm)?;
    let mut host = region.host;
    let mut copy = None;
    // The monitor's code is in plain memory and has no copy.
    if region.executable
        && let Some(buffer) = code_copy::find(region.host, region.length)
    {
        host = buffer
            .address_of(region.host)
            .ok_or_else(|| Unavailable("no memory for a copy of the generated code".into()))?;
        copy = Some(buffer);
    }
    if let Some(mapped) = vm.mapped.get_mut(&region.physical) {
        // The VM has the memory that was at the address when it was mapped, not the address. An
        // object lives for as long as the VM has it, so another cannot have its name.
        let same = mapped.users != 0
            && mapped.region == *region
            && mapped.objects == memory::objects(host, region.length)?;
        if !same {
            return Err(Unavailable(format!(
                "the place of {region:x?} still has {:x?}",
                mapped.region
            )));
        }
        mapped.users += 1;
        return Ok(());
    }
    let before: Vec<u32> = vm
        .mapped
        .values()
        .flat_map(|mapped| mapped.objects.iter().copied())
        .collect();
    let admission = Admission::new(host, region.length, region.executable, &before)?;
    let mut flags = ffi::HV_MEMORY_READ;
    if region.writable {
        flags |= ffi::HV_MEMORY_WRITE;
    }
    if region.executable {
        flags |= ffi::HV_MEMORY_EXEC;
    }
    // SAFETY: `admission` says that the memory is there, and is of a kind a VM may have.
    let result = unsafe {
        ffi::hv_vm_map(
            host as *mut _,
            region.physical,
            region.length as usize,
            flags,
        )
    };
    check(result, "hv_vm_map")?;
    let sealed = if region.executable {
        admission.seal()
    } else {
        Ok(())
    };
    // Asked now, because untouched memory gets its object only when it is mapped.
    let objects = sealed.and_then(|()| memory::objects(host, region.length));
    let mapped = Mapped {
        region: *region,
        users: 1,
        objects: objects.as_ref().cloned().unwrap_or_default(),
        _copy: copy,
    };
    vm.mapped.insert(region.physical, mapped);
    if let Err(why) = objects {
        let _ = vm.unmap(region);
        return Err(why);
    }
    Ok(())
}

pub(super) fn unmap(region: &Region) -> Result<(), Unavailable> {
    process().vm.as_mut().ok_or_else(no_vm)?.unmap(region)
}

impl Vm {
    fn unmap(&mut self, region: &Region) -> Result<(), Unavailable> {
        let Some(mapped) = self.mapped.get_mut(&region.physical) else {
            return Err(Unavailable(format!("{region:x?} is not mapped")));
        };
        if mapped.users > 1 {
            mapped.users -= 1;
            return Ok(());
        }
        // SAFETY: no vCPU needs the memory any more.
        let result = unsafe { ffi::hv_vm_unmap(region.physical, region.length as usize) };
        if let Err(why) = check(result, "hv_vm_unmap") {
            mapped.users = 0;
            return Err(why);
        }
        self.mapped.remove(&region.physical);
        Ok(())
    }
}
