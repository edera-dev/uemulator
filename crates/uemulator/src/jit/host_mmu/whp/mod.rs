//! The `Platform` of the Windows Hypervisor Platform (WHP): one partition with one processor for
//! each vCPU, no interrupt controller to speak of and no exits but the ones it always makes.
//!
//! **Nobody has run this on Windows.** What is written from documentation and from other VMMs
//! says so where it matters. The sources are `windows-sys` (generated from the x64 SDK headers,
//! wrong on arm64 for everything `a64.rs` defines), the arm64 half of mingw-w64's
//! `winhvplatformdefs.h`, Microsoft's OpenVMM (`vm/whp`, `vmm_core/virt_whp`) and QEMU
//! (`target/{i386,arm}/whpx`). `x64.rs` is compared with `windows-sys` at compile time.
//!
//! The architectures' halves know no Windows types and the calls go through `Api`, so tests on
//! any host drive all of it against a fake.
//!
//! Host memory: WHP takes any committed pages of the process, touched or not, and finds a page
//! that is not there yet itself; `Partition::provide` is for the versions that hand such an
//! access back. Pages that are reserved but not committed do not work on arm64 (OpenVMM's
//! `supports_memory_fault_resolution`). The library has none: guest RAM and the block validity
//! table are `alloc_zeroed`, which is `VirtualAlloc(MEM_COMMIT)` underneath, and so is the code
//! buffer.

#[cfg(any(target_arch = "aarch64", test))]
mod a64;
mod api;
#[cfg(any(target_arch = "x86_64", test))]
mod x64;

#[cfg(target_arch = "aarch64")]
use a64 as arch;
#[cfg(target_arch = "x86_64")]
use x64 as arch;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ffi::c_void;
use core::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use super::{Region, Unavailable, VcpuState};
use api::{Api, HRESULT, PartitionHandle, error_text};

/// The partition's only processor.
const PROCESSOR: u32 = 0;

const PAGE_SIZE: u64 = 4096;

/// `WHV_PARTITION_PROPERTY_CODE`: a `u32`.
const PROPERTY_PROCESSOR_COUNT: i32 = 0x1fff;

/// `WHV_MAP_GPA_RANGE_FLAGS`.
const MAP_READ: i32 = 1;
const MAP_WRITE: i32 = 2;
const MAP_EXECUTE: i32 = 4;

/// `WHV_ADVISE_GPA_RANGE_CODE`.
const ADVISE_POPULATE: i32 = 0;

/// `WHV_MEMORY_ACCESS_TYPE`.
const ACCESS_READ: i32 = 0;
const ACCESS_WRITE: i32 = 1;

/// How often in a row the same page may be handed back as missing before it is an error.
const PROVIDE_ATTEMPTS: u32 = 16;

/// `WHV_REGISTER_VALUE`. The interface wants 16-byte alignment, which `windows-sys` 0.101 leaves
/// out of its definition.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RegisterValue([u64; 2]);

impl From<u64> for RegisterValue {
    fn from(value: u64) -> Self {
        RegisterValue([value, 0])
    }
}

/// What an exit of the processor means here.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Exit {
    /// The doorbell. The exit leaves the program counter at its instruction: it is to go on at
    /// `resume`.
    Doorbell { resume: u64 },
    /// The host wanted the thread back, nothing happened.
    Again,
    /// An access the partition's physical address space did not allow: a page of a region that
    /// the hypervisor has not mapped yet, or a bug.
    Memory { physical: u64, write: bool },
    /// Everything else, for the log.
    Other(String),
}

pub(crate) struct Platform {
    partition: Partition,
    /// Written by every run. Large, so not on the stack of a loop that runs all the time.
    context: arch::ExitContext,
}

/// A partition and, once `create_processor` has been called, its processor.
struct Partition {
    api: Api,
    handle: PartitionHandle,
    has_processor: bool,
    regions: Vec<Region>,
    /// The page last asked for with `Exit::Memory` and how often in a row.
    missing: (u64, u32),
}

/// `WHV_MEMORY_RANGE_ENTRY`.
#[repr(C)]
struct MemoryRange {
    physical: u64,
    length: u64,
}

/// `WHV_ADVISE_GPA_RANGE_POPULATE`.
#[repr(C)]
struct Populate {
    flags: u32,
    access: i32,
}

impl Partition {
    /// A partition that is configured but not set up: `set_up` comes after the properties.
    fn new(api: Api) -> Result<Partition, Unavailable> {
        let mut handle = 0;
        check("WHvCreatePartition", unsafe {
            (api.create_partition)(&mut handle)
        })?;
        let partition = Partition {
            api,
            handle,
            has_processor: false,
            regions: Vec::new(),
            missing: (0, 0),
        };
        partition.set_property(PROPERTY_PROCESSOR_COUNT, &1u32)?;
        Ok(partition)
    }

    fn set_property<T>(&self, code: i32, value: &T) -> Result<(), Unavailable> {
        let result = unsafe {
            (self.api.set_partition_property)(
                self.handle,
                code,
                core::ptr::from_ref(value).cast(),
                size_of::<T>() as u32,
            )
        };
        if result < 0 {
            return Err(Unavailable(format!(
                "the Windows Hypervisor Platform refused partition property {code:#x}: {}",
                error_text(result)
            )));
        }
        Ok(())
    }

    fn set_up(&self) -> Result<(), Unavailable> {
        check("WHvSetupPartition", unsafe {
            (self.api.set_up_partition)(self.handle)
        })
    }

    fn create_processor(&mut self) -> Result<(), Unavailable> {
        check("WHvCreateVirtualProcessor", unsafe {
            (self.api.create_processor)(self.handle, PROCESSOR, 0)
        })?;
        self.has_processor = true;
        Ok(())
    }

    fn set_registers(&self, registers: &[(u32, RegisterValue)]) -> HRESULT {
        // The interface takes the names and the values as two arrays.
        let names: Vec<u32> = registers.iter().map(|register| register.0).collect();
        let values: Vec<RegisterValue> = registers.iter().map(|register| register.1).collect();
        unsafe {
            (self.api.set_registers)(
                self.handle,
                PROCESSOR,
                names.as_ptr(),
                names.len() as u32,
                values.as_ptr().cast(),
            )
        }
    }

    /// Moves the processor's program counter past the doorbell. WHP has no way to do that as
    /// part of the next run, so each ring costs a second call.
    fn resume_at(&self, program_counter: u64) -> Result<(), String> {
        let value = RegisterValue::from(program_counter);
        let result = unsafe {
            (self.api.set_registers)(
                self.handle,
                PROCESSOR,
                &arch::PROGRAM_COUNTER,
                1,
                core::ptr::from_ref(&value).cast(),
            )
        };
        if result < 0 {
            return Err(format!(
                "the program counter could not be set: {}",
                error_text(result)
            ));
        }
        Ok(())
    }

    fn map(&mut self, region: &Region) -> Result<(), Unavailable> {
        let mut flags = MAP_READ;
        if region.writable {
            flags |= MAP_WRITE;
        }
        if region.executable {
            flags |= MAP_EXECUTE;
        }
        let result = unsafe {
            (self.api.map_range)(
                self.handle,
                region.host as *const c_void,
                region.physical,
                region.length,
                flags,
            )
        };
        if result < 0 {
            return Err(Unavailable(format!(
                "WHvMapGpaRange of {:#x} bytes at {:#x} failed: {}",
                region.length,
                region.physical,
                error_text(result)
            )));
        }
        self.regions.push(*region);
        Ok(())
    }

    fn unmap(&mut self, region: &Region) -> Result<(), Unavailable> {
        check("WHvUnmapGpaRange", unsafe {
            (self.api.unmap_range)(self.handle, region.physical, region.length)
        })?;
        self.regions
            .retain(|mapped| mapped.physical != region.physical);
        Ok(())
    }

    /// Makes a page of a region present for an access that exited because it was not. Touching it
    /// in the process commits it (and copies it on a write to the shared zero page); the
    /// populate call then puts it into the partition, for which running again may be enough.
    fn provide(&mut self, physical: u64, write: bool) -> Result<(), String> {
        let page = physical & !(PAGE_SIZE - 1);
        let region = self
            .regions
            .iter()
            .find(|region| {
                physical
                    .checked_sub(region.physical)
                    .is_some_and(|offset| offset < region.length)
            })
            .filter(|region| region.writable || !write)
            .ok_or_else(|| {
                let kind = if write { "write to" } else { "read of" };
                format!("{kind} physical {physical:#x}, which is not mapped for it")
            })?;
        let attempts = if self.missing.0 == page {
            self.missing.1 + 1
        } else {
            1
        };
        self.missing = (page, attempts);
        if attempts > PROVIDE_ATTEMPTS {
            return Err(format!("physical {page:#x} does not become present"));
        }
        // Other threads may use the page: an atomic write that changes nothing.
        let byte = (region.host + (page - region.physical)) as *const AtomicU8;
        unsafe {
            if write {
                (*byte).fetch_or(0, Ordering::Relaxed);
            } else {
                (*byte).load(Ordering::Relaxed);
            }
        }
        if let Some(advise_range) = self.api.advise_range {
            let range = MemoryRange {
                physical: page,
                length: PAGE_SIZE,
            };
            let populate = Populate {
                flags: 0,
                access: if write { ACCESS_WRITE } else { ACCESS_READ },
            };
            // A failure shows as the same exit again.
            unsafe {
                advise_range(
                    self.handle,
                    core::ptr::from_ref(&range).cast(),
                    1,
                    ADVISE_POPULATE,
                    core::ptr::from_ref(&populate).cast(),
                    size_of::<Populate>() as u32,
                );
            }
        }
        Ok(())
    }
}

impl Drop for Partition {
    fn drop(&mut self) {
        unsafe {
            if self.has_processor {
                (self.api.delete_processor)(self.handle, PROCESSOR);
            }
            (self.api.delete_partition)(self.handle);
        }
    }
}

fn check(call: &str, result: HRESULT) -> Result<(), Unavailable> {
    if result < 0 {
        return Err(Unavailable(format!(
            "{call} failed: {}",
            error_text(result)
        )));
    }
    Ok(())
}

impl Platform {
    fn with_api(api: Api, state: &VcpuState) -> Result<Self, Unavailable> {
        let mut partition = Partition::new(api)?;
        arch::configure(&partition)?;
        partition.set_up()?;
        partition.create_processor()?;
        let result = partition.set_registers(&arch::initial_registers(state));
        if result < 0 {
            return Err(Unavailable(format!(
                "the processor's initial registers were refused: {}",
                error_text(result)
            )));
        }
        arch::set_optional_registers(&partition);
        Ok(Platform {
            partition,
            context: arch::ExitContext::new(),
        })
    }
}

impl super::Platform for Platform {
    const MAP_GRANULE: u64 = PAGE_SIZE;

    #[cfg(target_arch = "aarch64")]
    const DOORBELL: super::monitor::Doorbell = a64::DOORBELL;

    fn physical_bits() -> Result<u32, Unavailable> {
        // Asked for every region, and an answer takes a partition on arm64. No answer is asked
        // for again: the feature can be turned on.
        static KNOWN: AtomicU32 = AtomicU32::new(0);
        let known = KNOWN.load(Ordering::Relaxed);
        if known != 0 {
            return Ok(known);
        }
        let api = Api::load()?;
        api.require_hypervisor()?;
        let bits = arch::physical_bits(&api)?;
        KNOWN.store(bits, Ordering::Relaxed);
        Ok(bits)
    }

    fn new(state: &VcpuState) -> Result<Self, Unavailable> {
        Platform::with_api(Api::load()?, state)
    }

    fn map(&mut self, region: &Region) -> Result<(), Unavailable> {
        arch::check_region(region)?;
        self.partition.map(region)
    }

    fn unmap(&mut self, region: &Region) -> Result<(), Unavailable> {
        self.partition.unmap(region)
    }

    fn run(&mut self) -> Result<(), String> {
        loop {
            let result = unsafe {
                (self.partition.api.run_processor)(
                    self.partition.handle,
                    PROCESSOR,
                    core::ptr::from_mut(&mut self.context).cast(),
                    size_of::<arch::ExitContext>() as u32,
                )
            };
            if result < 0 {
                return Err(format!(
                    "WHvRunVirtualProcessor failed: {}",
                    error_text(result)
                ));
            }
            match self.context.exit() {
                Exit::Doorbell { resume } => {
                    self.partition.missing = (0, 0);
                    return self.partition.resume_at(resume);
                }
                Exit::Again => {}
                Exit::Memory { physical, write } => self
                    .partition
                    .provide(physical, write)
                    .map_err(|error| format!("{error} at pc {:#x}", self.context.pc()))?,
                Exit::Other(what) => {
                    return Err(format!("{what} at pc {:#x}", self.context.pc()));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
