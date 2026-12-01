//! The JIT's code buffer: pages the firmware hands out as `EfiLoaderCode`, the memory type it
//! keeps executable. The library cannot allocate executable memory on UEFI itself (it has no
//! firmware access), so it asks through `MachineConfig::code_memory`.

use alloc::boxed::Box;
use core::ptr::NonNull;

use uefi::boot::{self, AllocateType, MemoryType};
use uefi::mem::memory_map::MemoryAttribute;
use uefi::proto::security::MemoryProtection;
use uemulator::CodeMemory;

const PAGE_SIZE: usize = 4096;

pub struct LoaderCodePages {
    base: NonNull<u8>,
    pages: usize,
}

// The pages belong to this value alone until it is dropped; the library writes code into them
// under its own lock and every vCPU thread executes from them.
unsafe impl Send for LoaderCodePages {}
unsafe impl Sync for LoaderCodePages {}

unsafe impl CodeMemory for LoaderCodePages {
    fn base(&self) -> *mut u8 {
        self.base.as_ptr()
    }

    fn size(&self) -> usize {
        self.pages * PAGE_SIZE
    }
}

impl Drop for LoaderCodePages {
    fn drop(&mut self) {
        // Nothing to report a failure to; the pages are lost until the next boot at worst.
        let _ = unsafe { boot::free_pages(self.base, self.pages) };
    }
}

/// `bytes` of read-write-execute memory, or `None` when the firmware refuses.
///
/// EDK2's default no-execute policy (`PcdDxeNxMemoryProtectionPolicy`) leaves `EfiLoaderCode`
/// executable and writable, but firmware with the memory attribute protocol (EDK2 since 2023,
/// and what Windows-certified arm64 firmware ships) may map new pages read-only or no-execute, so
/// both attributes are cleared where the protocol exists. Without it the library's own probe
/// (`sys::runs_code`) finds out before any guest code is translated: an `EfiLoaderCode` page
/// that will not execute faults once, there, rather than mid-boot.
pub fn allocate(bytes: usize) -> Option<Box<dyn CodeMemory>> {
    let pages = bytes.div_ceil(PAGE_SIZE);
    let base = boot::allocate_pages(AllocateType::AnyPages, MemoryType::LOADER_CODE, pages).ok()?;
    let memory = LoaderCodePages { base, pages };
    if let Ok(handle) = boot::get_handle_for_protocol::<MemoryProtection>()
        && let Ok(protection) = boot::open_protocol_exclusive::<MemoryProtection>(handle)
    {
        // UEFI identity-maps memory, so the address is also the physical one the protocol takes.
        let start = base.as_ptr() as u64;
        let range = start..start + memory.size() as u64;
        protection
            .clear_memory_attributes(
                range,
                MemoryAttribute::READ_ONLY | MemoryAttribute::EXECUTE_PROTECT,
            )
            .ok()?;
    }
    Some(Box::new(memory))
}
