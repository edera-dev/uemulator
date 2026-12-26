//! Hypervisor.framework and the few Mach calls, by hand. The names and numbers are those of
//! `Hypervisor/hv_base.h`, `hv_error.h`, `hv_kern_types.h` (arm64), `hv.h` and `hv_vmx.h` (Intel)
//! in the macOS 11.3 and 13.3 SDKs, compared with what QEMU (`target/arm/hvf`,
//! `target/i386/hvf`) uses.
//!
//! Linking against the framework needs macOS 10.10 on Intel and 11.0 on Apple Silicon, which is
//! every one Rust runs on. What came later is looked up at run time (`later`).

use core::ffi::{CStr, c_void};

/// `hv_return_t`.
pub(super) type Return = i32;
pub(super) const HV_SUCCESS: Return = 0;
/// `err_common_hypervisor`; the errors count from it.
const HV_ERROR_BASE: Return = 0xfae9_4000_u32 as i32;
pub(super) const HV_ERROR: Return = HV_ERROR_BASE | 0x1;
pub(super) const HV_BUSY: Return = HV_ERROR_BASE | 0x2;
pub(super) const HV_BAD_ARGUMENT: Return = HV_ERROR_BASE | 0x3;
pub(super) const HV_NO_RESOURCES: Return = HV_ERROR_BASE | 0x5;
pub(super) const HV_NO_DEVICE: Return = HV_ERROR_BASE | 0x6;
pub(super) const HV_DENIED: Return = HV_ERROR_BASE | 0x7;
pub(super) const HV_UNSUPPORTED: Return = HV_ERROR_BASE | 0xf;

/// `hv_memory_flags_t`.
pub(super) const HV_MEMORY_READ: u64 = 1 << 0;
pub(super) const HV_MEMORY_WRITE: u64 = 1 << 1;
pub(super) const HV_MEMORY_EXEC: u64 = 1 << 2;

#[link(name = "Hypervisor", kind = "framework")]
unsafe extern "C" {
    pub fn hv_vm_destroy() -> Return;
    pub fn hv_vm_map(host: *mut c_void, physical: u64, size: usize, flags: u64) -> Return;
    pub fn hv_vm_unmap(physical: u64, size: usize) -> Return;
}

/// `mach/kern_return.h`.
pub(super) const KERN_SUCCESS: i32 = 0;
pub(super) const KERN_INVALID_ADDRESS: i32 = 1;
pub(super) const KERN_INVALID_ARGUMENT: i32 = 4;

/// `vm_region_submap_short_info_data_64_t` of `mach/vm_region.h`, which has 4-byte packing.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Default)]
pub(super) struct RegionInfo {
    pub protection: i32,
    pub max_protection: i32,
    pub inheritance: u32,
    pub offset: u64,
    pub user_tag: u32,
    pub ref_count: u32,
    pub shadow_depth: u16,
    pub external_pager: u8,
    pub share_mode: u8,
    pub is_submap: i32,
    pub behavior: i32,
    pub object_id: u32,
    pub user_wired_count: u16,
    pub flags: u16,
}
/// `VM_REGION_SUBMAP_SHORT_INFO_COUNT_64`: the size in 32-bit words.
pub(super) const REGION_INFO_WORDS: u32 = 12;
const _: () = assert!(size_of::<RegionInfo>() == 4 * REGION_INFO_WORDS as usize);

unsafe extern "C" {
    pub static mach_task_self_: u32;
    pub fn mach_vm_region_recurse(
        task: u32,
        address: *mut u64,
        size: *mut u64,
        depth: *mut u32,
        info: *mut RegionInfo,
        count: *mut u32,
    ) -> i32;
    pub fn mach_vm_protect(
        task: u32,
        address: u64,
        size: u64,
        set_maximum: i32,
        protection: i32,
    ) -> i32;
}

/// The address of a function that older systems lack.
#[cfg(target_arch = "aarch64")]
pub(super) fn later(name: &CStr) -> Option<*mut c_void> {
    // SAFETY: a valid name; the framework is linked, so it is among the loaded images.
    let function = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
    (!function.is_null()).then_some(function)
}

/// An integer `sysctl`, or `None` if the system has none of that name.
pub(super) fn sysctl(name: &CStr) -> Option<i32> {
    let mut value = 0i32;
    let mut size = size_of::<i32>();
    // SAFETY: `size` is the size of `value`.
    let result = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&raw mut value).cast(),
            &mut size,
            core::ptr::null_mut(),
            0,
        )
    };
    (result == 0 && size == size_of::<i32>()).then_some(value)
}
