//! The functions of `WinHvPlatform.dll`, looked up at run time: the DLL is there only where the
//! optional feature "Windows Hypervisor Platform" is on, and a program that imports it does not
//! start elsewhere. So nothing here may call `windows_sys::Win32::System::Hypervisor`'s functions.

use alloc::format;
use alloc::string::String;
use core::ffi::c_void;

use super::super::Unavailable;

/// Negative for a failure.
#[allow(clippy::upper_case_acronyms)]
pub(super) type HRESULT = i32;
pub(super) type PartitionHandle = isize;

type SetPartitionProperty =
    unsafe extern "system" fn(PartitionHandle, i32, *const c_void, u32) -> HRESULT;
type GetPartitionProperty =
    unsafe extern "system" fn(PartitionHandle, i32, *mut c_void, u32, *mut u32) -> HRESULT;
type MapRange =
    unsafe extern "system" fn(PartitionHandle, *const c_void, u64, u64, i32) -> HRESULT;
type AdviseRange = unsafe extern "system" fn(
    PartitionHandle,
    *const c_void,
    u32,
    i32,
    *const c_void,
    u32,
) -> HRESULT;
type SetRegisters =
    unsafe extern "system" fn(PartitionHandle, u32, *const u32, u32, *const c_void) -> HRESULT;

#[derive(Clone, Copy)]
pub(super) struct Api {
    pub get_capability: unsafe extern "system" fn(i32, *mut c_void, u32, *mut u32) -> HRESULT,
    pub create_partition: unsafe extern "system" fn(*mut PartitionHandle) -> HRESULT,
    pub set_up_partition: unsafe extern "system" fn(PartitionHandle) -> HRESULT,
    pub delete_partition: unsafe extern "system" fn(PartitionHandle) -> HRESULT,
    #[cfg_attr(target_arch = "x86_64", allow(dead_code))]
    pub get_partition_property: GetPartitionProperty,
    pub set_partition_property: SetPartitionProperty,
    pub map_range: MapRange,
    pub unmap_range: unsafe extern "system" fn(PartitionHandle, u64, u64) -> HRESULT,
    /// Windows 10 1903 does not have it yet.
    pub advise_range: Option<AdviseRange>,
    pub create_processor: unsafe extern "system" fn(PartitionHandle, u32, u32) -> HRESULT,
    pub delete_processor: unsafe extern "system" fn(PartitionHandle, u32) -> HRESULT,
    pub run_processor: unsafe extern "system" fn(PartitionHandle, u32, *mut c_void, u32) -> HRESULT,
    pub set_registers: SetRegisters,
}

/// `WHvCapabilityCodeHypervisorPresent`: a `BOOL`.
const CAPABILITY_HYPERVISOR_PRESENT: i32 = 0;

/// How to turn it on, for the end of a message.
const HOW_TO_ENABLE: &str = "turn on the Windows feature \"Windows Hypervisor Platform\" (Turn \
     Windows features on or off, or `dism /online /enable-feature /featurename:HypervisorPlatform \
     /all` as administrator) and restart Windows";

/// `WHV_E_*` and the ones a user can do something about, and the number of any other.
pub(super) fn error_text(result: HRESULT) -> String {
    let name = match result as u32 {
        0x8007_0005 => "access denied",
        0x8007_000e => "out of memory",
        0x8007_0057 => "invalid argument",
        0x8037_0300 => "unknown capability",
        0x8037_0301 => "insufficient buffer",
        0x8037_0302 => "unknown property",
        0x8037_0303 => "unsupported hypervisor configuration",
        0x8037_0304 => "invalid partition configuration",
        0x8037_0305 => "no such range of physical addresses",
        0x8037_0306 => "the processor exists already",
        0x8037_0307 => "the processor does not exist",
        0x8037_0308 => "invalid processor state",
        0x8037_0309 => "invalid register name",
        0x8037_0310 => "unsupported processor configuration",
        code => return format!("error {code:#010x}"),
    };
    format!("{name} ({:#010x})", result as u32)
}

impl Api {
    /// Reads a capability with a `u32` or `u64` for its value; an older Windows does not know
    /// every one.
    pub fn capability<T: Default>(&self, code: i32) -> Result<T, HRESULT> {
        let mut value = T::default();
        let mut written = 0;
        let result = unsafe {
            (self.get_capability)(
                code,
                core::ptr::from_mut(&mut value).cast(),
                size_of::<T>() as u32,
                &mut written,
            )
        };
        if result < 0 { Err(result) } else { Ok(value) }
    }

    /// The DLL can be there while the hypervisor is not running (no restart yet, virtualization
    /// off in the firmware, `bcdedit /set hypervisorlaunchtype off`).
    pub fn require_hypervisor(&self) -> Result<(), Unavailable> {
        match self.capability::<u32>(CAPABILITY_HYPERVISOR_PRESENT) {
            Ok(0) => Err(Unavailable(format!(
                "the Windows hypervisor is not running: enable virtualization in the computer's \
                 firmware, {HOW_TO_ENABLE}"
            ))),
            Ok(_) => Ok(()),
            Err(result) => Err(Unavailable(format!(
                "the Windows Hypervisor Platform does not answer: {}",
                error_text(result)
            ))),
        }
    }
}

#[cfg(windows)]
mod library {
    use super::{Api, HOW_TO_ENABLE};
    use crate::jit::host_mmu::Unavailable;
    use alloc::format;
    use alloc::vec::Vec;
    use core::ffi::CStr;
    use windows_sys::Win32::Foundation::HMODULE;
    use windows_sys::Win32::System::LibraryLoader::{
        GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
    };

    const LIBRARY: &str = "WinHvPlatform.dll";

    /// The function `name` as the type `F`, which must be a function pointer.
    unsafe fn function<F: Copy>(library: HMODULE, name: &CStr) -> Option<F> {
        const { assert!(size_of::<F>() == size_of::<usize>()) };
        let address = unsafe { GetProcAddress(library, name.as_ptr().cast()) }?;
        Some(unsafe { core::mem::transmute_copy(&address) })
    }

    impl Api {
        /// Only the system directory is searched, so a DLL of that name beside the program or in
        /// the working directory is not run. The library stays loaded: the pointers have no
        /// lifetime.
        pub fn load() -> Result<Api, Unavailable> {
            let name: Vec<u16> = LIBRARY.encode_utf16().chain([0]).collect();
            let library = unsafe {
                LoadLibraryExW(
                    name.as_ptr(),
                    core::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            if library.is_null() {
                return Err(Unavailable(format!(
                    "{LIBRARY} is not there: {HOW_TO_ENABLE}"
                )));
            }
            macro_rules! required {
                ($name:literal) => {
                    unsafe { function(library, $name) }.ok_or_else(|| {
                        Unavailable(format!(
                            "this version of Windows is too old: {LIBRARY} has no {}",
                            $name.to_string_lossy()
                        ))
                    })?
                };
            }
            Ok(Api {
                get_capability: required!(c"WHvGetCapability"),
                create_partition: required!(c"WHvCreatePartition"),
                set_up_partition: required!(c"WHvSetupPartition"),
                delete_partition: required!(c"WHvDeletePartition"),
                get_partition_property: required!(c"WHvGetPartitionProperty"),
                set_partition_property: required!(c"WHvSetPartitionProperty"),
                map_range: required!(c"WHvMapGpaRange"),
                unmap_range: required!(c"WHvUnmapGpaRange"),
                advise_range: unsafe { function(library, c"WHvAdviseGpaRange") },
                create_processor: required!(c"WHvCreateVirtualProcessor"),
                delete_processor: required!(c"WHvDeleteVirtualProcessor"),
                run_processor: required!(c"WHvRunVirtualProcessor"),
                set_registers: required!(c"WHvSetVirtualProcessorRegisters"),
            })
        }
    }
}

#[cfg(not(windows))]
impl Api {
    pub fn load() -> Result<Api, Unavailable> {
        Err(Unavailable(format!("not Windows: {HOW_TO_ENABLE}")))
    }
}

/// The signatures against `windows-sys`: this does not compile if one is wrong. Nothing calls
/// it, so the linker drops it and the DLL does not become an import.
#[cfg(windows)]
const _: () = {
    use windows_sys::Win32::System::Hypervisor as sys;

    const _: () = assert!(sys::WHvCapabilityCodeHypervisorPresent == CAPABILITY_HYPERVISOR_PRESENT);
    const _: () = assert!(size_of::<sys::WHV_PARTITION_HANDLE>() == size_of::<PartitionHandle>());
};
