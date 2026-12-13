#![cfg_attr(target_os = "uefi", no_std)]
#![cfg_attr(target_os = "uefi", no_main)]
// On a hosted target only `cargo test` builds anything: the hardware-independent modules, whose
// items are partly used by UEFI-only code that is not compiled there.
#![cfg_attr(not(target_os = "uefi"), allow(dead_code))]

#[cfg(not(target_os = "uefi"))]
fn main() {
    eprintln!("uemulator-uefi only builds for x86_64-unknown-uefi and aarch64-unknown-uefi");
}

#[cfg(any(target_os = "uefi", test))]
extern crate alloc;

#[cfg(any(target_os = "uefi", test))]
mod acpi;
#[cfg(any(all(target_os = "uefi", target_arch = "x86_64"), test))]
mod amdvi;
#[cfg(target_os = "uefi")]
mod app;
#[cfg(any(target_os = "uefi", test))]
mod blocks;
#[cfg(target_os = "uefi")]
mod cache;
#[cfg(target_os = "uefi")]
mod code_memory;
#[cfg(any(target_os = "uefi", test))]
mod config;
#[cfg(target_os = "uefi")]
mod console;
#[cfg(target_os = "uefi")]
mod firmware;
#[cfg(target_os = "uefi")]
mod heap;
#[cfg(any(all(target_os = "uefi", target_arch = "x86_64"), test))]
mod hv;
#[cfg(any(target_os = "uefi", test))]
mod io_tables;
#[cfg(any(target_os = "uefi", test))]
mod jit_cache;
#[cfg(any(target_os = "uefi", test))]
mod keymap;
#[cfg(target_os = "uefi")]
mod mp;
#[cfg(target_os = "uefi")]
mod net;
#[cfg(target_os = "uefi")]
mod passthrough;
#[cfg(any(target_os = "uefi", test))]
mod pci_path;
#[cfg(all(target_os = "uefi", target_arch = "aarch64"))]
mod psci;
#[cfg(target_os = "uefi")]
mod screen;
#[cfg(any(all(target_os = "uefi", target_arch = "aarch64"), test))]
mod smmu;
#[cfg(target_os = "uefi")]
mod storage;
#[cfg(any(target_os = "uefi", test))]
mod text;
#[cfg(all(target_os = "uefi", target_arch = "x86_64"))]
mod timer;
#[cfg(any(target_os = "uefi", test))]
mod unix_time;
#[cfg(any(all(target_os = "uefi", target_arch = "x86_64"), test))]
mod vtd;
