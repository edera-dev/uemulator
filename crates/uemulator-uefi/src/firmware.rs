//! The x86 UEFI firmware `build.rs` compiled from `crates/uemulator-firmware`, which the guest
//! boots through with `firmware=uefi` (`MachineConfig::uefi_firmware`).

pub const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uemulator-firmware.bin"));
