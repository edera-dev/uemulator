//! The `Platform` of KVM.

#[cfg(target_arch = "aarch64")]
mod a64;

use super::physical::PhysicalSpace;
use super::{Region, Unavailable, VcpuState};

pub(crate) struct Platform {}

impl super::Platform for Platform {
    const MAP_GRANULE: u64 = 4096;
    // `hvc` would be cheaper to emit, but KVM hands an unknown hypercall to user space only with
    // SMCCC filters (Linux 6.4), and answers it itself before that. A store outside the memory
    // slots is a KVM_EXIT_MMIO on every version.
    #[cfg(target_arch = "aarch64")]
    const DOORBELL: super::monitor::Doorbell = super::monitor::Doorbell::Store(0);

    type Space = PhysicalSpace;

    fn space() -> Result<PhysicalSpace, Unavailable> {
        Err(Unavailable("not implemented".into()))
    }

    fn new(_state: &VcpuState) -> Result<Self, Unavailable> {
        Err(Unavailable("not implemented".into()))
    }

    fn map(&mut self, _region: &Region) -> Result<(), Unavailable> {
        Err(Unavailable("not implemented".into()))
    }

    fn unmap(&mut self, _region: &Region) -> Result<(), Unavailable> {
        Err(Unavailable("not implemented".into()))
    }

    fn run(&mut self) -> Result<(), String> {
        Err("not implemented".into())
    }
}
