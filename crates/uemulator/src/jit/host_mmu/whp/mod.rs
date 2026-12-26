//! The `Platform` of the Windows Hypervisor Platform.

use super::physical::PhysicalSpace;
use super::{Region, Unavailable, VcpuState};

pub(crate) struct Platform {}

impl super::Platform for Platform {
    const MAP_GRANULE: u64 = 4096;
    #[cfg(target_arch = "aarch64")]
    const DOORBELL: super::monitor::Doorbell = super::monitor::Doorbell::Hvc;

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
