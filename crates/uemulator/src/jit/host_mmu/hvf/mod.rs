//! The `Platform` of Hypervisor.framework.
//!
//! macOS gives a process one VM. Every vCPU of every machine in the process is in it, each with
//! tables of its own, in one physical space.
//!
//! What asks nothing of macOS is also built for the tests of other hosts.

#[cfg(any(target_arch = "aarch64", test))]
#[cfg_attr(
    not(all(target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
mod a64;
#[cfg(target_os = "macos")]
mod ffi;
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
mod memory;
#[cfg(target_os = "macos")]
mod process;
#[cfg(any(target_arch = "x86_64", test))]
#[cfg_attr(
    not(all(target_os = "macos", target_arch = "x86_64")),
    allow(dead_code)
)]
mod x64;

#[cfg(target_os = "macos")]
pub(crate) use platform::Platform;

#[cfg(target_os = "macos")]
mod platform {
    use std::thread::{self, ThreadId};

    #[cfg(target_arch = "aarch64")]
    use super::a64::Vcpu;
    use super::process;
    #[cfg(target_arch = "x86_64")]
    use super::x64::Vcpu;
    use crate::jit::host_mmu::{Region, Unavailable, VcpuState};

    pub(crate) struct Platform {
        /// `None` only while it is dropped.
        vcpu: Option<Vcpu>,
        /// The framework lets only this thread use the vCPU.
        thread: ThreadId,
        mapped: Vec<Region>,
    }

    impl crate::jit::host_mmu::Platform for Platform {
        /// The host's page size.
        #[cfg(target_arch = "aarch64")]
        const MAP_GRANULE: u64 = 16 << 10;
        #[cfg(target_arch = "x86_64")]
        const MAP_GRANULE: u64 = 4 << 10;

        #[cfg(target_arch = "aarch64")]
        const DOORBELL: crate::jit::host_mmu::monitor::Doorbell =
            crate::jit::host_mmu::monitor::Doorbell::Hvc;

        type Space = process::Space;

        fn space() -> Result<process::Space, Unavailable> {
            process::space()
        }

        fn new(state: &VcpuState) -> Result<Platform, Unavailable> {
            Ok(Platform {
                vcpu: Some(Vcpu::new(state)?),
                thread: thread::current().id(),
                mapped: Vec::new(),
            })
        }

        fn map(&mut self, region: &Region) -> Result<(), Unavailable> {
            process::map(region)?;
            self.mapped.push(*region);
            Ok(())
        }

        fn unmap(&mut self, region: &Region) -> Result<(), Unavailable> {
            let Some(index) = self.mapped.iter().position(|mapped| mapped == region) else {
                return Err(Unavailable(format!("{region:x?} is not mapped")));
            };
            self.mapped.swap_remove(index);
            process::unmap(region)
        }

        fn run(&mut self) -> Result<(), String> {
            if thread::current().id() != self.thread {
                return Err("a vCPU runs only on the thread that made it".into());
            }
            self.vcpu.as_mut().ok_or("the vCPU is gone")?.run()
        }
    }

    impl Drop for Platform {
        fn drop(&mut self) {
            if let Some(vcpu) = self.vcpu.take() {
                if thread::current().id() == self.thread {
                    drop(vcpu);
                } else {
                    // Nobody else can destroy it, and a VM with a vCPU cannot be destroyed. It
                    // does not run, so its memory can go.
                    core::mem::forget(vcpu);
                    process::strand_vcpu();
                }
            }
            for region in core::mem::take(&mut self.mapped) {
                // What cannot be unmapped stays the VM's: `process` keeps its place taken.
                let _ = process::unmap(&region);
            }
        }
    }
}
