//! A vCPU on Apple Silicon. Numbers are from `Hypervisor/hv_vcpu_types.h` of the macOS 11.3 and
//! 13.3 SDKs, compared with QEMU's `target/arm/hvf/hvf.c`.

/// `hv_exit_reason_t`.
const HV_EXIT_REASON_CANCELED: u32 = 0;
const HV_EXIT_REASON_EXCEPTION: u32 = 1;
const HV_EXIT_REASON_VTIMER_ACTIVATED: u32 = 2;

/// ESR_EL2 (Arm ARM D24.2.40): the exception class, and that of `hvc` from AArch64, whose
/// immediate is in the low bits.
const ESR_CLASS_SHIFT: u32 = 26;
const ESR_CLASS_MASK: u64 = 0x3f;
const ESR_CLASS_HVC64: u64 = 0x16;
const ESR_HVC_IMMEDIATE_MASK: u64 = 0xffff;

/// `hv_vcpu_exit_t`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct Exit {
    reason: u32,
    syndrome: u64,
    virtual_address: u64,
    physical_address: u64,
}
const _: () = assert!(size_of::<Exit>() == 32 && core::mem::offset_of!(Exit, syndrome) == 8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Next {
    /// The VM rang; PC is after the `hvc` already.
    Rang,
    GoOn,
    Failed,
}

/// `run` goes on at once after these at most this often in a row: neither should happen twice
/// without the VM getting anywhere, and a VM that only exits is not to hang the program.
const IDLE_EXITS: u32 = 1 << 20;

fn next(exit: &Exit) -> Next {
    match exit.reason {
        // A signal, or the timer whose interrupt `hv_vcpu_set_vtimer_mask` keeps off.
        HV_EXIT_REASON_CANCELED | HV_EXIT_REASON_VTIMER_ACTIVATED => Next::GoOn,
        HV_EXIT_REASON_EXCEPTION
            if exit.syndrome >> ESR_CLASS_SHIFT & ESR_CLASS_MASK == ESR_CLASS_HVC64
                && exit.syndrome & ESR_HVC_IMMEDIATE_MASK == 0 =>
        {
            Next::Rang
        }
        _ => Next::Failed,
    }
}

/// `hv_sys_reg_t`: the register's encoding as in `mrs`, without the constant bit of op0.
const fn system_register(op0: u16, op1: u16, crn: u16, crm: u16, op2: u16) -> u16 {
    op0 << 14 | op1 << 11 | crn << 7 | crm << 3 | op2
}
const SCTLR_EL1: u16 = system_register(3, 0, 1, 0, 0);
const CPACR_EL1: u16 = system_register(3, 0, 1, 0, 2);
const TTBR0_EL1: u16 = system_register(3, 0, 2, 0, 0);
const TTBR1_EL1: u16 = system_register(3, 0, 2, 0, 1);
const TCR_EL1: u16 = system_register(3, 0, 2, 0, 2);
const MAIR_EL1: u16 = system_register(3, 0, 10, 2, 0);
const VBAR_EL1: u16 = system_register(3, 0, 12, 0, 0);
const TPIDR_EL1: u16 = system_register(3, 0, 13, 0, 4);
/// The framework's name for what EL1 has as SP.
const SP_EL1: u16 = system_register(3, 4, 4, 1, 0);

/// TTBR1_EL1's ASID field.
const ASID_SHIFT: u32 = 48;

/// Address space numbers. All vCPUs run under one VMID, so the ASID is all that keeps one from
/// using another's translations; the CPU may have only 8 bits of it.
struct Asids {
    used: [bool; 256],
    last: u8,
}

impl Asids {
    const fn new() -> Asids {
        Asids {
            used: [false; 256],
            last: 0,
        }
    }

    /// Never 0, which is what a vCPU without one has. The one given back longest ago, or nearly,
    /// so that a TLB has long lost what it had for it: nothing flushes before the first
    /// instruction of a new vCPU is fetched through the tables.
    fn take(&mut self) -> Option<u8> {
        let after = (1..=u8::MAX).map(|step| self.last.wrapping_add(step));
        let free = after
            .filter(|&asid| asid != 0)
            .find(|&asid| !self.used[usize::from(asid)])?;
        self.used[usize::from(free)] = true;
        self.last = free;
        Some(free)
    }

    fn give_back(&mut self, asid: u8) {
        self.used[usize::from(asid)] = false;
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(super) use vcpu::Vcpu;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod vcpu {
    use core::ffi::c_void;
    use core::ptr::NonNull;
    use std::sync::{Mutex, PoisonError};

    use super::super::ffi::{self, Return};
    use super::super::process::check;
    use super::*;
    use crate::jit::host_mmu::{Unavailable, VcpuState};

    /// `hv_reg_t`; X0 to X30 are 0 to 30.
    const HV_REG_PC: u32 = 31;
    const HV_REG_FPCR: u32 = 32;
    const HV_REG_CPSR: u32 = 34;

    unsafe extern "C" {
        fn hv_vcpu_create(
            vcpu: *mut u64,
            exit: *mut *mut Exit,
            configuration: *mut c_void,
        ) -> Return;
        fn hv_vcpu_destroy(vcpu: u64) -> Return;
        fn hv_vcpu_get_reg(vcpu: u64, register: u32, value: *mut u64) -> Return;
        fn hv_vcpu_set_reg(vcpu: u64, register: u32, value: u64) -> Return;
        fn hv_vcpu_set_sys_reg(vcpu: u64, register: u16, value: u64) -> Return;
        fn hv_vcpu_set_vtimer_mask(vcpu: u64, masked: bool) -> Return;
        fn hv_vcpu_run(vcpu: u64) -> Return;
    }

    /// Global because the VM is (`process`).
    static ASIDS: Mutex<Asids> = Mutex::new(Asids::new());

    /// An ASID that is given back when dropped, so not if its vCPU is forgotten.
    struct Asid(u8);

    impl Drop for Asid {
        fn drop(&mut self) {
            ASIDS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .give_back(self.0);
        }
    }

    pub(in super::super) struct Vcpu {
        id: u64,
        /// The framework writes it before `hv_vcpu_run` returns.
        exit: NonNull<Exit>,
        _asid: Asid,
    }

    impl Vcpu {
        pub fn new(state: &VcpuState) -> Result<Vcpu, Unavailable> {
            let asid = ASIDS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
                .map(Asid)
                .ok_or_else(|| Unavailable("too many vCPUs in this program".into()))?;
            let mut id = 0;
            let mut exit = core::ptr::null_mut();
            // SAFETY: as `hv_vcpu.h` declares it.
            let result = unsafe { hv_vcpu_create(&mut id, &mut exit, core::ptr::null_mut()) };
            match result {
                ffi::HV_BUSY => {
                    return Err(Unavailable(
                        "the thread has a vCPU already, and Hypervisor.framework allows it one"
                            .into(),
                    ));
                }
                ffi::HV_NO_RESOURCES => {
                    return Err(Unavailable(
                        "macOS allows this program no further vCPU".into(),
                    ));
                }
                _ => check(result, "hv_vcpu_create")?,
            }
            let asid_field = u64::from(asid.0) << ASID_SHIFT;
            let Some(exit) = NonNull::new(exit) else {
                // SAFETY: made just now, on this thread.
                unsafe { hv_vcpu_destroy(id) };
                return Err(Unavailable("hv_vcpu_create: no exit information".into()));
            };
            let vcpu = Vcpu {
                id,
                exit,
                _asid: asid,
            };
            let system = [
                (SCTLR_EL1, state.sctlr_el1),
                (CPACR_EL1, state.cpacr_el1),
                (TTBR0_EL1, state.ttbr0_el1),
                (TTBR1_EL1, state.ttbr1_el1 | asid_field),
                (TCR_EL1, state.tcr_el1),
                (MAIR_EL1, state.mair_el1),
                (VBAR_EL1, state.vbar_el1),
                (TPIDR_EL1, state.tpidr_el1),
                (SP_EL1, state.sp_el1),
            ];
            for (register, value) in system {
                // SAFETY: the vCPU is this thread's, here and below.
                let result = unsafe { hv_vcpu_set_sys_reg(vcpu.id, register, value) };
                check(result, &format!("setting system register {register:#x}"))?;
            }
            let general = [
                (HV_REG_PC, state.pc),
                (HV_REG_CPSR, state.pstate),
                (HV_REG_FPCR, 0),
            ];
            for (register, value) in general {
                let result = unsafe { hv_vcpu_set_reg(vcpu.id, register, value) };
                check(result, &format!("setting register {register}"))?;
            }
            // Nothing in the VM has a timer; whatever state it is in, it must not end a run.
            let result = unsafe { hv_vcpu_set_vtimer_mask(vcpu.id, true) };
            check(result, "hv_vcpu_set_vtimer_mask")?;
            Ok(vcpu)
        }

        pub fn run(&mut self) -> Result<(), String> {
            for _ in 0..IDLE_EXITS {
                // SAFETY: the vCPU is this thread's (`Platform::run`), and `exit` is valid for as
                // long as it is.
                let result = unsafe { hv_vcpu_run(self.id) };
                check(result, "hv_vcpu_run").map_err(|why| why.0)?;
                let exit = unsafe { self.exit.as_ptr().read_volatile() };
                match next(&exit) {
                    Next::Rang => return Ok(()),
                    Next::GoOn => {}
                    Next::Failed => {
                        let mut pc = 0;
                        unsafe { hv_vcpu_get_reg(self.id, HV_REG_PC, &mut pc) };
                        return Err(format!("unexpected exit at {pc:#x}: {exit:x?}"));
                    }
                }
            }
            Err("the VM exits again and again without getting on".into())
        }
    }

    impl Drop for Vcpu {
        fn drop(&mut self) {
            // SAFETY: on the thread that made it, or `Platform` would have forgotten it.
            unsafe { hv_vcpu_destroy(self.id) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_numbers_are_the_headers() {
        // HV_SYS_REG_* as `hv_vcpu_types.h` spells them out.
        for (ours, header) in [
            (SCTLR_EL1, 0xc080),
            (CPACR_EL1, 0xc082),
            (TTBR0_EL1, 0xc100),
            (TTBR1_EL1, 0xc101),
            (TCR_EL1, 0xc102),
            (MAIR_EL1, 0xc510),
            (VBAR_EL1, 0xc600),
            (TPIDR_EL1, 0xc684),
            (SP_EL1, 0xe208),
        ] {
            assert_eq!(ours, header, "{header:#x}");
        }
    }

    #[test]
    fn only_hvc_0_is_the_doorbell() {
        let exit = |reason, syndrome| Exit {
            reason,
            syndrome,
            virtual_address: 0,
            physical_address: 0,
        };
        let class = |class: u64, low: u64| class << ESR_CLASS_SHIFT | 1 << 25 | low;
        assert_eq!(next(&exit(1, class(0x16, 0))), Next::Rang);
        assert_eq!(next(&exit(1, class(0x16, 1))), Next::Failed);
        // `smc`, and data aborts from the VM.
        assert_eq!(next(&exit(1, class(0x17, 0))), Next::Failed);
        assert_eq!(next(&exit(1, class(0x24, 0))), Next::Failed);
        assert_eq!(next(&exit(0, class(0x16, 0))), Next::GoOn);
        assert_eq!(next(&exit(2, 0)), Next::GoOn);
        assert_eq!(next(&exit(3, class(0x16, 0))), Next::Failed);
    }

    #[test]
    fn address_space_numbers_are_distinct_and_rest_before_they_are_used_again() {
        let mut asids = Asids::new();
        let first = asids.take().unwrap();
        asids.give_back(first);
        let mut seen: Vec<u8> = (0..254).map(|_| asids.take().unwrap()).collect();
        assert!(!seen.contains(&first));
        seen.push(asids.take().unwrap());
        assert_eq!(seen.last(), Some(&first));
        assert_eq!(asids.take(), None);
        seen.sort_unstable();
        assert_eq!(seen, (1..=255).collect::<Vec<u8>>());
        asids.give_back(9);
        assert_eq!(asids.take(), Some(9));
    }
}
