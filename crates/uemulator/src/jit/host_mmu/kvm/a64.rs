//! What KVM needs to know about an arm64 vCPU.
//!
//! KVM runs the vCPU on the host's own CPU, and what the JIT found there works inside: LSE,
//! LRCPC, AES, SHA and the CRC instructions have no trap KVM sets for a VM without nested
//! virtualization, and FPCR's FEAT_AFP bits (AH, NEP, FIZ) have none in the architecture. What
//! KVM shows of a feature in the ID registers does not matter, as nothing in the VM reads them.
//! SVE, SME, pointer authentication and MTE do need `KVM_ARM_VCPU_INIT` features or capabilities;
//! the JIT emits none of them. The self-test executes one instruction of each kind it does.

use libc::{c_int, c_ulong};

use super::super::monitor::VcpuState;

const KVM_CHECK_EXTENSION: c_ulong = 0xae03;
const KVM_ARM_PREFERRED_TARGET: c_ulong = 0x8020_aeaf;
const KVM_ARM_VCPU_INIT: c_ulong = 0x4020_aeae;
const KVM_SET_ONE_REG: c_ulong = 0x4010_aeac;

/// Says how many physical address bits a VM may have, which is then `KVM_CREATE_VM`'s argument.
/// Kernels from before it (4.20) have 40 and take 0.
const KVM_CAP_ARM_VM_IPA_SIZE: c_int = 165;
const DEFAULT_PHYSICAL_BITS: u32 = 40;
/// More needs 52-bit descriptors, which the tables do not have.
const MOST_PHYSICAL_BITS: u32 = 48;

/// `struct kvm_vcpu_init`.
#[repr(C)]
#[derive(Default)]
struct VcpuInit {
    target: u32,
    features: [u32; 7],
}
const _: () = assert!(size_of::<VcpuInit>() == 0x20);

/// `struct kvm_one_reg`: the register's identifier and the address of its value.
#[repr(C)]
struct OneRegister {
    id: u64,
    address: u64,
}

const REGISTER_ARM64_U64: u64 = 0x6000_0000_0000_0000 | 0x0030_0000_0000_0000;
const REGISTER_CORE: u64 = 0x0010 << 16;
const REGISTER_SYSTEM: u64 = 0x0013 << 16;

/// A register of `struct kvm_regs`, by its index in 64-bit words (the identifier counts 32-bit
/// ones): x0 to x30, sp, pc, pstate, SP_EL1.
const fn core_register(word: u64) -> u64 {
    REGISTER_ARM64_U64 | REGISTER_CORE | word * 2
}
const PC: u64 = core_register(32);
const PSTATE: u64 = core_register(33);
const SP_EL1: u64 = core_register(34);

const fn system_register(op0: u64, op1: u64, crn: u64, crm: u64, op2: u64) -> u64 {
    REGISTER_ARM64_U64 | REGISTER_SYSTEM | op0 << 14 | op1 << 11 | crn << 7 | crm << 3 | op2
}
const SCTLR_EL1: u64 = system_register(3, 0, 1, 0, 0);
const CPACR_EL1: u64 = system_register(3, 0, 1, 0, 2);
const TTBR0_EL1: u64 = system_register(3, 0, 2, 0, 0);
const TTBR1_EL1: u64 = system_register(3, 0, 2, 0, 1);
const TCR_EL1: u64 = system_register(3, 0, 2, 0, 2);
const MAIR_EL1: u64 = system_register(3, 0, 10, 2, 0);
const VBAR_EL1: u64 = system_register(3, 0, 12, 0, 0);
const TPIDR_EL1: u64 = system_register(3, 0, 13, 0, 4);

/// The physical address bits a VM has, and what to give `KVM_CREATE_VM` for them.
pub(super) fn physical_bits(kvm: c_int) -> (u32, c_ulong) {
    // SAFETY: takes a number and touches no memory.
    let bits = unsafe { libc::ioctl(kvm, KVM_CHECK_EXTENSION as _, KVM_CAP_ARM_VM_IPA_SIZE) };
    match u32::try_from(bits) {
        Ok(bits) if bits > 0 => {
            let bits = bits.min(MOST_PHYSICAL_BITS);
            (bits, bits as c_ulong)
        }
        _ => (DEFAULT_PHYSICAL_BITS, 0),
    }
}

/// Makes the new vCPU a CPU like the host's, about to run from `state`.
pub(super) fn set_state(vm: c_int, vcpu: c_int, state: &VcpuState) -> std::io::Result<()> {
    let mut init = VcpuInit::default();
    // SAFETY: the structures are what the calls read and write.
    unsafe {
        check(libc::ioctl(
            vm,
            KVM_ARM_PREFERRED_TARGET as _,
            &mut init as *mut VcpuInit,
        ))?;
        check(libc::ioctl(
            vcpu,
            KVM_ARM_VCPU_INIT as _,
            &init as *const VcpuInit,
        ))?;
    }
    for (id, value) in [
        (PC, state.pc),
        (SP_EL1, state.sp_el1),
        (PSTATE, state.pstate),
        (SCTLR_EL1, state.sctlr_el1),
        (TCR_EL1, state.tcr_el1),
        (TTBR0_EL1, state.ttbr0_el1),
        (TTBR1_EL1, state.ttbr1_el1),
        (MAIR_EL1, state.mair_el1),
        (VBAR_EL1, state.vbar_el1),
        (CPACR_EL1, state.cpacr_el1),
        (TPIDR_EL1, state.tpidr_el1),
    ] {
        let register = OneRegister {
            id,
            address: &raw const value as u64,
        };
        // SAFETY: `register` names a live 64-bit value.
        check(unsafe {
            libc::ioctl(
                vcpu,
                KVM_SET_ONE_REG as _,
                &register as *const OneRegister,
            )
        })?;
    }
    Ok(())
}

fn check(result: c_int) -> std::io::Result<()> {
    if result < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}
