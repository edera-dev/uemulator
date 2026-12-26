//! arm64: the processor's registers and exits, from the arm64 half of the SDK's
//! `WinHvPlatformDefs.h` (build 26100) as mingw-w64 and Microsoft's OpenVMM
//! (`vm/whp/src/abi/arm64.rs`) have it, which agree. `windows-sys` 0.101 has the x64 half on
//! every target: its exit reasons and exit context are wrong here.
//!
//! The doorbell is a store to an unmapped physical address, which exits as `UnmappedGpa` like any
//! device access of a guest: what QEMU and OpenVMM live on. An `hvc` is the hypervisor's own
//! (PSCI, Hyper-V calls) and comes back only for some values, under a property of its own.

use alloc::format;

use super::{Exit, Region, Unavailable};

/// `WHV_REGISTER_NAME`.
const PC: u32 = 0x0002_0022;

pub(super) const PROGRAM_COUNTER: u32 = PC;

/// `WHV_RUN_VP_EXIT_REASON`, the hypervisor's own message types here.
const REASON_UNMAPPED_ADDRESS: u32 = 0x8000_0000;
const REASON_ADDRESS_INTERCEPT: u32 = 0x8000_0001;
const REASON_INVALID_REGISTER: u32 = 0x8000_0020;
const REASON_UNRECOVERABLE_EXCEPTION: u32 = 0x8000_0021;
const REASON_UNSUPPORTED_FEATURE: u32 = 0x8000_0022;
const REASON_CANCELED: u32 = 0xffff_ffff;

/// The syndrome of an exit is ESR_EL2: the exception class, and whether a data abort was a write.
const SYNDROME_CLASS_SHIFT: u32 = 26;
const CLASS_DATA_ABORT_LOWER: u64 = 0x24;
const DATA_ABORT_WRITE: u64 = 1 << 6;

const INSTRUCTION_LENGTH: u64 = 4;

/// No region may be below this physical address: the interrupt controller and the doorbell are
/// there, where QEMU's `virt` machine has its GIC and its UART.
const RESERVED_PHYSICAL: u64 = 0x1000_0000;
const GICD_ADDRESS: u64 = 0x0800_0000;
const DOORBELL_PHYSICAL: u64 = 0x0900_0000;
const DOORBELL_PAGE: u64 = 4096;

const INTERRUPT_CONTROLLER_GICV3: u32 = 1;
/// The usual private interrupts (Arm's Base System Architecture). Nothing here raises them.
const VIRTUAL_TIMER_INTERRUPT: u32 = 27;
const PERFORMANCE_MONITOR_INTERRUPT: u32 = 23;

/// `WHV_ARM64_IC_PARAMETERS` with its `WHV_ARM64_IC_GIC_V3_PARAMETERS`.
#[repr(C)]
#[derive(Clone, Copy)]
struct InterruptController {
    emulation: u32,
    reserved: u32,
    distributor: u64,
    translater: u64,
    reserved_gic: u32,
    lpi_bits: u32,
    timer_interrupt: u32,
    performance_monitor_interrupt: u32,
    reserved_tail: [u32; 6],
}
const _: () = assert!(size_of::<InterruptController>() == 64);

/// Both VMMs that run on arm64 WHP configure one, and QEMU says there is no other choice. The
/// VM's interrupts are masked and nothing sends any.
const INTERRUPT_CONTROLLER: InterruptController = InterruptController {
    emulation: INTERRUPT_CONTROLLER_GICV3,
    reserved: 0,
    distributor: GICD_ADDRESS,
    translater: 0,
    reserved_gic: 0,
    lpi_bits: 0,
    timer_interrupt: VIRTUAL_TIMER_INTERRUPT,
    performance_monitor_interrupt: PERFORMANCE_MONITOR_INTERRUPT,
    reserved_tail: [0; 6],
};

/// `WHV_RUN_VP_EXIT_CONTEXT`, whose union is a `WHV_MEMORY_ACCESS_CONTEXT` for what is used of
/// it: a message of the hypervisor's, header first. Nearly every exit starts with that header.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct ExitContext {
    pub reason: u32,
    reserved: [u32; 3],
    processor: u32,
    instruction_length: u8,
    access_kind: u8,
    execution_state: u16,
    pub pc: u64,
    pstate: u64,
    reserved_access: u32,
    instruction_byte_count: u8,
    access: u8,
    reserved_count: u16,
    instruction: [u8; 4],
    reserved_instruction: u32,
    linear: u64,
    pub physical: u64,
    pub syndrome: u64,
    rest: [u64; 24],
}
const _: () = {
    use core::mem::offset_of;
    const MESSAGE: usize = 16;
    assert!(size_of::<ExitContext>() == 272);
    assert!(offset_of!(ExitContext, pc) == MESSAGE + 8);
    assert!(offset_of!(ExitContext, physical) == MESSAGE + 48);
    assert!(offset_of!(ExitContext, rest) == MESSAGE + 64);
};

impl ExitContext {
    pub fn new() -> ExitContext {
        ExitContext {
            reason: 0,
            reserved: [0; 3],
            processor: 0,
            instruction_length: 0,
            access_kind: 0,
            execution_state: 0,
            pc: 0,
            pstate: 0,
            reserved_access: 0,
            instruction_byte_count: 0,
            access: 0,
            reserved_count: 0,
            instruction: [0; 4],
            reserved_instruction: 0,
            linear: 0,
            physical: 0,
            syndrome: 0,
            rest: [0; 24],
        }
    }

    pub fn pc(&self) -> u64 {
        self.pc
    }

    pub fn exit(&self) -> Exit {
        match self.reason {
            REASON_UNMAPPED_ADDRESS | REASON_ADDRESS_INTERCEPT => {
                let write = self.syndrome >> SYNDROME_CLASS_SHIFT == CLASS_DATA_ABORT_LOWER
                    && self.syndrome & DATA_ABORT_WRITE != 0;
                let doorbell = DOORBELL_PHYSICAL..DOORBELL_PHYSICAL + DOORBELL_PAGE;
                if write && doorbell.contains(&self.physical) {
                    return Exit::Doorbell {
                        resume: self.pc.wrapping_add(INSTRUCTION_LENGTH),
                    };
                }
                Exit::Memory {
                    physical: self.physical,
                    write,
                }
            }
            REASON_CANCELED => Exit::Again,
            REASON_UNRECOVERABLE_EXCEPTION => Exit::Other("unrecoverable exception".into()),
            REASON_INVALID_REGISTER => Exit::Other("invalid register value".into()),
            REASON_UNSUPPORTED_FEATURE => Exit::Other("unsupported processor feature".into()),
            reason => Exit::Other(format!("exit reason {reason:#x}")),
        }
    }
}

pub(super) fn check_region(region: &Region) -> Result<(), Unavailable> {
    if region.physical < RESERVED_PHYSICAL {
        return Err(Unavailable(format!(
            "physical {:#x} is reserved for the interrupt controller and the doorbell",
            region.physical
        )));
    }
    Ok(())
}

#[cfg(target_arch = "aarch64")]
mod processor {
    use super::super::api::Api;
    use super::super::{Partition, RegisterValue, VcpuState, error_text};
    use super::*;
    use crate::jit::host_mmu::monitor::Doorbell;

    const SP_EL1: u32 = 0x0002_0021;
    const PSTATE: u32 = 0x0002_0023;
    const SCTLR_EL1: u32 = 0x0004_0002;
    const CPACR_EL1: u32 = 0x0004_0004;
    const TTBR0_EL1: u32 = 0x0004_0005;
    const TTBR1_EL1: u32 = 0x0004_0006;
    const TCR_EL1: u32 = 0x0004_0007;
    const MAIR_EL1: u32 = 0x0004_000b;
    const VBAR_EL1: u32 = 0x0004_000c;
    const TPIDR_EL1: u32 = 0x0004_000e;
    /// Where the processor's part of the interrupt controller is.
    const GICR_BASE: u32 = 0x0006_3000;
    const GICR_ADDRESS: u64 = 0x080a_0000;

    pub const DOORBELL: Doorbell = Doorbell::Store(DOORBELL_PHYSICAL);

    const PROPERTY_INTERRUPT_CONTROLLER: i32 = 0x1012;
    const PROPERTY_PHYSICAL_BITS: i32 = 0x1011;
    const CAPABILITY_PHYSICAL_BITS: i32 = 0x100a;
    const CAPABILITY_FEATURES: i32 = 1;
    /// `WHV_CAPABILITY_FEATURES::Arm64Support`. The builds before it have another interface
    /// under the same names; QEMU refuses them too.
    const FEATURE_ARM64: u64 = 1 << 11;

    /// The smaller of what the hypervisor can (QEMU's source) and what a partition has unless
    /// told otherwise (OpenVMM's).
    pub fn physical_bits(api: &Api) -> Result<u32, Unavailable> {
        let features = api.capability::<u64>(CAPABILITY_FEATURES).unwrap_or(0);
        if features & FEATURE_ARM64 == 0 {
            return Err(Unavailable(
                "this version of Windows has only a preview of the arm64 hypervisor interface: \
                 update it to build 26100.3915 or later"
                    .into(),
            ));
        }
        let possible = api
            .capability::<u32>(CAPABILITY_PHYSICAL_BITS)
            .map_err(|result| {
                Unavailable(format!(
                    "the hypervisor does not say how many bits a physical address has: {}",
                    error_text(result)
                ))
            })?;
        let partition = Partition::new(*api)?;
        let mut bits = 0u32;
        let mut written = 0;
        let result = unsafe {
            (api.get_partition_property)(
                partition.handle,
                PROPERTY_PHYSICAL_BITS,
                core::ptr::from_mut(&mut bits).cast(),
                size_of::<u32>() as u32,
                &mut written,
            )
        };
        Ok(if result < 0 || bits == 0 {
            possible
        } else {
            bits.min(possible)
        })
    }

    pub fn configure(partition: &Partition) -> Result<(), Unavailable> {
        partition.set_property(PROPERTY_INTERRUPT_CONTROLLER, &INTERRUPT_CONTROLLER)
    }

    /// SCTLR_EL1, which turns translation on, after what it is made of.
    pub fn initial_registers(state: &VcpuState) -> [(u32, RegisterValue); 12] {
        [
            (GICR_BASE, GICR_ADDRESS.into()),
            (MAIR_EL1, state.mair_el1.into()),
            (TCR_EL1, state.tcr_el1.into()),
            (TTBR0_EL1, state.ttbr0_el1.into()),
            (TTBR1_EL1, state.ttbr1_el1.into()),
            (VBAR_EL1, state.vbar_el1.into()),
            (CPACR_EL1, state.cpacr_el1.into()),
            (TPIDR_EL1, state.tpidr_el1.into()),
            (SCTLR_EL1, state.sctlr_el1.into()),
            (SP_EL1, state.sp_el1.into()),
            (PSTATE, state.pstate.into()),
            (PC, state.pc.into()),
        ]
    }

    pub fn set_optional_registers(_partition: &Partition) {}
}

#[cfg(target_arch = "aarch64")]
pub(super) use processor::{
    DOORBELL, configure, initial_registers, physical_bits, set_optional_registers,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// A 64-bit store of a lower exception level, as a second-stage fault reports it.
    const STORE_SYNDROME: u64 = CLASS_DATA_ABORT_LOWER << SYNDROME_CLASS_SHIFT
        | 1 << 25
        | 1 << 24
        | 3 << 22
        | DATA_ABORT_WRITE;
    const FETCH_SYNDROME: u64 = 0x20 << SYNDROME_CLASS_SHIFT | 1 << 25;

    fn store(physical: u64) -> ExitContext {
        ExitContext {
            reason: REASON_UNMAPPED_ADDRESS,
            pc: 0xffff_0000_0000_2000,
            physical,
            syndrome: STORE_SYNDROME,
            ..ExitContext::new()
        }
    }

    #[test]
    fn the_doorbell_goes_on_after_its_instruction() {
        let doorbell = Exit::Doorbell {
            resume: 0xffff_0000_0000_2004,
        };
        assert_eq!(store(DOORBELL_PHYSICAL).exit(), doorbell);
        assert_eq!(store(DOORBELL_PHYSICAL + 8).exit(), doorbell);
        let intercepted = ExitContext {
            reason: REASON_ADDRESS_INTERCEPT,
            ..store(DOORBELL_PHYSICAL)
        };
        assert_eq!(intercepted.exit(), doorbell);
    }

    #[test]
    fn other_addresses_and_kinds_of_access_are_not_the_doorbell() {
        let elsewhere = DOORBELL_PHYSICAL + DOORBELL_PAGE;
        assert_eq!(
            store(elsewhere).exit(),
            Exit::Memory {
                physical: elsewhere,
                write: true
            }
        );
        for syndrome in [
            STORE_SYNDROME & !DATA_ABORT_WRITE,
            FETCH_SYNDROME | DATA_ABORT_WRITE,
        ] {
            let access = ExitContext {
                syndrome,
                ..store(DOORBELL_PHYSICAL)
            };
            assert_eq!(
                access.exit(),
                Exit::Memory {
                    physical: DOORBELL_PHYSICAL,
                    write: false
                }
            );
        }
    }

    #[test]
    fn exits_are_told_apart() {
        let exit = |reason| {
            ExitContext {
                reason,
                ..ExitContext::new()
            }
            .exit()
        };
        assert_eq!(exit(REASON_CANCELED), Exit::Again);
        // Among them the x64 numbers of a port access and a canceled run.
        for reason in [0, 2, 0x2001, 0x8000_0020, 0x8000_0021, 0x8000_0050] {
            assert!(matches!(exit(reason), Exit::Other(_)));
        }
    }

    #[test]
    fn regions_stay_clear_of_the_interrupt_controller_and_the_doorbell() {
        let region = |physical| Region {
            host: 0x7000_0000,
            length: 0x1000,
            physical,
            writable: true,
            executable: false,
        };
        assert!(check_region(&region(DOORBELL_PHYSICAL)).is_err());
        assert!(check_region(&region(RESERVED_PHYSICAL)).is_ok());
    }

    #[test]
    fn the_interrupt_controller_has_the_interface_s_layout() {
        let words: [u32; 16] = unsafe { core::mem::transmute(INTERRUPT_CONTROLLER) };
        assert_eq!(
            words,
            [1, 0, 0x0800_0000, 0, 0, 0, 0, 0, 27, 23, 0, 0, 0, 0, 0, 0]
        );
    }
}
