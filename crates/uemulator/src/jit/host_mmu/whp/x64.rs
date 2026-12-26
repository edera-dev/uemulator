//! x86-64: the processor's registers and exits. The doorbell is a port no one else has, which
//! exits as `X64IoPortAccess` with nothing configured.

use alloc::format;

use super::{Exit, RegisterValue};

/// `WHV_REGISTER_NAME`.
const RSP: u32 = 0x04;
const RIP: u32 = 0x10;
const RFLAGS: u32 = 0x11;
const ES: u32 = 0x12;
const CS: u32 = 0x13;
const SS: u32 = 0x14;
const DS: u32 = 0x15;
const FS: u32 = 0x16;
const GS: u32 = 0x17;
const TR: u32 = 0x19;
const IDTR: u32 = 0x1a;
const GDTR: u32 = 0x1b;
const CR0: u32 = 0x1c;
const CR3: u32 = 0x1e;
const CR4: u32 = 0x1f;
const XCR0: u32 = 0x27;
const EFER: u32 = 0x2001;
const MTRR_DEFAULT_TYPE: u32 = 0x200e;

pub(super) const PROGRAM_COUNTER: u32 = RIP;

/// `WHV_X64_SEGMENT_REGISTER::Attributes`: a descriptor's bits 40 to 55, so type, S, DPL and P
/// in the low byte and AVL, L, D and G from bit 12.
const CODE_64_BIT: u16 = 0xa09b;
const DATA: u16 = 0xc093;
const BUSY_TASK: u16 = 0x008b;
const FLAT_LIMIT: u32 = u32::MAX;

/// IA32_MTRR_DEF_TYPE: MTRRs enabled, with write-back for whatever none of them covers.
const MTRRS_ENABLED: u64 = 1 << 11;
const MTRR_WRITE_BACK: u64 = 6;

/// `WHV_RUN_VP_EXIT_REASON`.
const REASON_MEMORY_ACCESS: u32 = 0x0001;
const REASON_PORT_ACCESS: u32 = 0x0002;
const REASON_UNRECOVERABLE_EXCEPTION: u32 = 0x0004;
const REASON_INVALID_REGISTER: u32 = 0x0005;
const REASON_UNSUPPORTED_FEATURE: u32 = 0x0006;
const REASON_HALT: u32 = 0x0008;
const REASON_CANCELED: u32 = 0x2001;

/// `WHV_VP_EXIT_CONTEXT`: the low four bits of the byte that also holds CR8.
const INSTRUCTION_LENGTH: u8 = 0xf;
/// `out imm8, al`, if an exit does not say how long its instruction is.
const DOORBELL_LENGTH: u64 = 2;

/// `WHV_X64_IO_PORT_ACCESS_INFO`.
const PORT_WRITE: u32 = 1 << 0;
/// `WHV_MEMORY_ACCESS_INFO`: the kind of access is in the low two bits, 1 for a write.
const MEMORY_ACCESS_KIND: u32 = 3;
const MEMORY_WRITE: u32 = 1;

/// `WHV_RUN_VP_EXIT_CONTEXT`. Port and memory accesses have the same start, up to `access`.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct ExitContext {
    pub reason: u32,
    reserved: u32,
    execution_state: u16,
    pub instruction_length_and_cr8: u8,
    reserved_context: [u8; 5],
    code_segment: [u64; 2],
    pub rip: u64,
    rflags: u64,
    instruction_byte_count: u8,
    reserved_access: [u8; 3],
    instruction: [u8; 16],
    pub access: u32,
    /// The physical address of a memory access. A port number has only the low 16 bits; what is
    /// above them there is reserved.
    pub place: u64,
    rest: [u64; 18],
}

impl ExitContext {
    pub fn new() -> ExitContext {
        ExitContext {
            reason: 0,
            reserved: 0,
            execution_state: 0,
            instruction_length_and_cr8: 0,
            reserved_context: [0; 5],
            code_segment: [0; 2],
            rip: 0,
            rflags: 0,
            instruction_byte_count: 0,
            reserved_access: [0; 3],
            instruction: [0; 16],
            access: 0,
            place: 0,
            rest: [0; 18],
        }
    }

    pub fn pc(&self) -> u64 {
        self.rip
    }

    pub fn exit_at(&self, doorbell_port: u8) -> Exit {
        match self.reason {
            REASON_PORT_ACCESS => {
                let port = self.place as u16;
                if port != u16::from(doorbell_port) || self.access & PORT_WRITE == 0 {
                    return Exit::Other(format!("access to port {port:#x}"));
                }
                let length = match self.instruction_length_and_cr8 & INSTRUCTION_LENGTH {
                    0 => DOORBELL_LENGTH,
                    length => u64::from(length),
                };
                Exit::Doorbell {
                    resume: self.rip.wrapping_add(length),
                }
            }
            REASON_CANCELED => Exit::Again,
            REASON_MEMORY_ACCESS => Exit::Memory {
                physical: self.place,
                write: self.access & MEMORY_ACCESS_KIND == MEMORY_WRITE,
            },
            REASON_UNRECOVERABLE_EXCEPTION => Exit::Other("triple fault".into()),
            REASON_INVALID_REGISTER => Exit::Other("invalid register value".into()),
            REASON_UNSUPPORTED_FEATURE => Exit::Other("unsupported processor feature".into()),
            REASON_HALT => Exit::Other("halt".into()),
            reason => Exit::Other(format!("exit reason {reason:#x}")),
        }
    }
}

fn segment(base: u64, limit: u32, selector: u16, attributes: u16) -> RegisterValue {
    RegisterValue([
        base,
        u64::from(limit) | u64::from(selector) << 32 | u64::from(attributes) << 48,
    ])
}

/// `WHV_X64_TABLE_REGISTER`: 48 bits of padding, the limit, the base.
fn table(base: u64, limit: u16) -> RegisterValue {
    RegisterValue([u64::from(limit) << 48, base])
}

#[cfg(target_arch = "x86_64")]
mod processor {
    use super::super::api::Api;
    use super::super::{Partition, Region, Unavailable, VcpuState};
    use super::*;
    use crate::jit::host_mmu::monitor::DOORBELL_PORT;
    use alloc::{vec, vec::Vec};

    /// CPUID leaf with the bits of a physical address in the low byte of eax.
    const CPUID_ADDRESS_SIZES: u32 = 0x8000_0008;
    const PHYSICAL_BITS: u32 = 0xff;
    /// What four levels of nested page tables reach, whatever the CPU has.
    const NESTED_PAGING_BITS: u32 = 48;

    impl ExitContext {
        pub fn exit(&self) -> Exit {
            self.exit_at(DOORBELL_PORT)
        }
    }

    /// WHP has a capability for this on arm64 only; OpenVMM asks CPUID here too.
    pub fn physical_bits(_api: &Api) -> Result<u32, Unavailable> {
        #[allow(unused_unsafe)] // `__cpuid` is safe in newer versions of Rust.
        let sizes = unsafe { core::arch::x86_64::__cpuid(CPUID_ADDRESS_SIZES) };
        Ok((sizes.eax & PHYSICAL_BITS).min(NESTED_PAGING_BITS))
    }

    /// Nothing: a partition has the host's processor features, no APIC and no optional exits
    /// unless told otherwise, and that is what the generated code wants.
    pub fn configure(_partition: &Partition) -> Result<(), Unavailable> {
        Ok(())
    }

    pub fn check_region(_region: &Region) -> Result<(), Unavailable> {
        Ok(())
    }

    pub fn initial_registers(state: &VcpuState) -> Vec<(u32, RegisterValue)> {
        let data = |base| segment(base, FLAT_LIMIT, state.data_selector, DATA);
        let code = segment(0, FLAT_LIMIT, state.code_selector, CODE_64_BIT);
        let task = segment(
            state.tss_base,
            state.tss_limit,
            state.task_selector,
            BUSY_TASK,
        );
        let mut registers = vec![
            (RIP, state.rip.into()),
            (RSP, state.rsp.into()),
            (RFLAGS, state.rflags.into()),
            (CS, code),
            (SS, data(0)),
            (DS, data(0)),
            (ES, data(0)),
            (FS, data(0)),
            (GS, data(state.gs_base)),
            (TR, task),
            (GDTR, table(state.gdt_base, state.gdt_limit)),
            (IDTR, table(state.idt_base, state.idt_limit)),
            (CR0, state.cr0.into()),
            (CR3, state.cr3.into()),
            (CR4, state.cr4.into()),
            (EFER, state.efer.into()),
        ];
        // 0 for a CPU without XSAVE. No CPU takes a 0 there.
        if state.xcr0 != 0 {
            registers.push((XCR0, state.xcr0.into()));
        }
        registers
    }

    /// After a reset the MTRRs are off, which on a real processor makes all memory uncached.
    /// Whether the hypervisor follows them is not documented, so say write-back. By itself and
    /// without a look at the result: a version that does not know the register does not follow
    /// it either.
    pub fn set_optional_registers(partition: &Partition) {
        partition.set_registers(&[(MTRR_DEFAULT_TYPE, (MTRRS_ENABLED | MTRR_WRITE_BACK).into())]);
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) use processor::{
    check_region, configure, initial_registers, physical_bits, set_optional_registers,
};

/// `windows-sys` has the x64 definitions; ours are apart from them so that the tests run on other
/// hosts.
#[cfg(all(windows, target_arch = "x86_64"))]
const _: () = {
    use super::api::{HRESULT, PartitionHandle};
    use super::*;
    use core::mem::offset_of;
    use windows_sys::Win32::System::Hypervisor::*;

    macro_rules! same {
        ($($ours:expr, $theirs:expr;)*) => { $(assert!($ours as i64 == $theirs as i64);)* };
    }
    same! {
        RSP, WHvX64RegisterRsp;
        RIP, WHvX64RegisterRip;
        RFLAGS, WHvX64RegisterRflags;
        ES, WHvX64RegisterEs;
        CS, WHvX64RegisterCs;
        SS, WHvX64RegisterSs;
        DS, WHvX64RegisterDs;
        FS, WHvX64RegisterFs;
        GS, WHvX64RegisterGs;
        TR, WHvX64RegisterTr;
        IDTR, WHvX64RegisterIdtr;
        GDTR, WHvX64RegisterGdtr;
        CR0, WHvX64RegisterCr0;
        CR3, WHvX64RegisterCr3;
        CR4, WHvX64RegisterCr4;
        XCR0, WHvX64RegisterXCr0;
        EFER, WHvX64RegisterEfer;
        MTRR_DEFAULT_TYPE, WHvX64RegisterMsrMtrrDefType;
        REASON_MEMORY_ACCESS, WHvRunVpExitReasonMemoryAccess;
        REASON_PORT_ACCESS, WHvRunVpExitReasonX64IoPortAccess;
        REASON_UNRECOVERABLE_EXCEPTION, WHvRunVpExitReasonUnrecoverableException;
        REASON_INVALID_REGISTER, WHvRunVpExitReasonInvalidVpRegisterValue;
        REASON_UNSUPPORTED_FEATURE, WHvRunVpExitReasonUnsupportedFeature;
        REASON_HALT, WHvRunVpExitReasonX64Halt;
        REASON_CANCELED, WHvRunVpExitReasonCanceled;
        MEMORY_WRITE, WHvMemoryAccessWrite;
        PROPERTY_PROCESSOR_COUNT, WHvPartitionPropertyCodeProcessorCount;
        MAP_READ, WHvMapGpaRangeFlagRead;
        MAP_WRITE, WHvMapGpaRangeFlagWrite;
        MAP_EXECUTE, WHvMapGpaRangeFlagExecute;
        ADVISE_POPULATE, WHvAdviseGpaRangeCodePopulate;
        ACCESS_READ, WHvMemoryAccessRead;
        ACCESS_WRITE, WHvMemoryAccessWrite;
    }

    const CONTEXT: usize = offset_of!(WHV_RUN_VP_EXIT_CONTEXT, VpContext);
    const PAYLOAD: usize = offset_of!(WHV_RUN_VP_EXIT_CONTEXT, Anonymous);
    same! {
        size_of::<ExitContext>(), size_of::<WHV_RUN_VP_EXIT_CONTEXT>();
        offset_of!(ExitContext, reason), offset_of!(WHV_RUN_VP_EXIT_CONTEXT, ExitReason);
        // The bit field after the 16-bit execution state.
        offset_of!(ExitContext, instruction_length_and_cr8), CONTEXT + size_of::<u16>();
        offset_of!(ExitContext, rip), CONTEXT + offset_of!(WHV_VP_EXIT_CONTEXT, Rip);
        offset_of!(ExitContext, access),
            PAYLOAD + offset_of!(WHV_X64_IO_PORT_ACCESS_CONTEXT, AccessInfo);
        offset_of!(ExitContext, access), PAYLOAD + offset_of!(WHV_MEMORY_ACCESS_CONTEXT, AccessInfo);
        offset_of!(ExitContext, place),
            PAYLOAD + offset_of!(WHV_X64_IO_PORT_ACCESS_CONTEXT, PortNumber);
        offset_of!(ExitContext, place), PAYLOAD + offset_of!(WHV_MEMORY_ACCESS_CONTEXT, Gpa);
        size_of::<RegisterValue>(), size_of::<WHV_REGISTER_VALUE>();
        size_of::<MemoryRange>(), size_of::<WHV_MEMORY_RANGE_ENTRY>();
        size_of::<Populate>(), size_of::<WHV_ADVISE_GPA_RANGE_POPULATE>();
        size_of::<PartitionHandle>(), size_of::<WHV_PARTITION_HANDLE>();
        size_of::<HRESULT>(), size_of::<windows_sys::core::HRESULT>();
        offset_of!(WHV_X64_SEGMENT_REGISTER, Limit), 8;
        offset_of!(WHV_X64_SEGMENT_REGISTER, Selector), 12;
        offset_of!(WHV_X64_SEGMENT_REGISTER, Anonymous), 14;
        offset_of!(WHV_X64_TABLE_REGISTER, Limit), 6;
        offset_of!(WHV_X64_TABLE_REGISTER, Base), 8;
    }
};

#[cfg(test)]
mod tests {
    use super::*;

    const PORT: u8 = 0xe9;

    fn port_exit() -> ExitContext {
        ExitContext {
            reason: REASON_PORT_ACCESS,
            // CR8 above the length.
            instruction_length_and_cr8: 0x52,
            rip: 0xffff_8000_0000_1000,
            access: PORT_WRITE | 1 << 1,
            place: 0xabcd_0000 | u64::from(PORT),
            ..ExitContext::new()
        }
    }

    #[test]
    fn the_doorbell_goes_on_after_its_instruction() {
        assert_eq!(
            port_exit().exit_at(PORT),
            Exit::Doorbell {
                resume: 0xffff_8000_0000_1002
            }
        );
        let unknown_length = ExitContext {
            instruction_length_and_cr8: 0x50,
            ..port_exit()
        };
        assert_eq!(unknown_length.exit_at(PORT), port_exit().exit_at(PORT));
    }

    #[test]
    fn other_ports_and_reads_are_not_the_doorbell() {
        let other_port = ExitContext {
            place: 0x80,
            ..port_exit()
        };
        let read = ExitContext {
            access: 1 << 1,
            ..port_exit()
        };
        assert!(matches!(other_port.exit_at(PORT), Exit::Other(_)));
        assert!(matches!(read.exit_at(PORT), Exit::Other(_)));
    }

    #[test]
    fn exits_are_told_apart() {
        let exit = |reason, access| {
            ExitContext {
                reason,
                access,
                place: 0x1234_5678,
                ..ExitContext::new()
            }
            .exit_at(PORT)
        };
        assert_eq!(exit(REASON_CANCELED, 0), Exit::Again);
        for (access, write) in [(0, false), (1, true), (2, false), (0xd, true)] {
            assert_eq!(
                exit(REASON_MEMORY_ACCESS, access),
                Exit::Memory {
                    physical: 0x1234_5678,
                    write
                }
            );
        }
        for reason in [0, 4, 5, 6, 8, 0x1002, 0xffff_ffff] {
            assert!(matches!(exit(reason, 0), Exit::Other(_)));
        }
    }

    #[test]
    fn segments_and_tables_have_the_interface_s_layout() {
        let bytes = |value: RegisterValue| {
            let mut bytes = [0u8; 16];
            bytes[..8].copy_from_slice(&value.0[0].to_le_bytes());
            bytes[8..].copy_from_slice(&value.0[1].to_le_bytes());
            bytes
        };
        assert_eq!(
            bytes(segment(0x1122_3344_5566_7788, 0x99aa_bbcc, 8, CODE_64_BIT)),
            [
                0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, 0xcc, 0xbb, 0xaa, 0x99, 0x08, 0x00,
                0x9b, 0xa0
            ]
        );
        assert_eq!(
            bytes(table(0x1122_3344_5566_7788, 0x0fff)),
            [
                0, 0, 0, 0, 0, 0, 0xff, 0x0f, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11
            ]
        );
    }
}
