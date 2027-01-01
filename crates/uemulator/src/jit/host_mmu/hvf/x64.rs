//! A vCPU on Intel Macs, whose framework is a thin layer over VMX: this fills in the VMCS. Field
//! encodings and control bits are those of the SDM (Vol. 3C 25 and appendices A and B), as in
//! `Hypervisor/hv_arch_vmx.h` of the macOS 11.3 SDK, compared with QEMU's `target/i386/hvf`.
//! What an adjusted control does not allow is an error here, or a strange exit in the self-test.

/// `VMCS_*`.
mod field {
    pub const GUEST_ES: u32 = 0x800;
    pub const GUEST_CS: u32 = 0x802;
    pub const GUEST_SS: u32 = 0x804;
    pub const GUEST_DS: u32 = 0x806;
    pub const GUEST_FS: u32 = 0x808;
    pub const GUEST_GS: u32 = 0x80a;
    pub const GUEST_LDTR: u32 = 0x80c;
    pub const GUEST_TR: u32 = 0x80e;
    /// What to add to a segment's selector field for its other fields.
    pub const LIMIT: u32 = 0x4800 - GUEST_ES;
    pub const ACCESS_RIGHTS: u32 = 0x4814 - GUEST_ES;
    pub const BASE: u32 = 0x6806 - GUEST_ES;
    pub const GUEST_LINK_POINTER: u32 = 0x2800;
    pub const GUEST_DEBUGCTL: u32 = 0x2802;
    pub const GUEST_EFER: u32 = 0x2806;
    pub const PIN_BASED_CONTROLS: u32 = 0x4000;
    pub const PRIMARY_CONTROLS: u32 = 0x4002;
    pub const EXCEPTION_BITMAP: u32 = 0x4004;
    pub const EXIT_CONTROLS: u32 = 0x400c;
    pub const ENTRY_CONTROLS: u32 = 0x4012;
    pub const SECONDARY_CONTROLS: u32 = 0x401e;
    pub const GUEST_GDTR_LIMIT: u32 = 0x4810;
    pub const GUEST_IDTR_LIMIT: u32 = 0x4812;
    pub const GUEST_INTERRUPTIBILITY: u32 = 0x4824;
    pub const GUEST_ACTIVITY: u32 = 0x4826;
    pub const CR0_MASK: u32 = 0x6000;
    pub const CR4_MASK: u32 = 0x6002;
    pub const CR0_SHADOW: u32 = 0x6004;
    pub const CR4_SHADOW: u32 = 0x6006;
    pub const GUEST_CR0: u32 = 0x6800;
    pub const GUEST_CR3: u32 = 0x6802;
    pub const GUEST_CR4: u32 = 0x6804;
    pub const GUEST_GDTR_BASE: u32 = 0x6816;
    pub const GUEST_IDTR_BASE: u32 = 0x6818;
    pub const GUEST_DR7: u32 = 0x681a;
    pub const GUEST_RSP: u32 = 0x681c;
    pub const GUEST_RIP: u32 = 0x681e;
    pub const GUEST_RFLAGS: u32 = 0x6820;
}

/// Leave on an external interrupt and on an NMI, which are the host's.
const PIN_EXTERNAL_INTERRUPT: u64 = 1 << 0;
const PIN_NMI: u64 = 1 << 3;
/// `hlt` and port accesses leave: the one would hang the thread, the other is the doorbell.
const PRIMARY_HLT: u64 = 1 << 7;
const PRIMARY_IO: u64 = 1 << 24;
const PRIMARY_SECONDARY: u64 = 1 << 31;
const ENTRY_LONG_MODE: u64 = 1 << 9;
const ENTRY_LOAD_EFER: u64 = 1 << 15;

/// Access rights (SDM Vol. 3C table 25-2): accessed ring 0 64-bit code, accessed flat data, a
/// busy 64-bit TSS, and a segment that is not there.
const RIGHTS_CODE64: u64 = 0xa09b;
const RIGHTS_DATA: u64 = 0xc093;
const RIGHTS_TSS64_BUSY: u64 = 0x8b;
const RIGHTS_UNUSABLE: u64 = 1 << 16;

const DR7_RESET: u64 = 0x400;

/// Exit reasons (SDM Vol. 3D appendix C); the bit says that the VM was not entered at all.
const REASON_EXCEPTION_OR_NMI: u32 = 0;
const REASON_EXTERNAL_INTERRUPT: u32 = 1;
const REASON_CR_ACCESS: u32 = 28;
const REASON_IO: u32 = 30;
const REASON_EPT_VIOLATION: u32 = 48;
const REASON_ENTRY_FAILED: u32 = 1 << 31;

/// VM-exit interruption information: valid, and an NMI as its type.
const INTERRUPTION_VALID: u64 = 1 << 31;
const INTERRUPTION_TYPE_MASK: u64 = 7 << 8;
const INTERRUPTION_TYPE_NMI: u64 = 2 << 8;

/// Exit qualification of a port access: one byte (0 in the size field), out, not a string
/// instruction, and the port.
const IO_KIND_MASK: u64 = 0x1f;
const IO_PORT_SHIFT: u32 = 16;
const IO_PORT_MASK: u64 = 0xffff;

/// Exit qualification of a control register access: which, how, and the general register.
const CR_NUMBER_MASK: u64 = 0xf;
const CR_ACCESS_SHIFT: u32 = 4;
const CR_ACCESS_MASK: u64 = 3;
const CR_ACCESS_TO: u64 = 0;
const CR_ACCESS_FROM: u64 = 1;
const CR_REGISTER_SHIFT: u32 = 8;
const CR_REGISTER_MASK: u64 = 0xf;
/// In a value moved to CR3: keep the TLB. Not part of the register.
const CR3_NO_FLUSH: u64 = 1 << 63;

/// Control bits a CPU must have set (`capability`'s low half) and may have set (its high half),
/// as the framework reports them.
fn adjusted(requested: u64, capability: u64) -> Option<u64> {
    let value = (requested | (capability & 0xffff_ffff)) & (capability >> 32);
    (value & requested == requested).then_some(value)
}

/// A control register with the bits VMX needs set (`fixed0`) and clear (not in `fixed1`).
fn fixed(requested: u64, fixed0: u64, fixed1: u64) -> Option<u64> {
    let value = (requested | fixed0) & fixed1;
    (value & requested == requested).then_some(value)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Next {
    /// The VM rang; RIP is still at the instruction.
    Rang,
    GoOn,
    /// The framework maps a page when the VM first touches it.
    PageMissing,
    /// `mov` from or to CR3 and this general register: some CPUs cannot do without the exit.
    ReadCr3(u8),
    WriteCr3(u8),
    Failed,
}

fn next(reason: u32, qualification: u64, interruption: u64, doorbell_port: u8) -> Next {
    // With `REASON_ENTRY_FAILED` it equals none of these.
    match reason {
        REASON_EXTERNAL_INTERRUPT => Next::GoOn,
        REASON_EXCEPTION_OR_NMI
            if interruption & INTERRUPTION_VALID != 0
                && interruption & INTERRUPTION_TYPE_MASK == INTERRUPTION_TYPE_NMI =>
        {
            Next::GoOn
        }
        REASON_IO
            if qualification & IO_KIND_MASK == 0
                && qualification >> IO_PORT_SHIFT & IO_PORT_MASK == u64::from(doorbell_port) =>
        {
            Next::Rang
        }
        REASON_EPT_VIOLATION => Next::PageMissing,
        REASON_CR_ACCESS if qualification & CR_NUMBER_MASK == 3 => {
            let register = (qualification >> CR_REGISTER_SHIFT & CR_REGISTER_MASK) as u8;
            match qualification >> CR_ACCESS_SHIFT & CR_ACCESS_MASK {
                CR_ACCESS_TO => Next::WriteCr3(register),
                CR_ACCESS_FROM => Next::ReadCr3(register),
                _ => Next::Failed,
            }
        }
        _ => Next::Failed,
    }
}

/// `hv_x86_reg_t` of a general register by its number in an instruction: the framework goes by
/// name, in the order rax, rcx, rdx, rbx, rsi, rdi, rsp, rbp, r8 to r15 from 2.
fn general_register(number: u8) -> u32 {
    const HV_X86_RAX: u32 = 2;
    const ORDER: [u32; 16] = [0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15];
    HV_X86_RAX + ORDER[usize::from(number & 15)]
}

/// The vCPU's state and controls as VMCS fields.
#[cfg(target_arch = "x86_64")]
fn guest_fields(state: &crate::jit::host_mmu::VcpuState) -> Vec<(u32, u64)> {
    use field::*;
    const WHOLE: u64 = 0xffff_ffff;
    let code = (state.code_selector, 0, WHOLE, RIGHTS_CODE64);
    let data = (state.data_selector, 0, WHOLE, RIGHTS_DATA);
    let gs = (state.data_selector, state.gs_base, WHOLE, RIGHTS_DATA);
    let absent = (0, 0, 0, RIGHTS_UNUSABLE);
    let task = (
        state.task_selector,
        state.tss_base,
        u64::from(state.tss_limit),
        RIGHTS_TSS64_BUSY,
    );
    let mut fields = Vec::new();
    for (segment, (selector, base, limit, rights)) in [
        (GUEST_ES, data),
        (GUEST_CS, code),
        (GUEST_SS, data),
        (GUEST_DS, data),
        (GUEST_FS, data),
        (GUEST_GS, gs),
        (GUEST_LDTR, absent),
        (GUEST_TR, task),
    ] {
        fields.extend([
            (segment, u64::from(selector)),
            (segment + BASE, base),
            (segment + LIMIT, limit),
            (segment + ACCESS_RIGHTS, rights),
        ]);
    }
    fields.extend([
        (GUEST_GDTR_BASE, state.gdt_base),
        (GUEST_GDTR_LIMIT, u64::from(state.gdt_limit)),
        (GUEST_IDTR_BASE, state.idt_base),
        (GUEST_IDTR_LIMIT, u64::from(state.idt_limit)),
        (GUEST_LINK_POINTER, u64::MAX),
        (GUEST_DEBUGCTL, 0),
        (GUEST_INTERRUPTIBILITY, 0),
        (GUEST_ACTIVITY, 0),
        // The monitor handles its own exceptions.
        (EXCEPTION_BITMAP, 0),
        (GUEST_CR3, state.cr3),
        (GUEST_EFER, state.efer),
        (GUEST_DR7, DR7_RESET),
        (GUEST_RSP, state.rsp),
        (GUEST_RIP, state.rip),
        (GUEST_RFLAGS, state.rflags),
    ]);
    fields
}

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
pub(super) use vcpu::{Vcpu, address_bits};

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
mod vcpu {
    use core::ffi::c_void;

    use super::super::ffi::{self, Return};
    use super::super::process::check;
    use super::*;
    use crate::cpu::CR0_NE;
    use crate::jit::host_mmu::monitor::DOORBELL_PORT;
    use crate::jit::host_mmu::{Unavailable, VcpuState};

    unsafe extern "C" {
        fn hv_vcpu_create(vcpu: *mut u32, flags: u64) -> Return;
        fn hv_vcpu_destroy(vcpu: u32) -> Return;
        fn hv_vcpu_read_register(vcpu: u32, register: u32, value: *mut u64) -> Return;
        fn hv_vcpu_write_register(vcpu: u32, register: u32, value: u64) -> Return;
        fn hv_vcpu_read_fpstate(vcpu: u32, buffer: *mut c_void, size: usize) -> Return;
        fn hv_vcpu_write_fpstate(vcpu: u32, buffer: *mut c_void, size: usize) -> Return;
        fn hv_vcpu_invalidate_tlb(vcpu: u32) -> Return;
        /// Returns at every exit. `hv_vcpu_run_until`, which it is deprecated for, would hide
        /// interrupts and missing pages, but fails at random on macOS 10.15 (VirtualBox,
        /// `NEMR3Native-darwin.cpp`).
        fn hv_vcpu_run(vcpu: u32) -> Return;
        fn hv_vmx_vcpu_read_vmcs(vcpu: u32, field: u32, value: *mut u64) -> Return;
        fn hv_vmx_vcpu_write_vmcs(vcpu: u32, field: u32, value: u64) -> Return;
        fn hv_vmx_read_capability(which: u32, value: *mut u64) -> Return;
    }

    /// `hv_x86_reg_t`.
    const HV_X86_XCR0: u32 = 50;
    /// `hv_vmx_capability_t`. Those of the control registers are there from macOS 11.
    const CAPABILITY_PIN_BASED: u32 = 0;
    const CAPABILITY_PRIMARY: u32 = 1;
    const CAPABILITY_SECONDARY: u32 = 2;
    const CAPABILITY_ENTRY: u32 = 3;
    const CAPABILITY_EXIT: u32 = 4;
    const CAPABILITY_CR0_FIXED0: u32 = 11;
    const CAPABILITY_CR0_FIXED1: u32 = 12;
    const CAPABILITY_CR4_FIXED0: u32 = 13;
    const CAPABILITY_CR4_FIXED1: u32 = 14;
    const CR4_VMXE: u64 = 1 << 13;

    /// Read-only VMCS fields.
    const INSTRUCTION_ERROR: u32 = 0x4400;
    const EXIT_REASON: u32 = 0x4402;
    const EXIT_INTERRUPTION: u32 = 0x4404;
    const EXIT_INSTRUCTION_LENGTH: u32 = 0x440c;
    const EXIT_QUALIFICATION: u32 = 0x6400;
    const GUEST_PHYSICAL_ADDRESS: u32 = 0x2400;

    /// The framework's buffer for `hv_vcpu_read_fpstate` has the size of an XSAVE area; a page
    /// holds AVX-512's and is what QEMU and others pass.
    #[repr(C, align(64))]
    struct VectorState([u8; 4096]);
    /// Offsets in the FXSAVE area, and the values the x86-64 ABI starts a thread with.
    const FCW_AT: usize = 0;
    const FCW: u16 = 0x37f;
    const MXCSR_AT: usize = 24;
    const MXCSR: u32 = 0x1f80;

    /// How often in a row the VM may find the same page missing. The first exit puts it there;
    /// more often means that the framework has nothing for the address.
    const SAME_PAGE_MISSING: u32 = 64;
    /// Other exits in one `run` that are nobody's fault: host interrupts, for hours.
    const IDLE_EXITS: u64 = 1 << 32;

    /// The physical address bits a VM's own page tables may use: the CPU's.
    pub(in super::super) fn address_bits() -> u32 {
        /// CPUID leaf with the number in EAX's low byte.
        const ADDRESS_SIZES: u32 = 0x8000_0008;
        const FOUR_LEVEL_EPT_BITS: u32 = 48;
        // SAFETY: every 64-bit CPU has the leaf.
        #[allow(unused_unsafe)]
        let sizes = unsafe { core::arch::x86_64::__cpuid(ADDRESS_SIZES) };
        (sizes.eax & 0xff).clamp(36, FOUR_LEVEL_EPT_BITS)
    }

    fn capability(which: u32) -> Result<u64, Unavailable> {
        let mut value = 0;
        // SAFETY: as declared in `hv_vmx.h`.
        let result = unsafe { hv_vmx_read_capability(which, &mut value) };
        check(result, &format!("VMX capability {which}"))?;
        Ok(value)
    }

    pub(in super::super) struct Vcpu {
        id: u32,
    }

    impl Vcpu {
        pub fn new(state: &VcpuState) -> Result<Vcpu, Unavailable> {
            let mut id = 0;
            // SAFETY: `HV_VCPU_DEFAULT`.
            let result = unsafe { hv_vcpu_create(&mut id, 0) };
            if result == ffi::HV_BUSY {
                return Err(Unavailable(
                    "the thread has a vCPU already, and Hypervisor.framework allows it one".into(),
                ));
            }
            check(result, "hv_vcpu_create")?;
            let vcpu = Vcpu { id };
            vcpu.set_controls()?;
            vcpu.set_control_registers(state)?;
            for (field, value) in guest_fields(state) {
                vcpu.write(field, value)?;
            }
            // After CR4.OSXSAVE.
            if state.xcr0 != 0 {
                vcpu.write_register(HV_X86_XCR0, state.xcr0)?;
            }
            vcpu.set_vector_state()?;
            Ok(vcpu)
        }

        fn set_controls(&self) -> Result<(), Unavailable> {
            for (field, requested, which) in [
                (
                    field::PIN_BASED_CONTROLS,
                    PIN_EXTERNAL_INTERRUPT | PIN_NMI,
                    CAPABILITY_PIN_BASED,
                ),
                (
                    field::PRIMARY_CONTROLS,
                    PRIMARY_HLT | PRIMARY_IO | PRIMARY_SECONDARY,
                    CAPABILITY_PRIMARY,
                ),
                // The framework adds what it needs (EPT, VPID) to these itself.
                (field::SECONDARY_CONTROLS, 0, CAPABILITY_SECONDARY),
                (field::EXIT_CONTROLS, 0, CAPABILITY_EXIT),
                (
                    field::ENTRY_CONTROLS,
                    ENTRY_LONG_MODE | ENTRY_LOAD_EFER,
                    CAPABILITY_ENTRY,
                ),
            ] {
                let capability = capability(which)?;
                let value = adjusted(requested, capability).ok_or_else(|| {
                    Unavailable(format!(
                        "the CPU lacks one of the VMX controls {requested:#x} \
                         (capability {which}: {capability:#x})"
                    ))
                })?;
                self.write(field, value)?;
            }
            Ok(())
        }

        fn set_control_registers(&self, state: &VcpuState) -> Result<(), Unavailable> {
            let bits = |which0, which1, otherwise| {
                match (capability(which0), capability(which1)) {
                    (Ok(fixed0), Ok(fixed1)) => (fixed0, fixed1),
                    // macOS 10.15: what every CPU with VMX asks for, beyond what `state` has.
                    _ => (otherwise, u64::MAX),
                }
            };
            for (register, requested, (fixed0, fixed1), mask, shadow) in [
                (
                    field::GUEST_CR0,
                    state.cr0,
                    bits(CAPABILITY_CR0_FIXED0, CAPABILITY_CR0_FIXED1, CR0_NE),
                    field::CR0_MASK,
                    field::CR0_SHADOW,
                ),
                (
                    field::GUEST_CR4,
                    state.cr4,
                    bits(CAPABILITY_CR4_FIXED0, CAPABILITY_CR4_FIXED1, CR4_VMXE),
                    field::CR4_MASK,
                    field::CR4_SHADOW,
                ),
            ] {
                let value = fixed(requested, fixed0, fixed1).ok_or_else(|| {
                    Unavailable(format!(
                        "a VM cannot have {requested:#x} in a control register \
                         (allowed: {fixed1:#x})"
                    ))
                })?;
                // The VM does not write them: every bit is the host's, so a write is an exit.
                self.write(mask, u64::MAX)?;
                self.write(shadow, requested)?;
                self.write(register, value)?;
            }
            Ok(())
        }

        fn set_vector_state(&self) -> Result<(), Unavailable> {
            let mut buffer = Box::new(VectorState([0; 4096]));
            let size = size_of::<VectorState>();
            let pointer = (&raw mut *buffer).cast();
            // SAFETY: the buffer has that size.
            let result = unsafe { hv_vcpu_read_fpstate(self.id, pointer, size) };
            check(result, "hv_vcpu_read_fpstate")?;
            buffer.0[FCW_AT..][..2].copy_from_slice(&FCW.to_le_bytes());
            buffer.0[MXCSR_AT..][..4].copy_from_slice(&MXCSR.to_le_bytes());
            let pointer = (&raw mut *buffer).cast();
            // SAFETY: as above.
            let result = unsafe { hv_vcpu_write_fpstate(self.id, pointer, size) };
            check(result, "hv_vcpu_write_fpstate")
        }

        fn read(&self, field: u32) -> Result<u64, Unavailable> {
            let mut value = 0;
            // SAFETY: the vCPU is this thread's, here and below.
            let result = unsafe { hv_vmx_vcpu_read_vmcs(self.id, field, &mut value) };
            check(result, &format!("reading VMCS field {field:#x}"))?;
            Ok(value)
        }

        fn write(&self, field: u32, value: u64) -> Result<(), Unavailable> {
            let result = unsafe { hv_vmx_vcpu_write_vmcs(self.id, field, value) };
            check(
                result,
                &format!("writing {value:#x} to VMCS field {field:#x}"),
            )
        }

        fn write_register(&self, register: u32, value: u64) -> Result<(), Unavailable> {
            let result = unsafe { hv_vcpu_write_register(self.id, register, value) };
            check(
                result,
                &format!("writing {value:#x} to register {register}"),
            )
        }

        fn skip_instruction(&self) -> Result<(), Unavailable> {
            let length = self.read(EXIT_INSTRUCTION_LENGTH)?;
            self.write(field::GUEST_RIP, self.read(field::GUEST_RIP)? + length)
        }

        pub fn run(&mut self) -> Result<(), String> {
            self.run_to_doorbell().map_err(|why| why.0)
        }

        fn run_to_doorbell(&mut self) -> Result<(), Unavailable> {
            let mut missing = (0, 0);
            let mut times_missing = 0;
            for _ in 0..IDLE_EXITS {
                // SAFETY: the vCPU is this thread's (`Platform::run`).
                let result = unsafe { hv_vcpu_run(self.id) };
                if result != ffi::HV_SUCCESS {
                    let error = self.read(INSTRUCTION_ERROR).unwrap_or(0);
                    return check(result, &format!("hv_vcpu_run (VMX error {error})"));
                }
                let reason = self.read(EXIT_REASON)? as u32;
                let qualification = match reason {
                    REASON_EXTERNAL_INTERRUPT => 0,
                    _ => self.read(EXIT_QUALIFICATION)?,
                };
                let interruption = match reason {
                    REASON_EXCEPTION_OR_NMI => self.read(EXIT_INTERRUPTION)?,
                    _ => 0,
                };
                match next(reason, qualification, interruption, DOORBELL_PORT) {
                    Next::Rang => return self.skip_instruction(),
                    Next::GoOn => {}
                    Next::PageMissing => {
                        let this = (
                            self.read(GUEST_PHYSICAL_ADDRESS)?,
                            self.read(field::GUEST_RIP)?,
                        );
                        times_missing = if this == missing {
                            times_missing + 1
                        } else {
                            0
                        };
                        missing = this;
                        if times_missing >= SAME_PAGE_MISSING {
                            return Err(Unavailable(format!(
                                "nothing is mapped at physical {:#x}, which {:#x} accesses \
                                 (qualification {qualification:#x})",
                                this.0, this.1
                            )));
                        }
                    }
                    Next::ReadCr3(register) => {
                        let value = self.read(field::GUEST_CR3)?;
                        self.write_register(general_register(register), value)?;
                        self.skip_instruction()?;
                    }
                    Next::WriteCr3(register) => {
                        let mut value = 0;
                        let result = unsafe {
                            hv_vcpu_read_register(self.id, general_register(register), &mut value)
                        };
                        check(result, "hv_vcpu_read_register")?;
                        self.write(field::GUEST_CR3, value & !CR3_NO_FLUSH)?;
                        // The instruction would have dropped the VM's translations.
                        let result = unsafe { hv_vcpu_invalidate_tlb(self.id) };
                        check(result, "hv_vcpu_invalidate_tlb")?;
                        self.skip_instruction()?;
                    }
                    Next::Failed => {
                        let rip = self.read(field::GUEST_RIP)?;
                        let entry = if reason & REASON_ENTRY_FAILED != 0 {
                            "the VM could not be entered, "
                        } else {
                            ""
                        };
                        return Err(Unavailable(format!(
                            "unexpected exit at {rip:#x}: {entry}reason {}, \
                             qualification {qualification:#x}, interruption {interruption:#x}",
                            reason & !REASON_ENTRY_FAILED
                        )));
                    }
                }
            }
            Err(Unavailable(
                "the VM exits again and again without getting on".into(),
            ))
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

    const PORT: u8 = 0xe9;

    #[test]
    fn controls_are_adjusted_or_refused() {
        // Bits 1, 2 and 4 must be set; bits 0 to 7 may be.
        let capability = 0xff_0000_0016;
        assert_eq!(adjusted(0, capability), Some(0x16));
        assert_eq!(adjusted(1 << 7, capability), Some(0x96));
        assert_eq!(adjusted(1 << 8, capability), None);
        assert_eq!(fixed(0x20, 0x2000, 0x3727ff), Some(0x2020));
        assert_eq!(fixed(1 << 23, 0x2000, 0x3727ff), None);
    }

    #[test]
    fn exits_are_told_apart() {
        let io = |kind: u64, port: u64| next(30, port << 16 | kind, 0, PORT);
        assert_eq!(io(0, 0xe9), Next::Rang);
        // By immediate rather than DX; both ways are how the doorbell may be written.
        assert_eq!(io(1 << 6, 0xe9), Next::Rang);
        assert_eq!(io(0, 0xe8), Next::Failed);
        // Four bytes, in, and `outsb`.
        assert_eq!(io(3, 0xe9), Next::Failed);
        assert_eq!(io(1 << 3, 0xe9), Next::Failed);
        assert_eq!(io(1 << 4, 0xe9), Next::Failed);
        assert_eq!(next(1, 0, 0, PORT), Next::GoOn);
        assert_eq!(next(0, 0, 0x8000_0202, PORT), Next::GoOn);
        assert_eq!(next(0, 0, 0x8000_030e, PORT), Next::Failed);
        assert_eq!(next(48, 0x181, 0, PORT), Next::PageMissing);
        // `mov cr3, rdx`, `mov r9, cr3`, `mov cr0, rax`.
        assert_eq!(next(28, 2 << 8 | 3, 0, PORT), Next::WriteCr3(2));
        assert_eq!(next(28, 9 << 8 | 1 << 4 | 3, 0, PORT), Next::ReadCr3(9));
        assert_eq!(next(28, 0, 0, PORT), Next::Failed);
        for reason in [2, 12, 49, 1 << 31 | 1, 1 << 31 | 33, 1 << 31 | 48] {
            assert_eq!(next(reason, 0, 0, PORT), Next::Failed, "{reason:#x}");
        }
    }

    #[test]
    fn segment_fields_are_where_the_header_has_them() {
        // VMCS_GUEST_*_LIMIT, _AR and _BASE of `hv_arch_vmx.h`.
        for (selector, limit, rights, base) in [
            (field::GUEST_ES, 0x4800, 0x4814, 0x6806),
            (field::GUEST_CS, 0x4802, 0x4816, 0x6808),
            (field::GUEST_SS, 0x4804, 0x4818, 0x680a),
            (field::GUEST_DS, 0x4806, 0x481a, 0x680c),
            (field::GUEST_FS, 0x4808, 0x481c, 0x680e),
            (field::GUEST_GS, 0x480a, 0x481e, 0x6810),
            (field::GUEST_LDTR, 0x480c, 0x4820, 0x6812),
            (field::GUEST_TR, 0x480e, 0x4822, 0x6814),
        ] {
            assert_eq!(selector + field::LIMIT, limit);
            assert_eq!(selector + field::ACCESS_RIGHTS, rights);
            assert_eq!(selector + field::BASE, base);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_state_goes_into_its_fields_once_each() {
        let state = crate::jit::host_mmu::VcpuState {
            rip: 1,
            rsp: 2,
            rflags: 3,
            cr0: 4,
            cr3: 5,
            cr4: 6,
            efer: 7,
            xcr0: 8,
            gs_base: 9,
            gdt_base: 10,
            gdt_limit: 11,
            idt_base: 12,
            idt_limit: 13,
            tss_base: 14,
            tss_limit: 15,
            code_selector: 16,
            data_selector: 17,
            task_selector: 18,
        };
        let fields = guest_fields(&state);
        let map: std::collections::BTreeMap<u32, u64> = fields.iter().copied().collect();
        assert_eq!(map.len(), fields.len());
        for (field, value) in [
            (0x681e, 1),
            (0x681c, 2),
            (0x6820, 3),
            (0x6802, 5),
            (0x2806, 7),
            (0x6810, 9),
            (0x6816, 10),
            (0x4810, 11),
            (0x6818, 12),
            (0x4812, 13),
            (0x6814, 14),
            (0x480e, 15),
            (0x802, 16),
            (0x804, 17),
            (0x80a, 17),
            (0x80e, 18),
        ] {
            assert_eq!(map[&field], value, "{field:#x}");
        }
    }

    #[test]
    fn general_registers_by_number() {
        // HV_X86_RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8 to R15 of `hv_arch_x86.h`.
        let by_number: Vec<u32> = (0..16).map(general_register).collect();
        let header = [2, 3, 4, 5, 8, 9, 6, 7, 10, 11, 12, 13, 14, 15, 16, 17];
        assert_eq!(by_number, header);
    }
}
