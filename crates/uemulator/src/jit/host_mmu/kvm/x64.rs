//! What KVM needs to know about an x86-64 vCPU. The structures and numbers are those of
//! `asm/kvm.h`.

use std::io::Error;

use libc::{c_int, c_ulong};

use super::{failed, ioctl};
use crate::jit::host_mmu::{Unavailable, VcpuState};

const KVM_GET_SUPPORTED_CPUID: c_ulong = 0xc008_ae05;
const KVM_GET_REGS: c_ulong = 0x8090_ae81;
const KVM_SET_REGS: c_ulong = 0x4090_ae82;
const KVM_GET_SREGS: c_ulong = 0x8138_ae83;
const KVM_SET_SREGS: c_ulong = 0x4138_ae84;
const KVM_SET_CPUID2: c_ulong = 0x4008_ae90;
const KVM_SET_XCRS: c_ulong = 0x4188_aea7;

/// `KVM_MAX_CPUID_ENTRIES`; KVM refuses a list that is too short.
const CPUID_ENTRIES: usize = 256;
const CPUID_ADDRESS_SIZES: u32 = 0x8000_0008;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CpuidEntry {
    function: u32,
    index: u32,
    flags: u32,
    eax: u32,
    ebx: u32,
    ecx: u32,
    edx: u32,
    padding: [u32; 3],
}

#[repr(C)]
struct Cpuid {
    count: u32,
    padding: u32,
    entries: [CpuidEntry; CPUID_ENTRIES],
}

#[repr(C)]
#[derive(Default)]
struct Registers {
    /// rax, rbx, rcx, rdx, rsi and rdi.
    first: [u64; 6],
    rsp: u64,
    /// rbp and r8 to r15.
    others: [u64; 9],
    rip: u64,
    rflags: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Segment {
    base: u64,
    limit: u32,
    selector: u16,
    kind: u8,
    present: u8,
    dpl: u8,
    default_32: u8,
    not_system: u8,
    long: u8,
    granularity: u8,
    available: u8,
    unusable: u8,
    padding: u8,
}

#[repr(C)]
#[derive(Default)]
struct DescriptorTable {
    base: u64,
    limit: u16,
    padding: [u16; 3],
}

#[repr(C)]
#[derive(Default)]
struct SpecialRegisters {
    cs: Segment,
    ds: Segment,
    es: Segment,
    fs: Segment,
    gs: Segment,
    ss: Segment,
    tr: Segment,
    ldt: Segment,
    gdt: DescriptorTable,
    idt: DescriptorTable,
    cr0: u64,
    cr2: u64,
    cr3: u64,
    cr4: u64,
    cr8: u64,
    efer: u64,
    apic_base: u64,
    interrupts: [u64; 4],
}

const EXTENDED_CONTROLS: usize = 16;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ExtendedControl {
    register: u32,
    reserved: u32,
    value: u64,
}

#[repr(C)]
#[derive(Default)]
struct ExtendedControls {
    count: u32,
    flags: u32,
    registers: [ExtendedControl; EXTENDED_CONTROLS],
    padding: [u64; 16],
}

/// The size a request's number says its structure has.
const fn request_bytes(request: c_ulong) -> usize {
    (request >> 16 & 0x3fff) as usize
}
const _: () = {
    assert!(size_of::<Registers>() == request_bytes(KVM_SET_REGS));
    assert!(size_of::<SpecialRegisters>() == request_bytes(KVM_SET_SREGS));
    assert!(size_of::<ExtendedControls>() == request_bytes(KVM_SET_XCRS));
    assert!(size_of::<CpuidEntry>() == 40);
};

/// The features KVM can give a guest on this CPU.
fn supported_cpuid(kvm: c_int) -> Result<Box<Cpuid>, Error> {
    let mut cpuid = Box::new(Cpuid {
        count: CPUID_ENTRIES as u32,
        padding: 0,
        entries: [CpuidEntry::default(); CPUID_ENTRIES],
    });
    // SAFETY: the list has as many entries as it says.
    unsafe { ioctl(kvm, KVM_GET_SUPPORTED_CPUID, &raw mut *cpuid as u64) }?;
    Ok(cpuid)
}

pub(super) fn physical_bits(kvm: c_int) -> Result<u32, Error> {
    /// What four levels of nested page tables translate, whatever the CPU has.
    const FOUR_LEVELS: u32 = 48;
    /// Of a CPU that does not say (SDM Vol. 3A 4.1.4).
    const UNSAID: u32 = 36;
    let cpuid = supported_cpuid(kvm)?;
    let sizes = cpuid.entries[..cpuid.count as usize]
        .iter()
        .find(|entry| entry.function == CPUID_ADDRESS_SIZES)
        .map_or(UNSAID, |entry| entry.eax);
    // Linux 6.9 and later say in the second field what the nested tables reach, if that is less.
    let (cpu, nested) = (sizes & 0xff, sizes >> 16 & 0xff);
    let reach = if nested == 0 { cpu } else { cpu.min(nested) };
    Ok(reach.min(FOUR_LEVELS))
}

/// Gives the new vCPU the host's features, and `state`.
pub(super) fn set_state(kvm: c_int, vcpu: c_int, state: &VcpuState) -> Result<(), Unavailable> {
    let cpuid = supported_cpuid(kvm).map_err(failed("KVM_GET_SUPPORTED_CPUID"))?;
    // SAFETY: each request reads or writes the structure it is given, whose size is checked above.
    unsafe {
        // First, because KVM checks the control registers against it.
        ioctl(vcpu, KVM_SET_CPUID2, &raw const *cpuid as u64).map_err(failed("KVM_SET_CPUID2"))?;
        // What is not set here, the APIC's base for one, keeps its value.
        let mut special = SpecialRegisters::default();
        ioctl(vcpu, KVM_GET_SREGS, &raw mut special as u64).map_err(failed("KVM_GET_SREGS"))?;
        set_special(&mut special, state);
        ioctl(vcpu, KVM_SET_SREGS, &raw const special as u64).map_err(failed("KVM_SET_SREGS"))?;
        let registers = Registers {
            rsp: state.rsp,
            rip: state.rip,
            rflags: state.rflags,
            ..Registers::default()
        };
        ioctl(vcpu, KVM_SET_REGS, &raw const registers as u64).map_err(failed("KVM_SET_REGS"))?;
        if state.xcr0 != 0 {
            let mut controls = ExtendedControls {
                count: 1,
                ..ExtendedControls::default()
            };
            controls.registers[0].value = state.xcr0;
            ioctl(vcpu, KVM_SET_XCRS, &raw const controls as u64)
                .map_err(failed("KVM_SET_XCRS"))?;
        }
    }
    Ok(())
}

fn set_special(special: &mut SpecialRegisters, state: &VcpuState) {
    /// Segment types (SDM Vol. 3A 3.4.5.1 and 3.5): accessed code and data, a busy 64-bit TSS.
    const CODE: u8 = 0xb;
    const DATA: u8 = 0x3;
    const TASK_BUSY: u8 = 0xb;
    let flat = Segment {
        limit: u32::MAX,
        present: 1,
        not_system: 1,
        granularity: 1,
        ..Segment::default()
    };
    let data = Segment {
        selector: state.data_selector,
        kind: DATA,
        default_32: 1,
        ..flat
    };
    special.cs = Segment {
        selector: state.code_selector,
        kind: CODE,
        long: 1,
        ..flat
    };
    (special.ds, special.es, special.fs, special.ss) = (data, data, data, data);
    special.gs = Segment {
        base: state.gs_base,
        ..data
    };
    special.tr = Segment {
        base: state.tss_base,
        limit: state.tss_limit,
        selector: state.task_selector,
        kind: TASK_BUSY,
        present: 1,
        ..Segment::default()
    };
    special.gdt.base = state.gdt_base;
    special.gdt.limit = state.gdt_limit;
    special.idt.base = state.idt_base;
    special.idt.limit = state.idt_limit;
    special.cr0 = state.cr0;
    special.cr3 = state.cr3;
    special.cr4 = state.cr4;
    special.efer = state.efer;
}

/// Where the vCPU is, for the message about an exit nobody expected.
pub(super) fn describe(vcpu: c_int) -> String {
    let (mut registers, mut special) = (Registers::default(), SpecialRegisters::default());
    // SAFETY: as in `set_state`.
    let read = unsafe {
        ioctl(vcpu, KVM_GET_REGS, &raw mut registers as u64)
            .and_then(|_| ioctl(vcpu, KVM_GET_SREGS, &raw mut special as u64))
    };
    match read {
        Ok(_) => format!(
            "rip {:#x}, rsp {:#x}, cr2 {:#x}",
            registers.rip, registers.rsp, special.cr2
        ),
        Err(error) => format!("registers unknown: {error}"),
    }
}
