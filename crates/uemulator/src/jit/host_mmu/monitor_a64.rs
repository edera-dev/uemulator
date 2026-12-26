//! The VM's side of the mailbox on arm64, and the state its vCPU starts in.
//!
//! Everything runs at EL1 on SP_EL1 with interrupts masked. TPIDR_EL1 is the mailbox. TPIDR_EL0
//! and TPIDRRO_EL0 are the fault handler's to put registers aside in. Nothing else uses the
//! three: the VM has no EL0 and no operating system.
//!
//! **Instruction caches.** The library writes code through its own address, cleans and
//! invalidates by that address (`ExecMem`, `sys::flush_code`), and the VM runs it at the biased
//! one. That is enough:
//! - `dc cvau` cleans the line of the physical address, whatever address named it.
//! - `ic ivau` reaches every core of the inner shareable domain. A physically tagged and indexed
//!   cache drops the physical line. A virtually indexed one may drop only the lines of the set
//!   the address selects, but `HOST_BIAS` flips bits 46 and up and an index is made of far lower
//!   ones, so the biased address selects the same set.
//! - The barrier at the VM's end is the entry into it, an exception return.
//!
//! On macOS the VM runs a copy of the code buffer at another physical address, since a `MAP_JIT`
//! page must not be mapped into a VM (`hvf`). There the copy needs all of this itself, by its
//! own host address, for every word written or patched, before the VM can reach it. Its address
//! has other low bits than the biased one, which is sound only because Apple's instruction caches
//! are physically indexed (CTR_EL0.L1Ip is PIPT).

use core::mem::offset_of;

use super::tables::{Rights, Tables};
use super::{
    Fault, Mailbox, Platform as _, Probes, Reason, Unavailable, biased, platform::Platform,
};
use crate::jit::a64::{Asm, XZR, system_register};

/// What a platform sets before the vCPU first runs at EL1h with interrupts masked; everything
/// else stays as the hypervisor makes it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VcpuState {
    pub pc: u64,
    pub sp_el1: u64,
    /// The processor state, in the layout of SPSR_EL1.
    pub pstate: u64,
    pub sctlr_el1: u64,
    pub tcr_el1: u64,
    pub ttbr0_el1: u64,
    /// Bits 63:48 are the ASID of both halves (`TCR_A1`), zero here. A platform whose vCPUs share
    /// a VMID (one VM for the process) must give each its own, below 256: nothing else keeps one
    /// vCPU from using another's translations. The monitor reads it from the register.
    pub ttbr1_el1: u64,
    pub mair_el1: u64,
    pub vbar_el1: u64,
    pub cpacr_el1: u64,
    /// The mailbox, biased.
    pub tpidr_el1: u64,
}

/// How a platform's VM rings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum Doorbell {
    /// `hvc #0`.
    Hvc,
    /// A store to this physical page, which the platform leaves unmapped. The tables map
    /// `DOORBELL_ADDRESS` to it, as device memory.
    Store(u64),
}

/// Where the doorbell's page is for `Doorbell::Store`: the first of the biased half, inside
/// `BIAS_GUARD`, so no region is there. One `movz` makes it. No guest address can: with bit 63
/// clear and a 32-bit displacement it stays below 0x8000_0000_8000_0000 or in the last 2 GiB.
pub(crate) const DOORBELL_ADDRESS: u64 = 0xffff << DOORBELL_ADDRESS_SHIFT;
const DOORBELL_ADDRESS_SHIFT: u32 = 48;

const TPIDR_EL1: u32 = system_register(3, 0, 13, 0, 4);
const TTBR1_EL1: u32 = system_register(3, 0, 2, 0, 1);

const DSB_ISH: u32 = 0xd503_3b9f;
const DSB_ISHST: u32 = 0xd503_3a9f;
const ISB: u32 = 0xd503_3fdf;
const HVC_0: u32 = 0xd400_0002;
/// `tlbi aside1, x0`; the register is in the low bits.
const TLBI_ASIDE1: u32 = 0xd508_8740;

/// The registers a helper call may change besides its result: AAPCS64's own two for calls.
const SCRATCH: u32 = 16;
const MAILBOX: u32 = 17;

/// Rings. `MAILBOX` and NZCV keep their values, `SCRATCH` does not.
fn ring(asm: &mut Asm) {
    match Platform::DOORBELL {
        Doorbell::Hvc => asm.system(HVC_0),
        Doorbell::Store(_) => {
            asm.movz(SCRATCH, 0xffff, DOORBELL_ADDRESS_SHIFT / 16);
            // Without write-back or a second register: KVM needs the syndrome to describe it.
            asm.str_w(XZR, SCRATCH, 0);
        }
    }
}

/// Drops this vCPU's translations if the library asked for it (`Mailbox::flush`), with the
/// mailbox in `MAILBOX`. Clobbers `SCRATCH`; keeps NZCV.
///
/// The library changes a live entry in place, also the page it maps to, with no invalid entry
/// and `tlbi` in between (break-before-make). That is sound because nothing accesses such an
/// address before this runs: the VM stands still while the library writes, and what the monitor
/// itself touches (its code, the mailbox, the stack) is never remapped.
fn drop_translations(asm: &mut Asm) {
    let done = asm.label();
    asm.ldr_w(SCRATCH, MAILBOX, offset_of!(Mailbox, flush) as u32);
    asm.cbz(SCRATCH, done, false);
    asm.str_w(XZR, MAILBOX, offset_of!(Mailbox, flush) as u32);
    asm.mrs(SCRATCH, TTBR1_EL1);
    assert!(asm.and_imm(SCRATCH, SCRATCH, ASID_MASK, true));
    // The table writes were the library's, at another address. Inner shareable although `tlbi`
    // is local, because a hypervisor may broadcast it (HCR_EL2.FB) to cover a vCPU that moves
    // between cores.
    asm.system(DSB_ISHST);
    asm.system(TLBI_ASIDE1 | SCRATCH);
    asm.system(DSB_ISH);
    asm.system(ISB);
    asm.bind(done);
}

const ASID_MASK: u64 = 0xffff << 48;

/// A helper call, in place of `blr x16`: the function in x16, arguments in x0 to x3, the result
/// in x0. Clobbers x16 and x17 and nothing else, neither NZCV nor the registers a C function may
/// clobber. A biased pointer in x0 reaches the function as the host's.
pub(crate) fn emit_call(asm: &mut Asm) {
    asm.mrs(MAILBOX, TPIDR_EL1);
    asm.str(SCRATCH, MAILBOX, offset_of!(Mailbox, function) as u32);
    let arguments = offset_of!(Mailbox, arguments) as i32;
    asm.stp_off(0, 1, MAILBOX, arguments);
    asm.stp_off(2, 3, MAILBOX, arguments + 16);
    asm.movz(SCRATCH, Reason::Call as u32, 0);
    asm.str_w(SCRATCH, MAILBOX, offset_of!(Mailbox, reason) as u32);
    ring(asm);
    drop_translations(asm);
    asm.ldr(0, MAILBOX, offset_of!(Mailbox, result) as u32);
}

const TPIDR_EL0: u32 = system_register(3, 3, 13, 0, 2);
const TPIDRRO_EL0: u32 = system_register(3, 3, 13, 0, 3);
const ESR_EL1: u32 = system_register(3, 0, 5, 2, 0);
const FAR_EL1: u32 = system_register(3, 0, 6, 0, 0);
const ELR_EL1: u32 = system_register(3, 0, 4, 0, 1);

const ERET: u32 = 0xd69f_03e0;

const PAGE: usize = 4096;
/// The vectors, and after them the rest of the code.
const CODE_AT: usize = 0;
const MAILBOX_AT: usize = PAGE;
/// What runs on this is one activation of the direct trampoline: some hundred bytes. The
/// exception handler needs none.
const STACK_AT: usize = 2 * PAGE;
const STACK_BYTES: usize = 4 * PAGE;
/// The size of the block `build` fills.
pub(crate) const BLOCK_BYTES: usize = STACK_AT + STACK_BYTES;

/// Arm ARM D1.3.1: sixteen vectors of 32 instructions, the table aligned to its size.
const VECTORS: u64 = 16;
const VECTOR_WORDS: usize = 32;
/// Synchronous, from the current exception level on SP_EL1: the only one that can happen, since
/// PSTATE masks the others and there is no EL0.
const VECTOR_SYNCHRONOUS: u64 = 4;

/// The virtual address bits of each half: four levels of tables.
const ADDRESS_BITS: u64 = 48;

/// Memory attributes by the index table entries name them with. Normal write-back, read and
/// write-allocate, non-transient is what Linux, macOS and Windows give a process's own memory;
/// with `tables`' inner shareable it is the same memory to both sides, atomics, exclusives and
/// acquire/release included. Different attributes at two addresses of one page would lose
/// coherence (Arm ARM B2.12).
const MAIR: u64 = MAIR_NORMAL << (8 * ATTRIBUTE_NORMAL) | MAIR_DEVICE << (8 * ATTRIBUTE_DEVICE);
pub(super) const ATTRIBUTE_NORMAL: u64 = 0;
pub(super) const ATTRIBUTE_DEVICE: u64 = 1;
const MAIR_NORMAL: u64 = 0xff;
/// Device-nGnRE: the store to the doorbell is one access, not merged or repeated.
const MAIR_DEVICE: u64 = 0x04;

/// Table walks are write-back cacheable and inner shareable, as the library writes the tables.
const TCR_WALK_WRITE_BACK_INNER: u64 = 0b01 << 8 | 0b01 << 10 | 0b11 << 12;
/// The fields of the upper half are those of the lower half 16 bits up.
const TCR_UPPER_HALF: u32 = 16;
/// The upper half's 4 KiB granule; the lower half's is encoded as zero.
const TCR_TG1_4K: u64 = 0b10 << 30;
/// The ASID is TTBR1_EL1's.
const TCR_A1: u64 = 1 << 22;
/// 48 bits of physical address. Where the CPU has fewer, it takes those for this.
const TCR_IPS_48_BITS: u64 = 0b101 << 32;
/// Top-byte-ignore (TBI0, TBI1) is left off: an address with anything in its high bits must
/// fault, not alias one without. Hardware updates of the access flag and dirty state are off too.
const TCR: u64 = {
    let half = (64 - ADDRESS_BITS) | TCR_WALK_WRITE_BACK_INNER;
    half | half << TCR_UPPER_HALF | TCR_TG1_4K | TCR_A1 | TCR_IPS_48_BITS
};

/// SCTLR_EL1 (Arm ARM D23.2.147): translation, data and instruction caches, and the stack
/// alignment check a process has too. Alignment checking of data accesses (A) is off, as there.
const SCTLR_M: u64 = 1 << 0;
const SCTLR_C: u64 = 1 << 2;
const SCTLR_SA: u64 = 1 << 3;
/// Lets misaligned acquires and releases through within 16 bytes, where FEAT_LSE2 has it.
const SCTLR_NAA: u64 = 1 << 6;
const SCTLR_I: u64 = 1 << 12;
/// Exceptions leave PSTATE.PAN as it is.
const SCTLR_SPAN: u64 = 1 << 23;
/// PSTATE.SSBS in the exception handler; the interrupted code gets its own back.
const SCTLR_DSSBS: u64 = 1 << 44;
/// Bits that read as one on CPUs without the feature that gave them a meaning, where zero means
/// something unwanted: EOS and EIS (exceptions synchronize), TSCXT, nTLSMD, LSMAOE.
const SCTLR_ONES: u64 = 1 << 11 | 1 << 20 | 1 << 22 | 1 << 28 | 1 << 29;

/// CPACR_EL1.FPEN: no trap for floating point and SIMD. SVE and SME stay trapped, as the JIT
/// emits neither.
const CPACR_FPEN: u64 = 0b11 << 20;

/// PSTATE: EL1 on SP_EL1, with debug exceptions, SError, IRQ and FIQ masked. PAN is off, though
/// no page is accessible from EL0 anyway.
const PSTATE_EL1H: u64 = 0b0101;
const PSTATE_DAIF: u64 = 0b1111 << 6;
/// Set lets a load go ahead of older stores with unknown addresses. Clear costs a good part of
/// the speed, and a hypervisor starts vCPUs with it clear.
const PSTATE_SSBS: u64 = 1 << 12;

/// PSTATE.SSBS as this process has it: the operating system's choice, made for this process,
/// about code it does not trust holds for the same code in the VM.
fn host_ssbs() -> bool {
    if !std::arch::is_aarch64_feature_detected!("ssbs") {
        return false;
    }
    let value: u64;
    // SAFETY: FEAT_SSBS lets any program read the register, whose name is SSBS.
    unsafe {
        core::arch::asm!("mrs {}, S3_3_C4_C2_6", out(reg) value,
            options(nomem, nostack, preserves_flags));
    }
    value & PSTATE_SSBS != 0
}

/// Rings, and calls what the library put in `enter`, for ever.
fn idle_loop(asm: &mut Asm) {
    let again = asm.label();
    asm.bind(again);
    asm.mrs(MAILBOX, TPIDR_EL1);
    asm.str(0, MAILBOX, offset_of!(Mailbox, result) as u32);
    asm.movz(SCRATCH, Reason::Idle as u32, 0);
    asm.str_w(SCRATCH, MAILBOX, offset_of!(Mailbox, reason) as u32);
    ring(asm);
    drop_translations(asm);
    // For regions and code that are new since the last run. (A guest page's new entry needs none:
    // seen too late, it costs one more fault, whose handler has the barrier.)
    asm.system(DSB_ISHST);
    asm.system(ISB);
    let arguments = offset_of!(Mailbox, enter_arguments) as i32;
    asm.ldp_off(0, 1, MAILBOX, arguments);
    asm.ldp_off(2, 3, MAILBOX, arguments + 16);
    asm.ldr(SCRATCH, MAILBOX, offset_of!(Mailbox, enter) as u32);
    asm.blr(SCRATCH);
    asm.b(again);
}

/// The vector table, at the start of the code. The handler changes no register and not NZCV
/// (SPSR_EL1 keeps the interrupted code's, as nothing here takes another exception): the
/// interrupted code goes on at `Mailbox::fault_pc` as if nothing had happened, except that an
/// exclusive monitor it held is open, so its `stxr` fails and it tries again.
fn exception_vectors(asm: &mut Asm) {
    let common = asm.label();
    for vector in 0..VECTORS {
        asm.msr(TPIDR_EL0, MAILBOX);
        asm.movz(MAILBOX, vector as u32, 0);
        asm.b(common);
        while !asm.code.len().is_multiple_of(VECTOR_WORDS) {
            asm.nop();
        }
    }
    asm.bind(common);
    asm.msr(TPIDRRO_EL0, SCRATCH);
    asm.mrs(SCRATCH, TPIDR_EL1);
    asm.str(MAILBOX, SCRATCH, offset_of!(Mailbox, fault_vector) as u32);
    asm.mov(MAILBOX, SCRATCH);
    for (register, offset) in [
        (ESR_EL1, offset_of!(Mailbox, fault_code)),
        (FAR_EL1, offset_of!(Mailbox, fault_address)),
        (ELR_EL1, offset_of!(Mailbox, fault_pc)),
    ] {
        asm.mrs(SCRATCH, register);
        asm.str(SCRATCH, MAILBOX, offset as u32);
    }
    asm.movz(SCRATCH, Reason::Fault as u32, 0);
    asm.str_w(SCRATCH, MAILBOX, offset_of!(Mailbox, reason) as u32);
    ring(asm);
    // A page that became writable needs this as much as one that went away: the stale read-only
    // translation would make the access fault for ever.
    drop_translations(asm);
    asm.ldr(SCRATCH, MAILBOX, offset_of!(Mailbox, fault_pc) as u32);
    asm.msr(ELR_EL1, SCRATCH);
    // The library's new table entry, before the access that looks for it; `eret` is the `isb`.
    asm.system(DSB_ISHST);
    asm.mrs(SCRATCH, TPIDRRO_EL0);
    asm.mrs(MAILBOX, TPIDR_EL0);
    asm.system(ERET);
}

/// The functions the self-test calls in the VM, in the way it calls the trampoline.
fn probes(asm: &mut Asm) -> Probes {
    let finish = |asm: &mut Asm, value: u64| {
        asm.mov_imm(0, value);
        asm.ret();
    };
    let load = asm.here();
    asm.ldr(0, 0, 0);
    asm.ret();
    let store = asm.here();
    asm.str(1, 0, 0);
    finish(asm, Probes::DONE);
    let call = asm.here();
    asm.mov(SCRATCH, 0);
    asm.mov(0, 1);
    asm.mov(1, 2);
    emit_call(asm);
    asm.ret();
    let vectors = asm.here();
    features_probe(asm);
    finish(asm, Probes::DONE);
    let recovery = asm.here();
    finish(asm, Probes::RECOVERED);
    Probes {
        load,
        store,
        call,
        vectors,
        recovery,
    }
}

/// One instruction of each optional kind the generator found on the host. The VM's CPU is the
/// host's, but a hypervisor can trap some of it: better to find that out here. Returns early,
/// with 0, if FPCR does not keep FEAT_AFP's bits.
fn features_probe(asm: &mut Asm) {
    use crate::jit::{a64::AtomicOp, emit, host_has_afp};
    let (value, address, saved, misaligned) = (3, 4, 5, 6);
    asm.fmov_d_x(0, XZR);
    asm.mrs(address, TPIDR_EL1);
    asm.add_imm(address, address, offset_of!(Mailbox, scratch) as u32, true);
    asm.str(XZR, address, 0);
    if emit::host_has_lse() {
        asm.ld_atomic(AtomicOp::Add, address, value, address, 8);
    }
    if emit::host_has_rcpc() {
        asm.ldapr(value, address, 8);
    }
    if emit::host_has_rcpc2() {
        asm.ldapur(value, address, 8, 8, false);
    }
    if emit::host_has_lse2() {
        asm.add_imm(misaligned, address, 1, true);
        asm.ldar(value, misaligned, 4);
    }
    if emit::host_has_crc32() {
        asm.crc32c(value, value, value, 8);
    }
    if emit::host_has_cssc() {
        asm.cnt(value, value, true);
    }
    if emit::host_has_aes() {
        asm.aese(0, 0);
        asm.pmull_quadword(false, 0, 0, 0);
    }
    if emit::host_has_sha3() {
        asm.eor3(0, 0, 0, 0);
    }
    if host_has_afp() {
        /// FPCR's FIZ, AH and NEP (`arch_a64::arm_float_stub`).
        const AFP_CONTROLS: u64 = 0b111;
        let kept = asm.label();
        asm.mrs_fpcr(saved);
        asm.mov_imm(value, AFP_CONTROLS);
        asm.msr_fpcr(value);
        asm.mrs_fpcr(value);
        asm.msr_fpcr(saved);
        asm.sub_imm(value, value, AFP_CONTROLS as u32, true);
        asm.cbz(value, kept, true);
        asm.mov_imm(0, 0);
        asm.ret();
        asm.bind(kept);
    }
}

/// What `build` made.
pub(crate) struct Monitor {
    pub state: VcpuState,
    pub mailbox: *mut Mailbox,
    pub probes: Probes,
}

/// Fills the `BLOCK_BYTES` at `block`, maps them at their biased address, and says how the vCPU
/// starts: in the idle loop, with the MMU on from its first instruction.
///
/// # Safety
/// `block` is page-aligned zeroed memory of that size, and `physical` its place in the VM.
pub(crate) unsafe fn build(
    block: *mut u8,
    physical: u64,
    tables: &mut Tables,
) -> Result<Monitor, Unavailable> {
    let host = block as u64;
    let inside = |at: usize| biased(host + at as u64);
    let mut asm = Asm::new(inside(CODE_AT));
    exception_vectors(&mut asm);
    let idle = asm.here();
    idle_loop(&mut asm);
    let probes = probes(&mut asm);
    asm.finish();
    let bytes = size_of_val(asm.code.as_slice());
    assert!(bytes <= PAGE);
    // SAFETY: within the block, which nothing else refers to yet.
    unsafe {
        let code = block.add(CODE_AT);
        code.cast::<u32>()
            .copy_from_nonoverlapping(asm.code.as_ptr(), asm.code.len());
        crate::sys::flush_code(code, bytes);
    }
    let mut map = |at: usize, length: usize, rights| {
        tables.map_biased(
            host + at as u64,
            length as u64,
            physical + at as u64,
            rights,
        )
    };
    map(CODE_AT, PAGE, Rights::EXECUTE)?;
    map(MAILBOX_AT, BLOCK_BYTES - MAILBOX_AT, Rights::WRITE)?;
    if let Doorbell::Store(physical) = Platform::DOORBELL {
        tables.map_device(DOORBELL_ADDRESS, physical)?;
    }
    let ssbs = host_ssbs();
    let set_if = |condition: bool, bit: u64| if condition { bit } else { 0 };
    let state = VcpuState {
        pc: idle,
        sp_el1: inside(STACK_AT + STACK_BYTES),
        pstate: PSTATE_EL1H | PSTATE_DAIF | set_if(ssbs, PSTATE_SSBS),
        sctlr_el1: SCTLR_ONES
            | SCTLR_M
            | SCTLR_C
            | SCTLR_SA
            | SCTLR_I
            | SCTLR_SPAN
            | set_if(crate::jit::emit::host_has_lse2(), SCTLR_NAA)
            | set_if(ssbs, SCTLR_DSSBS),
        tcr_el1: TCR,
        ttbr0_el1: tables.root(0),
        ttbr1_el1: tables.root(1),
        mair_el1: MAIR,
        vbar_el1: inside(CODE_AT),
        cpacr_el1: CPACR_FPEN,
        tpidr_el1: inside(MAILBOX_AT),
    };
    Ok(Monitor {
        state,
        // SAFETY: within the block.
        mailbox: unsafe { block.add(MAILBOX_AT) }.cast(),
        probes,
    })
}

/// ESR_EL1's exception classes (Arm ARM D23.2.40) and the fields of a data abort's syndrome.
const ESR_CLASS_SHIFT: u32 = 26;
const ESR_CLASS_MASK: u64 = 0x3f;
const CLASS_DATA_ABORT: u64 = 0x25;
const CLASS_INSTRUCTION_ABORT: u64 = 0x21;
/// The access was a write. An atomic's is clear while the page is not even readable, so it
/// faults twice on a page that is not mapped.
const ISS_WRITE: u64 = 1 << 6;
/// FAR_EL1 does not hold the address.
const ISS_NO_ADDRESS: u64 = 1 << 10;
const ISS_STATUS_MASK: u64 = 0x3f;
/// Status codes, whose low two bits are the level of the walk.
const STATUS_LEVEL_MASK: u64 = 0b11;
const STATUS_TRANSLATION: u64 = 0b000100;
const STATUS_PERMISSION: u64 = 0b001100;
/// A misaligned exclusive, or atomic across 16 bytes.
const STATUS_ALIGNMENT: u64 = 0b100001;

/// Reads the exception the VM rang for.
pub(crate) fn fault(mailbox: &Mailbox) -> Fault {
    let syndrome = mailbox.fault_code;
    let status = syndrome & ISS_STATUS_MASK;
    let data_abort = mailbox.fault_vector == VECTOR_SYNCHRONOUS
        && syndrome >> ESR_CLASS_SHIFT & ESR_CLASS_MASK == CLASS_DATA_ABORT;
    let mapping = matches!(
        status & !STATUS_LEVEL_MASK,
        STATUS_TRANSLATION | STATUS_PERMISSION
    );
    Fault {
        pc: mailbox.fault_pc,
        // Without an address the library recovers at once, which is all that helps a misaligned
        // access: the page may well be mapped.
        address: (data_abort && mapping && syndrome & ISS_NO_ADDRESS == 0)
            .then_some(mailbox.fault_address),
        // What it says of an alignment fault differs between CPUs, and nobody asks.
        write: data_abort && mapping && syndrome & ISS_WRITE != 0,
        is_access: data_abort && (mapping || status == STATUS_ALIGNMENT),
    }
}

/// The same for a person.
pub(crate) fn describe(mailbox: &Mailbox) -> String {
    let class = mailbox.fault_code >> ESR_CLASS_SHIFT & ESR_CLASS_MASK;
    let mut text = format!(
        "exception through vector {} (class {class:#x}, ESR_EL1 {:#x}) at {:#x}",
        mailbox.fault_vector, mailbox.fault_code, mailbox.fault_pc
    );
    if matches!(class, CLASS_DATA_ABORT | CLASS_INSTRUCTION_ABORT) {
        text += &format!(", address {:#x}", mailbox.fault_address);
    }
    text
}
