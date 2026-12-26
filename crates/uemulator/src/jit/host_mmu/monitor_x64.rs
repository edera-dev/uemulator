//! The VM's side of the mailbox on x86-64, and the state its vCPU starts in.
//!
//! The monitor is a page of code (the idle loop, the exception stubs, the self-test's probes), a
//! page of descriptor tables, the mailbox, and two stacks. It reaches the mailbox through GS,
//! which generated code does not use, and the VM's stack pointer is the stack generated code has.

use core::mem::{offset_of, size_of};

use super::tables::{Rights, Tables};
use super::{ARGUMENTS, Fault, Mailbox, Probes, Reason, Unavailable, biased};
use crate::cpu::xsave::{XCR0_AVX, XCR0_AVX512, XCR0_SSE, XCR0_X87};
use crate::cpu::{
    CR0_ET, CR0_MP, CR0_NE, CR0_PE, CR0_PG, CR0_WP, CR4_PAE, EFER_LMA, EFER_LME, EFER_NXE,
};
use crate::jit::emit_x64::HostVectorFeatures;
use crate::jit::x64::*;

/// What a platform sets before the vCPU first runs; everything else stays as the hypervisor
/// makes it. Segments are flat 64-bit ring 0 ones, whose GDT nothing reads again but `iretq`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VcpuState {
    pub rip: u64,
    pub rsp: u64,
    pub rflags: u64,
    pub cr0: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub efer: u64,
    /// What XCR0 must be for the vector registers the JIT uses.
    pub xcr0: u64,
    /// The mailbox, biased.
    pub gs_base: u64,
    pub gdt_base: u64,
    pub gdt_limit: u16,
    pub idt_base: u64,
    pub idt_limit: u16,
    pub tss_base: u64,
    pub tss_limit: u32,
    pub code_selector: u16,
    pub data_selector: u16,
    pub task_selector: u16,
}

/// The doorbell is `out DOORBELL_PORT, al`.
pub(crate) const DOORBELL_PORT: u8 = 0xe9;

const PAGE: usize = 4096;
const CODE_AT: usize = 0;
const DESCRIPTORS_AT: usize = PAGE;
const MAILBOX_AT: usize = 2 * PAGE;
const EXCEPTION_STACK_AT: usize = 3 * PAGE;
/// What runs on this is one activation of the direct trampoline: some hundred bytes.
const STACK_AT: usize = EXCEPTION_STACK_AT + PAGE;
const STACK_BYTES: usize = 4 * PAGE;
/// The size of the block `build` fills.
pub(crate) const BLOCK_BYTES: usize = STACK_AT + STACK_BYTES;

/// CR4.OSFXSR and OSXMMEXCPT (SDM Vol. 3A 2.5): SSE, and #XM rather than #UD for an unmasked SSE
/// exception. OSXSAVE lets VEX and EVEX code run.
const CR4_OSFXSR: u64 = 1 << 9;
const CR4_OSXMMEXCPT: u64 = 1 << 10;
const CR4_OSXSAVE: u64 = 1 << 18;
/// Bit 1 is always set; IF is clear, and nothing would interrupt anyway.
const RFLAGS_INITIAL: u64 = 1 << 1;

const VECTORS: usize = 32;
const VECTOR_DOUBLE_FAULT: u64 = 8;
const VECTOR_STACK: u64 = 12;
const VECTOR_GENERAL_PROTECTION: u64 = 13;
const VECTOR_PAGE_FAULT: u64 = 14;
/// The vectors that push an error code (SDM Vol. 3A table 6-1; AMD's #VC and #SX are 29 and 30).
const PUSH_ERROR_CODE: [u64; 10] = [
    VECTOR_DOUBLE_FAULT,
    10,
    11,
    VECTOR_STACK,
    VECTOR_GENERAL_PROTECTION,
    VECTOR_PAGE_FAULT,
    17,
    21,
    29,
    30,
];
/// Page-fault error code bits: a write, a reserved bit in a table entry, an instruction fetch.
const ERROR_WRITE: u64 = 1 << 1;
const ERROR_RESERVED: u64 = 1 << 3;
const ERROR_FETCH: u64 = 1 << 4;

const GATE_BYTES: usize = 16;
const IDT_BYTES: usize = VECTORS * GATE_BYTES;
const CODE_SELECTOR: u16 = 0x08;
const DATA_SELECTOR: u16 = 0x10;
const TASK_SELECTOR: u16 = 0x18;
/// Present, ring 0, 64-bit code and flat data. The accessed bits are set, or the CPU would write
/// them.
const CODE_DESCRIPTOR: u64 = 0x00af_9b00_0000_ffff;
const DATA_DESCRIPTOR: u64 = 0x00cf_9300_0000_ffff;
/// The null descriptor, code, data, and the TSS's two halves.
const GDT_ENTRIES: usize = 5;
const TSS_BYTES: usize = 104;
/// Where the TSS holds IST1, the stack every exception uses: the interrupted code's own stack
/// pointer may have live data below it.
const TSS_IST1_AT: usize = 36;
/// With no I/O permission map: its offset is the TSS's size.
const TSS_IO_MAP_AT: usize = 102;
const GATE_IST1: u64 = 1;
/// Present, ring 0, 64-bit interrupt gate.
const GATE_INTERRUPT: u64 = 0x8e;
const DESCRIPTOR_PRESENT: u64 = 0x80;
const DESCRIPTOR_TSS_BUSY: u64 = 0xb;

/// Shadow space of the Win64 convention, in which the trampoline may store its arguments.
const SHADOW_SPACE: u64 = 32;

const PREFIX_GS: u8 = 0x65;
/// ModRM.rm and SIB of an absolute 32-bit address, here an offset from GS.
const RM_SIB: u8 = 0b100;
const SIB_ABSOLUTE: u8 = 0x25;
const OPCODE_STORE: u8 = 0x89;
const OPCODE_LOAD: u8 = 0x8b;

fn gs_operand(a: &mut Asm, digit: u8, offset: usize) {
    a.code
        .extend_from_slice(&[(digit & 7) << 3 | RM_SIB, SIB_ABSOLUTE]);
    a.code.extend_from_slice(&(offset as u32).to_le_bytes());
}

fn gs_move(a: &mut Asm, opcode: u8, register: u8, offset: usize) {
    const REX_WIDE: u8 = 0x48;
    let rex = REX_WIDE | (register >> 3) << 2;
    a.code.extend_from_slice(&[PREFIX_GS, rex, opcode]);
    gs_operand(a, register, offset);
}

fn store(a: &mut Asm, offset: usize, register: u8) {
    gs_move(a, OPCODE_STORE, register, offset);
}

fn load(a: &mut Asm, register: u8, offset: usize) {
    gs_move(a, OPCODE_LOAD, register, offset);
}

fn store_imm32(a: &mut Asm, offset: usize, value: u32) {
    a.code.extend_from_slice(&[PREFIX_GS, 0xc7]);
    gs_operand(a, 0, offset);
    a.code.extend_from_slice(&value.to_le_bytes());
}

/// Rings with `reason`, and afterwards drops the VM's TLB if the library asked for it. Clobbers
/// rax and the flags.
fn ring(a: &mut Asm, reason: Reason) {
    store_imm32(a, offset_of!(Mailbox, reason), reason as u32);
    a.code.extend_from_slice(&[0xe6, DOORBELL_PORT]);
    let done = a.label();
    // cmp dword gs:[flush], 0
    a.code.extend_from_slice(&[PREFIX_GS, 0x83]);
    gs_operand(a, CMP, offset_of!(Mailbox, flush));
    a.code.push(0);
    a.jcc(E, done);
    store_imm32(a, offset_of!(Mailbox, flush), 0);
    // mov rax, cr3; mov cr3, rax: drops every translation, as no entry is global.
    a.code
        .extend_from_slice(&[0x0f, 0x20, 0xd8, 0x0f, 0x22, 0xd8]);
    a.bind(done);
}

/// Calls the host function whose address is in rax, in the host process, with the arguments in
/// `ARGS`. Leaves its result in rax and every other register alone but the flags. Needs nothing of
/// the stack.
pub(crate) fn emit_call(a: &mut Asm) {
    store(a, offset_of!(Mailbox, function), RAX);
    for (index, register) in ARGS.into_iter().enumerate() {
        store(a, argument(index), register);
    }
    ring(a, Reason::Call);
    load(a, RAX, offset_of!(Mailbox, result));
}

const fn argument(index: usize) -> usize {
    assert!(index < ARGUMENTS);
    offset_of!(Mailbox, arguments) + index * size_of::<u64>()
}

/// Rings, and calls what the library put in `enter`, for ever.
fn idle_loop(a: &mut Asm) {
    let again = a.label();
    a.bind(again);
    ring(a, Reason::Idle);
    for (index, register) in ARGS.into_iter().enumerate() {
        load(
            a,
            register,
            offset_of!(Mailbox, enter_arguments) + index * size_of::<u64>(),
        );
    }
    // call gs:[enter]
    a.code.extend_from_slice(&[PREFIX_GS, 0xff]);
    gs_operand(a, 2, offset_of!(Mailbox, enter));
    store(a, offset_of!(Mailbox, result), RAX);
    a.jmp(again);
}

/// The exception stubs, whose addresses it returns. They change no register: the interrupted code
/// goes on at `Mailbox::fault_pc` as if nothing had happened.
fn exception_stubs(a: &mut Asm) -> [u64; VECTORS] {
    const PUSH_IMM8: u8 = 0x6a;
    let scratch = offset_of!(Mailbox, scratch);
    let common = a.label();
    let stubs = core::array::from_fn(|vector| {
        let at = a.here();
        if !PUSH_ERROR_CODE.contains(&(vector as u64)) {
            a.code.extend_from_slice(&[PUSH_IMM8, 0]);
        }
        a.code.extend_from_slice(&[PUSH_IMM8, vector as u8]);
        a.jmp(common);
        at
    });
    a.bind(common);
    store(a, scratch, RAX);
    // mov rax, cr2
    a.code.extend_from_slice(&[0x0f, 0x20, 0xd0]);
    store(a, offset_of!(Mailbox, fault_address), RAX);
    a.pop(RAX);
    store(a, offset_of!(Mailbox, fault_vector), RAX);
    a.pop(RAX);
    store(a, offset_of!(Mailbox, fault_code), RAX);
    // The frame `iretq` takes starts with rip.
    a.ld(RAX, mem(RSP, 0));
    store(a, offset_of!(Mailbox, fault_pc), RAX);
    ring(a, Reason::Fault);
    load(a, RAX, offset_of!(Mailbox, fault_pc));
    a.st(mem(RSP, 0), RAX, 8);
    load(a, RAX, scratch);
    // iretq
    a.code.extend_from_slice(&[0x48, 0xcf]);
    stubs
}

/// The functions the self-test calls in the VM, in the way it calls the trampoline.
fn probes(a: &mut Asm) -> Probes {
    let finish = |a: &mut Asm, value: u64| {
        a.mov_imm(RAX, value);
        a.ret();
    };
    let load = a.here();
    a.ld(RAX, mem(ARGS[0], 0));
    a.ret();
    let store = a.here();
    a.st(mem(ARGS[0], 0), ARGS[1], 8);
    finish(a, Probes::DONE);
    let call = a.here();
    a.mov_rr(RAX, ARGS[0], true);
    a.mov_rr(ARGS[0], ARGS[1], true);
    a.mov_rr(ARGS[1], ARGS[2], true);
    emit_call(a);
    a.ret();
    let vectors = a.here();
    let features = HostVectorFeatures::detect();
    a.xmm_op(OPCODE_PXOR, 0, 0);
    if features.fma || features.avx2 {
        const VPXOR: VexOp = VexOp::sse2(OPCODE_PXOR);
        a.vex_rr(VPXOR, true, 0, 0, 0);
        a.vzeroupper();
    }
    if features.avx512 {
        // The opmask registers and the encoding are what the state in XCR0 is for.
        a.mov_imm(RAX, 0);
        a.kmovq_from_gpr(1, RAX);
        a.masked_move(3, 0, 0, 1, true);
        a.vzeroupper();
    }
    finish(a, Probes::DONE);
    let recovery = a.here();
    finish(a, Probes::RECOVERED);
    Probes {
        load,
        store,
        call,
        vectors,
        recovery,
    }
}

fn put(bytes: &mut [u8], at: usize, value: u64) {
    bytes[at..at + size_of::<u64>()].copy_from_slice(&value.to_le_bytes());
}

/// The IDT, the GDT and the TSS, in that order.
fn descriptors(base: u64, exception_stack_top: u64, stubs: &[u64; VECTORS]) -> [u8; PAGE] {
    let mut page = [0; PAGE];
    for (vector, stub) in stubs.iter().enumerate() {
        // SDM Vol. 3A figure 6-8: the offset in three pieces around the selector and attributes.
        let low = stub & 0xffff
            | (CODE_SELECTOR as u64) << 16
            | GATE_IST1 << 32
            | GATE_INTERRUPT << 40
            | (stub >> 16 & 0xffff) << 48;
        put(&mut page, vector * GATE_BYTES, low);
        put(&mut page, vector * GATE_BYTES + 8, stub >> 32);
    }
    let tss = base + TSS_AT as u64;
    let limit = TSS_BYTES as u64 - 1;
    let tss_low = limit
        | (tss & 0xff_ffff) << 16
        | (DESCRIPTOR_PRESENT | DESCRIPTOR_TSS_BUSY) << 40
        | (tss >> 24 & 0xff) << 56;
    let gdt = [0, CODE_DESCRIPTOR, DATA_DESCRIPTOR, tss_low, tss >> 32];
    for (index, descriptor) in gdt.into_iter().enumerate() {
        put(&mut page, GDT_AT + index * size_of::<u64>(), descriptor);
    }
    put(&mut page, TSS_AT + TSS_IST1_AT, exception_stack_top);
    page[TSS_AT + TSS_IO_MAP_AT..][..2].copy_from_slice(&(TSS_BYTES as u16).to_le_bytes());
    page
}

const GDT_AT: usize = IDT_BYTES;
const GDT_BYTES: usize = GDT_ENTRIES * size_of::<u64>();
const TSS_AT: usize = (GDT_AT + GDT_BYTES).next_multiple_of(16);
const _: () = assert!(TSS_AT + TSS_BYTES <= PAGE);

/// What `build` made.
pub(crate) struct Monitor {
    pub state: VcpuState,
    pub mailbox: *mut Mailbox,
    pub probes: Probes,
}

/// Fills the `BLOCK_BYTES` at `block`, maps them at their biased address, and says how the vCPU
/// starts: in the idle loop.
///
/// # Safety
/// `block` is page-aligned zeroed memory of that size, and `physical` its place in the VM.
pub(crate) unsafe fn build(
    block: *mut u8,
    physical: u64,
    tables: &mut Tables,
) -> Result<Monitor, Unavailable> {
    let host = block as u64;
    let biased = |at: usize| biased(host + at as u64);
    let mut a = Asm::new(biased(CODE_AT));
    let idle = a.here();
    idle_loop(&mut a);
    let stubs = exception_stubs(&mut a);
    let probes = probes(&mut a);
    a.finish();
    assert!(a.code.len() <= PAGE);
    let descriptors = descriptors(
        biased(DESCRIPTORS_AT),
        biased(EXCEPTION_STACK_AT + PAGE),
        &stubs,
    );
    // SAFETY: both are within the block, which nothing else refers to yet.
    unsafe {
        block
            .add(CODE_AT)
            .copy_from_nonoverlapping(a.code.as_ptr(), a.code.len());
        block
            .add(DESCRIPTORS_AT)
            .copy_from_nonoverlapping(descriptors.as_ptr(), PAGE);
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
    map(DESCRIPTORS_AT, BLOCK_BYTES - DESCRIPTORS_AT, Rights::WRITE)?;
    let state = VcpuState {
        rip: idle,
        rsp: biased(STACK_AT + STACK_BYTES) - SHADOW_SPACE,
        rflags: RFLAGS_INITIAL,
        // WP: the tables' read-only entries hold in ring 0 only with it.
        cr0: CR0_PE | CR0_MP | CR0_ET | CR0_NE | CR0_WP | CR0_PG,
        cr3: tables.root(0),
        cr4: CR4_PAE
            | CR4_OSFXSR
            | CR4_OSXMMEXCPT
            | if vector_state() != 0 { CR4_OSXSAVE } else { 0 },
        efer: EFER_LME | EFER_LMA | EFER_NXE,
        xcr0: vector_state(),
        gs_base: biased(MAILBOX_AT),
        gdt_base: biased(DESCRIPTORS_AT + GDT_AT),
        gdt_limit: GDT_BYTES as u16 - 1,
        idt_base: biased(DESCRIPTORS_AT),
        idt_limit: IDT_BYTES as u16 - 1,
        tss_base: biased(DESCRIPTORS_AT + TSS_AT),
        tss_limit: TSS_BYTES as u32 - 1,
        code_selector: CODE_SELECTOR,
        data_selector: DATA_SELECTOR,
        task_selector: TASK_SELECTOR,
    };
    Ok(Monitor {
        state,
        // SAFETY: within the block.
        mailbox: unsafe { block.add(MAILBOX_AT) }.cast(),
        probes,
    })
}

/// XCR0 for what the JIT uses of the vector registers, or 0 where it uses no VEX code: then the
/// CPU may lack XSAVE.
fn vector_state() -> u64 {
    let features = HostVectorFeatures::detect();
    if features.avx512 {
        XCR0_X87 | XCR0_SSE | XCR0_AVX | XCR0_AVX512
    } else if features.avx2 || features.fma {
        XCR0_X87 | XCR0_SSE | XCR0_AVX
    } else {
        0
    }
}

/// Reads the exception the VM rang for.
pub(crate) fn fault(mailbox: &Mailbox) -> Fault {
    let (vector, code) = (mailbox.fault_vector, mailbox.fault_code);
    let page_fault = vector == VECTOR_PAGE_FAULT;
    Fault {
        pc: mailbox.fault_pc,
        // An address that is not canonical raises #GP, or #SS through rsp and rbp, and CR2 is
        // stale.
        address: page_fault.then_some(mailbox.fault_address),
        write: page_fault && code & ERROR_WRITE != 0,
        is_access: match vector {
            VECTOR_PAGE_FAULT => code & (ERROR_RESERVED | ERROR_FETCH) == 0,
            VECTOR_GENERAL_PROTECTION | VECTOR_STACK => true,
            _ => false,
        },
    }
}

/// The same for a person.
pub(crate) fn describe(mailbox: &Mailbox) -> String {
    let mut text = format!(
        "exception {} (error code {:#x}) at {:#x}",
        mailbox.fault_vector, mailbox.fault_code, mailbox.fault_pc
    );
    if mailbox.fault_vector == VECTOR_PAGE_FAULT {
        text += &format!(", address {:#x}", mailbox.fault_address);
    }
    text
}
