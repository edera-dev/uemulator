//! aarch64 block compiler. Lowers the decoded instructions of one translated block (see
//! `Jit::translate` in `native.rs`) to machine code. Common integer instructions (ALU at every
//! operand size including read-modify-write memory forms, mov, lea, movzx/movsx, inc/dec/neg/not,
//! shl/shr/sar, imul, setcc/cmovcc, push/pop, near jmp/jcc/call/ret and indirect call/jmp) are
//! emitted inline; every other instruction becomes a call to `helper_exec`, which runs the
//! interpreter on it, so coverage can grow one opcode at a time. See `docs/plans/06-jit.md`.
//!
//! Register roles. The prologue in `arch_a64.rs` sets up the callee-saved ones and enters the
//! block with `br`, so a block is straight-line code, not a function:
//! - `CPU` (x19): `*mut Cpu`.
//! - `TLB_BASE` (x20): `Cpu::tlb_active_base`, latched once on entry. A block therefore never
//!   runs across a CPL change; every instruction that changes CPL ends the block.
//! - `PAGE_BASE` (x21): guest address of the block's page. Blocks are position independent: every
//!   guest rip they use is `PAGE_BASE` plus an offset known when the block is translated (see
//!   `Gen::rip_to`), and the `rip`s in `compile` and below are such offsets, not addresses.
//! - `ICOUNT` (x29): `Cpu::icount` less `Cpu::icount_limit`, so not negative means stop. The
//!   field is stale while a block runs; every `Stub` and exit stub stores it before Rust runs
//!   and loads it back after, with the pinned registers.
//! - Every guest register has a host register (`PINNED_HOSTS`): x8..x15 hold rax..rdi, x22..x28
//!   and x17 r8..r15. They are never scratch: block code may write them only through
//!   `store_gpr`/`write_reg`, and reaches Rust only through a `Stub`, which stores them to
//!   `Cpu::gpr` and loads them back around the helper.
//! - x0..x7, x16 and x30 are scratch: x0/x1 are the ALU operands and the helper argument/return
//!   registers, `ADDRESS` (x2) the guest linear address being accessed, `SCRATCH_A..C` (x3..x5)
//!   temporaries of address arithmetic and the TLB probe, `VALUE` (x6) the value moved by mov-style
//!   instructions, `SAVED_EXTRA` (x7) one an instruction needs after a memory access, x16 the
//!   helper call target. x7 and x16 may also hold a page translation from one instruction to the
//!   next (`TRANSLATION_HOSTS`). x30 is `FLUSH_SCRATCH`: a block never returns, so the link
//!   register is only in use from a `bl` to the end of its stub.
//!   A memory access (`Gen::mem_load`, `Gen::mem_store` and the stack forms) keeps x0, x1,
//!   `ADDRESS`, `VALUE` and `SAVED_EXTRA`, on its slow path too (`arch_a64::thunk`), and clobbers
//!   the rest. Every other helper call clobbers all of them.
//!
//! Exit protocol. A block never returns by itself; it ends with a branch to one of the stubs in
//! the prologue (addresses in `Addrs`): `exit_ok` with x0 = `retired << EXIT_COUNT_SHIFT`,
//! `exit_fail` with x0 = helper status and x1 = index of the instruction that stopped the block,
//! or, for a control transfer to a known guest address, `chain` (see `Gen::chain_exit`), which
//! continues straight into the successor block when it exists and otherwise falls back to
//! `exit_ok`. The exit stubs pack `status | retired << EXIT_COUNT_SHIFT` into x0 and return to
//! `Cpu::step_block`. Instructions that change what the run loop must see (interrupt delivery,
//! halts, privilege, port I/O) always leave through `exit_ok`; the loop is where interrupts are
//! taken, and a chain hands back to it whenever `Cpu::next_event` is reached.
//!
//! `Cpu::rip` is not kept current inside a block. Whatever can fault or leave the block stores
//! it first: helpers get the instruction's rip as an argument, exits store the next rip.
//!
//! Flags are lazy (`LazyFlagsOp`). An inlined ALU instruction leaves a record of its result and
//! second operand (`Gen::pending_flags`), which is stored into `Cpu::lazy_*` when something may
//! read it there or a register it names changes, so the interpreter and `helper_cond` can compute
//! any flag on demand. Additionally the host NZCV flags still hold that result (`Gen::live`) until
//! something clobbers them, which lets a following `jcc` test them directly.

#[cfg(freestanding)]
use crate::prelude::*;
use core::mem::{offset_of, size_of};

mod direct;
#[cfg(all(test, host_mmu))]
pub(super) mod direct_check;
mod host_float;

use super::a64::*;
pub(super) use super::arch::Stub;
use super::arch::{
    CARRY_SLOT, FALLBACK_NZCV_SLOT, MEMORY_OPERAND_SLOT, OVERFLOW_SLOT, SAVED_FLAG_RESULT_SLOT,
    SAVED_FLAG_SOURCE_SLOT, SHIFT_OPERAND_SLOT, STUB_SCRATCH_SLOT,
};
use super::blocks::{self, RegionPlan, emptied};
use super::helpers::*;
use super::lower::{
    self, ALU_ADC, ALU_ADD, ALU_AND, ALU_CMP, ALU_OR, ALU_SBB, ALU_SUB, ALU_TEST, ALU_XOR, Alu,
    Dst, Lower, Lowering, NarrowMultiply, Product, Src, has_segment_base,
};
use super::native::{CompiledBlock, LinkEntry, LinkSite, RETURN_RING_ENTRIES, ResolveTarget};
use super::probe_groups::{self, AddressKey, GuestAddress};
#[cfg(jit_profile)]
use super::profile::{BlockProfile, Role};
use super::stack_run::{self, SLOT, StackRun, StackStep, stack_step};
use super::transitions::{self, ExitSource, Transition};
use super::vector::{
    AESDEC_OPCODE, AESENC_OPCODE, AESENCLAST_OPCODE, CompareRelation, ConvertForm, ConvertOp,
    CryptoForm, CryptoOp, DOUBLE_INFINITY_DOUBLED, DOUBLE_MIN_NORMAL_DOUBLED, ElementShift,
    ExtendForm, FloatForm, FloatMoveMaskForm, FloatOp, FusedOrder, InsertExtractForm,
    MXCSR_HOST_EXACT, MXCSR_HOST_EXACT_BITS, MXCSR_PRECISION_FLAG, MXCSR_PRECISION_MASK,
    MXCSR_ROUNDING_CONTROL, MaskCompareForm, MaskPredicate, SINGLE_INFINITY_DOUBLED,
    SINGLE_MIN_NORMAL_DOUBLED, ScalarFloatForm, ScalarFloatOp, Shuffle, ShuffleOperand,
    ShuffleSource, TernaryLogicForm, VariableShiftForm, convert_form, crypto_form,
    evex_broadcast_form, extend_form, float_broadcast_form, float_form, float_move_mask_form,
    insert_extract_form, lane_extract_form, legacy_form, mask_compare_form, scalar_float_form,
    ternary_logic_form, variable_shift_form,
};
use crate::cpu::cet::Cet;
use crate::cpu::decode::{CodeMode, Insn, NO_REG, VEX_OP_FLAG};
use crate::cpu::flags::{
    AC, ARITH, CF, DF, IF, IOPL, LazyFlagsOp, OF, PF, RESERVED_ONE, SF, TF, ZF,
};
use crate::cpu::sys::{CR8_MASK, CR8_TPR_SHIFT};
use crate::cpu::xsave::{XCR0_AVX, XCR0_AVX512, XCR0_SSE};
use crate::cpu::{CR0_EM, CR0_TS, CR4_OSFXSR, CR4_OSXSAVE, FSW_ERROR_SUMMARY};
use crate::cpu::{
    Cpu, EFLAGS_ALWAYS_LOADABLE, SEG_GS, SEG_PRESENT, Seg, TLB_ENTRIES_PER_MODE, TLB_EXEC_OFFSET,
    TLB_TAG_READ_ONLY, TLB_TAG_SHADOW_STACK, TlbEntry,
};
use direct::{CheckedBases, FaultRange, SplitSpan, UnalignedAccess};

// Byte offsets into the `#[repr(C)]` `Cpu` and `TlbEntry`, burned into the generated code.
// `offset_of!` makes them follow field moves; the generated code only breaks if a field's
// meaning or an adjacency noted below changes. Each must stay below 32 KiB (the scaled
// `ldr`/`str` immediate), or the assembler asserts when the first block is compiled.
const GPR_OFFSET: u32 = offset_of!(Cpu, gpr) as u32;
const GPR_SIZE: u32 = size_of::<u64>() as u32;
const RIP_OFFSET: u32 = offset_of!(Cpu, rip) as u32;
/// `Cpu::pmu.unretired`: the iterations of a repeated string instruction count in `icount`
/// without retiring an instruction each.
const PMU_UNRETIRED_OFFSET: u32 =
    (offset_of!(Cpu, pmu) + offset_of!(crate::cpu::pmu::Pmu, unretired)) as u32;
const PREPAID_ICOUNT_OFFSET: u32 = offset_of!(Cpu, prepaid_icount) as u32;
const REGION_SKIPPED_OFFSET: u32 = offset_of!(Cpu, region_skipped) as u32;
/// `lazy_size` must directly follow `lazy_op`: `store_lazy_op` writes both with one halfword
/// store (op in the low byte, size in the high byte).
const LAZY_OP_OFFSET: u32 = offset_of!(Cpu, lazy_op) as u32;
const LAZY_SIZE_SHIFT: u32 = 8;
const LAZY_DST_OFFSET: u32 = offset_of!(Cpu, lazy_dst) as u32;
const LAZY_SRC_OFFSET: u32 = offset_of!(Cpu, lazy_src) as u32;
const EFLAGS_OFFSET: u32 = offset_of!(Cpu, eflags) as u32;
/// `stp` stores the result and the second operand together.
const _: () = assert!(LAZY_SRC_OFFSET == LAZY_DST_OFFSET + 8);
const LAZY_SRC2_OFFSET: u32 = offset_of!(Cpu, lazy_src2) as u32;
const CR0_OFFSET: u32 = offset_of!(Cpu, cr0) as u32;
const CR4_OFFSET: u32 = offset_of!(Cpu, cr4) as u32;
const XMM_OFFSET: u32 = offset_of!(Cpu, xmm) as u32;
const ST_OFFSET: u32 = offset_of!(Cpu, st) as u32;
const FSW_OFFSET: u32 = offset_of!(Cpu, fsw) as u32;
const FTW_OFFSET: u32 = offset_of!(Cpu, ftw) as u32;
const OPMASK_OFFSET: u32 = offset_of!(Cpu, opmask) as u32;
const SHA256_NEXT_ROUNDS_OFFSET: u32 = offset_of!(Cpu, sha256_next_rounds) as u32;
const YMM_HI_OFFSET: u32 = offset_of!(Cpu, ymm_hi) as u32;
const ZMM_HI_OFFSET: u32 = offset_of!(Cpu, zmm_hi) as u32;
const OPMASK_SIZE: u32 = size_of::<u64>() as u32;
/// An opmask register number is the low three bits of its ModRM field.
const OPMASK_REGISTER_MASK: u8 = 7;
/// 128-bit lanes of a 512-bit vector register.
const VECTOR_LANES: u32 = 4;
/// The vpcmp immediate's predicates (SDM table of VPCMP).
const VPCMP_EQUAL: u8 = 0;
const VPCMP_LESS: u8 = 1;
const VPCMP_LESS_EQUAL: u8 = 2;
const VPCMP_FALSE: u8 = 3;
const VPCMP_NOT_EQUAL: u8 = 4;
const VPCMP_NOT_LESS: u8 = 5;
const VPCMP_NOT_LESS_EQUAL: u8 = 6;
const XCR0_OFFSET: u32 = offset_of!(Cpu, xcr0) as u32;
const MXCSR_OFFSET: u32 = offset_of!(Cpu, mxcsr) as u32;
const HOST_FLOAT_ARMED_OFFSET: u32 = offset_of!(Cpu, host_float_armed) as u32;
/// What `Cpu::evex_gate` requires of XCR0: the SSE, AVX and AVX-512 state components.
const XCR0_EVEX_STATE: u64 = XCR0_SSE | XCR0_AVX | XCR0_AVX512;
const XCR0_VEX_STATE: u64 = XCR0_SSE | XCR0_AVX;
/// Every 128-bit lane `ldr_q`/`str_q` of a vector register reaches must be within the 12-bit
/// scaled offset of the instruction (the highest lane of zmm31).
const _: () =
    assert!(offset_of!(Cpu, zmm_extra) + size_of::<[[u128; 4]; 16]>() <= 4096 * size_of::<u128>());
const _: () = assert!(offset_of!(Cpu, opmask) + size_of::<[u64; 8]>() < 4096 * size_of::<u64>());
const XMM_SIZE: u32 = size_of::<u128>() as u32;
const XMM_HALF: u32 = XMM_SIZE / 2;
/// Host vector registers of an inline vector instruction: the guest destination (also the result)
/// and the source operand.
const VECTOR_DST: u32 = 0;
const VECTOR_SRC: u32 = 1;
/// A third host vector register for the sequences that need a zero or an index vector.
const VECTOR_TEMPORARY: u32 = 2;
/// Where the lane engine's memory operand waits, 16 bytes a register; a broadcast element fills
/// the first. Free of the float checks' registers, which the integer forms do not use, and of
/// v0..v7.
const MEMORY_LANES: [u32; VECTOR_LANES as usize] = [16, 17, 18, 19];
/// Where the lane engine computes results it cannot put in the destination's slots yet.
const FOUR_RESULTS: [u32; VECTOR_LANES as usize] = [4, 5, 6, 7];
/// The write mask while a masked instruction commits (`Gen::begin_masked_write`), and the bits of
/// it one lane of words needs. The latter is a float check's, which are over by then.
const OPMASK_BITS: u32 = 3;
const OPMASK_LANE_BITS: u32 = 21;
/// Host vector registers of the floating-point domain checks (`Gen::begin_float_checks`), past
/// the operands, the masked commit's v2 and v3 and the results in v4..v7, below the vector
/// cache: the bounds, the refused elements so far, and scratch.
const FLOAT_MIN_NORMAL: u32 = 16;
const FLOAT_INFINITY: u32 = 17;
const FLOAT_REFUSED: u32 = 18;
const FLOAT_DOUBLED: u32 = 19;
const FLOAT_BELOW: u32 = 20;
const FLOAT_ABOVE: u32 = 21;
const RCX_INDEX: u8 = 1;
const SEG_BASE_OFFSET: u32 = (offset_of!(Cpu, seg) + offset_of!(Seg, base)) as u32;
const SEG_STRIDE: u32 = size_of::<Seg>() as u32;
const SEG_LIMIT_OFFSET: u32 = (offset_of!(Cpu, seg) + offset_of!(Seg, limit)) as u32;
const SEG_FLAGS_OFFSET: u32 = (offset_of!(Cpu, seg) + offset_of!(Seg, flags)) as u32;
const LEA: u16 = 0x8d;
const SEG_SELECTOR_OFFSET: u32 = (offset_of!(Cpu, seg) + offset_of!(Seg, sel)) as u32;
const GS_BASE_OFFSET: u32 = SEG_BASE_OFFSET + SEG_STRIDE * SEG_GS as u32;
const TLB_ACTIVE_BASE_OFFSET: u32 = offset_of!(Cpu, tlb_active_base) as u32;
const TASK_PRIORITY_ADDRESS_OFFSET: u32 = offset_of!(Cpu, task_priority_address) as u32;
const KGSBASE_OFFSET: u32 = offset_of!(Cpu, kgsbase) as u32;
const CPL_OFFSET: u32 = offset_of!(Cpu, cpl) as u32;
const BLOCK_EXIT_REQUESTED_OFFSET: u32 = offset_of!(Cpu, block_exit_requested) as u32;
/// `Cpu::tlb_holds_ac_translations`: inline `clac` hands over to the interpreter while
/// it is set, which empties those TLB entries once AC is clear (`Cpu::forget_ac_translations`).
const TLB_HOLDS_AC_OFFSET: u32 = offset_of!(Cpu, tlb_holds_ac_translations) as u32;
const MULTI_OFFSET: u32 = offset_of!(Cpu, multi) as u32;
const PKRU_OFFSET: u32 = offset_of!(Cpu, pkru) as u32;
const TSC_AUX_OFFSET: u32 = offset_of!(Cpu, tsc_aux) as u32;
/// `Svm::guest`, an `Option<Box<_>>`: zero exactly when no SVM guest runs, whose host could
/// intercept pause, rdtsc and pushf.
const SVM_GUEST_OFFSET: u32 = offset_of!(Cpu, svm.guest) as u32;
const RETURN_RING_OFFSET: u32 = offset_of!(Cpu, return_ring) as u32;
const SSP_OFFSET: u32 = (offset_of!(Cpu, cet) + offset_of!(Cet, ssp)) as u32;
// A scaled 64-bit `ldr`/`str` reaches 32 KiB.
const _: () = assert!(SSP_OFFSET < 32 * 1024);
/// Bytes a near call pushes on the shadow stack in 64-bit mode, the only mode compiled.
const SHADOW_STACK_ENTRY: u32 = 8;

// `TLB_TAG_READ_OFFSET` and `TLB_TAG_WRITE_OFFSET` name the comparison `tlb_probe` makes on the
// one data tag (`TlbEntry`): a read ignores the tag's rights bits, a store needs the bare page.
const TLB_TAG_READ_OFFSET: u32 = 0;
const TLB_TAG_WRITE_OFFSET: u32 = 1;
const TLB_TAG_OFFSET: u32 = offset_of!(TlbEntry, tag) as u32;
const TLB_ADDEND_OFFSET: u32 = offset_of!(TlbEntry, addend) as u32;
// `tlb_probe` loads the tag and the addend with one `ldp`.
const _: () = assert!(TLB_ADDEND_OFFSET == TLB_TAG_OFFSET + 8);
/// The exec entry of a slot is this far past its data entry: more than a scaled `ldr` reaches,
/// so the exec probes add it to the entry address first (`add_imm_lsl12`).
const TLB_EXEC_PAGES: u32 = (TLB_EXEC_OFFSET >> 12) as u32;
const _: () = assert!(TLB_EXEC_OFFSET.is_multiple_of(1 << 12) && TLB_EXEC_PAGES < 4096);
/// log2 of the entry size, so an entry address is `base + (index << TLB_ENTRY_SHIFT)`.
const TLB_ENTRY_SHIFT: u32 = size_of::<TlbEntry>().trailing_zeros();
const _: () = assert!(size_of::<TlbEntry>().is_power_of_two());

const PAGE_SHIFT: u32 = 12;
const PAGE_MASK: u64 = (1 << PAGE_SHIFT) - 1;

pub(super) const CPU: u32 = 19;
pub(super) const TLB_BASE: u32 = 20;
/// Guest virtual address of the page the block runs from (`rip & !0xfff`), latched on entry like
/// `TLB_BASE`: the trampoline sets it from `Cpu::rip`, the chain stub from its target, the check of
/// a cross-page link (`arch_a64::cross_page_check`) from the page it checked, and a same-page link
/// keeps it. Blocks are keyed by physical address alone
/// (`Jit::translate`), so the same translation runs at whatever virtual address the page is
/// mapped at (ASLR gives every process its own address for the same libc page), and every guest
/// address a block needs is this plus a translation-time offset. Callee-saved, so helper calls
/// keep it.
pub(super) const PAGE_BASE: u32 = 21;
/// The host register of each guest register (`Cpu::gpr`), indexed by its number. They live there
/// for as long as generated code runs, across chained and linked blocks: the trampoline loads
/// them, and every way out of generated code (the exit stubs, every helper stub and memory
/// thunk, see `Stub`) stores them back to `Cpu::gpr` first, and the stubs that return reload
/// them, since the helper may have changed them (the interpreter does). So it makes no difference that x8..x15 and x17 are
/// caller-saved. What is left is x0..x7, x16 and x30 for scratch, and x18, which the platform
/// owns on macOS and Windows. The assembler refuses to let block code write them except through `load_gpr`/`store_gpr`/`write_reg`
/// (`Asm::reserve`), or touch their `Cpu::gpr` slots (`Asm::reserve_slots`), and refuses
/// `blr`/`br`/`bl_abs` there, so a lowering that hard-codes one as scratch fails every test that
/// compiles it. `docs/plans/06-jit.md`, "Pinned guest registers".
pub(super) const PINNED_HOSTS: [u32; 16] = [
    8, 9, 10, 11, 12, 13, 14, 15, // rax..rdi
    24, 25, 26, 17, // r8..r11
    22, 23, 27, 28, // r12..r15
];
pub(super) const PINNED_HOST_MASK: u32 = {
    let mut mask = 0;
    let mut guest = 0;
    while guest < PINNED_HOSTS.len() {
        assert!(mask & 1 << PINNED_HOSTS[guest] == 0);
        mask |= 1 << PINNED_HOSTS[guest];
        guest += 1;
    }
    mask
};

/// The host register guest register `reg` lives in. Masked, not checked: an EVEX prefix can name
/// registers 16 to 31, and the library must not panic on a form that failed to reject one.
pub(super) fn pinned_host(reg: u8) -> u32 {
    PINNED_HOSTS[reg as usize % PINNED_HOSTS.len()]
}

/// A value the instruction still needs after a memory access, when x0, x1 and `VALUE` are taken:
/// a carry-in, a shift count, a branch target. The memory thunks keep it; the other stubs do not.
pub(super) const SAVED_EXTRA: u32 = 7;
/// `Cpu::icount`, relative to `Cpu::icount_limit`, while block code runs (see the module docs). In memory it was one chain of
/// load, add and store through every block, and an M5's cores forward such a store late more
/// often than not: a five-instruction loop ran at half the speed it does with the count here.
/// It is the frame pointer: Rust gets a valid one back in every stub
/// (`arch_a64::spill_pinned`), but a profiler that stops the thread in block code finds no callers.
pub(super) const ICOUNT: u32 = 29;
/// Clear once generated code has to go back to the run loop.
pub(super) const ICOUNT_SIGN_BIT: u32 = 63;
pub(super) const ADDRESS: u32 = 2;
pub(super) const SCRATCH_A: u32 = 3;
pub(super) const SCRATCH_B: u32 = 4;
pub(super) const SCRATCH_C: u32 = 5;
pub(super) const VALUE: u32 = 6;
/// Intra-procedure-call scratch register of AAPCS64; holds the target of `blr`.
pub(super) const CALL_TARGET: u32 = 16;
/// The slow path hands its info pair to the thunk in this register, and a load thunk its result
/// back: the registers below are the ones it keeps.
pub(super) const SLOW_INFO: u32 = CALL_TARGET;
pub(super) const SLOW_RESULT: u32 = CALL_TARGET;
/// The host registers that keep a guest translation from one guest instruction to the next
/// (`Gen::translations`): each holds a host address, or zero once a slow path ran. They are the
/// only scratch registers with a meaning between instructions. A lowering may still use them as
/// scratch without asking: writing one ends its translation (`Gen::sync_translations`), and
/// so does any call, so code that does it often costs probes, not correctness. One that has
/// written `SAVED_EXTRA` has it to itself for the rest of the instruction
/// (`Gen::extra_is_claimed`). x0..x6 and x30 are dead at every instruction boundary.
const TRANSLATION_HOSTS: [u32; 2] = [CALL_TARGET, SAVED_EXTRA];

/// Indices of rax, rdx and rsp in `Cpu::gpr`.
const RAX: u8 = 0;
const RDX: u8 = 2;
const RSP: u8 = 4;
const RBP: u8 = 5;
const RBX: u8 = 3;
const RSI: u8 = 6;
const RDI: u8 = 7;
const HIGH_BYTE_SHIFT: u32 = 8;
/// REX.B extends the register number embedded in the opcode (push/pop/mov r, imm).
const REX_B: u8 = 1;
const MODRM_MOD_REGISTER: u8 = 3;
const OPCODE_REG_MASK: u8 = 7;
const REX_B_REG_SHIFT: u8 = 3;

/// Shift counts of 8-, 16- and 32-bit operands are masked to five bits (SDM, SHL).
const NARROW_SHIFT_COUNT_MASK: u32 = 0x1f;
/// `Insn::op` of the VEX map-2 (0f38) BMI opcodes: bextr/shlx/sarx/shrx, bzhi/pdep/pext, andn,
/// and the blsr/blsmsk/blsi group (`cpu/bmi.rs`).
const VEX_BMI_SHIFT_OR_BEXTR: u16 = VEX_OP_FLAG | 0x2f7;
const VEX_BMI_BZHI_PEXT_PDEP: u16 = VEX_OP_FLAG | 0x2f5;
const VEX_BMI_ANDN: u16 = VEX_OP_FLAG | 0x2f2;
const VEX_BMI_GROUP17: u16 = VEX_OP_FLAG | 0x2f3;
/// mulx (VEX F2 0f38 f6); without VEX the same opcode is adcx (66) and adox (F3).
const VEX_BMI_MULX: u16 = VEX_OP_FLAG | 0x2f6;
/// rorx (VEX F2 0f3a f0): the one BMI2 instruction in map 3, so it has an imm8. OpenSSL's AVX2
/// SHA-512 does every 64-bit rotate with it.
const VEX_BMI_RORX: u16 = VEX_OP_FLAG | 0x3f0;
const ADCX_ADOX: u16 = 0x2f6;
/// `Insn::rep` for an F3 and an F2 prefix (also the mandatory prefixes of SSE and VEX forms).
const PREFIX_F3: u8 = 1;
/// The widest access `ldar`/`stlr` make, so the widest that can stay inline with
/// `Gen::ordered_memory` (aligned, or with `Gen::lse2` inside one granule).
const MAX_ORDERED_ACCESS_BYTES: u8 = 8;
/// The granule FEAT_LSE2 keeps a misaligned acquire or release inside (`Gen::lse2`); as a mask it
/// is the bit set in the last byte's distance from the first one's granule when it crosses one.
const LSE2_GRANULE_BYTES: u64 = 16;
const PREFIX_F2: u8 = 2;
/// movd/movq xmm, r/m (66 0f 6e) and r/m, xmm (66 0f 7e).
const MOVD_TO_VECTOR: u16 = 0x16e;
const MOVD_FROM_VECTOR: u16 = 0x17e;
/// bt/bts/btr/btc r/m, r (0f a3, ab, b3, bb) and group 8 (0f ba /4../7) with an imm8 offset.
const BIT_TEST_REGISTER_OFFSET: [u16; 4] = [0x1a3, 0x1ab, 0x1b3, 0x1bb];
const BIT_TEST_IMMEDIATE: u16 = 0x1ba;
/// Group 8's /4 is bt; /5, /6 and /7 are bts, btr and btc (/0../3 are #UD).
const GROUP8_FIRST_BIT_OP: u8 = 4;
/// Group 3 /6 and /7: div and idiv.
const GROUP3_DIV: u8 = 6;
const GROUP3_IDIV: u8 = 7;
/// VEX 0f 98 kortest and 0f 99 ktest (the opmask register tests).
const KORTEST: u16 = VEX_OP_FLAG | 0x198;
const KTEST: u16 = VEX_OP_FLAG | 0x199;
/// VEX 0f 77: vzeroupper (VEX.L 0) and vzeroall (VEX.L 1).
const VZERO: u16 = VEX_OP_FLAG | 0x177;
/// CR4.TSD: rdtsc above CPL 0 raises #GP.
const CR4_TSD: u64 = 1 << 2;
/// CR4.PKE: rdpkru and wrpkru exist.
const CR4_PKE: u64 = 1 << 22;
/// EFLAGS.IOPL (bits 13:12) and the flags pushf leaves out of its image.
const IOPL_SHIFT: u32 = 12;
const IOPL_BITS: u32 = 2;
const PUSHF_CLEARED: u64 = crate::cpu::flags::RF | crate::cpu::flags::VM;
const BMI_GROUP_BLSR: u8 = 1;
const BMI_GROUP_BLSMSK: u8 = 2;
const BMI_GROUP_BLSI: u8 = 3;
/// ModRM.reg of the shift group (c0/c1/d0..d3), after rol, ror, rcl and rcr.
const SHIFT_SHL: u8 = 4;
const SHIFT_SHR: u8 = 5;
const SHIFT_SAL_ALIAS: u8 = 6;
const SHIFT_SAR: u8 = 7;

/// Sets of condition codes, as `helpers::conditions_read` returns them: B and AE, E and NE, and S
/// and NS.
const CONDITIONS_ON_CARRY: u16 = 0b11 << 2;
const CONDITIONS_ON_RESULT: u16 = 0b11 << 4 | 0b11 << 8;
/// S, NS, L, GE, LE and G, which read SF.
const CONDITIONS_ON_SIGN: u16 = 0b11 << 8 | 0b1111 << 12;
/// O and NO.
const CONDITIONS_ON_OVERFLOW: u16 = 0b11;

const PUSH_POP_SIZE: u32 = 8;
/// Width of a W register, which byte and word operations are computed in.
const WORD_BITS: u32 = 32;
/// Bit of the packed CF/OF word of `LazyFlagsOp::SzpCfOf` that OF goes to (CF is bit 0).
const CF_OF_OF_BIT: u32 = crate::cpu::flags::SZP_CF_OF_SRC_OF_BIT;
/// The largest displacement `add_imm`/`sub_imm` encode directly.
const IMM12_LIMIT_I64: i64 = IMM12_LIMIT as i64;

/// Which x86 flag-producing instruction family the host NZCV flags currently mirror. These are
/// the only `LazyFlagsOp`s the JIT produces; `cond_map` depends on the flag semantics of each.
#[derive(Clone, Copy, PartialEq, Debug)]
enum FlagKind {
    Add,
    Sub,
    /// `adc`/`sbb`: the host `adcs`/`sbcs` leave NZCV exactly as `adds`/`subs` would for the same
    /// result, so conditions map as for `Add`/`Sub`; only the lazy record differs (it carries the
    /// carry-in, see `Gen::alu`).
    Adc,
    Sbb,
    /// An 8- or 16-bit `cmp` done as a 32-bit `subs` of the sign-extended operands. Extending
    /// keeps the signed and, as it is monotonic, the unsigned order, but the 32-bit difference
    /// never overflows: V is not OF, and N is the sign of the true difference, not SF.
    SignExtendedSub,
    Logic,
    /// `inc`/`dec`: N, Z and V of the host flags are right but C is not (x86 leaves CF alone),
    /// so conditions that read CF cannot use them.
    Inc,
    Dec,
    /// `fcmp` for comis and ucomis of an ordered pair, which clear SF, OF and PF: C is not CF
    /// and Z is ZF as for `Sub`, but N says less, not SF.
    FloatCompare,
    /// `fcmp`/`fcmpe` of any pair, unordered included (`emit/host_float.rs`).
    HostCompare,
    /// N and Z are SF and ZF; C and V say nothing (`tst` of a shift's result).
    Result,
    /// C is CF; the others say nothing.
    Carry,
    /// CF and OF are both not-Z (`imul`: the product does not fit); N, C and V say nothing.
    Product,
    /// `cmp` of zero-extended bytes or words in W registers: as `Sub` but for N and V.
    NarrowSub,
    /// `tst` of the same: as `Logic` but for N.
    NarrowLogic,
}

/// Host NZCV holds the flags of the last inlined ALU instruction. Not set at block start and
/// cleared by `helper`, whose call clobbers NZCV. Inline memory accesses preserve it.
#[derive(Clone, Copy, PartialEq, Debug)]
struct LiveFlags {
    kind: FlagKind,
}

#[derive(Clone, Copy, PartialEq)]
enum InPlaceShift {
    Shift(ShiftKind),
    RotateLeft,
    RotateRight,
}

impl InPlaceShift {
    /// `count` is from 1 to the width minus 1.
    fn emit_immediate(self, asm: &mut Asm, rd: u32, rn: u32, count: u32, is64: bool) {
        let bits = if is64 { u64::BITS } else { u32::BITS };
        match self {
            Self::Shift(ShiftKind::Shl) => asm.lsl_imm_sized(rd, rn, count, is64),
            Self::Shift(ShiftKind::Shr) => asm.lsr_imm_sized(rd, rn, count, is64),
            Self::Shift(ShiftKind::Sar) => asm.asr_imm_sized(rd, rn, count, is64),
            Self::RotateLeft => asm.ror_imm(rd, rn, bits - count, is64),
            Self::RotateRight => asm.ror_imm(rd, rn, count, is64),
        }
    }
}

/// How a loaded value narrower than its destination fills it.
#[derive(Clone, Copy, PartialEq)]
enum Extension {
    Zero,
    /// Sign-extended to 32 bits, the upper half clear.
    SignTo32,
    SignTo64,
}

enum SlowAccess {
    /// A whole-instruction fallback (`exec_fallback`): the inline probe, an alignment or SSE gate
    /// check failed, so run the instruction in the interpreter, which raises the right fault.
    /// `prepaid_insns` is the generator's `prepaid_insns` where the fallback was registered:
    /// what `icount` already holds of this block on every path that reaches it.
    Exec { prepaid_insns: u32 },
    /// `Exec` for a control transfer (`shadow_stack_push`/`shadow_stack_pop`): the interpreter
    /// runs the whole instruction, leaving `Cpu::rip` at its target, and the block ends there.
    /// `resume` is unused.
    ExecAndLeave { prepaid_insns: u32 },
    Load {
        dst: u32,
        size: u8,
        extension: Extension,
        stack: bool,
    },
    Store {
        /// The register holding the value, which the slow path moves to `VALUE` for the thunk.
        value: u32,
        size: u8,
        stack: bool,
        /// Set once the instruction is lowered (`Gen::defer_code_check`).
        code_check: Option<CodeCheck>,
    },
}

/// The self-modification check of a store, made on its slow path alone (`Gen::defer_code_check`).
struct CodeCheck {
    /// The words of the instruction after the store, which finish it before the block is left.
    rest: core::ops::Range<usize>,
    next_rip: u64,
    /// The flag record not yet in `Cpu` after the instruction.
    flags: Option<PendingFlags>,
}

/// Guest vector lanes kept in host registers across the instructions of a block
/// (`LaneState`), and what the block already knows about element 0 of each xmm register
/// (`ElementFacts`) and about MXCSR, which stays known as long as nothing unknown may have
/// written vector state, whether or not the register still has a slot.
#[derive(Clone, Copy, Default)]
struct VectorCache {
    lanes: LaneState,
    last_used: [u32; VECTOR_CACHE_SLOTS],
    clock: u32,
    facts: [ElementFacts; XMM_REGISTERS],
    /// An instruction of this block found `MXCSR_ROUNDING_CONTROL` nearest and the precision
    /// exception masked. Only ldmxcsr and the state restores change those, and they empty the
    /// cache like anything else it does not know. The precision flag is not part of it.
    mxcsr_control_checked: bool,
}

/// Where the guest's vector lanes are at one point of a block: slot `i` is host vector register
/// `VECTOR_CACHE_REGISTERS[i]` and holds the 128-bit lane at `Cpu` offset `slots[i]`
/// (`vector_lane_offset`). The cache is write-back: a lane an instruction wrote stays in its
/// slot (`dirty`), or is only known to be zero (`zero_unwritten`), and `Cpu` holds an old value
/// until `Gen::write_back_lanes`. So:
/// - block code reaches the vector registers only through `lane_source`, `load_lane`,
///   `lane_destination`, `store_lane` and `zero_vector_lanes`, never at their `Cpu` offsets;
/// - whatever leaves the block or calls Rust stores the unwritten lanes first: `call`, `helper`,
///   `exit_ok`, `fail_exit`, the flush `compile` puts before an instruction that ends the block,
///   and every out-of-line path, which carries the state of the place it branched off at;
/// - an instruction's slow path runs it again in the interpreter, so where it branches off the
///   registers must still hold what `Cpu` lacks: no dirty slot is reused before the last such
///   branch (`Gen::make_room`), and nothing is written before it;
/// - any call out of block code clobbers the slots, so whatever goes on after one loads them
///   again from `Cpu` (`reload_lanes`).
///
/// The slots are clobbered by calls, so the cache lives only within one block and is empty at
/// its start. A block that loops to itself keeps it from one round to the next in a second copy of
/// its body (`Gen::vector_loop`).
#[derive(Clone, Copy, Default)]
struct LaneState {
    slots: [Option<u16>; VECTOR_CACHE_SLOTS],
    /// One bit per slot: `Cpu` lacks its value.
    dirty: u32,
    /// One bit per lane (`zero_lane_bit`): it is zero, whichever path ran. A lane that is has no
    /// dirty slot; it may have a clean one, holding the zero.
    zero: u128,
    /// The lanes of `zero` that are not zero in `Cpu` yet.
    zero_unwritten: u128,
    sha256: Option<Sha256State>,
}

/// The two xmm registers with a SHA-256 state (`sha256rnds2 cdgh, abef`) while they stay in the
/// host's order, in slots keyed by `SHA256_LANES`, from one group of rounds to the next: x86
/// has A, B, E and F in one register and C, D, G and H in the other, both from the top, where
/// the host wants A..D and E..H from the bottom. Neither register has a slot or a value in
/// `Cpu` meanwhile. `Gen::settle_sha256` puts them back before anything else uses them.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Sha256State {
    cdgh: u8,
    abef: u8,
    /// Between the two `sha256rnds2` of four rounds: `Sha256Lane::Abcd` and `Efgh` are the state
    /// after all four, whose C, D, G and H are the first one's result already, but `abef` is
    /// still that of the state before, in the other two.
    halfway: bool,
}

impl Sha256State {
    /// `rounds`, a `sha256rnds2`, is the one that goes on from this state. That there is a state
    /// does not say so: a program may hash two messages at once, or start on a new one.
    fn goes_on_with(self, rounds: &Insn) -> bool {
        let expected = if self.halfway {
            (self.abef, self.cdgh)
        } else {
            (self.cdgh, self.abef)
        };
        rounds.md == MODRM_MOD_REGISTER && (rounds.reg, rounds.rm) == expected
    }
}

#[derive(Clone, Copy)]
enum Sha256Lane {
    Abcd,
    Efgh,
    AbcdBefore,
    EfghBefore,
}
const SHA256_LANES: u32 = CONSTANT_LANES - 0x10;

impl Sha256Lane {
    fn offset(self) -> u32 {
        SHA256_LANES + self as u32
    }
}

/// The bit of a lane in `LaneState::zero`: the 128 lanes of zmm0-31, in the order they have in
/// `Cpu`. None for the scratch lane at `SHA256_NEXT_ROUNDS_OFFSET`.
fn zero_lane_bit(offset: u32) -> Option<u128> {
    const _: () = assert!(
        ZMM_HI_OFFSET == YMM_HI_OFFSET + 16 * XMM_SIZE
            && YMM_HI_OFFSET == XMM_OFFSET + 16 * XMM_SIZE
            && offset_of!(Cpu, zmm_extra) as u32 == ZMM_HI_OFFSET + 32 * XMM_SIZE
    );
    let lane = offset.checked_sub(XMM_OFFSET)? / XMM_SIZE;
    (lane < u128::BITS).then(|| 1 << lane)
}

/// Vectors the generator needs again and again, which take a slot like a guest lane: the slot
/// is keyed by `CONSTANT_LANES` plus the constant, is never dirty and is filled by
/// `Gen::load_constant`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum VectorConstant {
    Zero,
    /// 0x8f in every byte: ANDed with pshufb's indices it keeps the bit that zeroes a byte and
    /// the index, so that `tbl`, which gives 0 past 15, does the same.
    ShuffleIndex,
    /// Bit `k % 8` in byte `k`, for gathering byte masks and spreading opmasks.
    ByteBits,
}
const VECTOR_CONSTANTS: [VectorConstant; 3] = [
    VectorConstant::Zero,
    VectorConstant::ShuffleIndex,
    VectorConstant::ByteBits,
];
/// Past every offset `vector_lane_offset` gives.
const CONSTANT_LANES: u32 = 0xfff0;
const _: () = assert!(SHA256_LANES > XMM_OFFSET + u128::BITS * XMM_SIZE);

impl LaneState {
    fn slot_of(&self, offset: u32) -> Option<usize> {
        self.slots
            .iter()
            .position(|&held| held == Some(offset as u16))
    }

    fn is_zero(&self, offset: u32) -> bool {
        zero_lane_bit(offset).is_some_and(|bit| self.zero & bit != 0)
    }

    /// The lane at `offset` gets a new value, not yet in a slot.
    fn forget(&mut self, offset: u32) {
        if let Some(slot) = self.slot_of(offset) {
            self.slots[slot] = None;
            self.dirty &= !(1 << slot);
        }
        if let Some(bit) = zero_lane_bit(offset) {
            self.zero &= !bit;
            self.zero_unwritten &= !bit;
        }
    }

    /// The lane at `offset` becomes zero.
    fn set_zero(&mut self, offset: u32) {
        let bit = zero_lane_bit(offset).expect("a guest lane");
        if self.zero & bit == 0 {
            self.forget(offset);
            self.zero |= bit;
            self.zero_unwritten |= bit;
        }
    }

    /// What a join may rely on: slots that hold the same lane on both ways in, unwritten if
    /// either way has it so (storing a clean slot again is harmless), and lanes zero on both.
    /// What a way in has unwritten beyond that it must store (`left_behind`).
    fn meet(self, other: LaneState) -> LaneState {
        debug_assert!(self.sha256.is_none() && other.sha256.is_none());
        let mut met = self;
        met.dirty |= other.dirty;
        for (slot, held) in met.slots.iter_mut().enumerate() {
            if *held != other.slots[slot] {
                *held = None;
            }
            if held.is_none() {
                met.dirty &= !(1 << slot);
            }
        }
        met.zero &= other.zero;
        met.zero_unwritten = (self.zero_unwritten | other.zero_unwritten) & met.zero;
        met
    }

    /// The unwritten lanes of this state that `join`, a `meet` it was part of, does not carry.
    fn left_behind(self, join: &LaneState) -> LaneState {
        let mut left = self;
        for slot in 0..VECTOR_CACHE_SLOTS {
            if self.slots[slot] == join.slots[slot] {
                left.dirty &= !(1 << slot);
            }
        }
        left.zero_unwritten &= !join.zero;
        left
    }

    fn all_written(&self) -> bool {
        self.dirty == 0 && self.zero_unwritten == 0 && self.sha256.is_none()
    }

    fn mark_written(&mut self) {
        self.dirty = 0;
        self.zero_unwritten = 0;
    }
}

/// The registers `VectorCache::facts` covers: xmm0-15, not the EVEX-only ones.
const XMM_REGISTERS: usize = 16;

/// What the block knows about the low 128 bits of an xmm register, for the scalar float forms.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct ElementFacts {
    /// Element 0 as a single, and as a double, is not denormal (it may be a NaN or infinite). A
    /// check on the fast path establishes this, so a slow path that resumes behind the check has
    /// to look again (`Assumptions`).
    single_not_denormal: bool,
    double_not_denormal: bool,
    /// Bits 127:32, and bits 127:64, are zero, whichever path ran.
    zero_above_single: bool,
    zero_above_double: bool,
}

impl ElementFacts {
    fn not_denormal(&self, double: bool) -> bool {
        if double {
            self.double_not_denormal
        } else {
            self.single_not_denormal
        }
    }

    fn zero_above(&self, double: bool) -> bool {
        self.zero_above_single || double && self.zero_above_double
    }

    fn meet(self, other: ElementFacts) -> ElementFacts {
        ElementFacts {
            single_not_denormal: self.single_not_denormal && other.single_not_denormal,
            double_not_denormal: self.double_not_denormal && other.double_not_denormal,
            zero_above_single: self.zero_above_single && other.zero_above_single,
            zero_above_double: self.zero_above_double && other.zero_above_double,
        }
    }
}

/// What the code after an instruction takes from checks that only its fast path made. Its slow
/// paths make them on the interpreter's result before they resume there, and leave the block
/// instead when one fails (`Gen::resume_if`).
#[derive(Clone, Copy, Default, PartialEq)]
struct Assumptions {
    /// `VectorCache::mxcsr_control_checked`.
    mxcsr_control: bool,
    /// One bit per xmm register: `ElementFacts::single_not_denormal`, `double_not_denormal`.
    singles: u16,
    doubles: u16,
    /// Host NZCV holds the flags as `FlagKind::FloatCompare` or `HostCompare`.
    float_compare: bool,
    /// `Gen::float_armed`: every slow path calls into Rust, which disarms.
    float_armed: bool,
    /// The bases that hold a checked guest address, in a direct block (`Gen::assumed_bases`).
    checked_bases: u32,
}

/// A rarely taken part of an inline scalar float instruction, out of line (`Gen::float_check`).
struct FloatCheck {
    entry: Label,
    resume: Label,
    /// The interpreter, for what the check cannot settle.
    slow: Label,
    double: bool,
    kind: FloatCheckKind,
}

enum FloatCheckKind {
    /// `VALUE` holds an operand whose exponent field is zero: fine if it is a zero.
    Operand,
    /// The result is zero, denormal, in the lowest binade, infinite or NaN: fine if it is a zero
    /// that is exact by construction (`Gen::accept_exact_zeros` has the argument).
    Result {
        op: FloatOp,
        first: u32,
        second: u32,
    },
    /// `Result` for cvtsd2ss of the double in host vector register `source`.
    NarrowResult {
        source: u32,
    },
    /// The precision flag is clear, `SCRATCH_A` holding MXCSR: set it unless the result is exact.
    Precision {
        op: FloatOp,
        first: u32,
        second: u32,
    },
    /// The same for a conversion of host vector register `source` to the integer in `VALUE`
    /// (`wide`: 64 bits), and to the single in `SCALAR_RESULT`: exact if it converts back.
    IntegerPrecision {
        source: u32,
        wide: bool,
    },
    NarrowPrecision {
        source: u32,
    },
}

/// The slots' host registers. The low halves of v8..v15 are callee-saved for Rust, so the
/// trampoline saves them (`arch_a64::prologue`); a call may clobber the high halves, so for
/// block code they are as volatile as the others.
const VECTOR_CACHE_REGISTERS: [u32; VECTOR_CACHE_SLOTS] = [
    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 8, 9, 10, 11, 12, 13, 14, 15,
];
const VECTOR_CACHE_SLOTS: usize = 18;

impl VectorCache {
    fn meet(self, other: VectorCache) -> VectorCache {
        let mut met = self;
        met.lanes = self.lanes.meet(other.lanes);
        for (facts, others) in met.facts.iter_mut().zip(other.facts) {
            *facts = facts.meet(others);
        }
        met.mxcsr_control_checked &= other.mxcsr_control_checked;
        met
    }

    /// The facts about the register whose low lane is at `Cpu` offset `offset`, if it is one of
    /// xmm0-15's.
    fn facts_of(&mut self, offset: u32) -> Option<&mut ElementFacts> {
        let register = offset.checked_sub(XMM_OFFSET)? / XMM_SIZE;
        self.facts.get_mut(register as usize)
    }

    fn slot_of(&self, offset: u32) -> Option<usize> {
        self.lanes.slot_of(offset)
    }

    fn touch(&mut self, slot: usize) {
        self.clock += 1;
        self.last_used[slot] = self.clock;
    }

    /// The slot to give to a new lane: an empty one, else the least recently used of those
    /// `Cpu` has too, else the least recently used of all.
    fn victim(&self) -> usize {
        let oldest = |dirty: bool| {
            (0..VECTOR_CACHE_SLOTS)
                .filter(|&slot| self.lanes.dirty >> slot & 1 == dirty as u32)
                .min_by_key(|&slot| self.last_used[slot])
        };
        self.lanes
            .slots
            .iter()
            .position(Option::is_none)
            .or_else(|| oldest(false))
            .or_else(|| oldest(true))
            .unwrap()
    }

    fn clear(&mut self) {
        debug_assert!(self.lanes.all_written());
        self.lanes = LaneState::default();
        self.facts = Default::default();
        self.mxcsr_control_checked = false;
    }
}

/// A page translation the block holds in `TRANSLATION_HOSTS[slot]`, checked by one probe for a
/// range of guest addresses, so that accesses inside it need no probe (`Gen::guest_access`). At
/// run time the register is either right for that whole range or zero, which every use tests:
/// a miss of the shared probe and everything out of line (a slow path may fault pages in,
/// flush the TLB or make a code page read-only) leave zero, and the access then probes for
/// itself. Nothing else can change this vCPU's TLB inside a block: other vCPUs only do while
/// this one waits in a helper or between blocks (`Cpu::with_exclusive`).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Translation {
    key: AddressKey,
    /// The register holds the host address of `key + origin`.
    origin: i64,
    /// Displacements from `key` of the first and last byte checked.
    low: i64,
    high: i64,
    /// The probe was a store's. A load's does not see read-only pages, code pages and pages
    /// the dirty log watches, all of which a store must miss.
    writable: bool,
    /// What `key + origin`, the guest address, was found to be a multiple of. The host address in
    /// the register is one too only up to what guest RAM is aligned to: the ordered accesses
    /// (`Gen::can_use`) count on 8 bytes and no more.
    alignment: u64,
    /// What is left of `probe_groups::Group::reuse`, to pick which one to give up.
    expected_uses: u32,
}

impl Translation {
    fn covers(&self, address: GuestAddress, size: u8, stores: bool) -> bool {
        self.key == address.key
            && address.displacement >= self.low
            && address
                .displacement
                .checked_add(size as i64 - 1)
                .is_some_and(|last| last <= self.high)
            && (self.writable || !stores)
    }
}

/// Where `Gen::host_address` left the host address.
#[derive(Clone, Copy)]
enum HostAddress {
    /// In `SCRATCH_B`.
    Whole,
    /// This register, `ADDRESS` or a guest register, plus `SCRATCH_B`.
    Sum(u32),
    /// In a direct block: the guest address itself, in `ADDRESS` or a guest register.
    Guest(u32),
}

impl HostAddress {
    /// The base and the offset register of a register-offset access.
    fn operands(self) -> (u32, u32) {
        match self {
            HostAddress::Whole => (SCRATCH_B, XZR),
            HostAddress::Sum(base) => (base, SCRATCH_B),
            HostAddress::Guest(address) => (address, XZR),
        }
    }
}

/// What the probe of an access with no translation to use has to check besides the page.
#[derive(Clone, Copy, PartialEq)]
enum SpanCheck {
    /// The last byte is in the same page, and an ordered access has an address it can take.
    Whole,
    /// The address is a multiple of the size, which implies both and comes free with the tag
    /// compare. Another address, nearly never seen where this is chosen, goes out of line to
    /// a `Whole` probe.
    Aligned,
    /// Nothing: known at translation time.
    Nothing,
}

/// The key of the addresses that go through the stack entry (`Gen::probe_stack_entry`).
const STACK: AddressKey = AddressKey::Registers {
    base: Some(RSP),
    index: None,
};

type Translations = [Option<Translation>; TRANSLATION_HOSTS.len()];

/// The data half of a guest access.
#[derive(Clone, Copy)]
enum Transfer {
    /// Into host register `dst`, which may be a pinned guest register, extended to 64 bits.
    Load { dst: u32, extension: Extension },
    /// The low bytes of host register `value`: a pinned one, xzr, or any scratch register but
    /// `ADDRESS` and `SCRATCH_A..C`.
    Store { value: u32 },
    /// None yet: the host address only, for a lowering that makes the access itself
    /// (`Gen::host_address`).
    HostAddress {
        stores: bool,
        /// What the address must be a multiple of.
        alignment: u64,
        /// Where everything else goes, the interpreter fallback of the whole instruction.
        slow: Label,
    },
}

impl Transfer {
    fn stores(&self) -> bool {
        match *self {
            Transfer::Load { .. } => false,
            Transfer::Store { .. } => true,
            Transfer::HostAddress { stores, .. } => stores,
        }
    }
}

/// An access through a translation that turned out to be zero, or whose own probe
/// (`SpanCheck::Aligned`) missed: it probes for its own address, out of line
/// (`Gen::emit_unmerged_accesses`).
struct UnmergedAccess {
    entry: Label,
    resume: Label,
    address: GuestAddress,
    transfer: Transfer,
    size: u8,
    stack: bool,
    insn_index: u32,
    rip: u64,
    /// The register to zero first: this access made the shared probe that missed.
    missed: Option<u32>,
    /// `SlowPath::extra_claimed`.
    extra_claimed: bool,
    /// `SlowPath::flags` and `SlowPath::lanes`.
    flags: Option<PendingFlags>,
    lanes: LaneState,
    /// As in `SlowAccess::Store`, for the store's own slow path.
    code_check: Option<CodeCheck>,
}

/// A probe that goes on to the slot's displaced entry (`TLB_DISPLACED_OFFSET`) when it misses
/// (`Gen::probe_either_page`), or from the stack entry to the slot's (`Gen::probe_stack_entry`),
/// out of line.
struct DisplacedProbe {
    entry: Label,
    /// Right after the inline probe, whose results a hit has: the addend in `SCRATCH_B`.
    hit: Label,
    miss: Label,
    /// The probe's: the slot is that of the address in `start`, the page that of `start + offset`.
    start: u32,
    offset: i64,
    stores: bool,
    alignment: u64,
    stack_entry: bool,
}

/// For `Gen::check_lane_writes`: from `at` on a slot holds a new value of its lane, and how many
/// of the block's slow paths there were.
#[cfg(test)]
struct LaneWrite {
    at: u64,
    slot: usize,
    slow_paths: usize,
}

/// An out-of-line memory access or fallback, emitted after the block body by `emit_slows`.
/// Entered when the inline path cannot go on (a TLB miss, a gate), and jumps back to `resume` when
/// the access succeeded.
struct SlowPath {
    entry: Label,
    resume: Label,
    access: SlowAccess,
    /// The host register the access's address is in, but for `offset`; the thunks want it in
    /// `ADDRESS`.
    address: u32,
    offset: i64,
    /// `Gen::extra_is_claimed` at the access.
    extra_claimed: bool,
    /// Index in the block of the instruction making the access.
    insn_index: u32,
    rip: u64,
    /// The flag record not yet in `Cpu` where the slow path branches off, which it stores first.
    flags: Option<PendingFlags>,
    /// The vector lanes where it branches off, whose unwritten ones it stores too.
    lanes: LaneState,
    /// The slots the code at `resume` expects, which it loads after its call: `lanes`' for a
    /// memory access, for a whole instruction the ones it leaves (`Gen::after_instruction`).
    resume_lanes: LaneState,
    /// For `SlowAccess::Exec`: the code at `resume` still uses the host flags from before the
    /// instruction (`Gen::keep_host_flags`). The thunks of the other kinds always keep them.
    keeps_nzcv: bool,
}

/// An operand of a deferred flag record: a host register (a pinned guest register, or xzr) or a
/// constant; or, only as the source of an inc or dec (which is the CF they leave alone), where
/// that CF is.
#[derive(Clone, Copy, PartialEq, Debug)]
enum FlagOperand {
    Host(u32),
    Imm(u64),
    /// The memory operand, in `MEMORY_OPERAND_SLOT`.
    MemoryOperand,
    /// What a guest register held when it was written, in this frame slot (`Gen::release_host`).
    Saved(u32),
    /// In bit 0 of `Cpu::lazy_src` already; the rest of the record there is stale.
    CarryInPlace,
    /// Still to be worked out from the record in `Cpu`, which is the one before the inc or dec.
    /// Loops that count with `dec` and never read CF (nearly all) replace the record before that.
    CarryOfOldRecord,
    /// Only as the source of a shift's `SzpCfOf` record: the CF and OF to be worked out from the
    /// operand before the shift, in `SHIFT_OPERAND_SLOT`, and the count, or `cl` when `None`.
    /// A `cl` of zero leaves the record in `Cpu` as it is.
    ShiftOut {
        kind: ShiftKind,
        count: Option<u32>,
    },
    /// Only as the source of `imul`'s `SzpCfOf` record: CF and OF are set unless the product
    /// fits. `SHIFT_OPERAND_SLOT` has its high half, or all of a 64-bit one with 32-bit operands.
    ProductOverflow,
    /// Minus the result: the operand of a `neg`.
    NegatedResult,
    /// Only as the source of tzcnt's and lzcnt's `SzpCfOf` record: CF is set when the count is
    /// the operand's width, and OF clear.
    FullCount,
    /// The whole record of a popcnt: ZF from the result, the other flags clear.
    OnlyZeroFlag,
    /// The whole record of a bt: the one in `Cpu` with the CF in `CARRY_SLOT` instead.
    BitTested,
    /// The whole record of a chain of adcx and adox: the flags in `Cpu::eflags` (the record there
    /// is `Eflags`) but for CF, in `CARRY_SLOT`, and OF, in `OVERFLOW_SLOT`.
    SplitCarries,
}

/// An entry of `Gen::shuffle_bytes`' table that is a zero byte: the first of a third source, all
/// zero, whose other bytes would do as well.
const SHUFFLED_ZERO: u8 = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Pairing {
    Zip1,
    Zip2,
    Uzp1,
    Uzp2,
    Trn1,
    Trn2,
}

impl Pairing {
    fn base(self) -> u32 {
        match self {
            Pairing::Zip1 => VEC_ZIP1,
            Pairing::Zip2 => VEC_ZIP2,
            Pairing::Uzp1 => VEC_UZP1,
            Pairing::Uzp2 => VEC_UZP2,
            Pairing::Trn1 => VEC_TRN1,
            Pairing::Trn2 => VEC_TRN2,
        }
    }
}

/// The byte rearrangements one host instruction does (`Copy` none, if in place). Sources are 0
/// and 1, the operands of `Gen::shuffle_bytes`, and 2, zero. Sizes are log2 of the bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Permute {
    Copy(u8),
    /// `ext`: the bytes of `high:low` from `count` on.
    Extract {
        low: u8,
        high: u8,
        count: u8,
    },
    /// `zip`, `uzp`, `trn`: elements of `a` and `b`, one from each in turn or half from each.
    Pair {
        pairing: Pairing,
        size: u8,
        a: u8,
        b: u8,
    },
    Duplicate {
        size: u8,
        from: u8,
        element: u8,
    },
    /// `rev16`, `rev32`, `rev64`: the elements of each container turned around.
    Reverse {
        container: u8,
        size: u8,
        from: u8,
    },
}

impl Permute {
    /// The source and its byte that byte `k` of the result is.
    fn entry(self, k: u8) -> (u8, u8) {
        const BYTES: u8 = XMM_SIZE as u8;
        match self {
            Permute::Copy(from) => (from, k),
            Permute::Extract { low, high, count } => {
                let byte = k + count;
                (if byte < BYTES { low } else { high }, byte % BYTES)
            }
            Permute::Pair {
                pairing,
                size,
                a,
                b,
            } => {
                let element = k >> size;
                let half = BYTES >> size >> 1;
                let (second, from) = match pairing {
                    Pairing::Zip1 => (element % 2, element / 2),
                    Pairing::Zip2 => (element % 2, element / 2 + half),
                    Pairing::Uzp1 => (element / half, 2 * (element % half)),
                    Pairing::Uzp2 => (element / half, 2 * (element % half) + 1),
                    Pairing::Trn1 => (element % 2, element & !1),
                    Pairing::Trn2 => (element % 2, element | 1),
                };
                let within = k & ((1 << size) - 1);
                (if second == 0 { a } else { b }, (from << size) | within)
            }
            Permute::Duplicate {
                size,
                from,
                element,
            } => (from, (element << size) | k & ((1 << size) - 1)),
            Permute::Reverse {
                container,
                size,
                from,
            } => (from, k ^ (((1 << (container - size)) - 1) << size)),
        }
    }

    fn gives(self, k: u8, wanted: u8) -> bool {
        let (source, byte) = self.entry(k);
        if source * XMM_SIZE as u8 >= SHUFFLED_ZERO {
            wanted == SHUFFLED_ZERO
        } else {
            wanted == source * XMM_SIZE as u8 + byte
        }
    }

    /// The one-instruction rearrangement that is `table`, whose zero bytes are `SHUFFLED_ZERO`.
    fn of(table: &[u8; XMM_SIZE as usize]) -> Option<Permute> {
        const PAIRINGS: [Pairing; 6] = [
            Pairing::Zip1,
            Pairing::Zip2,
            Pairing::Uzp1,
            Pairing::Uzp2,
            Pairing::Trn1,
            Pairing::Trn2,
        ];
        const BYTES: u8 = XMM_SIZE as u8;
        let source = |entry: u8| entry / BYTES;
        let matches = |permute: Permute| (0u8..).zip(table).all(|(k, &e)| permute.gives(k, e));
        let first = source(table[0]);
        if matches(Permute::Copy(first)) {
            return Some(Permute::Copy(first));
        }
        // The first and last byte name `ext`'s sources; where one is zero the other has the
        // count.
        let last = source(table[15]);
        let count = if table[0] < SHUFFLED_ZERO {
            table[0] % BYTES
        } else {
            (table[15] % BYTES + 1) % BYTES
        };
        let extract = Permute::Extract {
            low: first,
            high: last,
            count,
        };
        if count != 0 && matches(extract) {
            return Some(extract);
        }
        for size in 0..4 {
            let duplicate = Permute::Duplicate {
                size,
                from: first,
                element: (table[0] % BYTES) >> size,
            };
            if matches(duplicate) {
                return Some(duplicate);
            }
            for container in size + 1..4 {
                let reverse = Permute::Reverse {
                    container,
                    size,
                    from: first,
                };
                if matches(reverse) {
                    return Some(reverse);
                }
            }
            for pairing in PAIRINGS {
                // The second source starts with element 1, or for uzp with the upper half.
                let second = match pairing {
                    Pairing::Uzp1 | Pairing::Uzp2 => 8,
                    _ => 1 << size,
                };
                let pair = Permute::Pair {
                    pairing,
                    size,
                    a: first,
                    b: source(table[second]),
                };
                if matches(pair) {
                    return Some(pair);
                }
            }
        }
        None
    }

    /// A rearrangement and an `ins` that make `table`: the insert's element size, its index in
    /// the result and the table entry of its first byte. Inserts come from sources 0 and 1.
    fn with_insert(table: &[u8; XMM_SIZE as usize]) -> Option<(Permute, u32, u32, u8)> {
        const BYTES: usize = XMM_SIZE as usize;
        // Leave one element out: what it was does not matter to the rest, so try what each
        // rearrangement of the others would put there.
        let whole = |size: usize, start: usize| {
            let from = table[start];
            let bytes = &table[start..start + (1 << size)];
            (from < SHUFFLED_ZERO
                && (from as usize).is_multiple_of(1 << size)
                && (from..).zip(bytes).all(|(entry, &have)| entry == have))
            .then_some(from)
        };
        let mut candidates: Vec<Permute> = Vec::with_capacity(32);
        candidates.extend([Permute::Copy(0), Permute::Copy(1)]);
        const DWORD: usize = 4;
        let dwords = (0..BYTES)
            .step_by(DWORD)
            .all(|start| whole(2, start).is_some());
        if dwords {
            // Only shuffles of dwords are worth a longer search.
            for (a, b) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                candidates.extend([4, 8, 12].map(|count| Permute::Extract {
                    low: a,
                    high: b,
                    count,
                }));
                for size in [2, 3] {
                    candidates.extend(
                        [
                            Pairing::Zip1,
                            Pairing::Zip2,
                            Pairing::Uzp1,
                            Pairing::Uzp2,
                            Pairing::Trn1,
                            Pairing::Trn2,
                        ]
                        .map(|pairing| Permute::Pair {
                            pairing,
                            size,
                            a,
                            b,
                        }),
                    );
                }
            }
            for from in [0, 1] {
                candidates.extend((0..4).map(|element| Permute::Duplicate {
                    size: 2,
                    from,
                    element,
                }));
                candidates.push(Permute::Reverse {
                    container: 3,
                    size: 2,
                    from,
                });
            }
        }
        for permute in candidates {
            let wrong = |k: &usize| !permute.gives(*k as u8, table[*k]);
            let (Some(lowest), Some(highest)) =
                ((0..BYTES).find(wrong), (0..BYTES).rev().find(wrong))
            else {
                continue;
            };
            for size in 0..4 {
                if lowest >> size == highest >> size {
                    let start = lowest >> size << size;
                    if let Some(from) = whole(size, start) {
                        return Some((permute, size as u32, (start >> size) as u32, from));
                    }
                }
            }
        }
        None
    }
}

/// The two-operand bitwise instructions.
#[derive(Clone, Copy, Debug, PartialEq)]
enum BitOp {
    And,
    Or,
    Xor,
    /// `x & !y`.
    AndNot,
    /// `x | !y`.
    OrNot,
}

impl BitOp {
    const ALL: [BitOp; 5] = [
        BitOp::And,
        BitOp::Or,
        BitOp::Xor,
        BitOp::AndNot,
        BitOp::OrNot,
    ];

    fn base(self) -> u32 {
        match self {
            BitOp::And => VEC_AND,
            BitOp::Or => VEC_ORR,
            BitOp::Xor => VEC_EOR,
            BitOp::AndNot => VEC_BIC,
            BitOp::OrNot => VEC_ORN,
        }
    }

    fn table(self, x: u8, y: u8) -> u8 {
        match self {
            BitOp::And => x & y,
            BitOp::Or => x | y,
            BitOp::Xor => x ^ y,
            BitOp::AndNot => x & !y,
            BitOp::OrNot => x | !y,
        }
    }
}

/// `op` of two of a ternary function's operands, which are 0 (A), 1 (B) and 2 (C).
#[derive(Clone, Copy, Debug, PartialEq)]
struct BitStep {
    op: BitOp,
    x: u8,
    y: u8,
}

/// Host instructions for a vpternlog truth table (`Gen::ternary_logic`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum TernaryPlan {
    /// A function of B and C (`Gen::two_input_logic`).
    WithoutFirst(u8),
    One(BitStep),
    /// The bits of `set` where `by` is set, of `clear` elsewhere.
    Select {
        by: u8,
        set: u8,
        clear: u8,
    },
    /// FEAT_SHA3's `eor3`, and `bcax`: `flipped ^ (kept & !cleared)`.
    Xor3,
    XorAndNot {
        flipped: u8,
        kept: u8,
        cleared: u8,
    },
    /// `second` of `first`'s result and `other`, or the other way round.
    Two {
        first: BitStep,
        second: BitOp,
        other: u8,
        other_first: bool,
    },
    /// Two functions of B and C, chosen between by A.
    Split {
        where_set: u8,
        where_clear: u8,
    },
}

impl TernaryPlan {
    fn of(table: u8, sha3: bool) -> TernaryPlan {
        /// The truth tables of A, B and C themselves.
        const OPERANDS: [u8; 3] = [0xf0, 0xcc, 0xaa];
        const ORDERS: [[u8; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        const NIBBLE_BITS: u32 = 4;
        let (where_set, where_clear) = (table >> NIBBLE_BITS, table & 0xf);
        if where_set == where_clear {
            return TernaryPlan::WithoutFirst(where_set);
        }
        let of = |operand: u8| OPERANDS[operand as usize];
        for [x, y, z] in ORDERS {
            for op in BitOp::ALL {
                if op.table(of(x), of(y)) == table {
                    return TernaryPlan::One(BitStep { op, x, y });
                }
            }
            if of(x) & of(y) | !of(x) & of(z) == table {
                return TernaryPlan::Select {
                    by: x,
                    set: y,
                    clear: z,
                };
            }
            if sha3 && of(x) ^ (of(y) & !of(z)) == table {
                return TernaryPlan::XorAndNot {
                    flipped: x,
                    kept: y,
                    cleared: z,
                };
            }
        }
        if sha3 && of(0) ^ of(1) ^ of(2) == table {
            return TernaryPlan::Xor3;
        }
        for [x, y, other] in ORDERS {
            for op in BitOp::ALL {
                let between = op.table(of(x), of(y));
                for second in BitOp::ALL {
                    let first = BitStep { op, x, y };
                    for other_first in [false, true] {
                        let result = if other_first {
                            second.table(of(other), between)
                        } else {
                            second.table(between, of(other))
                        };
                        if result == table {
                            return TernaryPlan::Two {
                                first,
                                second,
                                other,
                                other_first,
                            };
                        }
                    }
                }
            }
        }
        TernaryPlan::Split {
            where_set,
            where_clear,
        }
    }
}

/// Where a deferred record's result (`lazy_dst`) is: in a register, or to be worked out again
/// from the operands of a `cmp` (`Sub`) or `test` (`And`), which keep no result.
#[derive(Clone, Copy, PartialEq, Debug)]
enum PendingResult {
    Host(u32),
    /// In `SAVED_FLAG_RESULT_SLOT`, like `FlagOperand::Saved`.
    Saved,
    Sub(FlagOperand, FlagOperand),
    And(FlagOperand, FlagOperand),
}

/// The lazy flag record of a register-only ALU instruction, kept out of `Cpu` while every value
/// it names still sits in a pinned guest register (or is a constant): most records are replaced
/// by the next ALU instruction before anything reads them, and storing each cost four
/// instructions. `Gen::flush_flags` stores it; see `Gen::pending_flags` for when.
#[derive(Clone, Copy, PartialEq, Debug)]
struct PendingFlags {
    lazy_op: LazyFlagsOp,
    size: u8,
    result: PendingResult,
    source: FlagOperand,
}

impl PendingFlags {
    fn reads(&self, host: u32) -> bool {
        let operand = |operand: FlagOperand| operand == FlagOperand::Host(host);
        let result = match self.result {
            PendingResult::Host(register) => register == host,
            PendingResult::Saved => false,
            PendingResult::Sub(a, b) | PendingResult::And(a, b) => operand(a) || operand(b),
        };
        let count = matches!(self.source, FlagOperand::ShiftOut { count: None, .. })
            && pinned_host(RCX_INDEX) == host;
        result || count || operand(self.source)
    }

    /// A bit for each of the frame's two slots the record needs (`FlagOperand::Saved`).
    fn saved_slots(&self) -> u32 {
        const RESULT: u32 = 1 << 0;
        const SOURCE: u32 = 1 << 1;
        let operand = |operand: FlagOperand| match operand {
            FlagOperand::Saved(SAVED_FLAG_RESULT_SLOT) => RESULT,
            FlagOperand::Saved(_) => SOURCE,
            _ => 0,
        };
        let result = match self.result {
            PendingResult::Host(_) => 0,
            PendingResult::Saved => RESULT,
            PendingResult::Sub(a, b) | PendingResult::And(a, b) => operand(a) | operand(b),
        };
        result | operand(self.source)
    }

    /// The record with what is in `host` in the frame's slots instead, which of them the caller
    /// has to store it in, and nothing if the record has no such form. The result and the second
    /// operand each have their own slot, so what an earlier call put there stays.
    fn without(mut self, host: u32) -> Option<(PendingFlags, [Option<u32>; 2])> {
        if !matches!(
            self.source,
            FlagOperand::Host(_)
                | FlagOperand::Imm(_)
                | FlagOperand::MemoryOperand
                | FlagOperand::Saved(_)
                | FlagOperand::CarryInPlace
                | FlagOperand::CarryOfOldRecord
                | FlagOperand::ShiftOut { count: Some(_), .. }
        ) {
            return None;
        }
        let mut stores = [None; 2];
        let mut release = |operand: &mut FlagOperand, slot: u32| {
            if *operand == FlagOperand::Host(host) {
                *operand = FlagOperand::Saved(slot);
                stores[(slot == SAVED_FLAG_SOURCE_SLOT) as usize] = Some(slot);
            }
        };
        match &mut self.result {
            PendingResult::Host(register) if *register == host => {
                self.result = PendingResult::Saved;
                release(&mut FlagOperand::Host(host), SAVED_FLAG_RESULT_SLOT);
            }
            PendingResult::Host(_) | PendingResult::Saved => {}
            PendingResult::Sub(a, b) | PendingResult::And(a, b) => {
                let same = a == b;
                release(a, SAVED_FLAG_RESULT_SLOT);
                if same {
                    *b = *a;
                } else {
                    release(b, SAVED_FLAG_SOURCE_SLOT);
                }
                self.source = *b;
            }
        }
        release(&mut self.source, SAVED_FLAG_SOURCE_SLOT);
        Some((self, stores))
    }
}

/// The second operand of `Gen::alu_in_place`.
#[derive(Clone, Copy)]
enum InPlaceOperand {
    Register(u32),
    /// Of add, sub or cmp: `add_sub_immediate`.
    AddSub(AddSubImmediate),
    /// Of the logic instructions: a bitmask immediate.
    Bitmask(u64),
}

/// A constant as the 12-bit immediate of an `adds` or `subs`.
#[derive(Clone, Copy)]
struct AddSubImmediate {
    /// The negated constant is encoded, for the opposite instruction. `subs rd, rn, #n` adds
    /// `!n` and one, so for a nonzero n it leaves the same carry and overflow as the `adds` of
    /// `-n` it stands for, and the other way round.
    negated: bool,
    imm12: u32,
    shifted_by_12: bool,
}

/// `constant`, truncated to the width, in the form `adds` and `subs` take, if it has one.
fn add_sub_immediate(constant: u64, is64: bool) -> Option<AddSubImmediate> {
    const LIMIT: u64 = IMM12_LIMIT as u64;
    let negative = if is64 {
        constant.wrapping_neg()
    } else {
        (constant as u32).wrapping_neg() as u64
    };
    [(false, constant), (true, negative)]
        .into_iter()
        .find_map(|(negated, value)| {
            if value < LIMIT {
                Some((negated, value, false))
            } else if value < LIMIT * LIMIT && value.is_multiple_of(LIMIT) {
                Some((negated, value / LIMIT, true))
            } else {
                None
            }
        })
        .map(|(negated, imm12, shifted_by_12)| AddSubImmediate {
            negated,
            imm12: imm12 as u32,
            shifted_by_12,
        })
}

/// The pinned host register of a register destination that is not a high byte.
fn dst_reg_host(dst: Dst) -> Option<u32> {
    match dst {
        Dst::Reg(reg, false) => Some(pinned_host(reg)),
        _ => None,
    }
}

/// The one register `Gen::flush_flags` uses: nothing in block code keeps a value there where a
/// record can be pending, so a flush can go anywhere between two instructions' worth of code. Not
/// x16 or x7, which can hold a translation (`TRANSLATION_HOSTS`): a branch stub flushes too, and
/// jumps back to code that trusts them.
pub(super) const FLUSH_SCRATCH: u32 = 30;

/// A second one for the records that need it, put aside in the frame meanwhile
/// (`Gen::with_second_scratch`). No pending record names it.
const FLUSH_SCRATCH_2: u32 = SCRATCH_C;

/// Where a chain of adcx and adox keeps its two carries (`FlagOperand::SplitCarries`), and a bt
/// its one (`FlagOperand::BitTested`).
const SPLIT_CARRIES: [(u32, u64); 2] = [(CARRY_SLOT, CF), (OVERFLOW_SLOT, OF)];

/// `Gen::bit_test`'s operations; the fourth complements the bit.
const BIT_TEST: u8 = 0;
const BIT_SET: u8 = 1;
const BIT_RESET: u8 = 2;

/// The read-modify-write of a memory operand that `Gen::memory_rmw` makes atomic.
#[derive(Clone, Copy)]
enum RmwOp {
    /// add, or, and, sub or xor (`ALU_*`) with a register or immediate operand
    Alu(u8, Src),
    Inc,
    Dec,
    Xadd,
    Xchg,
    Cmpxchg,
    /// bts, btr or btc (1, 2, 3) with an immediate bit offset (masked to the width)
    BitTest(u8, u32),
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum ShiftKind {
    Shl,
    Shr,
    Sar,
}

#[derive(Clone, Copy, PartialEq)]
enum BitScan {
    Bsf,
    Bsr,
    Tzcnt,
    Lzcnt,
}

/// What a condition code reduces to right after a flag-setting instruction of a given kind.
enum CondMap {
    /// Test this aarch64 condition with `b.cond`.
    Cond(u32),
    /// Equal or unordered after a host compare (`FlagKind::HostCompare`): EQ or VS.
    EqualOrUnordered,
    /// Its negation: NE and VC.
    NotEqual,
    Always,
    Never,
}

/// Whether this host has FEAT_LRCPC (`ldapr`). Builds for Apple's chips assume it (every one
/// has it); a hosted Linux build asks the OS, which caches the answer; a freestanding build
/// (the UEFI app) without the target feature keeps `ldar`, which is correct everywhere.
pub(crate) fn host_has_rcpc() -> bool {
    if cfg!(target_feature = "rcpc") {
        return true;
    }
    #[cfg(all(target_arch = "aarch64", not(freestanding)))]
    {
        std::arch::is_aarch64_feature_detected!("rcpc")
    }
    #[cfg(not(all(target_arch = "aarch64", not(freestanding))))]
    {
        false
    }
}

/// Whether this host has FEAT_LRCPC2 (`ldapur`, `stlur`), as every Apple chip from the M1 on
/// does. Same detection as `host_has_rcpc`.
pub(crate) fn host_has_rcpc2() -> bool {
    if cfg!(target_feature = "rcpc2") {
        return true;
    }
    #[cfg(all(target_arch = "aarch64", not(freestanding)))]
    {
        std::arch::is_aarch64_feature_detected!("rcpc2")
    }
    #[cfg(not(all(target_arch = "aarch64", not(freestanding))))]
    {
        false
    }
}

/// Whether this host has FEAT_AES and FEAT_PMULL (Rust's `aes` covers both), which
/// `Gen::crypto` runs AES-NI and PCLMULQDQ on. Every Apple chip has them, and builds for one
/// assume them; a hosted Linux build asks the OS; a freestanding build without the target
/// feature leaves the instructions to the interpreter.
pub(crate) fn host_has_aes() -> bool {
    if cfg!(target_feature = "aes") {
        return true;
    }
    #[cfg(all(target_arch = "aarch64", not(freestanding)))]
    {
        std::arch::is_aarch64_feature_detected!("aes")
    }
    #[cfg(not(all(target_arch = "aarch64", not(freestanding))))]
    {
        false
    }
}

/// The host has the vector instructions of FEAT_SHA3: `eor3`, `bcax`, `xar`.
pub(crate) fn host_has_sha3() -> bool {
    if cfg!(target_feature = "sha3") {
        return true;
    }
    #[cfg(all(target_arch = "aarch64", not(freestanding)))]
    {
        std::arch::is_aarch64_feature_detected!("sha3")
    }
    #[cfg(not(all(target_arch = "aarch64", not(freestanding))))]
    {
        false
    }
}

/// aeskeygenassist's result bytes as indices into `aese(x, 0)`, which is ShiftRows(SubBytes(x)):
/// SubWord of dword 1, RotWord(SubWord) of dword 1, the same of dword 3. ShiftRows moves the byte
/// at row `r`, column `c` (byte `r + 4c`) to column `c - r`, so the index of source byte `s` is
/// its row plus 4 times that column.
const KEY_ASSIST_INDICES: u128 = {
    const SOURCE_BYTES: [u32; 16] = [4, 5, 6, 7, 5, 6, 7, 4, 12, 13, 14, 15, 13, 14, 15, 12];
    const ROWS: u32 = 4;
    let mut indices = 0u128;
    let mut byte = 0;
    while byte < SOURCE_BYTES.len() {
        let source = SOURCE_BYTES[byte];
        let (row, column) = (source % ROWS, source / ROWS);
        let shifted = row + ROWS * ((column + ROWS - row) % ROWS);
        indices |= (shifted as u128) << (8 * byte);
        byte += 1;
    }
    indices
};

/// FEAT_LSE2 with misaligned load-acquires and store-releases allowed inside a 16-byte granule,
/// which needs SCTLR_EL1.nAA as well: macOS sets it (checked on M-series: a misaligned `ldapr`,
/// `ldar` and `stlr` work, one crossing a granule raises SIGBUS). Linux is not assumed to.
pub(crate) fn host_has_lse2() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        std::arch::is_aarch64_feature_detected!("lse2")
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        false
    }
}

/// Whether this host counts bits in general registers (FEAT_CSSC: `cnt`, `ctz`). The standard
/// library does not offer the test on a stable compiler.
pub(crate) fn host_has_cssc() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        const UNKNOWN: u8 = 0;
        const ABSENT: u8 = 1;
        const PRESENT: u8 = 2;
        static KNOWN: AtomicU8 = AtomicU8::new(UNKNOWN);
        match KNOWN.load(Ordering::Relaxed) {
            UNKNOWN => {}
            known => return known == PRESENT,
        }
        let mut value: libc::c_int = 0;
        let mut length = size_of::<libc::c_int>();
        // SAFETY: a NUL-terminated name, and a buffer with its length.
        let status = unsafe {
            libc::sysctlbyname(
                c"hw.optional.arm.FEAT_CSSC".as_ptr(),
                (&raw mut value).cast(),
                &mut length,
                core::ptr::null_mut(),
                0,
            )
        };
        let present = status == 0 && value != 0;
        KNOWN.store(if present { PRESENT } else { ABSENT }, Ordering::Relaxed);
        present
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "macos")))]
    {
        false
    }
}

/// Whether this host has the FEAT_LSE atomics (`ldaddal`, `swpal`, `casal`, ...), as every Apple
/// chip and every Armv8.1 core does. Same detection as `host_has_rcpc`.
pub(crate) fn host_has_lse() -> bool {
    if cfg!(target_feature = "lse") {
        return true;
    }
    #[cfg(all(target_arch = "aarch64", not(freestanding)))]
    {
        std::arch::is_aarch64_feature_detected!("lse")
    }
    #[cfg(not(all(target_arch = "aarch64", not(freestanding))))]
    {
        false
    }
}

/// Whether this host has FEAT_CRC32 (`crc32c*`), as every Apple chip and every Armv8.1 core
/// does. Same detection as `host_has_rcpc`.
pub(crate) fn host_has_crc32() -> bool {
    if cfg!(target_feature = "crc") {
        return true;
    }
    #[cfg(all(target_arch = "aarch64", not(freestanding)))]
    {
        std::arch::is_aarch64_feature_detected!("crc")
    }
    #[cfg(not(all(target_arch = "aarch64", not(freestanding))))]
    {
        false
    }
}

/// Maps an x86 condition code (low nibble of the Jcc opcode: O, NO, B, AE, E, NE, BE, A, S, NS,
/// P, NP, L, GE, LE, G) to a test of the host NZCV flags, valid when they were set by the
/// aarch64 instruction that corresponds to `kind`. `None` means the host flags cannot express it
/// and the caller must evaluate it from the lazy flags with `helper_cond`.
///
/// - Sub: aarch64 `subs` carry is the inverse of x86 borrow, so B/AE use CC/CS and BE/A use
///   LS/HI. N, Z and V mean the same as SF, ZF, OF.
/// - SignExtendedSub: as Sub, without the conditions that read OF or SF alone.
/// - Add: carry has the same sense as x86 CF, so B/AE use CS/CC. BE/A (CF | ZF) have no single
///   aarch64 condition.
/// - Logic: x86 clears CF and OF and aarch64 `ands` clears C and V, so O/B are constantly false
///   and NO/AE true, BE reduces to ZF (EQ) and A to NE; L/GE/LE/G compare N against V = 0 as is.
/// - FloatCompare: B/AE/E/NE/BE/A as for Sub; SF, OF and PF are clear.
/// - P/NP (parity) are never available after the others: aarch64 has no parity flag.
fn cond_map(kind: FlagKind, condition: u8) -> Option<CondMap> {
    use CondMap::*;
    let c = |cond| Some(Cond(cond));
    let index = condition as usize & 15;
    match kind {
        FlagKind::Result => match index {
            4 => c(EQ),
            5 => c(NE),
            8 => c(MI),
            9 => c(PL),
            _ => None,
        },
        FlagKind::NarrowSub => match index {
            2..=7 => cond_map(FlagKind::Sub, condition),
            _ => None,
        },
        FlagKind::NarrowLogic => match index {
            0..=7 => cond_map(FlagKind::Logic, condition),
            _ => None,
        },
        FlagKind::Product => match index {
            0 | 2 => c(NE),
            1 | 3 => c(EQ),
            _ => None,
        },
        FlagKind::Carry => match index {
            2 => c(CS),
            3 => c(CC),
            _ => None,
        },
        FlagKind::Sub | FlagKind::Sbb => [
            c(VS),
            c(VC),
            c(CC),
            c(CS),
            c(EQ),
            c(NE),
            c(LS),
            c(HI),
            c(MI),
            c(PL),
            None,
            None,
            c(LT),
            c(GE),
            c(LE),
            c(GT),
        ][index]
            .take(),
        FlagKind::SignExtendedSub => match index {
            0 | 1 | 8 | 9 => None,
            _ => cond_map(FlagKind::Sub, condition),
        },
        FlagKind::Add | FlagKind::Adc => [
            c(VS),
            c(VC),
            c(CS),
            c(CC),
            c(EQ),
            c(NE),
            None,
            None,
            c(MI),
            c(PL),
            None,
            None,
            c(LT),
            c(GE),
            c(LE),
            c(GT),
        ][index]
            .take(),
        // inc/dec: carry is preserved, so conditions on CF and the parity flag are out.
        FlagKind::Inc | FlagKind::Dec => [
            c(VS),
            c(VC),
            None,
            None,
            c(EQ),
            c(NE),
            None,
            None,
            c(MI),
            c(PL),
            None,
            None,
            c(LT),
            c(GE),
            c(LE),
            c(GT),
        ][index]
            .take(),
        FlagKind::FloatCompare => [
            Some(Never),
            Some(Always),
            c(CC),
            c(CS),
            c(EQ),
            c(NE),
            c(LS),
            c(HI),
            Some(Never),
            Some(Always),
            Some(Never),
            Some(Always),
            Some(Never),
            Some(Always),
            c(EQ),
            c(NE),
        ][index]
            .take(),
        // `fcmp`: less is N, equal Z and C, greater C, unordered C and V. x86's CF is less or
        // unordered, ZF equal or unordered, PF unordered, and SF and OF are clear.
        FlagKind::HostCompare => [
            Some(Never),
            Some(Always),
            c(LT),
            c(GE),
            Some(EqualOrUnordered),
            Some(NotEqual),
            c(LE),
            c(GT),
            Some(Never),
            Some(Always),
            c(VS),
            c(VC),
            Some(Never),
            Some(Always),
            Some(EqualOrUnordered),
            Some(NotEqual),
        ][index]
            .take(),
        FlagKind::Logic => [
            Some(Never),
            Some(Always),
            Some(Never),
            Some(Always),
            c(EQ),
            c(NE),
            c(EQ),
            c(NE),
            c(MI),
            c(PL),
            None,
            None,
            c(LT),
            c(GE),
            c(LE),
            c(GT),
        ][index]
            .take(),
    }
}

/// A register access of a stack run that waits to be paired with the next one (`Gen::stack_run`).
#[derive(Clone, Copy, PartialEq)]
enum HeldAccess {
    /// Host register `value` goes to the slot at `slot`.
    Store { value: u32, slot: i64 },
    /// Guest register `register` comes from the slot at `slot`.
    Load { register: u8, slot: i64 },
}

/// The fast path of a stack run past its probe, while it is being emitted.
struct StackCursor {
    /// Host address of offset `low`; offsets are from the address the run started at.
    host: StackHost,
    low: i64,
    /// Offset of the guest's stack pointer after the steps emitted so far, and the one the rsp
    /// register is up to date with.
    offset: i64,
    applied: i64,
    held: Option<HeldAccess>,
}

/// How a stack run's accesses reach host memory.
#[derive(Clone, Copy)]
enum StackHost {
    /// A register with the host address of the lowest slot.
    Base(u32),
    /// The run's only slot, at the sum of its guest address and the TLB entry's addend.
    Sum(u32, u32),
}

/// A stack run lowered again instruction by instruction, for when its probe missed
/// (`Gen::stack_run`), with the generator's state at the run's start.
struct StackFallback {
    entry: Label,
    resume: Label,
    index: usize,
    /// How many the run has.
    instructions: usize,
    pending_flags: Option<PendingFlags>,
    live: Option<LiveFlags>,
    prepaid_insns: u32,
    lanes: LaneState,
    /// `Gen::float_armed`, which no instruction of a run changes.
    float_armed: bool,
    /// The deferred record where the fast path joins.
    pending_at_resume: Option<PendingFlags>,
    live_at_resume: Option<LiveFlags>,
    /// The host registers that hold a translation there, one bit each.
    translations_at_resume: u64,
}

/// The register embedded in the low three opcode bits (push/pop/mov r, imm), extended by REX.B.
fn opcode_register(insn: &Insn) -> u8 {
    (insn.op as u8 & OPCODE_REG_MASK) | ((insn.rex & REX_B) << REX_B_REG_SHIFT)
}

/// Absolute addresses the generated code reaches with a direct `bl`/`b`: stubs and thunks that
/// `arch_a64::prologue` places at the start of the code buffer, within the +-128 MiB of any
/// block (`CODE_SIZE`).
#[derive(Clone)]
pub(crate) struct Addrs {
    /// Stubs that call `helper_exec_pair` and `helper_cond`, storing and reloading the pinned
    /// guest registers around the call (`arch_a64::helper_stub`).
    pub exec: Stub,
    pub cond: Stub,
    /// Puts the guest's floating-point mode in the host's registers (`arch_a64::arm_float_stub`).
    pub arm_float: Stub,
    /// The same for `helper_set_rotate_flags(cpu, packed CF/OF)`.
    pub rotate_flags: Stub,
    /// The same for `helper_whole_vector(cpu, packed, source low, source high)`.
    pub whole_vector: Stub,
    /// The CF of the flag record in `Cpu` into `STUB_SCRATCH_SLOT`; keeps every register
    /// (`arch_a64::record_carry_stub`), so it is called with `Asm::bl_leaf`.
    pub record_carry: Stub,
    /// Makes the record in `Cpu` one of kind `Eflags` (`arch_a64::record_eflags_stub`); called
    /// with `Asm::bl_leaf` too.
    pub record_eflags: Stub,
    /// The same for `helper_rdtsc(cpu)` and `helper_pause(cpu)`.
    pub rdtsc: Stub,
    pub pause: Stub,
    /// The same for `helper_sti(cpu, ends_block)`.
    pub sti: Stub,
    pub exit_ok: u64,
    pub exit_fail: u64,
    /// The block-to-block transfer stub (see `arch_a64::chain_stub`), or 0 when chaining is off
    /// and every block returns to the run loop.
    pub chain: u64,
    /// The mapping check in front of a cross-page link slot (`arch_a64::cross_page_check`).
    pub cross_page_check: u64,
    /// Memory-access thunks, indexed by `size_index` (1, 2, 4, 8 bytes), for the slow path of
    /// the inline TLB probe: zero-extending loads and stores.
    /// Sign-extending loads exist for 1, 2 and 4 bytes. The stack variants (push/pop/call/ret),
    /// indexed by `stack_slot_index`, raise #SS where the others raise #GP.
    pub load: [Stub; 4],
    pub load_signed: [Stub; 3],
    pub load_stack: [Stub; 2],
    pub store: [Stub; 4],
    pub store_stack: [Stub; 2],
    /// `arch_a64::displaced_probe` for a load's probe and a store's, by the logarithm of the
    /// alignment it checks.
    pub displaced_probe: [[Stub; PROBE_ALIGNMENTS]; 2],
    /// `arch_a64::stack_refill`, likewise.
    pub stack_refill: [[Stub; PROBE_ALIGNMENTS]; 2],
    /// The code is for the direct tier: it runs in the VM, where guest addresses are themselves
    /// (`emit/direct.rs`).
    pub direct: bool,
}

/// How many alignments a probe can ask for: powers of two up to a zmm register's size.
const PROBE_ALIGNMENTS: usize = (VECTOR_LANES * XMM_SIZE).trailing_zeros() as usize + 1;

/// Index of an operand size of 1, 2, 4 or 8 bytes in the `Addrs` thunk tables.
fn size_index(size: u8) -> usize {
    size.trailing_zeros() as usize
}

/// The stack slots generated code uses: 32-bit code's and 64-bit code's. A 66 prefix's 2-byte
/// slots stay in the interpreter.
pub(crate) const STACK_SLOT_SIZES: [u8; 2] = [4, 8];

/// Index of a stack slot size in the `Addrs` stack thunk tables, which follow `STACK_SLOT_SIZES`.
pub(crate) fn stack_slot_index(size: u8) -> usize {
    size_index(size) - size_index(STACK_SLOT_SIZES[0])
}

/// The taken side of a conditional branch before the last instruction, emitted out of line by
/// `emit_slows`, with the generator's state at the branch.
struct SideExit {
    label: Label,
    target: u64,
    next_rip: u64,
    retired: u32,
    prepaid: u32,
    flags: Option<PendingFlags>,
    lanes: LaneState,
    /// For a branch back to the block's start with vector lanes in slots (`Gen::vector_loop`):
    /// what the generator knows there.
    loop_state: Option<JoinState>,
}

/// A branch into the region, for `emit_slows` to finish (`Gen::internal_branch`).
struct InternalBranch {
    label: Label,
    /// The branch's instruction and its target's, by index.
    index: usize,
    target: usize,
    /// `Gen::prepaid_insns` at the branch.
    prepaid_insns: u32,
    state: JoinState,
}

/// What the generator knows at a join that it may keep when every way in knows the same
/// (`Gen::enter_join`).
#[derive(Clone, Copy, Default)]
struct JoinState {
    live: Option<LiveFlags>,
    pending_flags: Option<PendingFlags>,
    sse_gated: bool,
    mmx_gated: bool,
    evex_gated: bool,
    vex_gated: bool,
    float_armed: bool,
    vector_cache: VectorCache,
    translations: Translations,
    checked_bases: CheckedBases,
}

impl JoinState {
    /// Whether code generated from this state is right to enter in the state `other`, once
    /// `Gen::match_lanes` made the slots the same. Every field is named, so that one added later
    /// is decided on here too.
    fn fits(&self, other: &JoinState) -> bool {
        let &JoinState {
            // `Gen::vector_loop` starts without these.
            live: _,
            translations: _,
            checked_bases: _,
            pending_flags,
            sse_gated,
            mmx_gated,
            evex_gated,
            vex_gated,
            float_armed,
            vector_cache: cache,
        } = self;
        let others = &other.vector_cache;
        pending_flags == other.pending_flags
            && sse_gated <= other.sse_gated
            && mmx_gated <= other.mmx_gated
            && evex_gated <= other.evex_gated
            && vex_gated <= other.vex_gated
            && float_armed <= other.float_armed
            && cache.mxcsr_control_checked <= others.mxcsr_control_checked
            && cache.lanes.zero & !others.lanes.zero == 0
            && (cache.facts.iter().zip(&others.facts))
                .all(|(&facts, &has)| facts.meet(has) == facts)
    }

    fn meet(self, other: JoinState) -> JoinState {
        let mut translations = self.translations;
        for (held, other) in translations.iter_mut().zip(other.translations) {
            *held = held.zip(other).and_then(|(held, other)| {
                let met = Translation {
                    alignment: held.alignment.min(other.alignment),
                    expected_uses: held.expected_uses,
                    ..other
                };
                (Translation {
                    alignment: met.alignment,
                    ..held
                } == met)
                    .then_some(met)
            });
        }
        JoinState {
            translations,
            checked_bases: direct::meet_checked_bases(self.checked_bases, other.checked_bases),
            live: self.live.filter(|_| self.live == other.live),
            vector_cache: self.vector_cache.meet(other.vector_cache),
            pending_flags: self
                .pending_flags
                .filter(|_| self.pending_flags == other.pending_flags),
            sse_gated: self.sse_gated && other.sse_gated,
            mmx_gated: self.mmx_gated && other.mmx_gated,
            evex_gated: self.evex_gated && other.evex_gated,
            vex_gated: self.vex_gated && other.vex_gated,
            float_armed: self.float_armed && other.float_armed,
        }
    }
}

/// The lists a block is generated in, kept by a `Jit` handle from one block to the next: a block
/// fills about twenty, and allocating and freeing them was a fifth of the time translation took.
/// They are empty between blocks, so a block's code does not depend on the ones before it.
#[derive(Default)]
pub(crate) struct Scratch {
    asm: Asm,
    /// `CompiledBlock::code`.
    pub code: Vec<u8>,
    plan: RegionPlan,
    slow_paths: Vec<SlowPath>,
    slow_path_assumptions: Vec<Assumptions>,
    float_checks: Vec<FloatCheck>,
    unmerged_accesses: Vec<UnmergedAccess>,
    displaced_probes: Vec<DisplacedProbe>,
    unmerged_assumptions: Vec<Assumptions>,
    rips: Vec<u64>,
    smc_exits: Vec<(Label, u32, u64, Option<PendingFlags>, LaneState)>,
    side_exits: Vec<SideExit>,
    stack_fallbacks: Vec<StackFallback>,
    joins: Vec<Option<(Label, u32, bool, LaneState)>>,
    loop_misses: Vec<(Label, Option<PendingFlags>, LaneState)>,
    internal_branches: Vec<InternalBranch>,
    links: Vec<LinkSite>,
    cross_page_words: Vec<(usize, Label)>,
    return_landings: Vec<(Label, u64)>,
    flag_record_needed: Vec<bool>,
    float_gates: Vec<(Label, Label)>,
    fault_ranges: Vec<FaultRange>,
    unaligned_accesses: Vec<UnalignedAccess>,
    split_spans: Vec<SplitSpan>,
}

impl Scratch {
    /// Takes back the lists of a block that is installed.
    pub fn reclaim(&mut self, block: CompiledBlock) {
        self.code = emptied(block.code);
        self.links = emptied(block.links);
        self.asm.relocs = emptied(block.relocs);
    }
}

pub(crate) struct Gen<'a> {
    #[cfg(jit_profile)]
    pub profile: BlockProfile,
    pub asm: Asm,
    addrs: &'a Addrs,
    insns: &'a [Insn],
    slow_paths: Vec<SlowPath>,
    /// The host has `eor3` and `bcax` (`host_has_sha3`).
    sha3: bool,
    /// For each slow path, what it has to check before it resumes.
    slow_path_assumptions: Vec<Assumptions>,
    /// What the instruction being lowered checked on its fast path and later code relies on.
    assumptions: Assumptions,
    float_checks: Vec<FloatCheck>,
    vector_cache: VectorCache,
    /// What each of `TRANSLATION_HOSTS` holds on every path to the code emitted next. Go through
    /// `sync_translations` before relying on it.
    translations: Translations,
    /// `asm.calls` when `sync_translations` last looked.
    translations_calls: u32,
    /// What the current guest instruction wrote before `sync_translations` last cleared
    /// `asm.written`.
    written_this_instruction: u64,
    /// Bits of the registers of `TRANSLATION_HOSTS` this block ever used, which its slow paths
    /// must zero.
    translation_hosts_used: u64,
    unmerged_accesses: Vec<UnmergedAccess>,
    displaced_probes: Vec<DisplacedProbe>,
    #[cfg(test)]
    lane_writes: Vec<LaneWrite>,
    /// `slow_path_assumptions` for `unmerged_accesses`.
    unmerged_assumptions: Vec<Assumptions>,
    /// The page offset of each instruction, for `probe_groups::plan`; set by `compile`.
    rips: Vec<u64>,
    /// Out-of-line exits taken after a store set `block_exit_requested`: (label, index of the
    /// storing instruction, rip after it, the deferred flag record and the vector lanes there).
    smc_exits: Vec<(Label, u32, u64, Option<PendingFlags>, LaneState)>,
    side_exits: Vec<SideExit>,
    stack_fallbacks: Vec<StackFallback>,
    /// The block's internal branches and joins (`blocks::RegionPlan`), set by `compile`.
    plan: RegionPlan,
    /// The label of each join, the `prepaid_insns` it starts with, whether its ways in need not
    /// store a deferred flag record (they agree on it, or the flags are dead there), and the
    /// vector lanes it expects, once `compile` reached it.
    ///
    /// Twice the block's instructions: the second half, and in `InternalBranch` the indices from
    /// `first_join` on, are the second copy's (`vector_loop`).
    joins: Vec<Option<(Label, u32, bool, LaneState)>>,
    first_join: usize,
    /// The start of the second copy of the body and the state it was generated from.
    later_rounds: Option<(Label, JoinState)>,
    /// Where a branch back to the start found it had to leave (`loop_checks`), and the deferred
    /// flag record and the lanes there.
    loop_misses: Vec<(Label, Option<PendingFlags>, LaneState)>,
    /// The instruction being lowered is a conditional branch that ends the block, but its taken
    /// side goes out of line like that of one before the end, because it is a vector loop's.
    ends_vector_loop: bool,
    /// Internal branches, emitted out of line by `emit_slows` (`Gen::internal_branch`).
    internal_branches: Vec<InternalBranch>,
    live: Option<LiveFlags>,
    /// The guest's current flag record when it is not in `Cpu` yet (`PendingFlags`). Only an
    /// instruction `keeps_pending_flags` accepts runs with one; every other is preceded by a
    /// flush. The values it names stay put until then: a write to one of those registers
    /// (`store_gpr`, `write_reg`) flushes first, and so do `call` (any helper or stub may read
    /// `Cpu`) and everything that reads the record from `Cpu`. Out-of-line paths (slow paths,
    /// side and SMC exits) carry the record as it was where they branch off and store it first;
    /// block exits are flushed before.
    pending_flags: Option<PendingFlags>,
    /// Set by `alu` for `store_lazy_op`: the instruction's record can be deferred, naming these.
    defer_flag_record: Option<(PendingResult, FlagOperand)>,
    /// An inline SSE instruction of this block already checks CR0.EM/TS and CR4.OSFXSR. Anything
    /// that changes them (mov to cr, clts, lmsw, vmrun...) ends a block, so one check at the first
    /// such instruction covers the rest.
    sse_gated: bool,
    /// The `sha256rnds2` ahead whose result the lane at `SHA256_NEXT_ROUNDS_OFFSET` holds.
    next_sha256_rounds: Option<usize>,
    /// The block already checked `VectorGate::Mmx`, alone or in the SSE gate.
    mmx_gated: bool,
    /// The block already checked the AVX-512 state gate (CR4.OSXSAVE, XCR0, CR0.TS).
    evex_gated: bool,
    /// The block already checked the AVX state gate (`VectorGate::Avx`), or the AVX-512 one,
    /// which implies it. Not implied by `sse_gated`: the SSE gate checks other bits.
    vex_gated: bool,
    /// Instructions of this block already added to `Cpu::icount` ahead of an interpreter helper
    /// (the block index of the last one). Exact at translation time because a block is
    /// straight-line code: every instruction before a reachable one has executed.
    prepaid_insns: u32,
    /// Number of instructions lowered inline (not via `helper_exec`), for `Jit::inlined` statistics.
    pub inlined: u32,
    /// Offset of the block's first instruction in its page. Every `rip` in this file is such an
    /// offset from the page start (`PAGE_BASE` holds the start), compared and combined with
    /// wrapping arithmetic.
    entry_rip: u64,
    /// Byte offset of the body entry; the bytes before it are the link entry's checks (none
    /// without chaining).
    pub body_offset: u32,
    /// Label of the link entry's out-of-line exit, bound by `emit_slows`.
    link_entry_miss: Option<Label>,
    /// Patchable slots of exits to fixed addresses in the block's own page, and of cross-page
    /// ones `resolve` found a page for.
    pub links: Vec<LinkSite>,
    /// Where the targets of cross-page exits are mapped as the block is translated (none in
    /// tests that compile without a CPU).
    pub resolve: ResolveTarget<'a>,
    /// Cross-page links (index into `links`) and the literal holding their expected host page,
    /// whose offset is known once the literal pool is placed (`emit_slows`).
    cross_page_words: Vec<(usize, Label)>,
    /// The landings of the near calls this block wrote to the return ring, and the return
    /// address each continues at (`return_landing`).
    return_landings: Vec<(Label, u64)>,
    /// Per instruction: must the lazy flags it sets be recorded (`helpers::flag_record_needed`).
    flag_record_needed: Vec<bool>,
    /// The instruction being lowered has a dead flag record, which `store_lazy_op` leaves out.
    skip_flag_record: bool,
    /// Lowering a stack run or its fallback, which `release_host` has to treat alike.
    in_stack_run: bool,
    /// The instruction being lowered must not call out with a record pending (`call`).
    no_record_store: bool,
    /// Flag records left out, for `JitStats`.
    pub flag_records_skipped: u32,
    /// Guest loads are acquires and stores are releases, and only naturally aligned accesses (or,
    /// with `lse2`, ones inside a 16-byte granule) stay inline, the rest fault: x86 is TSO, and plain aarch64 loads and stores are not, which breaks a guest spin
    /// lock (a plain store releases it) once another vCPU runs on another host core.
    pub ordered_memory: bool,
    /// Ordered loads are `ldapr` instead of `ldar` (`host_has_rcpc`).
    pub rcpc: bool,
    /// Ordered accesses take an offset (`host_has_rcpc2`).
    pub rcpc2: bool,
    /// Bits are counted in general registers (`host_has_cssc`).
    pub cssc: bool,
    /// Misaligned ordered accesses within a 16-byte granule stay inline (`host_has_lse2`).
    pub lse2: bool,
    /// Ordered read-modify-writes are single LSE atomics instead of exclusive load/store loops
    /// (`host_has_lse`, `Gen::memory_rmw`).
    pub lse: bool,
    /// Float instructions run on the host's own, with FEAT_AFP (`emit/host_float.rs`).
    pub host_float: bool,
    /// The host's floating point is armed here, whichever way the block came
    /// (`arch_a64::arm_float_stub`).
    float_armed: bool,
    /// Out-of-line halves of `Gen::arm_float`: entry and resume.
    float_gates: Vec<(Label, Label)>,
    /// In a direct block (`emit/direct.rs`), where guest accesses may fault, in the order of the
    /// code; and the start and slow path of the range being emitted.
    fault_ranges: Vec<FaultRange>,
    open_fault_range: Option<(usize, Label)>,
    unaligned_accesses: Vec<UnalignedAccess>,
    split_spans: Vec<SplitSpan>,
    /// The guest registers that were found to hold an address below the upper half, on every path
    /// to the code emitted next. Go through `sync_translations` before relying on it.
    checked_bases: CheckedBases,
    /// The instruction being lowered has made a guest access.
    accessed: bool,
    /// The host has LSE atomics, whether or not the guest's accesses are ordered (`lse`).
    pub atomics: bool,
    /// The block is 32-bit code (`JitMode::Flat32`): EIP, ESP and 32-bit effective addresses
    /// wrap at 4 GiB, and the stack moves 4 bytes at a time (`docs/plans/42-legacy-jit.md`).
    legacy32: bool,
    /// The block runs only while a shadow stack is in use, and otherwise only while none is:
    /// `Cpu::code_tag` has it, which is part of the block's key.
    pub shadow_stack: bool,
    /// The instruction `try_inline` is lowering (index, offset in the page): what an FS or GS
    /// operand's segment check falls back to (`legacy_segment`).
    current: (u32, u64),
    /// Where the interpreter fallback of a failed segment check comes back: `compile` binds it
    /// after the instruction's inline code.
    segment_resume: Option<Label>,
}

/// The widths of the fraction and exponent fields of a single or a double.
fn float_layout(double: bool) -> (u32, u32) {
    if double {
        (f64::MANTISSA_DIGITS - 1, 11)
    } else {
        (f32::MANTISSA_DIGITS - 1, 8)
    }
}

/// The exponent field of a single or a double, in place.
fn exponent_mask(double: bool) -> u64 {
    let (fraction_bits, exponent_bits) = float_layout(double);
    ((1 << exponent_bits) - 1) << fraction_bits
}

/// The host vector register the scalar float forms compute in, clear of the operands.
const SCALAR_RESULT: u32 = 4;

impl<'a> Gen<'a> {
    #[cfg(test)]
    pub fn new(base: u64, addrs: &'a Addrs, insns: &'a [Insn]) -> Self {
        Gen::reusing(base, addrs, insns, Scratch::default())
    }

    /// Gives the lists back for the next block.
    pub fn into_scratch(self) -> Scratch {
        Scratch {
            code: Vec::new(),
            asm: self.asm.restart(0),
            plan: self.plan,
            slow_paths: emptied(self.slow_paths),
            slow_path_assumptions: emptied(self.slow_path_assumptions),
            float_checks: emptied(self.float_checks),
            unmerged_accesses: emptied(self.unmerged_accesses),
            displaced_probes: emptied(self.displaced_probes),
            unmerged_assumptions: emptied(self.unmerged_assumptions),
            rips: emptied(self.rips),
            smc_exits: emptied(self.smc_exits),
            side_exits: emptied(self.side_exits),
            stack_fallbacks: emptied(self.stack_fallbacks),
            joins: emptied(self.joins),
            loop_misses: emptied(self.loop_misses),
            internal_branches: emptied(self.internal_branches),
            links: emptied(self.links),
            cross_page_words: emptied(self.cross_page_words),
            return_landings: emptied(self.return_landings),
            flag_record_needed: emptied(self.flag_record_needed),
            float_gates: emptied(self.float_gates),
            fault_ranges: emptied(self.fault_ranges),
            unaligned_accesses: emptied(self.unaligned_accesses),
            split_spans: emptied(self.split_spans),
        }
    }

    pub fn reusing(base: u64, addrs: &'a Addrs, insns: &'a [Insn], scratch: Scratch) -> Self {
        let mut asm = scratch.asm.restart(base);
        asm.reserve(PINNED_HOST_MASK);
        asm.reserve_slots(
            CPU,
            GPR_OFFSET..GPR_OFFSET + GPR_SIZE * PINNED_HOSTS.len() as u32,
        );
        Gen {
            #[cfg(jit_profile)]
            profile: BlockProfile::new(&[], &[], 0),
            asm,
            addrs,
            insns,
            slow_paths: scratch.slow_paths,
            sha3: host_has_sha3(),
            slow_path_assumptions: scratch.slow_path_assumptions,
            assumptions: Assumptions::default(),
            float_checks: scratch.float_checks,
            vector_cache: VectorCache::default(),
            translations: Default::default(),
            translations_calls: 0,
            written_this_instruction: 0,
            translation_hosts_used: 0,
            unmerged_accesses: scratch.unmerged_accesses,
            displaced_probes: scratch.displaced_probes,
            #[cfg(test)]
            lane_writes: Vec::new(),
            unmerged_assumptions: scratch.unmerged_assumptions,
            rips: scratch.rips,
            smc_exits: scratch.smc_exits,
            stack_fallbacks: scratch.stack_fallbacks,
            side_exits: scratch.side_exits,
            plan: scratch.plan,
            joins: scratch.joins,
            first_join: 0,
            later_rounds: None,
            loop_misses: scratch.loop_misses,
            ends_vector_loop: false,
            internal_branches: scratch.internal_branches,
            pending_flags: None,
            defer_flag_record: None,
            live: None,
            sse_gated: false,
            next_sha256_rounds: None,
            mmx_gated: false,
            evex_gated: false,
            vex_gated: false,
            prepaid_insns: 0,
            inlined: 0,
            entry_rip: 0,
            body_offset: 0,
            link_entry_miss: None,
            links: scratch.links,
            resolve: &|_| None,
            cross_page_words: scratch.cross_page_words,
            return_landings: scratch.return_landings,
            flag_record_needed: flag_record_needed(insns, scratch.flag_record_needed),
            skip_flag_record: false,
            in_stack_run: false,
            no_record_store: false,
            flag_records_skipped: 0,
            ordered_memory: false,
            rcpc: false,
            rcpc2: false,
            cssc: false,
            lse2: false,
            lse: false,
            host_float: false,
            float_armed: false,
            float_gates: scratch.float_gates,
            fault_ranges: scratch.fault_ranges,
            open_fault_range: None,
            unaligned_accesses: scratch.unaligned_accesses,
            split_spans: scratch.split_spans,
            checked_bases: Default::default(),
            accessed: false,
            atomics: false,
            legacy32: insns
                .first()
                .is_some_and(|insn| insn.mode != CodeMode::Long64),
            shadow_stack: false,
            current: (0, 0),
            segment_resume: None,
        }
    }

    /// Counts the executions of the code emitted from here to `profile_end`. Uses x30, and x16
    /// behind the back of `translations`, which it may hold one of: it is put back. Leaves NZCV
    /// alone.
    #[cfg(jit_profile)]
    fn profile_begin(&mut self, insn: Option<usize>, tail: &'static str) {
        const COUNTER_ADDRESS: u32 = CALL_TARGET;
        const COUNTER: u32 = FLUSH_SCRATCH;
        self.profile_end();
        if self.direct() {
            // The counters are not mapped in the VM.
            return;
        }
        let Some((counter, address)) = self.profile.claim_counter() else {
            return;
        };
        let written = self.asm.written;
        self.asm.str(COUNTER_ADDRESS, SP, STUB_SCRATCH_SLOT);
        self.asm.mov_imm(COUNTER_ADDRESS, address);
        self.asm.ldr(COUNTER, COUNTER_ADDRESS, 0);
        self.asm.add_imm(COUNTER, COUNTER, 1, true);
        self.asm.str(COUNTER, COUNTER_ADDRESS, 0);
        self.asm.ldr(COUNTER_ADDRESS, SP, STUB_SCRATCH_SLOT);
        self.asm.written = written;
        self.profile.begin(insn, tail, counter, self.asm.code.len());
    }

    #[cfg(jit_profile)]
    fn profile_end(&mut self) {
        self.profile.end(self.asm.code.len());
    }

    fn load_gpr(&mut self, rd: u32, reg: u8) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Registers);
        let host = pinned_host(reg);
        if rd != host {
            self.asm.mov(rd, host);
        }
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    fn store_gpr(&mut self, reg: u8, rs: u32) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Registers);
        let host = pinned_host(reg);
        self.release_host(host);
        self.asm.write_pinned(|asm| asm.mov(host, rs));
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// The host register of guest register `reg`, to be written inside `Asm::write_pinned`. A
    /// deferred flag record that names it is stored now, so call this before any slow path is
    /// registered (`SlowPath::flags`), and keep the first write behind everything that can fault
    /// or that still reads the old value.
    fn gpr_target(&mut self, reg: u8) -> u32 {
        let host = pinned_host(reg);
        self.release_host(host);
        host
    }

    /// Computes guest register `reg` in place: `emit` gets the register to leave the full 64-bit
    /// value in, which may also be one of its sources (`pinned_host`). A W-form instruction
    /// already clears the upper half, as a 32-bit x86 one does.
    fn define_gpr(&mut self, reg: u8, emit: impl FnOnce(&mut Asm, u32)) {
        let target = self.gpr_target(reg);
        self.asm.write_pinned(|asm| emit(asm, target));
    }

    /// Calls a stub or thunk in the prologue. The only way block code reaches Rust: every `Stub`
    /// spills the pinned guest registers to `Cpu` before its helper runs and reloads them after.
    ///
    /// The unwritten vector lanes are stored first and the slots loaded again after, without
    /// any change to what the generator knows: some calls sit behind a run-time condition, and
    /// the code after both ways goes by one state. A helper that writes vector registers needs
    /// `forget_vector_registers` before it.
    fn call(&mut self, stub: Stub) {
        if cfg!(test) {
            assert!(
                self.pending_flags.is_none() || !self.no_record_store,
                "`neither_reads_nor_writes_flags` lists an instruction whose lowering calls out"
            );
        }
        self.flush_flags();
        let lanes = self.vector_cache.lanes;
        self.write_back_lanes(&lanes);
        self.asm.bl_stub(stub.address());
        self.reload_lanes(&lanes);
        let disarming = [
            self.addrs.exec,
            self.addrs.rdtsc,
            self.addrs.pause,
            self.addrs.sti,
        ];
        if disarming.iter().any(|s| s.address() == stub.address()) {
            self.float_armed = false;
        }
    }

    /// Stores a deferred flag record (`pending_flags`) into `Cpu`, as `store_lazy` would have.
    /// Touches neither the host flags nor any register but `FLUSH_SCRATCH`.
    fn flush_flags(&mut self) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::FlagRecord);
        let Some(pending) = self.pending_flags.take() else {
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        };
        if let FlagOperand::ShiftOut { kind, count } = pending.source {
            self.flush_shift_record(pending, kind, count);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        if pending.source == FlagOperand::ProductOverflow {
            self.flush_product_record(pending);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        if matches!(
            pending.source,
            FlagOperand::OnlyZeroFlag | FlagOperand::BitTested
        ) {
            self.flush_eflags_record(pending);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        if pending.source == FlagOperand::SplitCarries {
            self.replace_recorded_flags(&SPLIT_CARRIES);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        if pending.source == FlagOperand::CarryOfOldRecord {
            self.keep_old_carry();
        }
        self.asm.mov_imm(
            FLUSH_SCRATCH,
            (pending.lazy_op as u32 | (pending.size as u32) << LAZY_SIZE_SHIFT) as u64,
        );
        let only_result = match pending.result {
            PendingResult::Host(result) => Some(result),
            PendingResult::And(FlagOperand::Host(a), FlagOperand::Host(b)) if a == b => Some(a),
            _ => None,
        };
        if pending.lazy_op == LazyFlagsOp::Logic
            && let Some(result) = only_result
        {
            // Nothing reads the second operand of a Logic record (`store_lazy`).
            self.asm
                .stp_off(FLUSH_SCRATCH, result, CPU, LAZY_OP_OFFSET as i32);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        self.asm.strh(FLUSH_SCRATCH, CPU, LAZY_OP_OFFSET);
        match pending.result {
            PendingResult::Host(result) => {
                let source = match pending.source {
                    FlagOperand::CarryInPlace | FlagOperand::CarryOfOldRecord => None,
                    FlagOperand::NegatedResult => {
                        self.asm.sub(FLUSH_SCRATCH, XZR, result, true);
                        Some(FLUSH_SCRATCH)
                    }
                    FlagOperand::FullCount => {
                        let width_bit = (8 * pending.size as u32).trailing_zeros();
                        self.asm.ubfx(FLUSH_SCRATCH, result, width_bit, 1, true);
                        Some(FLUSH_SCRATCH)
                    }
                    source => Some(self.flag_operand(source, FLUSH_SCRATCH)),
                };
                match source {
                    Some(source) => self
                        .asm
                        .stp_off(result, source, CPU, LAZY_DST_OFFSET as i32),
                    None => self.asm.str(result, CPU, LAZY_DST_OFFSET),
                }
            }
            PendingResult::Saved => {
                self.asm.ldr(FLUSH_SCRATCH, SP, SAVED_FLAG_RESULT_SLOT);
                self.asm.str(FLUSH_SCRATCH, CPU, LAZY_DST_OFFSET);
                if !matches!(
                    pending.source,
                    FlagOperand::CarryInPlace | FlagOperand::CarryOfOldRecord
                ) {
                    let source = self.flag_operand(pending.source, FLUSH_SCRATCH);
                    self.asm.str(source, CPU, LAZY_SRC_OFFSET);
                }
            }
            PendingResult::Sub(a, b) => self.flush_compare_record(true, a, b),
            PendingResult::And(a, b) => self.flush_compare_record(false, a, b),
        }
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// Runs `emit` with `FLUSH_SCRATCH_2` free.
    fn with_second_scratch(&mut self, emit: impl FnOnce(&mut Self)) {
        self.asm.str(FLUSH_SCRATCH_2, SP, STUB_SCRATCH_SLOT);
        emit(self);
        self.asm.ldr(FLUSH_SCRATCH_2, SP, STUB_SCRATCH_SLOT);
    }

    /// Puts bits that wait in the frame, 0 or 1 each, into `Cpu::eflags`.
    fn replace_recorded_flags(&mut self, flags: &[(u32, u64)]) {
        self.with_second_scratch(|this| {
            this.asm.ldr(FLUSH_SCRATCH_2, CPU, EFLAGS_OFFSET);
            for &(slot, flag) in flags {
                this.asm.ldr(FLUSH_SCRATCH, SP, slot);
                this.asm.bfi(
                    FLUSH_SCRATCH_2,
                    FLUSH_SCRATCH,
                    flag.trailing_zeros(),
                    1,
                    true,
                );
            }
            this.asm.str(FLUSH_SCRATCH_2, CPU, EFLAGS_OFFSET);
        });
    }

    /// The operands of `flush_flags` for a cmp (`subtract`) or test, whose result is nowhere yet:
    /// `a - b` or `a & b`, and `b`.
    fn flush_compare_record(&mut self, subtract: bool, a: FlagOperand, b: FlagOperand) {
        let combine = |asm: &mut Asm, a: u32, b: u32| {
            if subtract {
                asm.sub(FLUSH_SCRATCH, a, b, true);
            } else {
                asm.and(FLUSH_SCRATCH, a, b, true);
            }
        };
        let in_register = |operand| matches!(operand, FlagOperand::Host(_) | FlagOperand::Imm(0));
        if in_register(b) {
            let a = self.flag_operand(a, FLUSH_SCRATCH);
            let b = self.flag_operand(b, FLUSH_SCRATCH);
            combine(&mut self.asm, a, b);
            self.asm
                .stp_off(FLUSH_SCRATCH, b, CPU, LAZY_DST_OFFSET as i32);
            return;
        }
        // One at a time: both do not fit in the one scratch register.
        self.flag_operand(b, FLUSH_SCRATCH);
        self.asm.str(FLUSH_SCRATCH, CPU, LAZY_SRC_OFFSET);
        match b {
            _ if in_register(a) || a == b => {
                let a = if a == b {
                    FLUSH_SCRATCH
                } else {
                    self.flag_operand(a, FLUSH_SCRATCH)
                };
                combine(&mut self.asm, a, FLUSH_SCRATCH);
            }
            FlagOperand::Imm(value) if subtract && value < IMM12_LIMIT as u64 => {
                self.flag_operand(a, FLUSH_SCRATCH);
                self.asm
                    .sub_imm(FLUSH_SCRATCH, FLUSH_SCRATCH, value as u32, true);
            }
            FlagOperand::Imm(value) if !subtract && is_bitmask_immediate(value, true) => {
                self.flag_operand(a, FLUSH_SCRATCH);
                assert!(self.asm.and_imm(FLUSH_SCRATCH, FLUSH_SCRATCH, value, true));
            }
            _ => self.with_second_scratch(|this| {
                let a = this.flag_operand(a, FLUSH_SCRATCH_2);
                combine(&mut this.asm, a, FLUSH_SCRATCH);
            }),
        }
        self.asm.str(FLUSH_SCRATCH, CPU, LAZY_DST_OFFSET);
    }

    /// `flush_flags` for a popcnt or bt (`FlagOperand::OnlyZeroFlag`, `BitTested`), whose flags no
    /// lazy record can hold: they go into `Cpu::eflags`.
    fn flush_eflags_record(&mut self, pending: PendingFlags) {
        if pending.source == FlagOperand::BitTested {
            self.asm.bl_leaf(self.addrs.record_eflags.address());
            self.replace_recorded_flags(&[(CARRY_SLOT, CF)]);
            return;
        }
        let PendingResult::Host(result) = pending.result else {
            unreachable!("popcnt leaves its result in a register")
        };
        // The leading zeros of 0, and of no other count.
        const ALL_ZEROS_BIT: u32 = u64::BITS.trailing_zeros();
        self.with_second_scratch(|this| {
            let (eflags, zero) = (FLUSH_SCRATCH_2, FLUSH_SCRATCH);
            this.asm.ldr(eflags, CPU, EFLAGS_OFFSET);
            this.asm.mov_imm(FLUSH_SCRATCH, ARITH);
            this.asm.bic(eflags, eflags, FLUSH_SCRATCH, true);
            this.asm.clz(zero, result, true);
            this.asm.lsr_imm(zero, zero, ALL_ZEROS_BIT);
            this.asm.bfi(eflags, zero, ZF.trailing_zeros(), 1, true);
            this.asm.str(eflags, CPU, EFLAGS_OFFSET);
        });
        self.asm.strb(XZR, CPU, LAZY_OP_OFFSET);
    }

    /// `flush_flags` for an `imul` (`FlagOperand::ProductOverflow`).
    fn flush_product_record(&mut self, pending: PendingFlags) {
        const CF_AND_OF: u64 = 1 | 1 << CF_OF_OF_BIT;
        let PendingResult::Host(result) = pending.result else {
            unreachable!("imul leaves its result in a register")
        };
        self.asm.mov_imm(
            FLUSH_SCRATCH,
            (pending.lazy_op as u32 | (pending.size as u32) << LAZY_SIZE_SHIFT) as u64,
        );
        self.asm.strh(FLUSH_SCRATCH, CPU, LAZY_OP_OFFSET);
        // It fits when what is above it is copies of its sign. No compare: the host flags may
        // be in use.
        let packed = FLUSH_SCRATCH;
        self.asm.ldr(packed, SP, SHIFT_OPERAND_SLOT);
        if pending.size == 8 {
            self.asm.sub_asr(packed, packed, result, 63);
        } else {
            self.asm.sub_sxtw(packed, packed, result);
        }
        let fits = self.asm.label();
        self.asm.cbz(packed, fits, true);
        self.asm.mov_imm(packed, CF_AND_OF);
        self.asm.bind(fits);
        self.asm
            .stp_off(result, packed, CPU, LAZY_DST_OFFSET as i32);
    }

    /// The register an operand of a deferred record is in, `scratch` if it has to be fetched.
    fn flag_operand(&mut self, operand: FlagOperand, scratch: u32) -> u32 {
        match operand {
            FlagOperand::Host(register) => return register,
            FlagOperand::Imm(0) => return XZR,
            FlagOperand::Imm(value) => self.asm.mov_imm(scratch, value),
            FlagOperand::MemoryOperand => self.asm.ldr(scratch, SP, MEMORY_OPERAND_SLOT),
            FlagOperand::Saved(slot) => self.asm.ldr(scratch, SP, slot),
            FlagOperand::CarryInPlace
            | FlagOperand::CarryOfOldRecord
            | FlagOperand::ShiftOut { .. }
            | FlagOperand::ProductOverflow
            | FlagOperand::NegatedResult
            | FlagOperand::FullCount
            | FlagOperand::OnlyZeroFlag
            | FlagOperand::BitTested
            | FlagOperand::SplitCarries => unreachable!("not a value"),
        }
        scratch
    }

    /// `flush_flags` for a shift (`FlagOperand::ShiftOut`): the formulas of `Cpu::shift_rotate`,
    /// as `shift` has them for the operands that are not pinned registers.
    fn flush_shift_record(&mut self, pending: PendingFlags, kind: ShiftKind, count: Option<u32>) {
        let result = match pending.result {
            PendingResult::Host(result) => Some(result),
            PendingResult::Saved => None,
            _ => unreachable!("a shift has a result"),
        };
        let (packed, operand) = (FLUSH_SCRATCH_2, FLUSH_SCRATCH);
        let is64 = pending.size == 8;
        let bits = 8 * pending.size as u32;
        self.with_second_scratch(|this| {
            let unchanged = this.asm.label();
            let rcx = pinned_host(RCX_INDEX);
            if count.is_none() {
                assert!(this.asm.and_imm(operand, rcx, bits as u64 - 1, true));
                this.asm.cbz(operand, unchanged, true);
            }
            this.asm.mov_imm(
                FLUSH_SCRATCH,
                (pending.lazy_op as u32 | (pending.size as u32) << LAZY_SIZE_SHIFT) as u64,
            );
            this.asm.strh(FLUSH_SCRATCH, CPU, LAZY_OP_OFFSET);
            let result = result.unwrap_or_else(|| {
                this.asm.ldr(FLUSH_SCRATCH, SP, SAVED_FLAG_RESULT_SLOT);
                FLUSH_SCRATCH
            });
            this.asm.str(result, CPU, LAZY_DST_OFFSET);
            this.asm.ldr(operand, SP, SHIFT_OPERAND_SLOT);
            // CF: the last bit shifted out, bit `bits - count` or `count - 1`.
            match count {
                Some(count) if kind == ShiftKind::Shl => {
                    this.asm.ubfx(packed, operand, bits - count, 1, is64)
                }
                Some(count) => this.asm.ubfx(packed, operand, count - 1, 1, is64),
                None => {
                    if kind == ShiftKind::Shl {
                        // A shift by -count is one by the width minus it.
                        this.asm.sub(packed, XZR, rcx, false);
                    } else {
                        this.asm.sub_imm(packed, rcx, 1, false);
                    }
                    this.asm.lsrv(packed, operand, packed, is64);
                    assert!(this.asm.and_imm(packed, packed, 1, false));
                }
            }
            match kind {
                ShiftKind::Shl => {
                    match count {
                        // The result's top bit, which `result` may no longer hold.
                        Some(count) => {
                            this.asm
                                .ubfx(FLUSH_SCRATCH, operand, bits - 1 - count, 1, is64)
                        }
                        None => this.asm.ubfx(FLUSH_SCRATCH, result, bits - 1, 1, is64),
                    }
                    this.asm.eor(FLUSH_SCRATCH, FLUSH_SCRATCH, packed, false);
                    this.asm.bfi(packed, FLUSH_SCRATCH, CF_OF_OF_BIT, 1, false);
                }
                ShiftKind::Shr => {
                    this.asm.ubfx(FLUSH_SCRATCH, operand, bits - 1, 1, is64);
                    this.asm.bfi(packed, FLUSH_SCRATCH, CF_OF_OF_BIT, 1, false);
                }
                ShiftKind::Sar => {}
            }
            this.asm.str(packed, CPU, LAZY_SRC_OFFSET);
            this.asm.bind(unchanged);
        });
    }

    /// Makes bit 0 of `lazy_src` the CF of the record in `Cpu`, which an inc or dec record is about
    /// to replace. Inc, Dec and SzpCfOf records have it there, and a loop's own `dec` is usually
    /// the last one stored. Clobbers only `FLUSH_SCRATCH` and leaves NZCV alone.
    fn keep_old_carry(&mut self) {
        const FIRST_KEEPING_CARRY: u32 = LazyFlagsOp::Inc as u32;
        /// Of the kind's distance from the first that keeps CF: clear for the three that do, set
        /// for the ones before (a negative distance) and for HostCompare.
        const OTHER_KIND_BIT: u32 = 3;
        const fn keeps_carry(op: LazyFlagsOp) -> bool {
            (op as u32).wrapping_sub(FIRST_KEEPING_CARRY) >> OTHER_KIND_BIT & 1 == 0
        }
        const _: () = assert!(
            keeps_carry(LazyFlagsOp::Inc)
                && keeps_carry(LazyFlagsOp::Dec)
                && keeps_carry(LazyFlagsOp::SzpCfOf)
                && !keeps_carry(LazyFlagsOp::Eflags)
                && !keeps_carry(LazyFlagsOp::Add)
                && !keeps_carry(LazyFlagsOp::Adc)
                && !keeps_carry(LazyFlagsOp::Sub)
                && !keeps_carry(LazyFlagsOp::Sbb)
                && !keeps_carry(LazyFlagsOp::Logic)
                && !keeps_carry(LazyFlagsOp::HostCompare)
        );
        let kept = self.asm.label();
        self.asm.ldrb(FLUSH_SCRATCH, CPU, LAZY_OP_OFFSET);
        self.asm
            .sub_imm(FLUSH_SCRATCH, FLUSH_SCRATCH, FIRST_KEEPING_CARRY, false);
        self.asm.tbz(FLUSH_SCRATCH, OTHER_KIND_BIT, kept);
        self.asm.bl_leaf(self.addrs.record_carry.address());
        self.asm.ldr(FLUSH_SCRATCH, SP, STUB_SCRATCH_SLOT);
        self.asm.str(FLUSH_SCRATCH, CPU, LAZY_SRC_OFFSET);
        self.asm.bind(kept);
    }

    /// Takes pinned register `host`, which is about to be written, out of the deferred flag
    /// record. If the block soon replaces the record, what it needs of the register goes to the
    /// frame, one store for the usual four of the record, and the record stays pending for the
    /// out-of-line paths until then. Otherwise the record is stored.
    ///
    /// It is stored too between a branch to a slow path and the place that path comes back to:
    /// the path stored the record before its call, and does not pass the store to the frame. And in
    /// a stack run, whose fast path and fallback come back together with one record pending but
    /// write their registers at different points, with different slow paths open.
    fn release_host(&mut self, host: u32) {
        let Some(pending) = self.pending_flags.filter(|pending| pending.reads(host)) else {
            return;
        };
        let skipped_by_a_slow_path =
            || (self.slow_paths.iter()).any(|path| self.asm.label_offset(path.resume).is_none());
        if !self.in_stack_run
            && flag_record_replaced(self.insns, &self.plan, self.current.0 as usize)
            && !skipped_by_a_slow_path()
            && let Some((saved, stores)) = pending.without(host)
        {
            #[cfg(jit_profile)]
            let outer = self.asm.enter_role(Role::FlagRecord);
            for slot in stores.into_iter().flatten() {
                self.asm.str(host, SP, slot);
            }
            self.pending_flags = Some(saved);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        self.flush_flags();
    }

    /// `rd = PAGE_BASE + rip`, where `rip` is the page-relative offset a block carries around
    /// (wrapping: a jump to a lower page is a negative offset). Plain `add`, so host flags stay
    /// live across it.
    fn rip_to(&mut self, rd: u32, rip: u64) {
        let legacy32 = self.legacy32;
        // `rd` is a guest register's own for `lea r, [rip + n]`.
        self.asm.write_pinned(|asm| {
            asm.add_constant(rd, PAGE_BASE, rip as i64, rd, true);
            if legacy32 {
                // EIP wraps at 4 GiB (`Cpu::branch_near`); `uxtw` leaves the host flags alone too.
                asm.uxtw(rd, rd);
            }
        });
    }

    /// `rd = rn + displacement` (64 bits, wrapping), without touching the host flags: nothing when
    /// they are the same register and the displacement is zero. `scratch` as in
    /// `Asm::add_constant`.
    fn add_displacement(&mut self, rd: u32, rn: u32, displacement: i64, scratch: u32) {
        if displacement != 0 {
            self.asm.add_constant(rd, rn, displacement, scratch, true);
        } else if rd != rn {
            self.asm.mov(rd, rn);
        }
    }

    fn set_rip(&mut self, rip: u64) {
        self.rip_to(1, rip);
        self.asm.str(1, CPU, RIP_OFFSET);
    }

    /// Leaves the block normally with `retired` instructions completed.
    fn exit_ok(&mut self, retired: u32) {
        let lanes = self.vector_cache.lanes;
        self.write_back_lanes(&lanes);
        self.asm.mov_imm(0, (retired as u64) << EXIT_COUNT_SHIFT);
        self.asm.b_abs(self.addrs.exit_ok);
    }

    /// Ends the block by continuing at the guest address in `x1`, with `retired` instructions
    /// done. With chaining that is a jump through the chain stub, which needs `icount` to
    /// already include the successor's first instruction (see `chain_stub`): the block pays
    /// for its own instructions except those paid ahead of a helper, plus that one. Without
    /// chaining it stores rip and returns to the run loop.
    fn chain_exit(&mut self, retired: u32) {
        debug_assert!(self.vector_cache.lanes.all_written());
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Exit);
        if self.addrs.chain == 0 {
            self.asm.str(1, CPU, RIP_OFFSET);
            self.exit_ok(retired);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        self.pay_icount(retired);
        // Only indirect exits come here when chaining: fixed ones go through `fixed_exit`.
        self.count_transition(Transition::StubIndirect);
        self.asm.b_abs(self.addrs.chain);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// One more of `kind` (`jit::transitions`), with the `jit-stats` feature; nothing without.
    /// Uses x16 and x30 only, and leaves NZCV alone.
    fn count_transition(&mut self, kind: Transition) {
        super::arch::count_transition(&mut self.asm, kind);
    }

    /// `count_transition` for an exit to the fixed page offset `target` by the instruction
    /// that ends at `next_rip`.
    fn count_exit(&mut self, source: ExitSource, next_rip: u64, target: u64) {
        self.count_transition(transitions::fixed_exit_kind(
            source,
            self.entry_rip,
            next_rip,
            target,
        ));
    }

    /// Charges `Cpu::icount` for the `retired` instructions of this block that are not paid yet,
    /// plus the successor's first (see `chain_stub`). Touches no host flags and no scratch
    /// register, so a `jcc` can pay once before its conditional branch.
    fn pay_icount(&mut self, retired: u32) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Exit);
        let owed = retired - self.prepaid_insns;
        self.asm.add_imm(ICOUNT, ICOUNT, owed, true);
        if self.prepaid_insns > 0 {
            // The next block's own accounting must not subtract this block's prepayment.
            self.asm.str(XZR, CPU, PREPAID_ICOUNT_OFFSET);
        }
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// `chain_exit` to a fixed guest address. Stores a pending flag record on the way
    /// (`fixed_exit`).
    fn chain_to(&mut self, rip: u64, retired: u32) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Exit);
        if self.addrs.chain == 0 {
            self.flush_flags();
            self.rip_to(1, rip);
            self.chain_exit(retired);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        self.pay_icount(retired);
        self.fixed_exit(rip);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// The end of a chained exit to the fixed guest address `target`, `icount` already paid: x1 =
    /// `target`, then the chain stub, with a link slot in front of it where one can go.
    ///
    /// Within the block's page the slot comes first (a linked jump skips the rest). For another
    /// page it comes after a check that the target's page still maps to the host page `resolve`
    /// found at translation (`arch_a64::cross_page_check`, which also sets `PAGE_BASE` for the
    /// successor): the block runs in every address space its page is mapped in, and the target
    /// page may map elsewhere in another, or after a remap, which the stub then handles.
    ///
    /// A flag record still pending is stored behind a first slot for successors that overwrite
    /// the flags unread (`LinkSite::flags_unstored`). That link lands past the entry checks, whose
    /// miss would show the guest's flags to an interrupt, so a backward one makes them here.
    fn fixed_exit(&mut self, target: u64) {
        debug_assert!(self.vector_cache.lanes.all_written());
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Exit);
        if target >> PAGE_SHIFT == self.entry_rip >> PAGE_SHIFT {
            // A forward link needs no entry checks: a loop has a link back.
            let forward = target > self.entry_rip;
            let mut flags_unstored = None;
            if self.pending_flags.is_some() {
                let stored = self.asm.label();
                if !forward {
                    self.entry_checks(stored);
                }
                flags_unstored = Some((self.asm.here() - self.asm.base()) as u32);
                self.asm.nop();
                self.asm.bind(stored);
                #[cfg(jit_profile)]
                self.profile_begin(None, "exit storing flags");
                self.flush_flags();
            }
            let entry = if forward {
                LinkEntry::Body
            } else {
                LinkEntry::Checked
            };
            self.link_slot(target, None, entry);
            if let Some(site) = self.links.last_mut() {
                site.flags_unstored = flags_unstored;
            }
            self.rip_to(1, target);
            self.count_transition(Transition::StubSamePage);
            self.asm.b_abs(self.addrs.chain);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        self.flush_flags();
        self.rip_to(1, target);
        if self.addrs.chain != 0 {
            self.checked_link(target);
        }
        self.count_transition(Transition::StubCrossPage);
        self.asm.b_abs(self.addrs.chain);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// With x1 = `target`: a link slot to it behind `arch_a64::cross_page_check`, which takes it
    /// only while the exec TLB maps `target`'s page to the host page `resolve` finds now. Falls
    /// through to whatever follows when it does not.
    fn checked_link(&mut self, target: u64) {
        const EXPECTED_HOST_PAGE: u32 = 2;
        let resolved = (self.resolve)(target);
        let word = self
            .asm
            .literal(resolved.map_or(0, |resolved| resolved.host_page));
        self.asm.ldr_literal(EXPECTED_HOST_PAGE, word);
        self.asm.bl_stub(self.addrs.cross_page_check);
        let elsewhere = self.asm.label();
        self.asm.b_cond(NE, elsewhere);
        self.link_slot(
            target,
            resolved.map(|resolved| resolved.phys_page),
            LinkEntry::Checked,
        );
        self.cross_page_words.push((self.links.len() - 1, word));
        self.asm.bind(elsewhere);
    }

    /// `entry` = the address of the return-ring entry (`native::ReturnRings`) for the return
    /// address at `ADDRESS` on the guest's stack. Clobbers `ADDRESS`.
    fn return_entry(&mut self, entry: u32) {
        const ENTRY_SHIFT: u32 = 4;
        // One entry per slot, so a call straight after a call does not take its entry.
        let slot_shift = self.stack_slot().trailing_zeros();
        let slots = (RETURN_RING_ENTRIES as u64 - 1) << slot_shift;
        self.asm.ldr(entry, CPU, RETURN_RING_OFFSET);
        assert!(self.asm.and_imm(ADDRESS, ADDRESS, slots, true));
        self.asm
            .add_lsl(entry, entry, ADDRESS, ENTRY_SHIFT - slot_shift);
    }

    /// Notes (`next_rip` as the guest pushed it, a landing that continues there) in the return
    /// ring for the near call just lowered, after its stack and shadow-stack pushes, so a call
    /// that faulted never gets here. `ADDRESS` is the return address's place on the stack. Uses
    /// x2..x5.
    fn push_return(&mut self, next_rip: u64) {
        if self.addrs.chain == 0 {
            return;
        }
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Exit);
        let (entry, return_rip, landing_address) = (SCRATCH_A, SCRATCH_B, SCRATCH_C);
        let landing = self.asm.label();
        self.return_landings.push((landing, next_rip));
        self.return_entry(entry);
        self.rip_to(return_rip, next_rip);
        self.asm.adr(landing_address, landing);
        self.asm.stp_off(return_rip, landing_address, entry, 0);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// Ends the block at a near ret, x1 = the popped rip and `ADDRESS` where it was on the stack:
    /// enters the landing of that place's return-ring entry if it was made for this rip, else the
    /// chain stub. `icount` is paid first, as for any chained exit: the landing and the stub both
    /// expect it.
    fn return_exit(&mut self, retired: u32) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Exit);
        self.count_transition(Transition::Indirect);
        if self.addrs.chain == 0 {
            self.chain_exit(retired);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        self.pay_icount(retired);
        let (entry, return_rip, landing_address) = (SCRATCH_A, SCRATCH_B, SCRATCH_C);
        let miss = self.asm.label();
        self.return_entry(entry);
        self.asm.ldp_off(return_rip, landing_address, entry, 0);
        self.asm.cmp(return_rip, 1, true);
        self.asm.b_cond(NE, miss);
        self.count_transition(Transition::ReturnStackHit);
        self.asm.br_to_generated(landing_address);
        self.asm.bind(miss);
        self.count_transition(Transition::StubIndirect);
        self.asm.b_abs(self.addrs.chain);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// Where a ret that matched this block's call lands, x1 = `next_rip` as the ret popped it
    /// and `PAGE_BASE` still the ret's block's.
    ///
    /// A continuation in this block's page needs no look at the TLB: the call ran in that page at
    /// this linear address, at this privilege, and nothing has dropped the translation since, or
    /// the entry would be gone (`native::ReturnRings`). For another page nothing says it was ever
    /// executable, so the link is taken only while the exec TLB half in use maps it to the host
    /// page `resolve` found now; that is `arch_a64::cross_page_check` inline.
    /// All ways go through the successor's entry checks (`link_entry`, `chain_stub`), so an
    /// exit request or a due event still stops the guest at the continuation, and a guest that
    /// loops through rets alone too.
    fn return_landing(&mut self, next_rip: u64) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Exit);
        if next_rip >> PAGE_SHIFT == self.entry_rip >> PAGE_SHIFT {
            assert!(self.asm.and_imm(PAGE_BASE, 1, !PAGE_MASK, true));
            self.link_slot(next_rip, None, LinkEntry::Checked);
            self.count_transition(Transition::StubSamePage);
            self.asm.b_abs(self.addrs.chain);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        const TLB_SLOT_MASK: u64 = (TLB_ENTRIES_PER_MODE - 1) as u64;
        let (entry, page, value, expected) = (2, 3, 4, 5);
        let resolved = (self.resolve)(next_rip);
        let Some(target) = resolved else {
            self.count_transition(Transition::StubIndirect);
            self.asm.b_abs(self.addrs.chain);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        };
        let elsewhere = self.asm.label();
        let word = self.asm.literal(target.host_page);
        self.asm.ldr_literal(expected, word);
        self.asm.lsr_imm(entry, 1, PAGE_SHIFT);
        assert!(self.asm.and_imm(entry, entry, TLB_SLOT_MASK, true));
        self.asm.add_lsl(entry, TLB_BASE, entry, TLB_ENTRY_SHIFT);
        self.asm.add_imm_lsl12(entry, entry, TLB_EXEC_PAGES);
        assert!(self.asm.and_imm(page, 1, !PAGE_MASK, true));
        self.asm.ldr(value, entry, TLB_TAG_OFFSET);
        self.asm.cmp(page, value, true);
        self.asm.b_cond(NE, elsewhere);
        self.asm.ldr(value, entry, TLB_ADDEND_OFFSET);
        self.asm.add(value, value, page, true);
        self.asm.cmp(value, expected, true);
        self.asm.b_cond(NE, elsewhere);
        self.asm.mov(PAGE_BASE, page);
        self.link_slot(next_rip, Some(target.phys_page), LinkEntry::Checked);
        self.cross_page_words.push((self.links.len() - 1, word));
        self.asm.bind(elsewhere);
        self.count_transition(Transition::StubIndirect);
        self.asm.b_abs(self.addrs.chain);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// Emits the nop that `Jit::translate` turns into a direct jump to the block at `target_rip`
    /// once it exists (see `LinkSite`; `phys_page` for a target in another page). It sits right
    /// before the `b chain` exit, which therefore still runs while the slot is a nop. The jump
    /// skips the stub and its probes, so it lands on the successor's link entry, which repeats
    /// the stub's checks, unless `entry` says otherwise; icount must already be paid, as for
    /// the stub.
    fn link_slot(&mut self, target_rip: u64, phys_page: Option<u64>, entry: LinkEntry) {
        if self.addrs.chain == 0 {
            return;
        }
        self.links.push(LinkSite {
            code_offset: (self.asm.here() - self.asm.base()) as u32,
            target_rip,
            word_offset: None,
            phys_page,
            entry,
            flags_unstored: None,
        });
        self.asm.nop();
    }

    /// The checks `chain_stub` does before it jumps into a block, for a block reached by a
    /// direct link instead: out of time (`icount` has reached `next_event`) or told to leave
    /// (`block_exit_requested`). On a miss it gives back the pre-charge and returns to the run
    /// loop at this block's first instruction, as the stub's miss path does.
    fn link_entry(&mut self) {
        let miss = self.asm.label();
        self.entry_checks(miss);
        self.link_entry_miss = Some(miss);
    }

    fn entry_checks(&mut self, miss: Label) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Exit);
        self.asm.branch_if_bit_clear(ICOUNT, ICOUNT_SIGN_BIT, miss);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// `link_entry` for a branch back to the start that keeps `lanes` in their slots.
    fn loop_checks(&mut self, lanes: LaneState) {
        let miss = self.asm.label();
        self.entry_checks(miss);
        self.loop_misses.push((miss, self.pending_flags, lanes));
    }

    /// The taken side of a branch back to the start, `exit`: on to `start`, which expects `lanes`
    /// and the flag record of `exit`.
    ///
    /// Through a link slot, which `Jit::install` fills in at once, and not a plain branch:
    /// another vCPU that writes to this code sets nothing this one looks at, but takes the
    /// links into the block out, and the loop then leaves through the chain stub.
    fn next_round(&mut self, exit: &SideExit, start: Label, lanes: &LaneState) {
        self.pay_icount(exit.retired);
        self.loop_checks(exit.lanes);
        self.match_lanes(&exit.lanes, lanes);
        let start = self.asm.label_offset(start).expect("bound before its loop");
        self.link_slot(exit.target, None, LinkEntry::Loop(start));
        self.write_back_lanes(lanes);
        self.flush_flags();
        self.rip_to(1, exit.target);
        self.count_transition(Transition::StubSamePage);
        self.asm.b_abs(self.addrs.chain);
    }

    /// Brings the slots and `Cpu` from the state `from` to `to`, whose zero lanes are all zero in
    /// `from` too (`JoinState::fits`). Every value that has to move goes through `Cpu`.
    fn match_lanes(&mut self, from: &LaneState, to: &LaneState) {
        let mut left = *from;
        for slot in 0..VECTOR_CACHE_SLOTS {
            // A slot `to` has as clean must be in `Cpu`: nothing after this stores it.
            if from.slots[slot] == to.slots[slot] && to.dirty >> slot & 1 != 0 {
                left.dirty &= !(1 << slot);
            }
        }
        left.zero_unwritten &= !to.zero_unwritten;
        self.write_back_lanes(&left);
        for (slot, &wanted) in to.slots.iter().enumerate() {
            if let Some(offset) = wanted
                && from.slots[slot] != wanted
            {
                let register = VECTOR_CACHE_REGISTERS[slot];
                if from.is_zero(offset as u32) {
                    self.asm.vec_zero(register);
                } else {
                    self.load_slot(register, offset as u32);
                }
            }
        }
    }

    /// Leaves the block because of a non-zero helper status already in x0; `insn_index` is the
    /// instruction that stopped the block (the stub decides whether it counts as retired).
    fn fail_exit(&mut self, insn_index: u32) {
        let lanes = self.vector_cache.lanes;
        self.write_back_lanes(&lanes);
        self.asm.mov_imm(1, insn_index as u64);
        self.asm.b_abs(self.addrs.exit_fail);
    }

    /// Runs instruction `index` through the interpreter. If `terminal`, the block ends after
    /// it: `exec` already left `Cpu::rip` at the next instruction or the branch target.
    fn helper(&mut self, index: usize, rip: u64, terminal: bool) {
        // Address of the decoded instruction, baked into the code: `Jit::translate` keeps the
        // owning slice alive in the `Block` for as long as this code can run.
        let insn = &self.insns[index] as *const Insn as u64;
        self.prepay(index);
        self.forget_vector_registers();
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Interpreter);
        // helper_exec_pair(cpu, [insn, rip]) -> status
        let pair = self.asm.literal_pair_insn(insn, index as u32, rip);
        self.asm.mov(0, CPU);
        self.asm.adr(1, pair);
        self.call(self.addrs.exec);
        let ok = self.asm.label();
        self.asm.cbz(0, ok, true);
        self.fail_exit(index as u32);
        self.asm.bind(ok);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
        if terminal && chains_after(&self.insns[index]) {
            // The instruction may have changed the privilege level, which picks the TLB half.
            self.asm.ldr(TLB_BASE, CPU, TLB_ACTIVE_BASE_OFFSET);
            if self.direct() {
                super::arch::flip_bias(&mut self.asm, TLB_BASE);
            }
            self.asm.ldr(1, CPU, RIP_OFFSET);
            self.chain_exit(index as u32 + 1);
        } else if terminal {
            self.exit_ok(index as u32 + 1);
        }
        // The interpreter wrote its own flag state and the call clobbered host NZCV.
        self.live = None;
    }

    /// Adds the instructions before `index` to `Cpu::icount` ahead of something that reads the
    /// clock in the middle of the block (an interpreter helper, rdtsc).
    fn prepay(&mut self, index: usize) {
        if index as u32 > self.prepaid_insns {
            // `Cpu::icount` is only advanced when the block exits, but the interpreter may read
            // the clock now (rdtsc, port I/O, a load from a device such as the HPET counter, which
            // is how Xen reads it with a moffs `mov`). Pay for the instructions executed since
            // the last payment (the first one of the block was counted by `run`) and record the
            // running total in `prepaid_icount`, which `step_block` subtracts from the block's
            // count. Paying the full `index` again for a second helper would double-count the
            // first payment.
            let owed = index as u32 - self.prepaid_insns;
            self.asm.add_imm(ICOUNT, ICOUNT, owed, true);
            self.asm.mov_imm(SCRATCH_B, index as u64);
            self.asm.str(SCRATCH_B, CPU, PREPAID_ICOUNT_OFFSET);
            self.prepaid_insns = index as u32;
        }
    }

    /// `prepay` for an out-of-line path entered with `prepaid_insns` already paid: charges the
    /// instructions before `index` at run time without changing the generator's
    /// `prepaid_insns`, which the inline code after the path still goes by. Returns what it
    /// charged, for the caller to hand back if the path rejoins the block.
    fn prepay_on_slow_path(&mut self, index: u32, prepaid_insns: u32) -> u32 {
        let owed = index - prepaid_insns;
        if owed > 0 {
            self.asm.add_imm(ICOUNT, ICOUNT, owed, true);
            self.asm.mov_imm(SCRATCH_B, index as u64);
            self.asm.str(SCRATCH_B, CPU, PREPAID_ICOUNT_OFFSET);
        }
        owed
    }

    /// Computes the guest linear address of the memory operand into `dest` (the effective
    /// address plus the FS/GS base). Clobbers `SCRATCH_A`. Only valid for the address size
    /// `plain_address_size` accepts: 64 bits in 64-bit code, 32 bits (truncated) in 32-bit code.
    fn effective_address(&mut self, insn: &Insn, next_rip: u64, dest: u32) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Address);
        if insn.rip_rel {
            self.rip_to(dest, next_rip.wrapping_add(insn.disp as u64));
        } else {
            let key = AddressKey::Registers {
                base: (insn.base != NO_REG).then_some(insn.base),
                index: (insn.index != NO_REG).then_some((insn.index, insn.scale)),
            };
            self.compute_address(
                GuestAddress {
                    key,
                    displacement: insn.disp,
                },
                dest,
            );
        }
        if insn.mode != CodeMode::Long64 {
            // A 32-bit effective address wraps at 4 GiB, and in flat code it is the linear
            // address of everything but an FS or GS operand. lea never goes through a segment.
            self.asm.uxtw(dest, dest);
            if insn.op != LEA {
                self.legacy_segment(insn, dest);
            }
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
            return;
        }
        if has_segment_base(insn) {
            self.asm.ldr(
                SCRATCH_A,
                CPU,
                SEG_BASE_OFFSET + SEG_STRIDE * insn.seg as u32,
            );
            self.asm.add(dest, dest, SCRATCH_A, true);
        }
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// `dest = address`. Clobbers `SCRATCH_A`, or nothing else when that is `dest`.
    fn compute_address(&mut self, address: GuestAddress, dest: u32) {
        let AddressKey::Registers { base, index } = address.key else {
            self.rip_to(dest, address.displacement as u64);
            return;
        };
        // Base and index registers are read in place, so `[rdi + 8]` is one `add`.
        let base = base.map(pinned_host);
        let index = index.map(|(index, scale)| (pinned_host(index), scale));
        let partial = match (base, index) {
            (Some(base), Some((index, scale))) => {
                self.asm.add_lsl(dest, base, index, scale as u32);
                dest
            }
            (Some(base), None) => base,
            (None, Some((index, 0))) => index,
            (None, Some((index, scale))) => {
                self.asm.lsl_imm(dest, index, scale as u32);
                dest
            }
            (None, None) => {
                self.asm.mov_imm(dest, address.displacement as u64);
                return;
            }
        };
        self.add_displacement(dest, partial, address.displacement, SCRATCH_A);
    }

    /// Turns the 32-bit offset in `dest` into the linear address of an FS or GS operand in
    /// `Flat32` code (nothing for the flat segments). The segment may change between runs of the
    /// block, so its cache is read at run time: a present, writable, expand-up data segment
    /// whose limit covers `LEGACY_MAX_OPERAND` bytes at the offset gets its base added; anything
    /// else (a null selector, a read-only or expand-down segment, an offset near the limit)
    /// sends the whole instruction to the interpreter, which raises the fault or does the
    /// access. Uses `SCRATCH_A` only and leaves the host flags alone (a live ALU result may be
    /// waiting for a jcc); emit it before anything of the instruction is committed.
    fn legacy_segment(&mut self, insn: &Insn, dest: u32) {
        if !has_segment_base(insn) {
            return;
        }
        let (insn_index, rip) = self.current;
        let (fallback, resume) = self.exec_fallback(insn_index, rip);
        assert!(self.segment_resume.is_none(), "two segment operands");
        self.segment_resume = Some(resume);
        let segment = SEG_STRIDE * insn.seg as u32;
        self.asm.ldr_w(SCRATCH_A, CPU, SEG_FLAGS_OFFSET + segment);
        self.asm.ubfx(
            SCRATCH_A,
            SCRATCH_A,
            SEG_TYPE_FIRST_BIT,
            SEG_TYPE_BITS,
            false,
        );
        self.asm
            .sub_imm(SCRATCH_A, SCRATCH_A, SEG_TYPE_FAST_DATA, false);
        self.asm.cbnz(SCRATCH_A, fallback, false);
        self.asm.ldr_w(SCRATCH_A, CPU, SEG_FLAGS_OFFSET + segment);
        self.asm
            .ubfx(SCRATCH_A, SCRATCH_A, SEG_PRESENT.trailing_zeros(), 1, false);
        self.asm.cbz(SCRATCH_A, fallback, false);
        // limit - offset - (LEGACY_MAX_OPERAND - 1), in 64 bits: negative (bit 63) when the
        // last byte would lie past the limit.
        self.asm.ldr_w(SCRATCH_A, CPU, SEG_LIMIT_OFFSET + segment);
        self.asm.sub(SCRATCH_A, SCRATCH_A, dest, true);
        self.asm
            .sub_imm(SCRATCH_A, SCRATCH_A, LEGACY_MAX_OPERAND - 1, true);
        self.asm.lsr_imm(SCRATCH_A, SCRATCH_A, 63);
        self.asm.cbnz(SCRATCH_A, fallback, true);
        self.asm.ldr(SCRATCH_A, CPU, SEG_BASE_OFFSET + segment);
        self.asm.add(dest, dest, SCRATCH_A, true);
        self.asm.uxtw(dest, dest);
    }

    /// One iteration of a string instruction without a rep prefix, in `Flat32` code with 32-bit
    /// addressing or in 64-bit code with 64-bit addressing (`helpers::inline_long_string`, which
    /// keeps FS and GS out: there RSI and RDI are the addresses as they are, with no segment and
    /// no wrap). In 32-bit code the source is DS:ESI or its override (FS and GS through
    /// `legacy_segment`), the destination ES:EDI, flat. Both accesses happen before anything is written back, then
    /// ESI/EDI move by the element size, backwards with EFLAGS.DF set (read at run time: `cld`
    /// and `std` do not end a block, and a block runs under either), and wrap at 4 GiB. cmps and
    /// scas record `Sub` flags of the source (or the accumulator) minus the destination, as
    /// the interpreter's `string_iterations_legacy` does.
    /// Returns whether it stored.
    fn legacy_string(&mut self, insn: &Insn, insn_index: u32, rip: u64) -> bool {
        let op = insn.op;
        let size = if op & 1 == 0 { 1 } else { insn.opsize };
        let (moves, compares, stores, loads) = (0xa4..=0xa5, 0xa6..=0xa7, 0xaa..=0xab, 0xac..=0xad);
        let reads_source = moves.contains(&op) || compares.contains(&op) || loads.contains(&op);
        let uses_destination = !loads.contains(&op);
        let wide = insn.mode == CodeMode::Long64;
        // The interpreter checks both operands against their limits before it reads the source,
        // whose page fault or accessed bit would otherwise come first. In flat code only a
        // destination running over 4 GiB is past its limit, and that is always #GP: this
        // fallback never comes back, so the code after it need not expect one.
        let destination_past_limit =
            (!wide && size > 1 && reads_source && uses_destination).then(|| {
                let (fallback, resume) = self.exec_fallback(insn_index, rip);
                self.load_gpr(SCRATCH_A, RDI);
                self.asm.uxtw(SCRATCH_A, SCRATCH_A);
                self.asm
                    .add_imm(SCRATCH_A, SCRATCH_A, size as u32 - 1, true);
                self.asm.lsr_imm(SCRATCH_A, SCRATCH_A, u32::BITS);
                self.asm.cbnz(SCRATCH_A, fallback, true);
                resume
            });
        // cmps reads [edi] before [esi], as the interpreter does.
        if compares.contains(&op) {
            self.load_gpr(ADDRESS, RDI);
            if !wide {
                self.asm.uxtw(ADDRESS, ADDRESS);
            }
            self.mem_load(VALUE, size, false, insn_index, rip);
            self.asm.mov(0, VALUE);
        }
        if reads_source {
            self.load_gpr(ADDRESS, RSI);
            if !wide {
                self.asm.uxtw(ADDRESS, ADDRESS);
                self.legacy_segment(insn, ADDRESS);
            }
            // The second load of a cmps keeps x0.
            let target = if compares.contains(&op) { 1 } else { VALUE };
            self.mem_load(target, size, false, insn_index, rip);
        }
        let mut stored = false;
        if moves.contains(&op) || stores.contains(&op) {
            if stores.contains(&op) {
                self.read_reg(VALUE, 0, false);
            }
            self.load_gpr(ADDRESS, RDI);
            if !wide {
                self.asm.uxtw(ADDRESS, ADDRESS);
            }
            self.mem_store(size, insn_index, rip);
            stored = true;
        } else if loads.contains(&op) {
            self.write_reg(0, false, size, VALUE);
        } else {
            // cmps: [esi] - [edi]; scas: accumulator - [edi]
            if compares.contains(&op) {
                self.asm.mov(SCRATCH_A, 0);
                self.asm.mov(0, 1);
                self.asm.mov(1, SCRATCH_A);
            } else {
                self.read_reg(0, 0, false);
                self.load_gpr(ADDRESS, RDI);
                if !wide {
                    self.asm.uxtw(ADDRESS, ADDRESS);
                }
                self.mem_load(1, size, false, insn_index, rip);
            }
            self.compare_x0_x1(size);
        }
        // step = size - 2 * size * DF; flags-neutral, so a cmps/scas result stays live.
        self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
        self.asm
            .ubfx(SCRATCH_A, SCRATCH_A, DF.trailing_zeros(), 1, true);
        self.asm
            .lsl_imm(SCRATCH_A, SCRATCH_A, size.trailing_zeros() + 1);
        for (register, used) in [(RSI, reads_source), (RDI, uses_destination)] {
            if used {
                let index = pinned_host(register);
                self.asm.add_imm(SCRATCH_B, index, size as u32, true);
                if wide {
                    self.define_gpr(register, |asm, rd| asm.sub(rd, SCRATCH_B, SCRATCH_A, true));
                    continue;
                }
                self.asm.sub(SCRATCH_B, SCRATCH_B, SCRATCH_A, true);
                self.asm.uxtw(SCRATCH_B, SCRATCH_B);
                self.store_gpr(register, SCRATCH_B);
            }
        }
        if let Some(resume) = destination_past_limit {
            self.asm.bind(resume);
        }
        stored
    }

    /// `cmp` of x0 with x1 at `size`, recording `Sub` flags as `alu` does for `ALU_CMP`.
    fn compare_x0_x1(&mut self, size: u8) {
        if size < 4 {
            let shift = WORD_BITS - 8 * size as u32;
            self.asm.lsl_imm_sized(SCRATCH_A, 0, shift, false);
            self.asm.lsl_imm_sized(SCRATCH_B, 1, shift, false);
            self.asm.subs(SCRATCH_A, SCRATCH_A, SCRATCH_B, false);
            self.asm.lsr_imm_sized(0, SCRATCH_A, shift, false);
        } else {
            self.asm.subs(0, 0, 1, size == 8);
        }
        self.store_lazy_op(FlagKind::Sub, size);
    }

    /// Zero-extends the low `size` bytes of `register` in place (nothing at 8 bytes).
    fn zero_extend(&mut self, register: u32, size: u8) {
        match size {
            1 => self.asm.uxtb(register, register),
            2 => self.asm.uxth(register, register),
            4 => self.asm.uxtw(register, register),
            _ => {}
        }
    }

    /// `rd = rn & constant` (64-bit). A constant that is not an encodable bitmask immediate is
    /// materialised in `CALL_TARGET`, which nothing else uses while a probe runs; `and_imm`
    /// emits nothing in that case, so ignoring its result would silently drop the mask.
    fn and_constant(&mut self, rd: u32, rn: u32, constant: u64) {
        if !self.asm.and_imm(rd, rn, constant, true) {
            self.asm.mov_imm(CALL_TARGET, constant);
            self.asm.and(rd, rn, CALL_TARGET, true);
        }
    }

    /// Inline soft-TLB lookup for an access of `size` bytes at `ADDRESS`; branches to `slow` on a
    /// miss. On a hit `SCRATCH_B` holds the entry's addend (the host address is `ADDRESS` plus
    /// it) and `SCRATCH_A` is clobbered. `tag_offset` selects the read or write tag.
    ///
    /// This is the same lookup as the first lines of `Cpu::translate`/`mem_read`/`mem_write`:
    /// the slot is `(la >> 12) & (TLB_ENTRIES_PER_MODE - 1)` within the half that `TLB_BASE`
    /// already points at, and the access hits iff the tag names the page (a load) or is the bare
    /// page (a store; see `TlbEntry` for the rights bits). The tag is compared against the page
    /// of the access's *last* byte while the slot comes from its first, so an access that
    /// crosses a page never matches and takes the slow path, which splits it. Tags are only ever
    /// set for validated pages, so non-canonical addresses, MMIO, not-present pages, permission
    /// failures and (for stores) pages holding translated code all miss, and an empty tag
    /// differs from every address of its slot and the next (`TlbEntry::empty`).
    ///
    /// Nothing here sets the host flags, so a live NZCV survives a fast-path access.
    fn tlb_probe(&mut self, size: u8, tag_offset: u32, slow: Label) {
        self.tlb_probe_tagged(size, tag_offset, slow, 0);
    }

    /// `tlb_probe` for an access that will not use `ldar`/`stlr`, which may then have any
    /// alignment with `ordered_memory` too (see `partial_move`).
    fn tlb_probe_any_alignment(&mut self, size: u8, tag_offset: u32, slow: Label) {
        let ordered = core::mem::replace(&mut self.ordered_memory, false);
        self.tlb_probe_tagged(size, tag_offset, slow, 0);
        self.ordered_memory = ordered;
    }

    /// `tlb_probe` for a tag that is the page plus `tag_bits` (`TLB_TAG_SHADOW_STACK`).
    fn tlb_probe_tagged(&mut self, size: u8, tag_offset: u32, slow: Label, tag_bits: u64) {
        if self.direct() {
            self.direct_probe(size, tag_offset == TLB_TAG_WRITE_OFFSET, slow);
            return;
        }
        self.probe_page(
            ADDRESS,
            ADDRESS,
            size as i64 - 1,
            tag_offset,
            slow,
            tag_bits,
            1,
        );
        self.tlb_probe_alignment(ADDRESS, Some(SCRATCH_B), size, slow);
    }

    /// The lookup of `tlb_probe`: the slot of the address in `slot_from`, whose tag must name the
    /// page of the address `compared + offset`. When those two are the ends of a range shorter
    /// than a page, either way round, a hit means the whole range is in the page: with the
    /// ends in neighbouring pages the tag of the one's slot never names the other. An address
    /// `compared + offset` that is not a multiple of `alignment`, at most a zmm register's size, misses too. Leaves
    /// the addend in `SCRATCH_B`; clobbers `SCRATCH_A` and `SCRATCH_C`.
    #[allow(clippy::too_many_arguments)]
    fn probe_page(
        &mut self,
        slot_from: u32,
        compared: u32,
        offset: i64,
        tag_offset: u32,
        slow: Label,
        tag_bits: u64,
        alignment: u64,
    ) {
        const _: () = assert!(
            (TLB_TAG_READ_ONLY | TLB_TAG_SHADOW_STACK) & (VECTOR_LANES * XMM_SIZE - 1) as u64 == 0
        );
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Probe);
        // The bits of the address that must be the tag's: the page, and zeros for the alignment.
        let compared_bits = !PAGE_MASK | (alignment - 1);
        let entry = SCRATCH_A;
        let tag = SCRATCH_A;
        let addend = SCRATCH_B;
        let page = SCRATCH_C;
        self.asm.ubfx(
            entry,
            slot_from,
            PAGE_SHIFT,
            TLB_ENTRIES_PER_MODE.trailing_zeros(),
            true,
        );
        self.asm.add_lsl(entry, TLB_BASE, entry, TLB_ENTRY_SHIFT);
        // One `ldp` for the tag and the addend next to it (see `TlbEntry`); the tag replaces the
        // entry address, which nothing needs afterwards.
        self.asm.ldp_off(tag, addend, entry, TLB_TAG_OFFSET as i32);
        let other_end = if offset == 0 {
            compared
        } else {
            self.add_displacement(page, compared, offset, page);
            page
        };
        if tag_offset == TLB_TAG_READ_OFFSET && tag_bits == 0 {
            // Any rights bits let a read through: equal above the page offset is a hit. As many
            // instructions as the store's compare.
            self.asm.eor(page, tag, other_end, true);
            self.and_constant(page, page, compared_bits);
        } else {
            debug_assert_eq!(
                tag_offset, TLB_TAG_WRITE_OFFSET,
                "a tagged probe is a store's"
            );
            // The tag must be exactly the page plus `tag_bits`.
            self.and_constant(page, other_end, compared_bits);
            if tag_bits != 0 {
                // The page is aligned, so the add is an or (and, unlike `adds`, keeps NZCV).
                self.asm.add_imm(page, page, tag_bits as u32, true);
            }
            self.asm.eor(page, tag, page, true);
        }
        self.asm.cbnz(page, slow, true);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// `probe_page` for the range from the address in `start` to `start + offset`, which also finds
    /// a page whose entry another pushed out of the slot, without a word more in line. For the
    /// probes whose miss is dear: several accesses then probe one by one, or the interpreter runs
    /// a vector instruction. The thunks look there for the rest (`arch_a64::displaced_access`).
    /// Clobbers `FLUSH_SCRATCH` as well.
    fn probe_either_page(
        &mut self,
        start: u32,
        offset: i64,
        tag_offset: u32,
        miss: Label,
        alignment: u64,
    ) {
        let entry = self.asm.label();
        self.probe_page(start, start, offset, tag_offset, entry, 0, alignment);
        let hit = self.asm.label();
        self.asm.bind(hit);
        self.displaced_probes.push(DisplacedProbe {
            entry,
            hit,
            miss,
            start,
            offset,
            stores: tag_offset == TLB_TAG_WRITE_OFFSET,
            alignment,
            stack_entry: false,
        });
    }

    /// `probe_either_page` with the half's stack entry (`TLB_HEADER_ENTRIES`) in place of a slot,
    /// for a range that starts at an address made from rsp. The entry lets loads and stores
    /// through alike; what is not in it is looked for in the slot, out of line, and copied there
    /// if stores may use it. `alignment` is asked of `start`, and `offset` is not negative.
    /// Clobbers `FLUSH_SCRATCH` as well.
    fn probe_stack_entry(
        &mut self,
        start: u32,
        offset: i64,
        stores: bool,
        miss: Label,
        alignment: u64,
    ) {
        const STACK_ENTRY: i32 = -(size_of::<TlbEntry>() as i32);
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Probe);
        let (tag, addend, different) = (SCRATCH_A, SCRATCH_B, SCRATCH_C);
        self.asm.ldp_off(tag, addend, TLB_BASE, STACK_ENTRY);
        if offset == 0 {
            self.asm.eor_lsr(different, tag, start, PAGE_SHIFT);
        } else {
            // Both ends: no slot says which page the start is in.
            self.add_displacement(different, start, offset, different);
            self.asm.eor_lsr(different, tag, different, PAGE_SHIFT);
            self.asm.eor_lsr(tag, tag, start, PAGE_SHIFT);
            self.asm.orr(different, different, tag, true);
        }
        if alignment > 1 {
            // The bits that have to be zero, at the top, where a page number has none.
            let to_the_top = u64::BITS - alignment.trailing_zeros();
            self.asm.orr_lsl(different, different, start, to_the_top);
        }
        let (entry, hit) = (self.asm.label(), self.asm.label());
        self.asm.cbnz(different, entry, true);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
        self.asm.bind(hit);
        self.displaced_probes.push(DisplacedProbe {
            entry,
            hit,
            miss,
            start,
            offset,
            stores,
            alignment,
            stack_entry: true,
        });
    }

    /// The out-of-line halves of `probe_either_page` and `probe_stack_entry`.
    fn emit_displaced_probes(&mut self) {
        let mut displaced_probes = core::mem::take(&mut self.displaced_probes);
        for probe in displaced_probes.drain(..) {
            self.asm.bind(probe.entry);
            #[cfg(jit_profile)]
            self.profile_begin(None, "displaced probe");
            self.asm.mov(SCRATCH_A, probe.start);
            self.add_displacement(SCRATCH_C, probe.start, probe.offset, SCRATCH_C);
            let stubs = if probe.stack_entry {
                &self.addrs.stack_refill
            } else {
                &self.addrs.displaced_probe
            };
            let stubs = &stubs[probe.stores as usize];
            let stub = stubs[probe.alignment.trailing_zeros() as usize];
            self.asm.bl_leaf(stub.address());
            self.asm.cbnz(SCRATCH_C, probe.miss, true);
            self.asm.b(probe.hit);
        }
        self.displaced_probes = displaced_probes;
    }

    /// The end of `tlb_probe_tagged`: under `ordered_memory`, the accesses `ldar`/`stlr` cannot
    /// make at the address in `address` go to `slow`: a guest address with the addend that makes
    /// it the host's, or the host address itself.
    fn tlb_probe_alignment(&mut self, address: u32, addend: Option<u32>, size: u8, slow: Label) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Probe);
        let page = SCRATCH_C;
        if self.ordered_memory && size > 1 && size <= MAX_ORDERED_ACCESS_BYTES {
            // `ldar` and `stlr` fault on a misaligned address, so such an access takes the slow
            // path, where the interpreter's accessor copes with it. Wider (vector) accesses are
            // plain `ldr q`/`str q` with a barrier, which take any alignment: x86 does not make
            // them atomic either, and glibc's string functions load unaligned vectors all the
            // time (with threads every one of them went to the interpreter).
            self.and_constant(page, address, size as u64 - 1);
            if self.lse2 {
                // FEAT_LSE2 takes a misaligned `ldapr`/`stlr` that stays inside one 16-byte
                // granule, single-copy atomic, and faults across one: only those go out of line.
                // Aligned accesses, nearly all of them, still pass on the first test.
                let aligned = self.asm.label();
                self.asm.cbz(page, aligned, true);
                // The host's granules: guest RAM need not start at one.
                let host = match addend {
                    Some(addend) => {
                        self.asm.add(page, address, addend, true);
                        page
                    }
                    None => address,
                };
                self.and_constant(page, host, LSE2_GRANULE_BYTES - 1);
                self.asm.add_imm(page, page, size as u32 - 1, true);
                self.and_constant(page, page, LSE2_GRANULE_BYTES);
                self.asm.cbnz(page, slow, true);
                self.asm.bind(aligned);
            } else {
                self.asm.cbnz(page, slow, true);
            }
        }
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// A guest prefetch as the host's: `prfm` on the host address when the read side of the soft
    /// TLB has the page, nothing otherwise. A prefetch never faults and
    /// changes no architectural state, so a miss (an unmapped page, MMIO, a non-canonical
    /// address) just skips it, without a page walk. The hint maps to the nearest host level:
    /// NTA to a streaming L1 prefetch, T0/T1/T2 to L1/L2/L3, prefetchw to a store prefetch.
    fn prefetch(&mut self, insn: &Insn, next_rip: u64) {
        const PREFETCH_GROUP: u16 = 0x118;
        const PREFETCHW_REG: u8 = 1;
        let operation = match (insn.op, insn.reg) {
            (PREFETCH_GROUP, 0) => PRFM_LOAD_L1_STREAM,
            (PREFETCH_GROUP, 1) => PRFM_LOAD_L1_KEEP,
            (PREFETCH_GROUP, 2) => PRFM_LOAD_L2_KEEP,
            (PREFETCH_GROUP, 3) => PRFM_LOAD_L3_KEEP,
            (_, PREFETCHW_REG) => PRFM_STORE_L1_KEEP,
            _ => PRFM_LOAD_L1_KEEP,
        };
        let skip = self.asm.label();
        self.effective_address(insn, next_rip, ADDRESS);
        if self.direct() {
            self.check_address(ADDRESS, skip);
            self.asm.prfm(operation, ADDRESS);
            self.asm.bind(skip);
            return;
        }
        self.tlb_probe_any_alignment(1, TLB_TAG_READ_OFFSET, skip);
        self.asm.add(SCRATCH_B, ADDRESS, SCRATCH_B, true);
        self.asm.prfm(operation, SCRATCH_B);
        self.asm.bind(skip);
    }

    /// The ordered (`ordered_memory`) load of a guest load: `ldapr` where the host has it, else
    /// `ldar`. Every guest store is an `stlr`, so `ldar`'s extra RCsc order (an earlier `stlr`
    /// visible before the load) is store-to-load order, the one thing x86 TSO does not promise.
    /// Locked instructions, fences and a failed cmpxchg get that order from their own `dmb ish`
    /// (`full_barrier_after_locked_access`) or, as LSE atomics, from their acquire-release, not
    /// from this load. Cost: the QEMU fork measured
    /// `ldar` at about 9x `ldapr` in load streams on Oryon and the same on Apple cores.
    fn load_acquire(&mut self, dst: u32, base: u32, size: u8) {
        let rcpc = self.rcpc;
        self.asm.write_pinned(|asm| {
            if rcpc {
                asm.ldapr(dst, base, size);
            } else {
                asm.ldar(dst, base, size);
            }
        });
    }

    /// Loads `size` bytes at `ADDRESS` into `dst` (zero- or sign-extended to 64 bits). The slow
    /// path preserves the host flags, x0, x1, `ADDRESS`, `VALUE` and `SAVED_EXTRA` but, being a
    /// call, no other scratch register.
    fn mem_load(&mut self, dst: u32, size: u8, signed: bool, insn_index: u32, rip: u64) {
        let extension = if signed {
            Extension::SignTo64
        } else {
            Extension::Zero
        };
        self.load_access(dst, size, extension, insn_index, rip, false);
    }

    /// Loads the `size`-byte memory operand of `insn` straight into guest register `reg` (bits
    /// 15:8 of it with `high`), as an instruction of operand size `operand_size` writes it. A fault leaves the
    /// register alone.
    #[allow(clippy::too_many_arguments)]
    fn load_to_gpr(
        &mut self,
        insn: &Insn,
        next_rip: u64,
        reg: u8,
        high: bool,
        operand_size: u8,
        size: u8,
        extension: Extension,
        insn_index: u32,
        rip: u64,
    ) {
        if operand_size < 4 {
            self.load_operand_extended(insn, next_rip, VALUE, size, extension, insn_index, rip);
            self.write_reg(reg, high, operand_size, VALUE);
            return;
        }
        let target = self.gpr_target(reg);
        self.load_operand_extended(insn, next_rip, target, size, extension, insn_index, rip);
    }

    /// Extends the low `size` bytes of `register` in place, as `load_access` would have.
    fn extend_loaded(asm: &mut Asm, register: u32, size: u8, extension: Extension) {
        let is64 = match extension {
            Extension::Zero => return,
            Extension::SignTo32 => false,
            Extension::SignTo64 => true,
        };
        match size {
            1 => asm.sxtb(register, register, is64),
            2 => asm.sxth(register, register, is64),
            4 if is64 => asm.sxtw(register, register),
            _ => {}
        }
    }

    fn load_access(
        &mut self,
        dst: u32,
        size: u8,
        extension: Extension,
        insn_index: u32,
        rip: u64,
        stack: bool,
    ) {
        let transfer = Transfer::Load { dst, extension };
        self.single_access(
            ADDRESS,
            transfer,
            size,
            SpanCheck::Whole,
            stack,
            stack,
            insn_index,
            rip,
        );
    }

    /// Stores the low `size` bytes of `VALUE` to `ADDRESS`. A store to a page holding translated
    /// code always misses the write tag; the slow path then invalidates those blocks
    /// (`Cpu::code_written`) and sets `block_exit_requested`, which must be polled after the
    /// instruction (`defer_code_check`).
    fn mem_store(&mut self, size: u8, insn_index: u32, rip: u64) {
        self.mem_store_from(VALUE, size, insn_index, rip);
    }

    /// `mem_store` of the low bytes of `value`: a pinned guest register, xzr or a scratch register
    /// the probe leaves alone (not `ADDRESS` or `SCRATCH_A..C`). Unlike `mem_store` it does not
    /// keep `VALUE`: the slow path moves `value` there for the thunk.
    fn mem_store_from(&mut self, value: u32, size: u8, insn_index: u32, rip: u64) {
        self.store_access(value, size, insn_index, rip, false);
    }

    fn store_access(&mut self, value: u32, size: u8, insn_index: u32, rip: u64, stack: bool) {
        let transfer = Transfer::Store { value };
        self.single_access(
            ADDRESS,
            transfer,
            size,
            SpanCheck::Whole,
            stack,
            stack,
            insn_index,
            rip,
        );
    }

    /// One access at the guest address in host register `address` (`ADDRESS` or a pinned guest
    /// register), behind a probe of its own, of the stack entry if `stack_entry`. `stack` marks an
    /// implicit stack access, whose address is a multiple of the size but for odd code.
    #[allow(clippy::too_many_arguments)]
    fn single_access(
        &mut self,
        address: u32,
        transfer: Transfer,
        size: u8,
        check: SpanCheck,
        stack: bool,
        stack_entry: bool,
        insn_index: u32,
        rip: u64,
    ) {
        debug_assert!(check != SpanCheck::Aligned, "needs an out-of-line probe");
        if self.direct() {
            self.direct_single_access(address, transfer, size, stack, insn_index, rip);
            return;
        }
        let last = if check == SpanCheck::Whole {
            size as i64 - 1
        } else {
            0
        };
        if let Transfer::HostAddress {
            stores,
            alignment,
            slow,
        } = transfer
        {
            let host = self.single_host_address(
                address,
                check,
                size,
                stores,
                alignment,
                stack_entry,
                slow,
            );
            self.finish_host_address(host);
            return;
        }
        if cfg!(test)
            && let Transfer::Load { dst, .. } = transfer
        {
            assert!(
                !self.pending_flags.is_some_and(|pending| pending.reads(dst)),
                "a load over a register the deferred flag record names"
            );
        }
        // For the slow path, which branches off before the transfer.
        let flags = self.pending_flags;
        let entry = self.asm.label();
        let resume = self.asm.label();
        let (tag, access) = match transfer {
            Transfer::HostAddress { .. } => unreachable!("handled above"),
            Transfer::Load { dst, extension } => (
                TLB_TAG_READ_OFFSET,
                SlowAccess::Load {
                    dst,
                    size,
                    extension,
                    stack,
                },
            ),
            Transfer::Store { value } => (
                TLB_TAG_WRITE_OFFSET,
                SlowAccess::Store {
                    value,
                    size,
                    stack,
                    code_check: None,
                },
            ),
        };
        let stores = transfer.stores();
        if stack_entry && stack {
            self.probe_stack_entry(address, 0, stores, entry, size as u64);
        } else {
            if stack_entry {
                self.probe_stack_entry(address, last, stores, entry, 1);
            } else {
                self.probe_page(address, address, last, tag, entry, 0, 1);
            }
            if check == SpanCheck::Whole {
                self.tlb_probe_alignment(address, Some(SCRATCH_B), size, entry);
            }
        }
        self.probed_transfer(address, transfer, size);
        self.asm.bind(resume);
        self.slow_paths.push(SlowPath {
            entry,
            resume,
            access,
            address,
            offset: 0,
            extra_claimed: self.extra_is_claimed(),
            insn_index,
            rip,
            flags,
            lanes: self.vector_cache.lanes,
            resume_lanes: self.vector_cache.lanes,
            keeps_nzcv: false,
        });
    }

    /// The access to the guest address in `address` after a probe left the addend in `SCRATCH_B`.
    fn probed_transfer(&mut self, address: u32, transfer: Transfer, size: u8) {
        // addend = host page - guest page, so the host address is `address` + addend.
        if self.ordered_memory {
            self.asm.add(SCRATCH_B, address, SCRATCH_B, true);
            match transfer {
                Transfer::Load { dst, extension } => {
                    self.load_acquire(dst, SCRATCH_B, size);
                    self.asm
                        .write_pinned(|asm| Self::extend_loaded(asm, dst, size, extension));
                }
                Transfer::Store { value } => self.asm.stlr(value, SCRATCH_B, size),
                Transfer::HostAddress { .. } => {}
            }
        } else {
            match transfer {
                Transfer::Load { dst, extension } => self.asm.write_pinned(|asm| {
                    if extension == Extension::SignTo32 && size < 4 {
                        asm.ldrs_w_r(dst, address, SCRATCH_B, size);
                    } else {
                        let signed = extension == Extension::SignTo64;
                        asm.ldr_r(dst, address, SCRATCH_B, size, signed);
                    }
                }),
                Transfer::Store { value } => self.asm.str_r(value, address, SCRATCH_B, size),
                Transfer::HostAddress { .. } => {}
            }
        }
    }

    /// The access at `host + offset`, in the range of a translation.
    fn translated_transfer(&mut self, host: u32, offset: i64, transfer: Transfer, size: u8) {
        if self.ordered_memory {
            let in_place = self.rcpc2 && Asm::ordered_offset_fits(offset);
            if !in_place {
                self.add_displacement(SCRATCH_B, host, offset, SCRATCH_B);
            }
            match transfer {
                Transfer::Load { dst, extension } if in_place => self.asm.write_pinned(|asm| {
                    if extension == Extension::SignTo32 && size < 4 {
                        asm.ldapurs_w(dst, host, offset, size);
                    } else {
                        asm.ldapur(dst, host, offset, size, extension == Extension::SignTo64);
                    }
                }),
                Transfer::Load { dst, extension } => {
                    self.load_acquire(dst, SCRATCH_B, size);
                    self.asm
                        .write_pinned(|asm| Self::extend_loaded(asm, dst, size, extension));
                }
                Transfer::Store { value } if in_place => {
                    self.asm.stlur(value, host, offset, size);
                }
                Transfer::Store { value } => self.asm.stlr(value, SCRATCH_B, size),
                Transfer::HostAddress { .. } => unreachable!("`guest_access` makes it"),
            }
            return;
        }
        // An alignment check puts `host` below the range (`translation_slot`), so the far end can
        // be further than the 255 bytes an unscaled offset reaches.
        let (host, offset) = if Asm::offset_fits(offset, size) {
            (host, offset)
        } else {
            self.add_displacement(SCRATCH_B, host, offset, SCRATCH_B);
            (SCRATCH_B, 0)
        };
        match transfer {
            Transfer::Load { dst, extension } => self.asm.write_pinned(|asm| {
                if extension == Extension::SignTo32 && size < 4 {
                    asm.ldrs_w_at(dst, host, offset, size);
                } else {
                    asm.ldr_at(dst, host, offset, size, extension == Extension::SignTo64);
                }
            }),
            Transfer::Store { value } => self.asm.str_at(value, host, offset, size),
            Transfer::HostAddress { .. } => unreachable!("`guest_access` makes it"),
        }
    }

    /// Whether the access can go through `held`: it is in the range, with the rights, and, for an
    /// ordered one, known to be at an address `ldapr` and `stlr` take.
    fn can_use(
        &self,
        held: &Translation,
        address: GuestAddress,
        transfer: &Transfer,
        size: u8,
    ) -> bool {
        const HALF_GRANULE: i64 = LSE2_GRANULE_BYTES as i64 / 2;
        if !held.covers(address, size, transfer.stores()) {
            return false;
        }
        if !self.ordered_memory || matches!(transfer, Transfer::HostAddress { .. }) {
            return true;
        }
        let offset = address.displacement.wrapping_sub(held.origin);
        let size = size as i64;
        held.alignment as i64 >= size && offset.rem_euclid(size) == 0
            || self.lse2
                && held.alignment as i64 >= HALF_GRANULE
                && offset.rem_euclid(HALF_GRANULE) + size <= HALF_GRANULE
    }

    fn span_check(&self, address: GuestAddress, transfer: &Transfer, size: u8) -> SpanCheck {
        let naturally_placed = address.displacement.rem_euclid(size as i64) == 0;
        let host_address = matches!(transfer, Transfer::HostAddress { .. });
        if size == 1 {
            SpanCheck::Nothing
        } else if address.key == AddressKey::Page {
            let start = address.displacement as u64 & PAGE_MASK;
            let whole = start + size as u64 <= PAGE_MASK + 1;
            if whole && (naturally_placed || host_address || !self.ordered_memory) {
                SpanCheck::Nothing
            } else {
                SpanCheck::Whole
            }
        } else if host_address {
            SpanCheck::Whole
        } else if self.ordered_memory || address.key == STACK && naturally_placed {
            // Compilers keep rsp a multiple of 8. Elsewhere unaligned accesses are common enough
            // (`memcpy`, hashing) that an unordered one had better take them in line.
            SpanCheck::Aligned
        } else {
            SpanCheck::Whole
        }
    }

    /// Loads `size` bytes at `address` into `dst`. `dst` is a scratch register or a pinned guest
    /// register, which is written only if the load succeeds. The host flags survive; `ADDRESS`
    /// and the other scratch registers do not. The registers `address` names must hold what they
    /// did before the instruction: a slow path computes the address again.
    fn load_at(
        &mut self,
        address: GuestAddress,
        dst: u32,
        size: u8,
        extension: Extension,
        insn_index: u32,
        rip: u64,
    ) {
        let transfer = Transfer::Load { dst, extension };
        self.guest_access(address, transfer, size, false, insn_index, rip);
    }

    /// Stores the low `size` bytes of `value` (see `Transfer::Store`) at `address`; otherwise as
    /// `load_at`. The instruction then needs `defer_code_check`.
    fn store_at(&mut self, address: GuestAddress, value: u32, size: u8, insn_index: u32, rip: u64) {
        let transfer = Transfer::Store { value };
        self.guest_access(address, transfer, size, false, insn_index, rip);
    }

    /// `load_at` for the memory operand of `insn`, any that `memory_inlinable` takes,
    /// zero-extended.
    #[allow(clippy::too_many_arguments)]
    fn load_operand(
        &mut self,
        insn: &Insn,
        next_rip: u64,
        dst: u32,
        size: u8,
        insn_index: u32,
        rip: u64,
    ) {
        self.load_operand_extended(insn, next_rip, dst, size, Extension::Zero, insn_index, rip);
    }

    #[allow(clippy::too_many_arguments)]
    fn load_operand_extended(
        &mut self,
        insn: &Insn,
        next_rip: u64,
        dst: u32,
        size: u8,
        extension: Extension,
        insn_index: u32,
        rip: u64,
    ) {
        match GuestAddress::of_operand(insn, next_rip) {
            Some(address) => self.load_at(address, dst, size, extension, insn_index, rip),
            None => {
                self.effective_address(insn, next_rip, ADDRESS);
                self.load_access(dst, size, extension, insn_index, rip, false);
            }
        }
    }

    /// `store_at` for the memory operand of `insn`.
    fn store_operand(
        &mut self,
        insn: &Insn,
        next_rip: u64,
        value: u32,
        size: u8,
        insn_index: u32,
        rip: u64,
    ) {
        match GuestAddress::of_operand(insn, next_rip) {
            Some(address) => self.store_at(address, value, size, insn_index, rip),
            None => {
                self.effective_address(insn, next_rip, ADDRESS);
                self.mem_store_from(value, size, insn_index, rip);
            }
        }
    }

    /// Points `SCRATCH_B` at the host address of the `size`-byte memory operand of `insn`, for a
    /// read or (`stores`) a write that the caller makes. What the TLB does not have, a page
    /// crossing and an address that is not a multiple of `alignment` go to `slow`, an
    /// interpreter fallback of the whole instruction. Clobbers `ADDRESS` and `SCRATCH_A..C`.
    fn host_address(
        &mut self,
        insn: &Insn,
        next_rip: u64,
        size: u8,
        stores: bool,
        alignment: u64,
        slow: Label,
    ) -> HostAddress {
        let transfer = Transfer::HostAddress {
            stores,
            alignment,
            slow,
        };
        let (insn_index, rip) = self.current;
        if let Some(address) = GuestAddress::of_operand(insn, next_rip) {
            return self.guest_access(address, transfer, size, false, insn_index, rip);
        }
        self.effective_address(insn, next_rip, ADDRESS);
        if self.direct() {
            self.check_address(ADDRESS, slow);
            self.direct_operand(ADDRESS, size, stores, alignment, slow);
            return HostAddress::Guest(ADDRESS);
        }
        let check = SpanCheck::Whole;
        self.single_host_address(ADDRESS, check, size, stores, alignment, false, slow)
    }

    /// Puts all of `host` in `SCRATCH_B`.
    fn finish_host_address(&mut self, host: HostAddress) {
        match host {
            HostAddress::Whole => {}
            HostAddress::Sum(base) => self.asm.add(SCRATCH_B, base, SCRATCH_B, true),
            HostAddress::Guest(address) => self.asm.mov(SCRATCH_B, address),
        }
    }

    /// Probes for the guest address in `address` alone; a miss or a misaligned one goes to `slow`.
    #[allow(clippy::too_many_arguments)]
    fn single_host_address(
        &mut self,
        address: u32,
        check: SpanCheck,
        size: u8,
        stores: bool,
        alignment: u64,
        stack_entry: bool,
        slow: Label,
    ) -> HostAddress {
        let tag = if stores {
            TLB_TAG_WRITE_OFFSET
        } else {
            TLB_TAG_READ_OFFSET
        };
        // An address that is a multiple of the size has its last byte in the same page.
        let last = if check == SpanCheck::Whole && alignment < size as u64 {
            size as i64 - 1
        } else {
            0
        };
        debug_assert!(
            last == 0 || alignment == 1,
            "the compare is with the last byte"
        );
        if stack_entry {
            self.probe_stack_entry(address, last, stores, slow, alignment);
        } else {
            self.probe_either_page(address, last, tag, slow, alignment);
        }
        HostAddress::Sum(address)
    }

    /// Branches to `slow` unless `address` is a multiple of `alignment`, a power of two up to a zmm
    /// register's size: the guest address, for the host's may not be when it is
    /// (`Translation::alignment`). Clobbers `SCRATCH_A`.
    fn require_alignment(&mut self, address: GuestAddress, alignment: u64, slow: Label) {
        let displacement = address.displacement & (alignment as i64 - 1);
        let low = match address.key {
            // The block's page is aligned to more than any operand.
            AddressKey::Page
            | AddressKey::Registers {
                base: None,
                index: None,
            } => {
                if displacement != 0 {
                    self.asm.b(slow);
                }
                return;
            }
            AddressKey::Registers {
                base: Some(base),
                index: None,
            } if displacement == 0 => pinned_host(base),
            key => {
                self.compute_address(GuestAddress { key, displacement }, SCRATCH_A);
                SCRATCH_A
            }
        };
        self.and_constant(SCRATCH_A, low, alignment - 1);
        self.asm.cbnz(SCRATCH_A, slow, true);
    }

    /// One guest access, through a translation the block holds, or with a probe that makes one
    /// when later accesses can use it (`probe_groups::plan`), or with its own.
    fn guest_access(
        &mut self,
        address: GuestAddress,
        transfer: Transfer,
        size: u8,
        stack: bool,
        insn_index: u32,
        rip: u64,
    ) -> HostAddress {
        if let Transfer::Load { dst, .. } = transfer {
            // Before the paths split, so that all of them reach the end with the same record pending.
            self.release_host(dst);
        }
        if self.direct() {
            return self.direct_access(address, transfer, size, stack, insn_index, rip);
        }
        self.sync_translations();
        let held = self.translations.iter().position(|held| {
            held.as_ref()
                .is_some_and(|held| self.can_use(held, address, &transfer, size))
        });
        let entry = self.asm.label();
        let (slot, missed) = match held {
            Some(slot) => {
                #[cfg(jit_profile)]
                let outer = self.asm.enter_role(Role::Probe);
                self.asm.cbz(TRANSLATION_HOSTS[slot], entry, true);
                #[cfg(jit_profile)]
                self.asm.leave_role(outer);
                (slot, None)
            }
            None => match self.translation_slot(address, &transfer, size, insn_index) {
                Some((slot, translation)) => {
                    self.make_translation(slot, translation, entry);
                    (slot, Some(TRANSLATION_HOSTS[slot]))
                }
                None => {
                    let register = self.address_register(address);
                    let check = self.span_check(address, &transfer, size);
                    let stack_entry = address.key == STACK;
                    if let Transfer::HostAddress {
                        stores,
                        alignment,
                        slow,
                    } = transfer
                    {
                        return self.single_host_address(
                            register,
                            check,
                            size,
                            stores,
                            alignment,
                            stack_entry,
                            slow,
                        );
                    }
                    if check != SpanCheck::Aligned {
                        self.single_access(
                            register,
                            transfer,
                            size,
                            check,
                            stack,
                            stack_entry,
                            insn_index,
                            rip,
                        );
                        return HostAddress::Whole;
                    }
                    let tag = if transfer.stores() {
                        TLB_TAG_WRITE_OFFSET
                    } else {
                        TLB_TAG_READ_OFFSET
                    };
                    if stack_entry {
                        let stores = transfer.stores();
                        self.probe_stack_entry(register, 0, stores, entry, size as u64);
                    } else {
                        self.probe_page(register, register, 0, tag, entry, 0, size as u64);
                    }
                    self.probed_transfer(register, transfer, size);
                    let resume = self.asm.label();
                    self.asm.bind(resume);
                    self.unmerged_accesses.push(UnmergedAccess {
                        entry,
                        resume,
                        address,
                        transfer,
                        size,
                        stack,
                        insn_index,
                        rip,
                        missed: None,
                        extra_claimed: self.extra_is_claimed(),
                        flags: self.pending_flags,
                        lanes: self.vector_cache.lanes,
                        code_check: None,
                    });
                    return HostAddress::Whole;
                }
            },
        };
        let mut translation = self.translations[slot].expect("just found or made");
        translation.expected_uses = translation
            .expected_uses
            .saturating_sub(probe_groups::CERTAIN);
        let offset = address.displacement.wrapping_sub(translation.origin);
        let host = TRANSLATION_HOSTS[slot];
        match transfer {
            Transfer::HostAddress {
                alignment, slow, ..
            } => {
                #[cfg(jit_profile)]
                let outer = self.asm.enter_role(Role::Probe);
                let whole = offset & (alignment as i64 - 1) == 0;
                if !whole || translation.alignment < alignment {
                    self.require_alignment(address, alignment, slow);
                    if whole {
                        translation.alignment = alignment;
                    }
                }
                self.add_displacement(SCRATCH_B, host, offset, SCRATCH_B);
                #[cfg(jit_profile)]
                self.asm.leave_role(outer);
            }
            _ => self.translated_transfer(host, offset, transfer, size),
        }
        self.translations[slot] = Some(translation);
        let resume = self.asm.label();
        self.asm.bind(resume);
        self.unmerged_accesses.push(UnmergedAccess {
            entry,
            resume,
            address,
            transfer,
            size,
            stack,
            insn_index,
            rip,
            missed,
            extra_claimed: self.extra_is_claimed(),
            flags: self.pending_flags,
            lanes: self.vector_cache.lanes,
            code_check: None,
        });
        HostAddress::Whole
    }

    /// The host register that holds `address`: a pinned base register itself, else `ADDRESS`,
    /// computed there.
    fn address_register(&mut self, address: GuestAddress) -> u32 {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Address);
        let register = match address {
            GuestAddress {
                key:
                    AddressKey::Registers {
                        base: Some(base),
                        index: None,
                    },
                displacement: 0,
            } => pinned_host(base),
            _ => {
                self.compute_address(address, ADDRESS);
                ADDRESS
            }
        };
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
        register
    }

    /// The translation the access should make for others to use, and in which slot.
    fn translation_slot(
        &self,
        address: GuestAddress,
        transfer: &Transfer,
        size: u8,
        insn_index: u32,
    ) -> Option<(usize, Translation)> {
        let index = insn_index as usize;
        let stores = transfer.stores();
        let group = probe_groups::plan(
            self.insns, &self.rips, &self.plan, index, address, size, stores,
        );
        if !group.is_worthwhile() {
            return None;
        }
        // The one with the least left to do; a worse trade is not made.
        let uses = |slot: usize| self.translations[slot].map_or(0, |held| held.expected_uses);
        let extra_claimed = self.extra_is_claimed();
        let slot = (0..TRANSLATION_HOSTS.len())
            .filter(|&slot| !(extra_claimed && TRANSLATION_HOSTS[slot] == SAVED_EXTRA))
            .min_by_key(|&slot| (uses(slot), self.translations[slot].is_some()))?;
        if uses(slot) >= group.reuse {
            return None;
        }
        // The register holds an address that is aligned whenever the widest access is: then one
        // check serves every access at a multiple of its size from it.
        let (alignment, aligned_displacement) = match (*transfer, group.widest) {
            (Transfer::HostAddress { alignment, .. }, _) if alignment > 1 => {
                (alignment as i64, address.displacement)
            }
            (_, (size, displacement)) if self.ordered_memory => (size as i64, displacement),
            _ => (1, 0),
        };
        // From the key's own value where that is near enough: no `add` for the first address,
        // and the range checked grows by the distance.
        let whole = -probe_groups::GROUP_BYTES..probe_groups::GROUP_BYTES;
        let from_key = address.key != AddressKey::Page
            && whole.contains(&group.low)
            && whole.contains(&group.high)
            && (group.low >= 0 || group.high <= 0)
            && aligned_displacement.rem_euclid(alignment) == 0;
        let origin = if from_key {
            0
        } else {
            let past = group.low.wrapping_sub(aligned_displacement);
            group.low.checked_sub(past.rem_euclid(alignment))?
        };
        let translation = Translation {
            key: address.key,
            origin,
            low: group.low,
            high: group.high,
            writable: group.stores,
            alignment: alignment as u64,
            // The access that makes it takes one off again.
            expected_uses: group.reuse + probe_groups::CERTAIN,
        };
        self.can_use(&translation, address, transfer, size)
            .then_some((slot, translation))
    }

    /// Probes for `translation` and puts the host address in slot `slot`, or branches to `miss`,
    /// which must zero the register.
    fn make_translation(&mut self, slot: usize, translation: Translation, miss: Label) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::Probe);
        let host = TRANSLATION_HOSTS[slot];
        let Translation {
            key,
            origin,
            low,
            high,
            writable,
            alignment,
            ..
        } = translation;
        let start = self.address_register(GuestAddress {
            key,
            displacement: origin,
        });
        let other_end = if low < origin {
            low - origin
        } else {
            high - origin
        };
        // Down to a multiple of the alignment, which stays in the page of an aligned range.
        let other_end = other_end & !(alignment as i64 - 1);
        let tag = if writable {
            TLB_TAG_WRITE_OFFSET
        } else {
            TLB_TAG_READ_OFFSET
        };
        if key == STACK && other_end >= 0 {
            self.probe_stack_entry(start, other_end, writable, miss, alignment);
        } else {
            self.probe_either_page(start, other_end, tag, miss, alignment);
        }
        self.asm.add(host, start, SCRATCH_B, true);
        self.asm.written &= !(1 << host);
        self.translation_hosts_used |= 1 << host;
        self.translations[slot] = Some(translation);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// Forgets the translations that the code emitted since the last time made wrong: it wrote
    /// their host register or a guest register of their address, or called out, which clobbers
    /// the registers and may change the TLB.
    fn sync_translations(&mut self) {
        self.sync_translations_after(&[]);
    }

    /// `sync_translations` after the instructions `steps` as a whole, which keeps the
    /// translations through registers they only moved by a constant.
    fn sync_translations_after(&mut self, steps: &[Insn]) {
        let written = core::mem::take(&mut self.asm.written);
        self.written_this_instruction |= written;
        let mut guest_written = 0u16;
        let calls = core::mem::replace(&mut self.translations_calls, self.asm.calls);
        if self.direct() {
            self.sync_checked_bases(written, calls != self.asm.calls, steps);
        }
        if calls != self.asm.calls {
            self.translations = Default::default();
            return;
        }
        if self.translations.iter().all(Option::is_none) {
            return;
        }
        for register in 0..u16::BITS as u8 {
            guest_written |= ((written >> pinned_host(register) & 1) as u16) << register;
        }
        for (slot, held) in self.translations.iter_mut().enumerate() {
            let Some(translation) = held else {
                continue;
            };
            let mut moved = 0i64;
            let mut changed = written >> TRANSLATION_HOSTS[slot] & 1 != 0;
            for register in 0..u16::BITS as u8 {
                if guest_written >> register & 1 == 0 || !translation.key.reads(register) {
                    continue;
                }
                // Only a register whose write shows up here has moved since the translation was
                // last right.
                changed |= steps.is_empty();
                for insn in steps {
                    match probe_groups::constant_step(insn) {
                        Some((stepped, step)) if stepped == register => {
                            moved = moved.wrapping_add(translation.key.shift(register, step));
                        }
                        _ => changed = true,
                    }
                }
            }
            let shifted = [translation.origin, translation.low, translation.high]
                .map(|displacement| displacement.checked_sub(moved));
            match shifted {
                [Some(origin), Some(low), Some(high)] if !changed => {
                    (translation.origin, translation.low, translation.high) = (origin, low, high);
                }
                _ => *held = None,
            }
        }
    }

    /// The host registers that hold a translation, one bit each.
    fn held_translations(&self) -> u64 {
        core::iter::zip(TRANSLATION_HOSTS, &self.translations)
            .filter(|(_, held)| held.is_some())
            .map(|(host, _)| 1 << host)
            .sum()
    }

    /// After a call on an out-of-line path that comes back into the block: the translations are
    /// gone (`Translation`).
    fn zero_translations(&mut self) {
        self.zero_translations_but(false);
    }

    /// `zero_translations` in the middle of an instruction, which leaves `SAVED_EXTRA` alone when
    /// the lowering has a value there (and so no translation).
    fn zero_translations_but(&mut self, extra_claimed: bool) {
        for host in TRANSLATION_HOSTS {
            if self.translation_hosts_used >> host & 1 != 0
                && !(extra_claimed && host == SAVED_EXTRA)
            {
                self.asm.mov(host, XZR);
            }
        }
    }

    /// Whether the current instruction has written `SAVED_EXTRA`: a value it wants back after a
    /// memory access, which must then neither make a translation there nor zero it on its slow
    /// path. The translation the register held is gone by the end of the instruction either way.
    fn extra_is_claimed(&self) -> bool {
        (self.asm.written | self.written_this_instruction) >> SAVED_EXTRA & 1 != 0
    }

    /// The accesses whose translation is zero, each with its own probe. Adds slow paths.
    fn emit_unmerged_accesses(&mut self) {
        let assumptions = core::mem::take(&mut self.unmerged_assumptions);
        let mut accesses = core::mem::take(&mut self.unmerged_accesses);
        for (index, unmerged) in accesses.drain(..).enumerate() {
            self.asm.bind(unmerged.entry);
            #[cfg(jit_profile)]
            self.profile_begin(None, "unmerged access");
            if let Some(host) = unmerged.missed {
                self.asm.mov(host, XZR);
            }
            // Still pending here, as at `resume`; only the slow path below stores it.
            self.pending_flags = unmerged.flags;
            self.vector_cache.lanes = unmerged.lanes;
            let register = self.address_register(unmerged.address);
            self.single_access(
                register,
                unmerged.transfer,
                unmerged.size,
                SpanCheck::Whole,
                unmerged.stack,
                // The stack entry has been tried, or the range is in two pages, and its accesses
                // would take turns at the entry.
                false,
                unmerged.insn_index,
                unmerged.rip,
            );
            if let Transfer::Store { .. } | Transfer::Load { .. } = unmerged.transfer
                && let Some(slow) = self.slow_paths.last_mut()
            {
                slow.extra_claimed = unmerged.extra_claimed;
                if let SlowAccess::Store { code_check, .. } = &mut slow.access {
                    *code_check = unmerged.code_check;
                }
            }
            self.asm.b(unmerged.resume);
            // For the slow path the access added; `HostAddress` adds none.
            self.slow_path_assumptions.resize(
                self.slow_paths.len(),
                assumptions.get(index).copied().unwrap_or_default(),
            );
        }
        self.unmerged_accesses = accesses;
        self.unmerged_assumptions = assumptions;
        self.pending_flags = None;
        self.vector_cache.lanes = LaneState::default();
    }

    /// CET: in a block for code with a shadow stack (`shadow_stack`; otherwise nothing), pushes
    /// the return address `return_rip` on it too. The access probes the TLB for the shadow-stack
    /// write tag (`TLB_TAG_SHADOW_STACK`); on a miss the interpreter runs the whole call again
    /// (`SlowAccess::ExecAndLeave`), walking, faulting or filling the tag. That is only right
    /// while nothing of the call is committed: emit this after the ordinary push's store and
    /// before rsp is written. Keeps `ADDRESS` (through x0); leaves the return address in `VALUE`.
    fn shadow_stack_push(&mut self, return_rip: u64, insn_index: u32, rip: u64) {
        if !self.shadow_stack {
            return;
        }
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::ShadowStack);
        let fallback = self.leaving_fallback(insn_index, rip);
        self.asm.mov(0, ADDRESS);
        self.shadow_stack_entry(return_rip, fallback);
        self.asm.str(ADDRESS, CPU, SSP_OFFSET);
        self.asm.mov(ADDRESS, 0);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// Stores `return_rip` in the shadow-stack entry below SSP, and leaves SSP alone. The entry's
    /// address goes to `ADDRESS`, the return address to `VALUE`.
    fn shadow_stack_entry(&mut self, return_rip: u64, fallback: Label) {
        self.rip_to(VALUE, return_rip);
        self.asm.ldr(ADDRESS, CPU, SSP_OFFSET);
        self.asm.sub_imm(ADDRESS, ADDRESS, SHADOW_STACK_ENTRY, true);
        self.tlb_probe_tagged(8, TLB_TAG_WRITE_OFFSET, fallback, TLB_TAG_SHADOW_STACK);
        if self.ordered_memory {
            self.asm.add(SCRATCH_B, ADDRESS, SCRATCH_B, true);
            self.asm.stlr(VALUE, SCRATCH_B, 8);
        } else {
            self.asm.str_r(VALUE, ADDRESS, SCRATCH_B, 8);
        }
    }

    /// Both pushes of a near call that read its target from memory, up to the write of rsp, whose
    /// value it leaves in `ADDRESS`. The return address may go over the operand
    /// (`call [rsp - 8]`), and the interpreter, or the guest after a fault, starts the call again:
    /// so the shadow stack goes first, and is not in use until SSP moves
    /// (`Cpu::push_return_address_past_operand`, which does the same).
    fn push_past_operand(&mut self, return_rip: u64, insn_index: u32, rip: u64) {
        if self.shadow_stack {
            #[cfg(jit_profile)]
            let outer = self.asm.enter_role(Role::ShadowStack);
            let fallback = self.leaving_fallback(insn_index, rip);
            self.shadow_stack_entry(return_rip, fallback);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
        }
        self.return_slot_address();
        self.rip_to(VALUE, return_rip);
        self.stack_store_slot(insn_index, rip);
        if self.shadow_stack {
            #[cfg(jit_profile)]
            let outer = self.asm.enter_role(Role::ShadowStack);
            self.asm.ldr(SCRATCH_A, CPU, SSP_OFFSET);
            self.asm
                .sub_imm(SCRATCH_A, SCRATCH_A, SHADOW_STACK_ENTRY, true);
            self.asm.str(SCRATCH_A, CPU, SSP_OFFSET);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
        }
    }

    /// `ADDRESS` = where a near call stores its return address, the new rsp.
    fn return_slot_address(&mut self) {
        self.load_gpr(ADDRESS, RSP);
        self.asm.sub_imm(ADDRESS, ADDRESS, self.stack_slot(), true);
        self.wrap_to_32_bits(ADDRESS);
    }

    /// The shadow-stack half of a near `ret` whose target is in x1: pops the shadow stack's copy
    /// and compares, leaving a mismatch (#CP) to the interpreter like a TLB miss; see
    /// `shadow_stack_push`. Keeps `ADDRESS` (through x0) and x1; clobbers `VALUE`.
    fn shadow_stack_pop(&mut self, insn_index: u32, rip: u64) {
        if !self.shadow_stack {
            return;
        }
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::ShadowStack);
        let fallback = self.leaving_fallback(insn_index, rip);
        self.asm.mov(0, ADDRESS);
        self.asm.ldr(ADDRESS, CPU, SSP_OFFSET);
        self.tlb_probe_tagged(8, TLB_TAG_WRITE_OFFSET, fallback, TLB_TAG_SHADOW_STACK);
        if self.ordered_memory {
            self.asm.add(SCRATCH_B, ADDRESS, SCRATCH_B, true);
            self.load_acquire(VALUE, SCRATCH_B, 8);
        } else {
            self.asm.ldr_r(VALUE, ADDRESS, SCRATCH_B, 8, false);
        }
        self.asm.cmp(VALUE, 1, true);
        self.asm.b_cond(NE, fallback);
        self.asm.add_imm(ADDRESS, ADDRESS, SHADOW_STACK_ENTRY, true);
        self.asm.str(ADDRESS, CPU, SSP_OFFSET);
        self.asm.mov(ADDRESS, 0);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// An out-of-line path that has the interpreter run the instruction, of which nothing may be
    /// committed, and leaves the block after it.
    fn leaving_fallback(&mut self, insn_index: u32, rip: u64) -> Label {
        let entry = self.asm.label();
        let resume = self.asm.label();
        self.slow_paths.push(SlowPath {
            entry,
            resume,
            access: SlowAccess::ExecAndLeave {
                prepaid_insns: self.prepaid_insns,
            },
            address: ADDRESS,
            offset: 0,
            // The interpreter runs the whole instruction: nothing is left to want it back.
            extra_claimed: false,
            insn_index,
            rip,
            flags: self.pending_flags,
            lanes: self.vector_cache.lanes,
            resume_lanes: self.vector_cache.lanes,
            keeps_nzcv: false,
        });
        entry
    }

    /// Bytes a push or pop moves: 8, or 4 in 32-bit code (`Flat32` has SS.B set).
    fn stack_slot(&self) -> u32 {
        if self.legacy32 { 4 } else { PUSH_POP_SIZE }
    }

    /// Truncates an offset or stack address just computed in `register` to 32 bits in 32-bit code.
    fn wrap_to_32_bits(&mut self, register: u32) {
        if self.legacy32 {
            self.asm.uxtw(register, register);
        }
    }

    /// `mem_load` of one stack slot (`stack_slot`), an implicit stack access: only the slow path
    /// differs (#SS, not #GP).
    fn stack_load_slot(&mut self, dst: u32, insn_index: u32, rip: u64) {
        let size = self.stack_slot() as u8;
        self.load_access(dst, size, Extension::Zero, insn_index, rip, true);
    }

    /// `mem_store` of one stack slot; see `stack_load_slot`.
    fn stack_store_slot(&mut self, insn_index: u32, rip: u64) {
        let size = self.stack_slot() as u8;
        self.store_access(VALUE, size, insn_index, rip, true);
    }

    /// rsp = `ADDRESS` + `popped`, the end of a near return. Uses `SCRATCH_A`.
    fn pop_from_address(&mut self, popped: u32) {
        let rsp = pinned_host(RSP);
        self.release_host(rsp);
        // A 32-bit add wraps ESP.
        let wide = !self.legacy32;
        if (popped as i64) < IMM12_LIMIT_I64 {
            self.asm
                .write_pinned(|asm| asm.add_imm(rsp, ADDRESS, popped, wide));
        } else {
            self.asm.mov_imm(SCRATCH_A, popped as u64);
            self.asm
                .write_pinned(|asm| asm.add(rsp, ADDRESS, SCRATCH_A, wide));
        }
    }

    /// Self-modifying code: after a store that may have invalidated this very block, stop before
    /// the next instruction. The store itself retired, so the exit counts `insn_index + 1`. Also
    /// stops, for nothing but no harm, when the event deadline has passed. Not for an instruction
    /// that opens an interrupt shadow (`sti`).
    fn smc_check(&mut self, insn_index: u32, next_rip: u64) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::CodeCheck);
        let exit = self.exit_after(insn_index, next_rip);
        self.asm.branch_if_bit_clear(ICOUNT, ICOUNT_SIGN_BIT, exit);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// An out-of-line exit to the run loop with instruction `insn_index` retired.
    fn exit_after(&mut self, insn_index: u32, next_rip: u64) -> Label {
        let exit = self.asm.label();
        self.smc_exits.push((
            exit,
            insn_index,
            next_rip,
            self.pending_flags,
            self.vector_cache.lanes,
        ));
        exit
    }

    /// `smc_check` for the instruction just lowered, whose slow paths are those from `first_slow`
    /// on and whose unmerged accesses those from `first_unmerged` on, without anything on its fast path. Only Rust sets `block_exit_requested`, and a store
    /// that hits the write tag writes no page holding code, so the flag needs a look only after
    /// a slow-path store: there, if it is set, what the instruction does after the store is
    /// repeated out of line and the block is left. An interpreter fallback (`SlowAccess::Exec`)
    /// needs nothing: `helper_exec` leaves the block itself. A lowering that branches after its
    /// store keeps the inline check.
    fn defer_code_check(
        &mut self,
        first_slow: usize,
        first_unmerged: usize,
        insn_index: u32,
        next_rip: u64,
    ) {
        let slow_stores = self.slow_paths[first_slow..]
            .iter()
            .filter(|slow| matches!(slow.access, SlowAccess::Store { .. }))
            .map(|slow| slow.resume);
        let unmerged_stores = self.unmerged_accesses[first_unmerged..]
            .iter()
            .filter(|unmerged| matches!(unmerged.transfer, Transfer::Store { .. }))
            .map(|unmerged| unmerged.resume);
        let movable = slow_stores.chain(unmerged_stores).all(|resume| {
            // A copy of a guest access would have no fault range.
            self.asm.movable_since(resume).is_some() && !self.faults_since(resume)
        });
        if !movable {
            self.smc_check(insn_index, next_rip);
            return;
        }
        let flags = self.pending_flags;
        let asm = &self.asm;
        let check_after = |resume: Label| {
            asm.movable_since(resume).map(|rest| CodeCheck {
                rest,
                next_rip,
                flags,
            })
        };
        for slow in &mut self.slow_paths[first_slow..] {
            if let SlowAccess::Store { code_check, .. } = &mut slow.access {
                *code_check = check_after(slow.resume);
            }
        }
        for unmerged in &mut self.unmerged_accesses[first_unmerged..] {
            if matches!(unmerged.transfer, Transfer::Store { .. }) {
                unmerged.code_check = check_after(unmerged.resume);
            }
        }
    }

    /// The end of a slow-path store: back to `resume`, or out of the block when it may have
    /// changed the code (`defer_code_check`). Keeps the host flags, which the rest of the
    /// instruction may have been given by its fast path.
    fn finish_slow_store(&mut self, check: Option<CodeCheck>, resume: Label, insn_index: u32) {
        let Some(check) = check else {
            self.asm.b(resume);
            return;
        };
        // As in `smc_check`: the call worked the limit out again on its way back.
        let leave = self.asm.label();
        self.asm.branch_if_bit_clear(ICOUNT, ICOUNT_SIGN_BIT, leave);
        self.asm.b(resume);
        self.asm.bind(leave);
        self.asm.repeat(check.rest);
        self.pending_flags = check.flags;
        self.flush_flags();
        self.set_rip(check.next_rip);
        self.exit_ok(insn_index + 1);
    }

    /// Stores the unwritten lanes of `lanes` to `Cpu`, two at a time where they are neighbours.
    /// Changes nothing the generator knows, so it also serves paths taken only sometimes.
    /// Leaves NZCV alone; clobbers `FLUSH_SCRATCH` and `VECTOR_TEMPORARY`.
    fn write_back_lanes(&mut self, lanes: &LaneState) {
        /// What `stp` of two q registers reaches from its base.
        const PAIR_REACH: core::ops::RangeInclusive<i64> =
            -64 * XMM_SIZE as i64..=63 * XMM_SIZE as i64;
        if lanes.all_written() {
            return;
        }
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::VectorMove);
        let mut stores: Vec<(u32, u32)> = (0..VECTOR_CACHE_SLOTS)
            .filter(|&slot| lanes.dirty >> slot & 1 != 0)
            .map(|slot| {
                let offset = lanes.slots[slot].expect("a dirty slot holds a lane");
                (offset as u32, VECTOR_CACHE_REGISTERS[slot])
            })
            .filter(|&(offset, _)| offset < SHA256_LANES)
            .collect();
        if let Some(state) = lanes.sha256 {
            self.write_back_sha256(lanes, state);
        }
        if lanes.zero_unwritten != 0 {
            self.asm.vec_zero(VECTOR_TEMPORARY);
            stores.extend(
                (0..u128::BITS)
                    .filter(|lane| lanes.zero_unwritten >> lane & 1 != 0)
                    .map(|lane| (XMM_OFFSET + XMM_SIZE * lane, VECTOR_TEMPORARY)),
            );
        }
        stores.sort_unstable();
        let is_pair = |k: usize| k + 1 < stores.len() && stores[k].0 + XMM_SIZE == stores[k + 1].0;
        // The q offsets of `Cpu` are out of `stp`'s reach, so pairs need an address of their
        // own, which two of them pay for.
        let mut base: Option<u32> = None;
        let mut k = 0;
        while k < stores.len() {
            let (offset, register) = stores[k];
            let reachable = |base: u32| PAIR_REACH.contains(&(offset as i64 - base as i64));
            if is_pair(k) && !base.is_some_and(reachable) {
                let mut pairs = 0;
                let mut next = k;
                while next < stores.len() {
                    pairs += is_pair(next) as u32;
                    next += 1 + is_pair(next) as usize;
                }
                base = (pairs > 1).then(|| {
                    // A 4 KiB multiple when there is one in reach: a single `add`.
                    self.lane_base(offset)
                });
            }
            match base.filter(|&base| is_pair(k) && reachable(base)) {
                Some(base) => {
                    let displacement = offset as i32 - base as i32;
                    self.asm
                        .stp_q(register, stores[k + 1].1, FLUSH_SCRATCH, displacement);
                    k += 2;
                }
                None => {
                    self.asm.str_q(register, CPU, offset);
                    k += 1;
                }
            }
        }
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// Points `FLUSH_SCRATCH` at `Cpu` offset `offset` or a little below, and returns which.
    fn lane_base(&mut self, offset: u32) -> u32 {
        const PAGE: u32 = 1 << PAGE_SHIFT;
        let base = if offset < PAGE {
            self.asm.add_imm(FLUSH_SCRATCH, CPU, offset, true);
            return offset;
        } else {
            offset / PAGE * PAGE
        };
        self.asm.add_imm_lsl12(FLUSH_SCRATCH, CPU, base / PAGE);
        if offset - base < 64 * XMM_SIZE {
            return base;
        }
        self.asm
            .add_imm(FLUSH_SCRATCH, FLUSH_SCRATCH, offset - base, true);
        offset
    }

    /// Loads the slots of `lanes` from `Cpu`, after a call that clobbered them.
    fn reload_lanes(&mut self, lanes: &LaneState) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::VectorMove);
        for (slot, offset) in lanes.slots.into_iter().enumerate() {
            if let Some(offset) = offset
                && !(SHA256_LANES..CONSTANT_LANES).contains(&(offset as u32))
            {
                self.load_slot(VECTOR_CACHE_REGISTERS[slot], offset as u32);
            }
        }
        if let Some(state) = lanes.sha256 {
            self.reload_sha256(lanes, state);
        }
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// Makes `Cpu` hold every vector lane, on the way the block goes on: the slots stay.
    fn flush_vectors(&mut self) {
        self.settle_sha256();
        let lanes = self.vector_cache.lanes;
        self.write_back_lanes(&lanes);
        self.vector_cache.lanes.mark_written();
    }

    /// `flush_vectors`, then an empty cache: for a call that may read and write any vector
    /// register, which every way through the instruction must make.
    fn forget_vector_registers(&mut self) {
        self.flush_vectors();
        self.vector_cache.clear();
    }

    /// The parts of a SHA-256 state (`Sha256State`) that are not in `Cpu`: each lane there and
    /// the host's halves it is made of, `efgh` and `abcd`, and whether of their upper halves.
    /// Halfway through four rounds the second `sha256rnds2`'s result is one of them.
    fn sha256_parts(
        lanes: &LaneState,
        state: Sha256State,
    ) -> impl Iterator<Item = (u32, u32, u32, bool)> {
        let register = |lane: Sha256Lane| {
            let slot = lanes.slot_of(lane.offset()).expect("the state's slots");
            VECTOR_CACHE_REGISTERS[slot]
        };
        let xmm = |register: u8| XMM_OFFSET + XMM_SIZE * register as u32;
        let (abcd, efgh) = (register(Sha256Lane::Abcd), register(Sha256Lane::Efgh));
        let cdgh = (xmm(state.cdgh), efgh, abcd, true);
        let (abef, next) = if state.halfway {
            let abcd_before = register(Sha256Lane::AbcdBefore);
            let efgh_before = register(Sha256Lane::EfghBefore);
            (
                (xmm(state.abef), efgh_before, abcd_before, false),
                Some((SHA256_NEXT_ROUNDS_OFFSET, efgh, abcd, false)),
            )
        } else {
            ((xmm(state.abef), efgh, abcd, false), None)
        };
        [cdgh, abef].into_iter().chain(next)
    }

    /// `out` = the guest's register made of one half each of `efgh` and `abcd`.
    fn guest_sha256_half(&mut self, out: u32, efgh: u32, abcd: u32, upper: bool) {
        const DWORD_LOG2: u32 = 2;
        const QWORD_LOG2: u32 = 3;
        let zip = if upper { VEC_ZIP2 } else { VEC_ZIP1 };
        self.asm.vec_op(zip, QWORD_LOG2, out, efgh, abcd);
        self.asm.vec_unary(VEC_REV64, DWORD_LOG2, out, out);
    }

    /// `write_back_lanes` for the SHA-256 state.
    fn write_back_sha256(&mut self, lanes: &LaneState, state: Sha256State) {
        for (offset, efgh, abcd, upper) in Self::sha256_parts(lanes, state) {
            self.guest_sha256_half(VECTOR_TEMPORARY, efgh, abcd, upper);
            self.asm.str_q(VECTOR_TEMPORARY, CPU, offset);
        }
    }

    /// `reload_lanes` for the SHA-256 state, which `write_back_sha256` stored.
    fn reload_sha256(&mut self, lanes: &LaneState, state: Sha256State) {
        const DWORD_LOG2: u32 = 2;
        const QWORD_LOG2: u32 = 3;
        let mut parts = Self::sha256_parts(lanes, state);
        let (cdgh, abef) = (parts.next(), parts.next());
        // Halfway, the state after the four rounds has the next result for its `abef`.
        let (Some((cdgh, efgh, abcd, _)), Some(before)) = (cdgh, abef) else {
            return;
        };
        let next = parts.next();
        let abef = next.map_or(before.0, |next| next.0);
        self.asm.ldr_q(efgh, CPU, cdgh);
        self.asm.ldr_q(abcd, CPU, abef);
        self.asm.vec_unary(VEC_REV64, DWORD_LOG2, efgh, efgh);
        self.asm.vec_unary(VEC_REV64, DWORD_LOG2, abcd, abcd);
        self.asm
            .vec_op(VEC_ZIP2, QWORD_LOG2, VECTOR_TEMPORARY, abcd, efgh);
        self.asm.vec_op(VEC_ZIP1, QWORD_LOG2, efgh, abcd, efgh);
        self.asm
            .vec_op(VEC_ORR, 0, abcd, VECTOR_TEMPORARY, VECTOR_TEMPORARY);
        if next.is_some() {
            // Only the lower halves are ever used again.
            let (abef, efgh, abcd, _) = before;
            self.asm.ldr_q(abcd, CPU, abef);
            self.asm.vec_unary(VEC_REV64, DWORD_LOG2, abcd, abcd);
            self.asm.vec_op(VEC_ZIP1, QWORD_LOG2, efgh, abcd, abcd);
            self.asm.vec_op(VEC_ZIP2, QWORD_LOG2, abcd, abcd, abcd);
        }
    }

    /// Puts a SHA-256 state kept in the host's order back into slots of the guest's registers.
    /// Not between an instruction's branches to its slow path, which stores the slots as they
    /// were when it was registered (`SlowPath::lanes`).
    fn settle_sha256(&mut self) {
        let Some(state) = self.vector_cache.lanes.sha256 else {
            return;
        };
        let lanes = self.vector_cache.lanes;
        let mut parts = Self::sha256_parts(&lanes, state);
        let (cdgh, abef, next) = (parts.next(), parts.next(), parts.next());
        // Each result takes a slot no later one is made from.
        let rename = |this: &mut Self, from: Sha256Lane, to: u32| {
            let slot = lanes.slot_of(from.offset()).expect("the state's slots");
            this.vector_cache.lanes.slots[slot] = Some(to as u16);
            VECTOR_CACHE_REGISTERS[slot]
        };
        if let (Some((offset, efgh, abcd, upper)), Some(abef)) = (cdgh, abef) {
            self.guest_sha256_half(VECTOR_TEMPORARY, efgh, abcd, upper);
            if let Some((next_offset, efgh, abcd, upper)) = next {
                let out = rename(self, Sha256Lane::Abcd, next_offset);
                self.guest_sha256_half(out, efgh, abcd, upper);
                let out = rename(self, Sha256Lane::AbcdBefore, abef.0);
                self.guest_sha256_half(out, abef.1, abef.2, abef.3);
            } else {
                let out = rename(self, Sha256Lane::Abcd, abef.0);
                self.guest_sha256_half(out, abef.1, abef.2, abef.3);
            }
            let out = rename(self, Sha256Lane::Efgh, offset);
            self.asm
                .vec_op(VEC_ORR, 0, out, VECTOR_TEMPORARY, VECTOR_TEMPORARY);
        }
        self.vector_cache
            .lanes
            .forget(Sha256Lane::EfghBefore.offset());
        self.vector_cache.lanes.sha256 = None;
    }

    /// Instruction `index` neither uses the registers of a SHA-256 state kept in the host's
    /// order nor goes anywhere in the block but on, so the state can stay: as long as no field
    /// of its ModRM is their number, whatever kind of register that names. Of all `sha256rnds2`
    /// only the one that goes on from the state counts.
    fn leaves_sha256(&self, index: usize, state: Sha256State) -> bool {
        let insn = &self.insns[index];
        let is_register = insn.md == MODRM_MOD_REGISTER;
        if self.plan.joins[index] || ends_block(insn) || is_conditional_branch(insn) {
            return false;
        }
        if whole_vector(insn).is_some_and(|form| form.op == WholeVectorOp::Sha256Rounds2) {
            // Rounds on anything else, a memory operand included, may start a state of their own.
            let next = |k: usize| self.plan.joins[k];
            return state.goes_on_with(insn)
                && (state.halfway
                    || super::vector::next_sha256_rounds(self.insns, index, next).is_some());
        }
        let is_state = |register: u8| register == state.cdgh || register == state.abef;
        !insn.vex && !insn.evex && !is_state(insn.reg) && !(is_register && is_state(insn.rm))
    }

    /// Starts instruction `index`, which uses vector registers: its operands' slots become the
    /// most recently used, and if the operands without one need more slots than are empty or
    /// clean, the oldest dirty ones are stored now. After this no dirty slot is reused while the
    /// instruction reads its operands, so its slow path, whose branch may come after any of the
    /// loads, finds the unwritten lanes of `SlowPath::lanes` where they were.
    fn make_room(&mut self, index: u32) {
        /// xmm0 as an implicit operand and the scratch lane of `sha256_rounds`, or constants.
        const IMPLICIT_LANES: u32 = VECTOR_CONSTANTS.len() as u32;
        // The slots of a SHA-256 state cannot be stored one by one.
        const FEW_CLEAN_SLOTS: u32 = IMPLICIT_LANES + 3;
        let dirty = self.vector_cache.lanes.dirty.count_ones();
        if dirty + FEW_CLEAN_SLOTS > VECTOR_CACHE_SLOTS as u32 {
            self.settle_sha256();
        }
        let insn = &self.insns[index as usize];
        let lanes = if insn.evex {
            VECTOR_LANES
        } else if insn.vex_l {
            2
        } else {
            1
        };
        let registers = [
            Some(insn.reg),
            (insn.md == MODRM_MOD_REGISTER).then_some(insn.rm),
            (insn.vex || insn.evex).then_some(insn.vex_v),
        ];
        // Of the slots that are not dirty: those the operands lack, and those of clean operands.
        let mut wanted = IMPLICIT_LANES;
        for register in registers.into_iter().flatten() {
            for lane in 0..lanes {
                let offset = vector_lane_offset(register, lane) as u32;
                match self.vector_cache.slot_of(offset) {
                    Some(slot) => {
                        self.vector_cache.touch(slot);
                        wanted += (self.vector_cache.lanes.dirty >> slot & 1 == 0) as u32;
                    }
                    None => wanted += 1,
                }
            }
        }
        let dirty = self.vector_cache.lanes.dirty.count_ones();
        let free = VECTOR_CACHE_SLOTS as u32 - dirty;
        for _ in free..wanted {
            let oldest = (0..VECTOR_CACHE_SLOTS)
                .filter(|&slot| self.vector_cache.lanes.dirty >> slot & 1 != 0)
                .min_by_key(|&slot| self.vector_cache.last_used[slot]);
            let Some(slot) = oldest else { break };
            self.write_back_slot(slot);
        }
    }

    fn write_back_slot(&mut self, slot: usize) {
        let offset = self.vector_cache.lanes.slots[slot].expect("a dirty slot holds a lane");
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::VectorMove);
        self.asm
            .str_q(VECTOR_CACHE_REGISTERS[slot], CPU, offset as u32);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
        self.vector_cache.lanes.dirty &= !(1 << slot);
    }

    /// The slot of the lane at `offset`, one taken from another lane if it has none, and whether
    /// it holds the lane's value.
    fn claim_slot(&mut self, offset: u32) -> (usize, bool) {
        let held = self.vector_cache.slot_of(offset);
        let slot = held.unwrap_or_else(|| {
            let slot = self.vector_cache.victim();
            // Otherwise the instruction's slow path would store the wrong lane.
            debug_assert!(
                self.vector_cache.lanes.dirty >> slot & 1 == 0,
                "make_room left no clean slot"
            );
            self.vector_cache.lanes.slots[slot] = Some(offset as u16);
            slot
        });
        self.vector_cache.touch(slot);
        (slot, held.is_some())
    }

    /// `register` = the lane or constant a slot is keyed by.
    fn load_slot(&mut self, register: u32, offset: u32) {
        match offset.checked_sub(CONSTANT_LANES) {
            Some(constant) => self.load_constant(register, VECTOR_CONSTANTS[constant as usize]),
            None => self.asm.ldr_q(register, CPU, offset),
        }
    }

    fn load_constant(&mut self, register: u32, constant: VectorConstant) {
        const SHUFFLE_INDEX_BITS: u8 = 0x8f;
        const BYTE_BITS: u64 = 0x8040_2010_0804_0201;
        match constant {
            VectorConstant::Zero => self.asm.vec_zero(register),
            VectorConstant::ShuffleIndex => self.asm.vec_splat_byte(register, SHUFFLE_INDEX_BITS),
            VectorConstant::ByteBits => {
                let literal = self.asm.literal_pair(BYTE_BITS, BYTE_BITS);
                self.asm.ldr_q_literal(register, literal);
            }
        }
    }

    /// A host vector register that holds `constant`, to read only.
    fn constant(&mut self, constant: VectorConstant) -> u32 {
        self.lane_source(CONSTANT_LANES + constant as u32)
    }

    /// The host vector register that holds the guest lane at `Cpu` offset `offset`, its cache
    /// slot (loaded first if need be; a lane known to be zero may share the constant's), for an
    /// operand the instruction only reads. It stays valid until the instruction writes the lane,
    /// or has used `VECTOR_CACHE_SLOTS` others.
    fn lane_source(&mut self, offset: u32) -> u32 {
        if self.vector_cache.lanes.is_zero(offset) && self.vector_cache.slot_of(offset).is_none() {
            return self.constant(VectorConstant::Zero);
        }
        let (slot, held) = self.claim_slot(offset);
        let register = VECTOR_CACHE_REGISTERS[slot];
        if !held {
            #[cfg(jit_profile)]
            let outer = self.asm.enter_role(Role::VectorMove);
            self.load_slot(register, offset);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
        }
        register
    }

    /// Host vector register `v` = the guest lane at `Cpu` offset `offset`, a copy to change.
    fn load_lane(&mut self, v: u32, offset: u32) {
        let source = self.lane_source(offset);
        self.copy_vector(v, source);
    }

    fn copy_vector(&mut self, to: u32, from: u32) {
        if to == from {
            return;
        }
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::VectorMove);
        self.asm.vec_op(VEC_ORR, 0, to, from, from);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// The host vector register the instruction being lowered must write the new value of the
    /// guest lane at `Cpu` offset `offset` to, all 128 bits: its cache slot, which is an
    /// operand's too if the instruction reads the same lane. Only after the last branch to the
    /// instruction's slow path and the last read of the lane's old value, except by the host
    /// instruction that writes it.
    fn lane_destination(&mut self, offset: u32) -> u32 {
        let (slot, _) = self.claim_slot(offset);
        if let Some(facts) = self.vector_cache.facts_of(offset) {
            *facts = ElementFacts::default();
        }
        let lanes = &mut self.vector_cache.lanes;
        if let Some(bit) = zero_lane_bit(offset) {
            lanes.zero &= !bit;
            lanes.zero_unwritten &= !bit;
        }
        lanes.dirty |= 1 << slot;
        #[cfg(test)]
        self.lane_writes.push(LaneWrite {
            at: self.asm.here() - self.asm.base(),
            slot,
            slow_paths: self.slow_paths.len(),
        });
        VECTOR_CACHE_REGISTERS[slot]
    }

    fn forget_facts(&mut self, register: u8) {
        if let Some(facts) = self
            .vector_cache
            .facts_of(vector_lane_offset(register, 0) as u32)
        {
            *facts = ElementFacts::default();
        }
    }

    /// `lane_destination` in another register than the one that holds the lane now, which keeps
    /// the old value while the instruction needs it.
    fn fresh_lane_destination(&mut self, offset: u32) -> u32 {
        let slot = self.vector_cache.victim();
        let held = self.vector_cache.slot_of(offset);
        let lanes = &mut self.vector_cache.lanes;
        debug_assert!(held != Some(slot) && lanes.dirty >> slot & 1 == 0);
        if let Some(held) = held {
            lanes.slots[held] = None;
            lanes.dirty &= !(1 << held);
        }
        lanes.slots[slot] = Some(offset as u16);
        self.lane_destination(offset)
    }

    /// The guest lane at `Cpu` offset `offset` = host vector register `v`. `lane_destination`
    /// saves the copy where the result can be computed in place.
    fn store_lane(&mut self, v: u32, offset: u32) {
        let destination = self.lane_destination(offset);
        self.copy_vector(destination, v);
    }

    /// The lane just stored at `offset` is zero above its low single or `double`, on every path.
    fn lane_zero_above(&mut self, offset: u32, double: bool) {
        if let Some(facts) = self.vector_cache.facts_of(offset) {
            facts.zero_above_single = !double;
            facts.zero_above_double = true;
        }
    }

    /// Keeps the translations right after the `count` instructions from `index`, lowered as one,
    /// and gives the slow paths they added what they need to resume: the slots to load and what
    /// to check.
    fn after_instruction(&mut self, index: usize, count: usize) {
        let insns = self.insns;
        self.close_fault_range();
        self.accessed = false;
        self.sync_translations_after(&insns[index..index + count]);
        self.written_this_instruction = 0;
        let lanes = self.vector_cache.lanes;
        let added = self.slow_path_assumptions.len();
        for slow in &mut self.slow_paths[added..] {
            if matches!(slow.access, SlowAccess::Exec { .. }) {
                slow.resume_lanes = lanes;
            }
        }
        self.assumptions.float_armed = self.float_armed;
        self.assumptions.checked_bases = self.assumed_bases();
        let assumptions = core::mem::take(&mut self.assumptions);
        self.unmerged_assumptions
            .resize(self.unmerged_accesses.len(), assumptions);
        self.slow_path_assumptions
            .resize(self.slow_paths.len(), assumptions);
    }

    /// Panics if a slow path stores a slot that has a later value where the path branches off:
    /// `lane_destination` before the last branch to the instruction's slow path. The interpreter
    /// would read, and a fault leave, the new value for the old. In the test build only, for
    /// every block a test compiles: the wrong path itself is rarely taken.
    #[cfg(test)]
    fn check_lane_writes(&self) {
        // Some branches get there by way of code that is emitted only after this, one piece of it
        // through another: a displaced probe misses to an unmerged access, whose own probe then
        // misses to the slow path.
        let checks = self.float_checks.iter();
        let checks = checks.map(|check| (check.slow, check.entry));
        let probes = self.displaced_probes.iter();
        let probes = probes.map(|probe| (probe.miss, probe.entry));
        let accesses = self.unmerged_accesses.iter();
        let accesses = accesses.filter_map(|access| match access.transfer {
            Transfer::HostAddress { slow, .. } => Some((slow, access.entry)),
            Transfer::Load { .. } | Transfer::Store { .. } => None,
        });
        let detours: Vec<(Label, Label)> = checks.chain(probes).chain(accesses).collect();
        let last_branch = |entry: Label| {
            let mut labels = vec![entry];
            let mut followed = 0;
            while let Some(&label) = labels.get(followed) {
                let through = detours.iter().filter(|&&(target, _)| target == label);
                labels.extend(through.map(|&(_, by_way_of)| by_way_of));
                followed += 1;
            }
            let branches = labels.into_iter();
            branches
                .filter_map(|label| self.asm.last_branch_to(label))
                .max()
        };
        for (index, path) in self.slow_paths.iter().enumerate() {
            #[cfg(host_mmu)]
            self.check_lane_writes_before_a_fault(index, path);
            let Some(branch) = last_branch(path.entry) else {
                continue;
            };
            for write in &self.lane_writes {
                assert!(
                    write.slow_paths <= index
                        || write.at > branch
                        || path.lanes.dirty >> write.slot & 1 == 0,
                    "the instruction at {:#x} writes the lane of slot {} before its last \
                     branch to a slow path",
                    path.rip,
                    write.slot
                );
            }
        }
    }

    /// Emits everything out of line: side exits, slow paths and what they share. Placed after the
    /// block body (and after its final exit branch) so the hot path falls through. Also resolves
    /// all labels.
    fn emit_slows(&mut self) {
        #[cfg(test)]
        self.check_lane_writes();
        #[cfg(jit_profile)]
        self.profile_end();
        // The main path ended with the record flushed; each out-of-line path below starts from
        // the record as it was where it branched off.
        debug_assert!(self.pending_flags.is_none());
        // The same goes for the vector lanes: `vector_cache` is empty from here on but for the
        // paths that set it.
        self.vector_cache.lanes = LaneState::default();
        let mut return_landings = core::mem::take(&mut self.return_landings);
        for (landing, next_rip) in return_landings.drain(..) {
            self.asm.bind(landing);
            self.pending_flags = None;
            #[cfg(jit_profile)]
            self.profile_begin(None, "return landing");
            self.return_landing(next_rip);
        }
        self.return_landings = return_landings;
        let mut stack_fallbacks = core::mem::take(&mut self.stack_fallbacks);
        for fallback in stack_fallbacks.drain(..) {
            self.stack_fallback(fallback);
        }
        self.stack_fallbacks = stack_fallbacks;
        // NZCV is left alone: the join may expect the host flags as the branch left them.
        let mut internal_branches = core::mem::take(&mut self.internal_branches);
        for branch in internal_branches.drain(..) {
            self.asm.bind(branch.label);
            #[cfg(jit_profile)]
            self.profile_begin(None, "internal branch");
            let (join, join_prepaid, keeps_record, join_lanes) =
                self.joins[branch.target].expect("a join after its branch");
            let lanes = branch.state.vector_cache.lanes.left_behind(&join_lanes);
            self.write_back_lanes(&lanes);
            if !keeps_record {
                self.pending_flags = branch.state.pending_flags;
                self.flush_flags();
            }
            self.pending_flags = None;
            let prepaid = branch.prepaid_insns;
            let skipped = (branch.target - branch.index - 1) as i64;
            let adjustment = join_prepaid as i64 - prepaid as i64 - skipped;
            if adjustment > 0 {
                self.asm.add_imm(ICOUNT, ICOUNT, adjustment as u32, true);
            } else if adjustment < 0 {
                self.asm
                    .sub_imm(ICOUNT, ICOUNT, adjustment.unsigned_abs() as u32, true);
            }
            if join_prepaid != prepaid {
                self.asm.mov_imm(SCRATCH_A, join_prepaid as u64);
                self.asm.str(SCRATCH_A, CPU, PREPAID_ICOUNT_OFFSET);
            }
            if self.addrs.chain == 0 && skipped > 0 {
                self.asm.ldr(SCRATCH_A, CPU, REGION_SKIPPED_OFFSET);
                self.asm.add_imm(SCRATCH_A, SCRATCH_A, skipped as u32, true);
                self.asm.str(SCRATCH_A, CPU, REGION_SKIPPED_OFFSET);
            }
            self.asm.b(join);
        }
        self.internal_branches = internal_branches;
        let mut side_exits = core::mem::take(&mut self.side_exits);
        let prepaid_at_end = self.prepaid_insns;
        for exit in side_exits.drain(..) {
            self.asm.bind(exit.label);
            self.pending_flags = exit.flags;
            #[cfg(jit_profile)]
            self.profile_begin(None, "side exit");
            // Pay as the branch would have: helpers after it may have prepaid more.
            self.prepaid_insns = exit.prepaid;
            if let Some((start, expected)) = self.later_rounds
                && let Some(state) = exit.loop_state
                && expected.fits(&state)
            {
                self.count_exit(ExitSource::Branch, exit.next_rip, exit.target);
                self.next_round(&exit, start, &expected.vector_cache.lanes);
                continue;
            }
            self.write_back_lanes(&exit.lanes);
            self.count_exit(ExitSource::Branch, exit.next_rip, exit.target);
            self.chain_to(exit.target, exit.retired);
        }
        self.side_exits = side_exits;
        self.prepaid_insns = prepaid_at_end;
        let mut smc_exits = core::mem::take(&mut self.smc_exits);
        for (exit, insn_index, next_rip, flags, lanes) in smc_exits.drain(..) {
            self.asm.bind(exit);
            self.pending_flags = flags;
            #[cfg(jit_profile)]
            self.profile_begin(None, "code-check exit");
            self.flush_flags();
            self.write_back_lanes(&lanes);
            self.set_rip(next_rip);
            self.exit_ok(insn_index + 1);
        }
        self.smc_exits = smc_exits;
        let mut loop_misses = core::mem::take(&mut self.loop_misses);
        for (miss, flags, lanes) in loop_misses.drain(..) {
            self.asm.bind(miss);
            #[cfg(jit_profile)]
            self.profile_begin(None, "loop miss");
            self.pending_flags = flags;
            self.flush_flags();
            self.write_back_lanes(&lanes);
            // As for `link_entry_miss`.
            self.asm.sub_imm(ICOUNT, ICOUNT, 1, true);
            self.set_rip(self.entry_rip);
            self.exit_ok(1);
        }
        self.loop_misses = loop_misses;
        if let Some(miss) = self.link_entry_miss.take() {
            self.asm.bind(miss);
            self.asm.sub_imm(ICOUNT, ICOUNT, 1, true);
            #[cfg(jit_profile)]
            self.profile_begin(None, "link entry miss");
            self.set_rip(self.entry_rip);
            // One instruction retired in the exit code, as in the stub's miss path.
            self.exit_ok(1);
        }
        #[cfg(jit_profile)]
        self.profile_end();
        let mut float_gates = core::mem::take(&mut self.float_gates);
        for (entry, resume) in float_gates.drain(..) {
            self.asm.bind(entry);
            #[cfg(jit_profile)]
            self.profile_begin(None, "float arming");
            self.asm.bl_stub(self.addrs.arm_float.address());
            self.asm.b(resume);
        }
        self.float_gates = float_gates;
        #[cfg(jit_profile)]
        self.profile_end();
        self.asm.written = 0;
        let mut float_checks = core::mem::take(&mut self.float_checks);
        for check in float_checks.drain(..) {
            self.float_check(check);
        }
        self.float_checks = float_checks;
        // They come back into the block without saying so.
        debug_assert_eq!(self.asm.written & self.translation_hosts_used, 0);
        self.emit_unmerged_accesses();
        self.emit_displaced_probes();
        self.emit_unaligned_accesses();
        self.emit_split_spans();
        #[cfg(jit_profile)]
        self.profile_end();
        let mut slow_paths = core::mem::take(&mut self.slow_paths);
        let assumptions = core::mem::take(&mut self.slow_path_assumptions);
        for (index, slow) in slow_paths.drain(..).enumerate() {
            let assumed = assumptions.get(index).copied().unwrap_or_default();
            self.asm.bind(slow.entry);
            #[cfg(jit_profile)]
            self.profile_begin(None, "slow path");
            self.pending_flags = slow.flags;
            self.flush_flags();
            self.write_back_lanes(&slow.lanes);
            if let SlowAccess::ExecAndLeave { prepaid_insns } = slow.access {
                // The block ends here and the exit reads `prepaid_icount` at run time, so the
                // prepayment can stay.
                self.prepay_on_slow_path(slow.insn_index, prepaid_insns);
                let insn = &self.insns[slow.insn_index as usize] as *const Insn as u64;
                let pair = self.asm.literal_pair_insn(insn, slow.insn_index, slow.rip);
                self.asm.mov(0, CPU);
                self.asm.adr(1, pair);
                self.call(self.addrs.exec);
                let done = self.asm.label();
                self.asm.cbz(0, done, true);
                self.fail_exit(slow.insn_index);
                self.asm.bind(done);
                self.exit_ok(slow.insn_index + 1);
                continue;
            }
            if let SlowAccess::Exec { prepaid_insns } = slow.access {
                // Not `helper`: that pays for the instructions before this one for the rest of
                // the block, which a path that is only sometimes taken cannot do. The interpreter
                // may still read the clock (a device behind the operand, rdtsc in an SVM guest),
                // so the earlier instructions are paid for the call and handed back after it:
                // the code after `resume` must find `icount` and `prepaid_icount` as the fast
                // path leaves them. A failure leaves them paid; the exit stub reads
                // `prepaid_icount` and works out the retired count from the index, as for a
                // faulting memory access.
                if slow.keeps_nzcv {
                    self.asm.mrs_nzcv(FLUSH_SCRATCH);
                    self.asm.str(FLUSH_SCRATCH, SP, FALLBACK_NZCV_SLOT);
                }
                let owed = self.prepay_on_slow_path(slow.insn_index, prepaid_insns);
                let insn = &self.insns[slow.insn_index as usize] as *const Insn as u64;
                let pair = self.asm.literal_pair_insn(insn, slow.insn_index, slow.rip);
                self.asm.mov(0, CPU);
                self.asm.adr(1, pair);
                self.call(self.addrs.exec);
                self.zero_translations();
                self.reload_lanes(&slow.resume_lanes);
                if slow.keeps_nzcv {
                    debug_assert!(
                        assumed
                            == Assumptions {
                                checked_bases: assumed.checked_bases,
                                ..Default::default()
                            }
                    );
                    self.asm.ldr(FLUSH_SCRATCH, SP, FALLBACK_NZCV_SLOT);
                    self.asm.msr_nzcv(FLUSH_SCRATCH);
                }
                if owed == 0 && assumed == Assumptions::default() {
                    self.asm.cbz(0, slow.resume, true);
                } else {
                    let failed = self.asm.label();
                    self.asm.cbnz(0, failed, true);
                    if owed != 0 {
                        self.asm.sub_imm(ICOUNT, ICOUNT, owed, true);
                        self.asm.mov_imm(SCRATCH_B, prepaid_insns as u64);
                        self.asm.str(SCRATCH_B, CPU, PREPAID_ICOUNT_OFFSET);
                    }
                    self.resume_if(assumed, slow.resume, slow.insn_index);
                    self.asm.bind(failed);
                }
                self.fail_exit(slow.insn_index);
                continue;
            }
            if slow.offset != 0 {
                self.add_displacement(ADDRESS, slow.address, slow.offset, SCRATCH_A);
            } else if slow.address != ADDRESS {
                self.asm.mov(ADDRESS, slow.address);
            }
            // The thunk keeps the host flags and x0, x1, x2, x6 and x7 across its helper call; see
            // `arch_a64::thunk`. On an exception it leaves the block itself.
            let info = self.asm.literal_pair(slow.rip, slow.insn_index as u64);
            self.asm.adr(SLOW_INFO, info);
            match slow.access {
                SlowAccess::Exec { .. } | SlowAccess::ExecAndLeave { .. } => {
                    unreachable!("handled above")
                }
                SlowAccess::Load {
                    dst,
                    size,
                    extension,
                    stack,
                } => {
                    let thunk = if stack {
                        self.addrs.load_stack[stack_slot_index(size)]
                    } else if extension != Extension::Zero && size < 8 {
                        self.addrs.load_signed[size_index(size)]
                    } else {
                        self.addrs.load[size_index(size)]
                    };
                    self.call(thunk);
                    // The thunk sign-extends to 64 bits.
                    if extension == Extension::SignTo32 {
                        self.asm.write_pinned(|asm| asm.uxtw(dst, SLOW_RESULT));
                    } else {
                        self.asm.write_pinned(|asm| asm.mov(dst, SLOW_RESULT));
                    }
                }
                SlowAccess::Store {
                    value,
                    size,
                    stack,
                    code_check,
                } => {
                    if value != VALUE {
                        self.asm.mov(VALUE, value);
                    }
                    let thunk = if stack {
                        self.addrs.store_stack[stack_slot_index(size)]
                    } else {
                        self.addrs.store[size_index(size)]
                    };
                    self.call(thunk);
                    self.zero_translations_but(slow.extra_claimed);
                    self.reload_lanes(&slow.resume_lanes);
                    self.finish_slow_store(code_check, slow.resume, slow.insn_index);
                    continue;
                }
            }
            self.zero_translations_but(slow.extra_claimed);
            self.reload_lanes(&slow.resume_lanes);
            self.asm.b(slow.resume);
        }
        self.slow_paths = slow_paths;
        self.slow_path_assumptions = assumptions;
        self.asm.finish();
        let mut cross_page_words = core::mem::take(&mut self.cross_page_words);
        for (link, word) in cross_page_words.drain(..) {
            self.links[link].word_offset = self.asm.label_offset(word);
        }
        self.cross_page_words = cross_page_words;
    }

    /// Ends an interpreter fallback that succeeded: on to `resume` when what the code there
    /// assumes holds after the interpreter's instruction, else out of the block, which `rip`
    /// (already at the next instruction) re-enters without the assumptions.
    fn resume_if(&mut self, assumed: Assumptions, resume: Label, insn_index: u32) {
        if assumed == Assumptions::default() {
            self.asm.b(resume);
            return;
        }
        if assumed.float_armed {
            self.asm.bl_stub(self.addrs.arm_float.address());
        }
        let leave = self.asm.label();
        self.check_bases_again(assumed.checked_bases, leave);
        if assumed.mxcsr_control {
            self.asm.ldr_w(SCRATCH_A, CPU, MXCSR_OFFSET);
            self.check_mxcsr_control(leave);
        }
        for register in 0..XMM_REGISTERS as u32 {
            let offset = XMM_OFFSET + XMM_SIZE * register;
            for (registers, double) in [(assumed.singles, false), (assumed.doubles, true)] {
                if registers & 1 << register == 0 {
                    continue;
                }
                let not_denormal = self.asm.label();
                if double {
                    self.asm.ldr(VALUE, CPU, offset);
                } else {
                    self.asm.ldr_w(VALUE, CPU, offset);
                }
                self.asm.tst_imm(VALUE, exponent_mask(double), double);
                self.asm.b_cond(NE, not_denormal);
                self.branch_unless_zero(VALUE, double, leave);
                self.asm.bind(not_denormal);
            }
        }
        if assumed.float_compare {
            // An unordered pair set PF, which NZCV cannot carry. Without it less is CF, equal is
            // ZF, and `fcmp` would have left N and Z for them, C unless less.
            const NZCV_C_BIT: u32 = 29;
            const NZCV_Z_BIT: u32 = 30;
            const NZCV_N_BIT: u32 = 31;
            self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
            self.asm.tst_imm(SCRATCH_A, PF, true);
            self.asm.b_cond(NE, leave);
            self.asm
                .ubfx(VALUE, SCRATCH_A, ZF.trailing_zeros(), 1, true);
            self.asm.lsl_imm(VALUE, VALUE, NZCV_Z_BIT);
            self.asm.bfi(VALUE, SCRATCH_A, NZCV_N_BIT, 1, true);
            assert!(self.asm.and_imm(SCRATCH_A, SCRATCH_A, CF, true));
            self.asm.mov_imm(SCRATCH_B, 1);
            self.asm.eor(SCRATCH_A, SCRATCH_A, SCRATCH_B, true);
            self.asm.bfi(VALUE, SCRATCH_A, NZCV_C_BIT, 1, true);
            self.asm.msr_nzcv(VALUE);
        }
        self.asm.b(resume);
        self.asm.bind(leave);
        if assumed.mxcsr_control
            || assumed.float_compare
            || assumed.singles | assumed.doubles != 0
            || assumed.checked_bases != 0
        {
            self.exit_ok(insn_index + 1);
        }
    }

    /// Branches to `refused` unless MXCSR, in `SCRATCH_A`, rounds to nearest and masks the
    /// precision exception. Clobbers `VALUE`.
    fn check_mxcsr_control(&mut self, refused: Label) {
        // PM is the bit below RC: the three together are 1.
        const _: () = assert!(MXCSR_ROUNDING_CONTROL == MXCSR_PRECISION_MASK * 6);
        self.asm.ubfx(
            VALUE,
            SCRATCH_A,
            MXCSR_PRECISION_MASK.trailing_zeros(),
            3,
            false,
        );
        self.asm.cmp_imm(VALUE, 1, false);
        self.asm.b_cond(NE, refused);
    }

    /// Branches to `target` unless the single or double in general register `value` is +0 or -0.
    /// Clobbers it.
    fn branch_unless_zero(&mut self, value: u32, double: bool, target: Label) {
        self.asm.lsl_imm_sized(value, value, 1, double);
        self.asm.cbnz(value, target, double);
    }

    fn float_check(&mut self, check: FloatCheck) {
        /// Free host vector registers: the domain checks' of the packed forms.
        const ERROR: u32 = FLOAT_REFUSED;
        const PART: u32 = FLOAT_DOUBLED;
        const OTHER: u32 = FLOAT_BELOW;
        let FloatCheck {
            entry,
            resume,
            slow,
            double,
            kind,
        } = check;
        self.asm.bind(entry);
        let branch_if_zero = |this: &mut Self, vector: u32| {
            let other = this.asm.label();
            this.asm.fmov_general_from_vector(VALUE, vector, double);
            this.branch_unless_zero(VALUE, double, other);
            this.asm.b(resume);
            this.asm.bind(other);
        };
        match kind {
            FloatCheckKind::Operand => {
                self.branch_unless_zero(VALUE, double, slow);
                self.asm.b(resume);
            }
            FloatCheckKind::Result { op, first, second } => {
                self.asm
                    .fmov_general_from_vector(VALUE, SCALAR_RESULT, double);
                self.branch_unless_zero(VALUE, double, slow);
                match op {
                    FloatOp::Add | FloatOp::Subtract | FloatOp::SquareRoot => {
                        self.asm.b(resume);
                    }
                    FloatOp::Multiply => {
                        branch_if_zero(self, first);
                        branch_if_zero(self, second);
                        self.asm.b(slow);
                    }
                    FloatOp::Divide => {
                        branch_if_zero(self, first);
                        self.asm.b(slow);
                    }
                    _ => self.asm.b(slow),
                }
            }
            FloatCheckKind::NarrowResult { source } => {
                self.asm.fmov_general_from_vector(VALUE, source, true);
                self.branch_unless_zero(VALUE, true, slow);
                self.asm.b(resume);
            }
            FloatCheckKind::Precision { op, first, second } => {
                // The rounding error, exactly: Knuth's two-sum for a sum, a fused multiply-add
                // for the others, whose residual is exact unless it underflows. `scale` is the
                // operand whose exponent rules that out: the residual is at most two
                // significands below it.
                let scale = match op {
                    FloatOp::Add | FloatOp::Subtract => {
                        let (undo, redo) = if op == FloatOp::Add {
                            (FP_SUB, FP_ADD)
                        } else {
                            (FP_ADD, FP_SUB)
                        };
                        // part = result - first (what `second` became); error = (first - (result
                        // - part)) + (second - part), `second` negated for a difference.
                        let asm = &mut self.asm;
                        asm.float_scalar(FP_SUB, double, PART, SCALAR_RESULT, first);
                        asm.float_scalar(FP_SUB, double, OTHER, SCALAR_RESULT, PART);
                        asm.float_scalar(FP_SUB, double, ERROR, first, OTHER);
                        asm.float_scalar(undo, double, OTHER, second, PART);
                        asm.float_scalar(redo, double, ERROR, ERROR, OTHER);
                        None
                    }
                    FloatOp::Multiply => {
                        self.asm
                            .float_fused(FP_NMSUB, double, ERROR, first, second, SCALAR_RESULT);
                        Some(SCALAR_RESULT)
                    }
                    FloatOp::Divide => {
                        self.asm
                            .float_fused(FP_MSUB, double, ERROR, SCALAR_RESULT, second, first);
                        Some(first)
                    }
                    FloatOp::SquareRoot => {
                        self.asm.float_fused(
                            FP_MSUB,
                            double,
                            ERROR,
                            SCALAR_RESULT,
                            SCALAR_RESULT,
                            second,
                        );
                        Some(second)
                    }
                    _ => {
                        self.asm.b(slow);
                        return;
                    }
                };
                if let Some(scale) = scale {
                    branch_if_zero(self, SCALAR_RESULT);
                    self.asm.fmov_general_from_vector(VALUE, scale, double);
                    self.exponent_field(VALUE, VALUE, double);
                    let digits = if double {
                        f64::MANTISSA_DIGITS
                    } else {
                        f32::MANTISSA_DIGITS
                    };
                    self.asm.cmp_imm(VALUE, 2 * digits + 1, false);
                    self.asm.b_cond(LS, slow);
                }
                self.asm.fcmp_zero(ERROR, double);
                self.raise_precision_unless_equal(resume, slow);
            }
            FloatCheckKind::IntegerPrecision { source, wide } => {
                self.asm.scvtf(ERROR, VALUE, double, wide);
                self.asm.fcmp_scalar(ERROR, source, double);
                self.raise_precision_unless_equal(resume, slow);
            }
            FloatCheckKind::NarrowPrecision { source } => {
                self.asm.fcvt_scalar(ERROR, SCALAR_RESULT, true);
                self.asm.fcmp_scalar(ERROR, source, true);
                self.raise_precision_unless_equal(resume, slow);
            }
        }
    }

    /// After an `fcmp` that finds an exact result equal: on to `resume`, with the precision flag
    /// set in MXCSR (in `SCRATCH_A`) if it was not. Unordered is an overflow inside the two-sum,
    /// at the very top of the range, which says nothing.
    fn raise_precision_unless_equal(&mut self, resume: Label, slow: Label) {
        self.asm.b_cond(EQ, resume);
        self.asm.b_cond(VS, slow);
        self.asm
            .orr_imm(SCRATCH_A, SCRATCH_A, MXCSR_PRECISION_FLAG as u64, false);
        self.asm.str_w(SCRATCH_A, CPU, MXCSR_OFFSET);
        self.asm.b(resume);
    }

    /// `rd` = the biased exponent of the single or double in `value`.
    fn exponent_field(&mut self, rd: u32, value: u32, double: bool) {
        let (fraction_bits, exponent_bits) = float_layout(double);
        self.asm
            .ubfx(rd, value, fraction_bits, exponent_bits, double);
    }

    /// Records the flags of the instruction just emitted: the result is in x0, the second
    /// operand in x1 (the carry-in for `inc`/`dec`, CF and OF packed for shifts). For logic ops
    /// the interpreter stores 0 in `lazy_src` while this stores the operand; that is equivalent
    /// because `flags::compute` derives a Logic result from the result alone (CF and OF are
    /// cleared), and `inc`/`dec` take their carry-in from the materialised flags, not from the
    /// previous `lazy_src` (`diff_flags` checks all consumers).
    fn store_lazy(&mut self, lazy_op: LazyFlagsOp, operand_size: u8) {
        self.store_lazy_from(lazy_op, operand_size, 0, 1);
    }

    /// `store_lazy` with the result and the second operand in any registers but `SCRATCH_B`.
    fn store_lazy_from(
        &mut self,
        lazy_op: LazyFlagsOp,
        operand_size: u8,
        result: u32,
        source: u32,
    ) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::FlagRecord);
        // A deferred record of an earlier instruction is replaced as a whole.
        self.pending_flags = None;
        self.asm.mov_imm(
            SCRATCH_B,
            (lazy_op as u32 | (operand_size as u32) << LAZY_SIZE_SHIFT) as u64,
        );
        self.asm.strh(SCRATCH_B, CPU, LAZY_OP_OFFSET);
        self.asm
            .stp_off(result, source, CPU, LAZY_DST_OFFSET as i32);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// `store_lazy` for an instruction whose result the host NZCV flags also mirror.
    fn store_lazy_op(&mut self, kind: FlagKind, operand_size: u8) {
        self.store_lazy_op_from(kind, operand_size, 0, 1);
    }

    fn store_lazy_op_from(&mut self, kind: FlagKind, operand_size: u8, result: u32, source: u32) {
        let lazy_op = match kind {
            FlagKind::Add => LazyFlagsOp::Add,
            FlagKind::Sub | FlagKind::SignExtendedSub => LazyFlagsOp::Sub,
            FlagKind::Adc => LazyFlagsOp::Adc,
            FlagKind::Sbb => LazyFlagsOp::Sbb,
            FlagKind::Logic => LazyFlagsOp::Logic,
            FlagKind::Inc => LazyFlagsOp::Inc,
            FlagKind::Dec => LazyFlagsOp::Dec,
            FlagKind::FloatCompare
            | FlagKind::HostCompare
            | FlagKind::Result
            | FlagKind::Carry
            | FlagKind::Product
            | FlagKind::NarrowSub
            | FlagKind::NarrowLogic => {
                unreachable!("these instructions record their own flags")
            }
        };
        let deferred = self.defer_flag_record.take();
        if self.skip_flag_record {
            // A later instruction of the block overwrites these flags before anything can read
            // them; the host flags (`live`) still serve a jcc that follows. Whatever an earlier
            // instruction left pending is replaced by these, so nothing can read it either.
            self.flag_records_skipped += 1;
            self.pending_flags = None;
        } else if let Some((result, source)) = deferred {
            self.pending_flags = Some(PendingFlags {
                lazy_op,
                size: operand_size,
                result,
                source,
            });
        } else {
            self.store_lazy_from(lazy_op, operand_size, result, source);
            if matches!(kind, FlagKind::Adc | FlagKind::Sbb) {
                // The carry-in, which `Gen::alu` parked in `SAVED_EXTRA`.
                self.asm.str(SAVED_EXTRA, CPU, LAZY_SRC2_OFFSET);
            }
        }
        self.live = Some(LiveFlags { kind });
    }

    /// Whether a memory operand can use the inline access path: 64-bit address size (a 67 prefix
    /// would need 32-bit wrapping) and no LOCK prefix. Every segment override is fine:
    /// `effective_address` adds the FS/GS bases and 64-bit mode ignores the rest.
    fn memory_inlinable(insn: &Insn) -> bool {
        plain_address_size(insn) && !insn.lock
    }

    /// An immediate as the operand of an operation of `size` bytes: truncated to the width,
    /// which only differs from the sign-extended decode for 8-byte operations.
    fn immediate_for(size: u8, imm: i64) -> u64 {
        lower::imm_for(size, imm)
    }

    /// The register an instruction names with `reg` at operand `size`: without a REX prefix
    /// byte-register numbers 4..=7 are ah, ch, dh and bh.
    fn named_register(insn: &Insn, reg: u8, size: u8) -> (u8, bool) {
        lower::named_register(insn, reg, size)
    }

    /// The ModRM.rm operand as a destination or source.
    fn rm_dst(insn: &Insn, size: u8) -> Dst {
        lower::rm_dst(insn, size)
    }

    fn rm_src(insn: &Insn, size: u8) -> Src {
        lower::rm_src(insn, size)
    }

    /// Loads register `reg` into `rd`. A high-byte register comes down to bits 7:0 with the rest
    /// clear; otherwise the bits above the operand width are whatever the register holds, so
    /// callers must mask or shift them away.
    fn read_reg(&mut self, rd: u32, reg: u8, high: bool) {
        self.load_gpr(rd, reg);
        if high {
            self.asm.ubfx(rd, rd, HIGH_BYTE_SHIFT, 8, true);
        }
    }

    /// A register whose low bits are guest register `reg`, or its bits 15:8 with `high`: the
    /// pinned host register itself where it can be, else `scratch`. The bits above the operand
    /// are whatever the register holds, as for `read_reg`.
    fn reg_source(&mut self, reg: u8, high: bool, scratch: u32) -> u32 {
        let source = pinned_host(reg);
        if !high {
            return source;
        }
        self.asm.ubfx(scratch, source, HIGH_BYTE_SHIFT, 8, true);
        scratch
    }

    /// `mov` between registers at `size` bytes. No flags change.
    fn move_register(&mut self, dst: (u8, bool), src: (u8, bool), size: u8) {
        let ((dst_reg, dst_high), (src_reg, src_high)) = (dst, src);
        match size {
            8 if dst_reg == src_reg => {}
            8 => {
                let source = pinned_host(src_reg);
                self.store_gpr(dst_reg, source);
            }
            4 => {
                let source = pinned_host(src_reg);
                self.define_gpr(dst_reg, |asm, rd| asm.uxtw(rd, source));
            }
            _ => {
                if src_high && !dst_high {
                    let host = pinned_host(dst_reg);
                    let source = pinned_host(src_reg);
                    self.release_host(host);
                    self.asm
                        .write_pinned(|asm| asm.bfxil(host, source, HIGH_BYTE_SHIFT, 8));
                    return;
                }
                let source = self.reg_source(src_reg, src_high, VALUE);
                self.write_reg(dst_reg, dst_high, size, source);
            }
        }
    }

    /// A register holding `immediate`: xzr for zero, else `scratch`.
    fn immediate_source(&mut self, immediate: u64, scratch: u32) -> u32 {
        if immediate == 0 {
            return XZR;
        }
        self.asm.mov_imm(scratch, immediate);
        scratch
    }

    /// `mov r, imm` at `size` bytes, `immediate` truncated to them.
    fn move_immediate(&mut self, reg: u8, high: bool, size: u8, immediate: u64) {
        if size >= 4 {
            self.define_gpr(reg, |asm, rd| asm.mov_imm(rd, immediate));
        } else if size == 2 {
            let host = pinned_host(reg);
            self.release_host(host);
            self.asm
                .write_pinned(|asm| asm.movk(host, immediate as u32, 0));
        } else {
            let source = self.immediate_source(immediate, VALUE);
            self.write_reg(reg, high, size, source);
        }
    }

    /// `lea`: the address arithmetic at the operand size, straight into the destination. The
    /// segment base is not part of it.
    fn lea(&mut self, insn: &Insn, next_rip: u64) {
        let is64 = insn.opsize == 8;
        if insn.rip_rel {
            let target = self.gpr_target(insn.reg);
            self.rip_to(target, next_rip.wrapping_add(insn.disp as u64));
            if !is64 {
                self.asm.write_pinned(|asm| asm.uxtw(target, target));
            }
            return;
        }
        // Both are read by the first instruction that writes the destination, which may be one of
        // them.
        let base = (insn.base != NO_REG).then(|| pinned_host(insn.base));
        let index = (insn.index != NO_REG).then(|| pinned_host(insn.index));
        let (scale, displacement) = (insn.scale as u32, insn.disp);
        self.define_gpr(insn.reg, |asm, rd| {
            let sum = match (base, index) {
                (Some(base), Some(index)) => {
                    asm.add_lsl_sized(rd, base, index, scale, is64);
                    rd
                }
                (None, Some(index)) if scale != 0 => {
                    asm.lsl_imm_sized(rd, index, scale, is64);
                    rd
                }
                (Some(only), None) | (None, Some(only)) if displacement != 0 => only,
                (Some(only), None) | (None, Some(only)) => {
                    // Also `lea eax, [rax]`, which clears the upper half.
                    if is64 {
                        asm.mov(rd, only);
                    } else {
                        asm.uxtw(rd, only);
                    }
                    return;
                }
                (None, None) => {
                    let mask = if is64 { u64::MAX } else { u32::MAX as u64 };
                    asm.mov_imm(rd, displacement as u64 & mask);
                    return;
                }
            };
            if displacement != 0 {
                asm.add_constant(rd, sum, displacement, SCRATCH_B, is64);
            }
        });
    }

    /// Writes the low `size` bytes of `rs` to register `reg`: 1 and 2 byte operands merge into
    /// the old value, 4 byte ones must already be zero-extended in `rs` (a 32-bit write clears
    /// the upper half).
    fn write_reg(&mut self, reg: u8, high: bool, size: u8, rs: u32) {
        if size >= 4 {
            self.store_gpr(reg, rs);
            return;
        }
        let (lsb, width) = match (size, high) {
            (2, _) => (0, 16),
            (_, true) => (HIGH_BYTE_SHIFT, 8),
            (_, false) => (0, 8),
        };
        let host = pinned_host(reg);
        self.release_host(host);
        self.asm
            .write_pinned(|asm| asm.bfi(host, rs, lsb, width, true));
    }

    /// Loads the `size`-byte operand `dst` names into `rd` (zero-extended for memory, raw for
    /// registers; see `read_reg`).
    #[allow(clippy::too_many_arguments)]
    fn load_dst(
        &mut self,
        insn: &Insn,
        dst: Dst,
        rd: u32,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        match dst {
            Dst::Reg(reg, high) => self.read_reg(rd, reg, high),
            Dst::Mem => self.load_operand(insn, next_rip, rd, size, insn_index, rip),
        }
    }

    /// Writes x0 to the operand `dst` names. A memory write returns true: the caller must follow
    /// with `smc_check`. The address is the one `load_dst` computed; the store may fault, which
    /// is why flags are recorded only after it, from x0 and x1, which it keeps.
    fn store_dst(&mut self, dst: Dst, size: u8, insn_index: u32, rip: u64) -> bool {
        match dst {
            Dst::Reg(reg, high) => {
                self.write_reg(reg, high, size, 0);
                false
            }
            Dst::Mem => {
                let insn = &self.insns[insn_index as usize];
                let next_rip = rip.wrapping_add(insn.len as u64);
                let transfer = Transfer::Store { value: 0 };
                match GuestAddress::of_operand(insn, next_rip) {
                    Some(address) => {
                        self.guest_access(address, transfer, size, false, insn_index, rip);
                    }
                    // `load_dst` left the address there.
                    None => self.single_access(
                        ADDRESS,
                        transfer,
                        size,
                        SpanCheck::Whole,
                        false,
                        false,
                        insn_index,
                        rip,
                    ),
                }
                true
            }
        }
    }

    /// `cmp` or `test` of 8 or 16 bits. An operand that is a register's low part is used where it
    /// is, whatever sits above it: shifted to the top of a word, which gives the narrow flags
    /// exactly, or extended by the compare. One from memory or a high byte is extracted, sign-
    /// extended, first. The record is the same one `alu` would store.
    #[allow(clippy::too_many_arguments)]
    fn compare_narrow(
        &mut self,
        insn: &Insn,
        alu_op: u8,
        dst: Dst,
        src: Src,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let bits = 8 * size as u32;
        let shift = WORD_BITS - bits;
        let is_cmp = alu_op == ALU_CMP;
        let sign_extended = |value: u64| {
            let value = if size == 1 {
                value as i8 as i32
            } else {
                value as i16 as i32
            };
            value as u32 as u64
        };
        // First, because its slow path clobbers every scratch register.
        let memory = match (dst, src) {
            (Dst::Mem, _) => Some(0),
            (_, Src::Mem) => Some(1),
            _ => None,
        };
        if let Some(loaded) = memory {
            let extension = Extension::SignTo32;
            self.load_operand_extended(insn, next_rip, loaded, size, extension, insn_index, rip);
        }
        // Each operand, and whether it was extracted, into x0 or x1.
        let (first, first_extracted) = match dst {
            Dst::Reg(reg, false) => (pinned_host(reg), false),
            Dst::Reg(reg, true) => {
                self.asm.sbfx(0, pinned_host(reg), HIGH_BYTE_SHIFT, 8);
                (0, true)
            }
            Dst::Mem => (0, true),
        };
        let deferral = Self::deferrable_record(alu_op, dst, src);
        // Where the result goes that a record stored now needs.
        let result = if deferral.is_some() { XZR } else { 0 };
        let mut source = XZR;
        let kind = match src {
            Src::Imm(immediate) if immediate & crate::cpu::flags::mask(size) == 0 => {
                // The result is the operand for cmp and 0 for test. Neither carries or
                // overflows, so a cmp's flags are those of a logic operation too.
                if !is_cmp {
                    self.asm.ands(result, XZR, XZR, false);
                } else if first_extracted {
                    self.asm.tst(first, first, false);
                } else {
                    self.asm.adds_lsl(XZR, XZR, first, shift);
                }
                FlagKind::Logic
            }
            Src::Imm(immediate) if is_cmp => {
                let extended = if first_extracted {
                    first
                } else {
                    self.asm.sbfx(SCRATCH_A, first, 0, bits);
                    SCRATCH_A
                };
                let immediate = sign_extended(immediate);
                if deferral.is_none() && !self.skip_flag_record {
                    self.asm.mov_imm(1, immediate);
                    source = 1;
                }
                match add_sub_immediate(immediate, false) {
                    Some(encoded) => self.asm.add_sub_flags_imm(
                        !encoded.negated,
                        result,
                        extended,
                        encoded.imm12,
                        encoded.shifted_by_12,
                        false,
                    ),
                    None => {
                        self.asm.mov_imm(SCRATCH_B, immediate);
                        self.asm.subs(result, extended, SCRATCH_B, false);
                    }
                }
                FlagKind::SignExtendedSub
            }
            Src::Imm(immediate) => {
                let extended = sign_extended(immediate);
                let narrow = immediate & crate::cpu::flags::mask(size);
                if first_extracted {
                    if !self.asm.ands_imm(result, first, extended, false) {
                        self.asm.mov_imm(1, extended);
                        self.asm.ands(result, first, 1, false);
                    }
                } else if narrow == extended && self.asm.ands_imm(XZR, first, narrow, false) {
                    // The sign bit is not in the mask, so N is clear, as SF is.
                } else {
                    self.asm.mov_imm(SCRATCH_A, narrow << shift);
                    self.asm.ands_lsl(XZR, SCRATCH_A, first, shift);
                }
                FlagKind::Logic
            }
            Src::Reg(..) | Src::Mem => {
                let (second, second_extracted) = match src {
                    Src::Reg(reg, true) => {
                        self.asm.sbfx(1, pinned_host(reg), HIGH_BYTE_SHIFT, 8);
                        (1, true)
                    }
                    Src::Reg(reg, false) => (pinned_host(reg), false),
                    _ => (1, true),
                };
                source = second;
                match (is_cmp, first_extracted, second_extracted) {
                    (true, false, false) => {
                        self.asm.lsl_imm_sized(SCRATCH_A, first, shift, false);
                        self.asm.subs_lsl(XZR, SCRATCH_A, second, shift);
                        FlagKind::Sub
                    }
                    (true, true, _) => {
                        self.asm.subs_sign_extended(result, first, second, size);
                        FlagKind::SignExtendedSub
                    }
                    (true, false, true) => {
                        self.asm.sbfx(0, first, 0, bits);
                        self.asm.subs(result, 0, second, false);
                        FlagKind::SignExtendedSub
                    }
                    (false, false, false) if first == second => {
                        self.asm.adds_lsl(XZR, XZR, first, shift);
                        FlagKind::Logic
                    }
                    (false, false, false) => {
                        self.asm.lsl_imm_sized(SCRATCH_A, first, shift, false);
                        self.asm.ands_lsl(XZR, SCRATCH_A, second, shift);
                        FlagKind::Logic
                    }
                    (false, true, true) => {
                        self.asm.ands(result, first, second, false);
                        FlagKind::Logic
                    }
                    (false, _, _) => {
                        self.asm.and(0, first, second, false);
                        self.asm.adds_lsl(XZR, XZR, 0, shift);
                        FlagKind::Logic
                    }
                }
            }
        };
        if src == Src::Mem && !self.skip_flag_record {
            // The load is behind us, so nothing can fault on the record this one replaces.
            self.pending_flags = None;
            self.park_memory_operand(source);
        }
        self.defer_flag_record = deferral;
        // A cmp with 0 records a subtraction, though its host flags are read as `kind`.
        let recorded = if is_cmp { FlagKind::Sub } else { kind };
        self.store_lazy_op_from(recorded, size, result, source);
        self.live = Some(LiveFlags { kind });
    }

    /// Emits `dst = dst <alu_op> src` at `size` (1, 2, 4 or 8) and records its flags. `alu_op`
    /// is one of the `ALU_*` values; `ALU_CMP` and `ALU_TEST` discard the result. Returns true
    /// if it stored to memory (the caller follows with `smc_check`).
    ///
    /// Byte and word operations run in W registers on operands shifted up to the top of the
    /// word, so the host NZCV flags describe the narrow operation exactly and `jcc` can use
    /// them; the result is shifted back down for the write.
    #[allow(clippy::too_many_arguments)]
    fn alu(
        &mut self,
        insn: &Insn,
        alu_op: u8,
        dst: Dst,
        src: Src,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        // adc and sbb take the guest CF as their carry-in. With no host flags to read it from,
        // the interpreter's `condition_holds` computes it, and that call comes before the
        // operands are loaded because it clobbers every scratch register.
        let carry_in = matches!(alu_op, ALU_ADC | ALU_SBB);
        if matches!(alu_op, ALU_CMP | ALU_TEST) {
            if self.compare_in_place(insn, alu_op, dst, src, size, next_rip, insn_index, rip) {
                return false;
            }
        } else if carry_in {
            if self.add_carry_in_place(insn, alu_op, dst, src, size, next_rip, insn_index, rip) {
                return false;
            }
        } else if self.alu_in_place(insn, alu_op, dst, src, size, next_rip, insn_index, rip) {
            return false;
        }
        if !carry_in && size >= 4 {
            return self.alu_wide(insn, alu_op, dst, src, size, next_rip, insn_index, rip);
        }
        if matches!(alu_op, ALU_CMP | ALU_TEST) {
            self.compare_narrow(insn, alu_op, dst, src, size, next_rip, insn_index, rip);
            return false;
        }
        let live_carry = self.live_carry();
        if carry_in && live_carry.is_none() {
            self.carry_from_lazy_record();
        }
        match (dst, src) {
            (Dst::Mem, Src::Reg(reg, high)) => {
                self.load_dst(insn, dst, 0, size, next_rip, insn_index, rip);
                self.read_reg(1, reg, high);
            }
            (Dst::Mem, Src::Imm(immediate)) => {
                self.load_dst(insn, dst, 0, size, next_rip, insn_index, rip);
                self.asm.mov_imm(1, immediate);
            }
            (Dst::Reg(reg, high), Src::Mem) => {
                self.load_operand(insn, next_rip, 1, size, insn_index, rip);
                self.read_reg(0, reg, high);
            }
            (Dst::Reg(dst_reg, dst_high), Src::Reg(src_reg, src_high)) => {
                self.read_reg(0, dst_reg, dst_high);
                self.read_reg(1, src_reg, src_high);
            }
            (Dst::Reg(reg, high), Src::Imm(immediate)) => {
                self.read_reg(0, reg, high);
                self.asm.mov_imm(1, immediate);
            }
            (Dst::Mem, Src::Mem) => unreachable!(),
        }
        let is64 = size == 8;
        let (a, b, shift) = if size < 4 {
            let shift = WORD_BITS - 8 * size as u32;
            self.asm.lsl_imm_sized(SCRATCH_A, 0, shift, false);
            self.asm.lsl_imm_sized(SCRATCH_B, 1, shift, false);
            (SCRATCH_A, SCRATCH_B, shift)
        } else {
            (0, 1, 0)
        };
        if carry_in {
            // Inline memory accesses preserve the host flags, so a live carry is still there.
            if let Some(live) = live_carry {
                self.carry_from_live_flags(SAVED_EXTRA, live);
            }
            if size < 4 {
                // The host carry enters at bit 0, below the shifted operands. With a carry-in,
                // ones in the `shift` bits under the second operand make it ripple up into the
                // operation's lowest bit and leave zeros behind (so Z still describes the narrow
                // result): for `adcs` 1...1 + 0 + C=1, for `sbcs` 0 + ~(1...1) + C=0 (sbcs adds
                // the complement, with C = no borrow). Without one the low bits stay zero and
                // nothing ripples. The fill is (CF << shift) - CF; neither op touches the flags.
                let fill = SCRATCH_C;
                self.asm.lsl_imm_sized(fill, SAVED_EXTRA, shift, false);
                self.asm.sub(fill, fill, SAVED_EXTRA, false);
                self.asm.orr(b, b, fill, false);
            }
            // Host C = the carry-in for `adcs`, its complement for `sbcs`.
            if alu_op == ALU_ADC {
                self.asm.cmp_imm(SAVED_EXTRA, 1, true);
            } else {
                self.asm.subs(XZR, XZR, SAVED_EXTRA, true);
            }
        }
        // `orr` and `eor` do not set flags, so a flag-setting `ands` of the result follows.
        let kind = match alu_op {
            ALU_ADD => {
                self.asm.adds(a, a, b, is64);
                FlagKind::Add
            }
            ALU_OR => {
                self.asm.orr(a, a, b, is64);
                self.asm.ands(XZR, a, a, is64);
                FlagKind::Logic
            }
            ALU_AND => {
                self.asm.ands(a, a, b, is64);
                FlagKind::Logic
            }
            ALU_ADC => {
                self.asm.adcs(a, a, b, is64);
                FlagKind::Adc
            }
            ALU_SBB => {
                self.asm.sbcs(a, a, b, is64);
                FlagKind::Sbb
            }
            ALU_SUB => {
                self.asm.subs(a, a, b, is64);
                FlagKind::Sub
            }
            _ => {
                debug_assert_eq!(alu_op, ALU_XOR);
                if matches!((dst, src), (Dst::Reg(d, dh), Src::Reg(s, sh)) if d == s && dh == sh) {
                    // The zeroing idiom: an `eor` of a register with itself still waits for
                    // the old value on Apple and Oryon cores (the QEMU fork's F-735), so the
                    // zero and its flags come from xzr.
                    self.asm.ands(a, XZR, XZR, is64);
                } else {
                    self.asm.eor(a, a, b, is64);
                    self.asm.ands(XZR, a, a, is64);
                }
                FlagKind::Logic
            }
        };
        if size < 4 {
            self.asm.lsr_imm_sized(0, a, shift, false);
        }
        let deferral = Self::deferrable_record(alu_op, dst, src);
        if deferral.is_some() {
            // Register-only: nothing can fault before the new record replaces the old one, so
            // the old one need not be stored first when the destination register is written.
            self.pending_flags = None;
            if src == Src::Mem {
                self.park_memory_operand(1);
            }
        }
        // A 32-bit result written to a register zero-extends, which the W-form op already did.
        let stored = self.store_dst(dst, size, insn_index, rip);
        self.defer_flag_record = deferral;
        self.store_lazy_op(kind, size);
        stored
    }

    /// `cmp` and `test` of pinned registers, constants and a memory operand, on the operands where
    /// they are, with the record deferred. A byte or word is compared zero-extended, which gets
    /// everything but SF and OF right; when a condition that follows reads those, `alu`'s shifted
    /// form does it instead. Returns false, emitting nothing, for that and for high bytes.
    #[allow(clippy::too_many_arguments)]
    fn compare_in_place(
        &mut self,
        insn: &Insn,
        alu_op: u8,
        dst: Dst,
        src: Src,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        const MEMORY: u32 = 0;
        const SCRATCH: u32 = 1;
        let is64 = size == 8;
        let narrow = size < 4;
        let width_mask = crate::cpu::flags::mask(size);
        let a = match dst {
            Dst::Mem => FlagOperand::MemoryOperand,
            _ => match dst_reg_host(dst) {
                Some(host) => FlagOperand::Host(host),
                None => return false,
            },
        };
        let b = match src {
            Src::Mem => FlagOperand::MemoryOperand,
            Src::Imm(immediate) => FlagOperand::Imm(immediate & width_mask),
            Src::Reg(reg, false) => FlagOperand::Host(pinned_host(reg)),
            Src::Reg(_, true) => return false,
        };
        let test = alu_op == ALU_TEST;
        // `test` with a constant whose sign bit is clear has SF clear, as N is.
        let sign_clear = matches!(b, FlagOperand::Imm(value) if test && value & crate::cpu::flags::sign(size) == 0);
        if narrow && !sign_clear {
            let missing = CONDITIONS_ON_SIGN | if test { 0 } else { CONDITIONS_ON_OVERFLOW };
            if conditions_read(self.insns, insn_index as usize) & missing != 0 {
                return false;
            }
        }
        let memory = a == FlagOperand::MemoryOperand || b == FlagOperand::MemoryOperand;
        if memory {
            self.load_operand(insn, next_rip, MEMORY, size, insn_index, rip);
        }
        let host = |operand| match operand {
            FlagOperand::Host(host) => host,
            _ => MEMORY,
        };
        let first = host(a);
        // Zero-extended already; a pinned register has the rest of the guest's above a narrow
        // operand.
        let first_is_wide = !narrow || a == FlagOperand::MemoryOperand;
        let kind = if test {
            match b {
                FlagOperand::Imm(value) => {
                    if value == 0 {
                        self.asm.ands(XZR, XZR, XZR, is64);
                    } else if !self.asm.ands_imm(XZR, first, value, is64) {
                        self.asm.mov_imm(SCRATCH, value);
                        self.asm.tst(first, SCRATCH, is64);
                    }
                }
                _ if first_is_wide || b == FlagOperand::MemoryOperand => {
                    self.asm.tst(first, host(b), is64)
                }
                _ if a == b => self.asm.tst_imm(first, width_mask, false),
                _ => {
                    self.asm.and(SCRATCH, first, host(b), false);
                    self.asm.tst_imm(SCRATCH, width_mask, false);
                }
            }
            if narrow && !sign_clear {
                FlagKind::NarrowLogic
            } else {
                FlagKind::Logic
            }
        } else if narrow && !first_is_wide && b == FlagOperand::Imm(0) {
            // No borrow and no overflow, as after a `test`.
            self.asm.tst_imm(first, width_mask, false);
            FlagKind::NarrowLogic
        } else {
            let first = if first_is_wide {
                first
            } else {
                if size == 1 {
                    self.asm.uxtb(SCRATCH, first);
                } else {
                    self.asm.uxth(SCRATCH, first);
                }
                SCRATCH
            };
            match b {
                FlagOperand::Imm(value) => {
                    let negated = value.wrapping_neg() & width_mask;
                    if value < IMM12_LIMIT as u64 {
                        self.asm.cmp_imm(first, value as u32, is64);
                    } else if !narrow && negated < IMM12_LIMIT as u64 {
                        self.asm.adds_imm(XZR, first, negated as u32, is64);
                    } else {
                        // Neither operand is `FLUSH_SCRATCH`, and nothing is flushed before the compare.
                        self.asm.mov_imm(FLUSH_SCRATCH, value);
                        self.asm.cmp(first, FLUSH_SCRATCH, is64);
                    }
                }
                FlagOperand::Host(second) if narrow => self.asm.cmp_extended(first, second, size),
                _ => self.asm.cmp(first, host(b), is64),
            }
            if narrow {
                FlagKind::NarrowSub
            } else {
                FlagKind::Sub
            }
        };
        // Nothing faults from here on: the new record replaces the old one, which may name the
        // slot.
        self.pending_flags = None;
        if self.skip_flag_record {
            self.flag_records_skipped += 1;
        } else {
            if memory {
                self.park_memory_operand(MEMORY);
            }
            self.pending_flags = Some(PendingFlags {
                lazy_op: if test {
                    LazyFlagsOp::Logic
                } else {
                    LazyFlagsOp::Sub
                },
                size,
                result: if test {
                    PendingResult::And(a, b)
                } else {
                    PendingResult::Sub(a, b)
                },
                source: b,
            });
        }
        self.live = Some(LiveFlags { kind });
        true
    }

    /// Keeps a loaded memory operand for a deferred flag record (`FlagOperand::MemoryOperand`).
    /// The record before must be gone: it may name the slot.
    fn park_memory_operand(&mut self, value: u32) {
        debug_assert!(self.pending_flags.is_none());
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::FlagRecord);
        self.asm.str(value, SP, MEMORY_OPERAND_SLOT);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// `alu` for a 32- or 64-bit add, sub, and, or or xor whose record can be deferred
    /// (`deferrable_record`: a pinned register with one, a constant or memory): the operation runs
    /// on the pinned register itself, with no copies through x0 and x1. A 32-bit W-form result
    /// zero-extends into the pinned register as x86 does. The host flags come out exactly as
    /// `alu`'s do (`live` relies on that); adding a constant as `subs` of its negation (not zero)
    /// gives the same carry and overflow. `or` and `xor` set the host flags only for a condition
    /// that follows. Returns false, emitting nothing, for anything else.
    #[allow(clippy::too_many_arguments)]
    fn alu_in_place(
        &mut self,
        insn: &Insn,
        alu_op: u8,
        dst: Dst,
        src: Src,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        if size < 4 {
            return false;
        }
        let Some(deferral) = Self::deferrable_record(alu_op, dst, src) else {
            return false;
        };
        let (Dst::Reg(dst_reg, _), Some(dst_host)) = (dst, dst_reg_host(dst)) else {
            return false;
        };
        const OPERAND: u32 = 0;
        let is64 = size == 8;
        let operand = match src {
            Src::Reg(src_reg, _) => InPlaceOperand::Register(pinned_host(src_reg)),
            Src::Mem => {
                self.load_operand(insn, next_rip, OPERAND, size, insn_index, rip);
                InPlaceOperand::Register(OPERAND)
            }
            Src::Imm(immediate) => {
                let arithmetic = matches!(alu_op, ALU_ADD | ALU_SUB);
                match add_sub_immediate(immediate, is64) {
                    Some(encoded) if arithmetic => InPlaceOperand::AddSub(encoded),
                    _ if !arithmetic && is_bitmask_immediate(immediate, is64) => {
                        InPlaceOperand::Bitmask(immediate)
                    }
                    _ => InPlaceOperand::Register(self.immediate_source(immediate, OPERAND)),
                }
            }
        };
        let same_register = matches!(src, Src::Reg(src_reg, _) if src_reg == dst_reg);
        // Nothing can fault from here on, before the new record replaces the old one.
        self.pending_flags = None;
        if src == Src::Mem && !self.skip_flag_record {
            self.park_memory_operand(OPERAND);
        }
        let kind = match alu_op {
            ALU_ADD => FlagKind::Add,
            ALU_SUB => FlagKind::Sub,
            _ => FlagKind::Logic,
        };
        self.asm.write_pinned(|asm| match (alu_op, operand) {
            // The zeroing idiom: see `alu` (F-735) for why not from the register itself.
            // `subs` of xzr from itself sets C (no borrow) as `subs r, r, r` would.
            (ALU_SUB, _) if same_register => asm.subs(dst_host, XZR, XZR, is64),
            (ALU_XOR, _) if same_register => asm.ands(dst_host, XZR, XZR, is64),
            (_, InPlaceOperand::AddSub(immediate)) => {
                let subtract = (alu_op != ALU_ADD) != immediate.negated;
                asm.add_sub_flags_imm(
                    subtract,
                    dst_host,
                    dst_host,
                    immediate.imm12,
                    immediate.shifted_by_12,
                    is64,
                );
            }
            (ALU_ADD, InPlaceOperand::Register(rm)) => asm.adds(dst_host, dst_host, rm, is64),
            (ALU_SUB, InPlaceOperand::Register(rm)) => asm.subs(dst_host, dst_host, rm, is64),
            (ALU_OR, InPlaceOperand::Register(rm)) => asm.orr(dst_host, dst_host, rm, is64),
            (ALU_XOR, InPlaceOperand::Register(rm)) => asm.eor(dst_host, dst_host, rm, is64),
            (_, InPlaceOperand::Register(rm)) => asm.ands(dst_host, dst_host, rm, is64),
            (_, InPlaceOperand::Bitmask(mask)) => {
                let encoded = match alu_op {
                    ALU_OR => {
                        asm.orr_imm(dst_host, dst_host, mask, is64);
                        true
                    }
                    ALU_XOR => asm.eor_imm(dst_host, dst_host, mask, is64),
                    _ => asm.ands_imm(dst_host, dst_host, mask, is64),
                };
                debug_assert!(encoded, "checked by is_bitmask_immediate");
            }
        });
        let flags_set =
            matches!(alu_op, ALU_ADD | ALU_SUB | ALU_AND) || same_register && alu_op == ALU_XOR;
        let conditions = if flags_set {
            0
        } else {
            conditions_read(self.insns, insn_index as usize)
        };
        if conditions != 0 {
            // `orr` and `eor` set no flags.
            self.asm.tst(dst_host, dst_host, is64);
        }
        self.defer_flag_record = Some(deferral);
        self.store_lazy_op(kind, size);
        if !flags_set && conditions == 0 {
            self.live = None;
        }
        true
    }

    /// `alu` for a 32- or 64-bit adc or sbb of a pinned register: on the register itself, with
    /// the carry straight from the host's when the instruction before left it there in the right
    /// sense (`adcs` adds C, `sbcs` borrows on not-C). The record is deferred, but for the carry-in:
    /// that is in `Cpu::lazy_src2` already, which only the record this one replaces could still
    /// have read. Returns false, emitting nothing, for anything else.
    #[allow(clippy::too_many_arguments)]
    fn add_carry_in_place(
        &mut self,
        insn: &Insn,
        alu_op: u8,
        dst: Dst,
        src: Src,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        const OPERAND: u32 = 0;
        let Some(host) = dst_reg_host(dst).filter(|_| size >= 4) else {
            return false;
        };
        let source = match src {
            Src::Reg(_, true) => return false,
            Src::Reg(reg, false) => pinned_host(reg),
            Src::Imm(0) => XZR,
            _ => OPERAND,
        };
        let is64 = size == 8;
        let subtract = alu_op == ALU_SBB;
        let live = self.live_carry();
        let usable = live.is_some_and(|live| match live.kind {
            FlagKind::Add | FlagKind::Adc | FlagKind::Carry => !subtract,
            FlagKind::Sub
            | FlagKind::SignExtendedSub
            | FlagKind::Sbb
            | FlagKind::NarrowSub
            | FlagKind::FloatCompare => subtract,
            _ => false,
        });
        if !usable {
            match live {
                Some(live) => self.live_carry_to(SAVED_EXTRA, live),
                None => self.carry_from_lazy_record(),
            }
        }
        match src {
            Src::Mem => {
                self.load_operand(insn, next_rip, OPERAND, size, insn_index, rip);
            }
            Src::Imm(0) | Src::Reg(..) => {}
            Src::Imm(immediate) => self.asm.mov_imm(OPERAND, immediate),
        }
        // Nothing can fault from here on, before the new record replaces the old one.
        self.pending_flags = None;
        let recorded = !self.skip_flag_record;
        if !usable {
            if subtract {
                self.asm.subs(XZR, XZR, SAVED_EXTRA, true);
            } else {
                self.asm.cmp_imm(SAVED_EXTRA, 1, true);
            }
        }
        if recorded {
            let carry = if usable {
                self.asm.cset(FLUSH_SCRATCH, if subtract { CC } else { CS });
                FLUSH_SCRATCH
            } else {
                SAVED_EXTRA
            };
            self.asm.str(carry, CPU, LAZY_SRC2_OFFSET);
        }
        let mut result_source = match src {
            Src::Imm(immediate) => FlagOperand::Imm(immediate),
            Src::Mem => FlagOperand::MemoryOperand,
            Src::Reg(..) => FlagOperand::Host(source),
        };
        let (mut minuend, mut subtrahend) = (host, source);
        if source == host {
            if subtract {
                // -CF, and the same flags, whatever the register held: compilers make masks
                // this way, and need not wait for it.
                (minuend, subtrahend) = (XZR, XZR);
                result_source = FlagOperand::Host(XZR);
            } else {
                result_source = FlagOperand::MemoryOperand;
            }
        }
        if recorded && result_source == FlagOperand::MemoryOperand {
            self.park_memory_operand(source);
        }
        self.asm.write_pinned(|asm| {
            if subtract {
                asm.sbcs(host, minuend, subtrahend, is64)
            } else {
                asm.adcs(host, host, source, is64)
            }
        });
        self.defer_flag_record = Some((PendingResult::Host(host), result_source));
        self.store_lazy_op(
            if subtract {
                FlagKind::Sbb
            } else {
                FlagKind::Adc
            },
            size,
        );
        true
    }

    /// `alu` for the other 32- and 64-bit instructions without a carry-in: one operand is in
    /// memory, or a register is not pinned, or the record cannot be deferred. Pinned registers
    /// are still operated on in place.
    #[allow(clippy::too_many_arguments)]
    fn alu_wide(
        &mut self,
        insn: &Insn,
        alu_op: u8,
        dst: Dst,
        src: Src,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let is64 = size == 8;
        let memory = match (dst, src) {
            (Dst::Mem, _) => Some(0),
            (_, Src::Mem) => Some(1),
            _ => None,
        };
        // First, because its slow path clobbers every scratch register.
        if let Some(loaded) = memory {
            self.load_operand(insn, next_rip, loaded, size, insn_index, rip);
        }
        let first = match dst {
            Dst::Reg(reg, _) => pinned_host(reg),
            Dst::Mem => 0,
        };
        let mut second = match src {
            Src::Reg(reg, _) => pinned_host(reg),
            Src::Imm(immediate) => self.immediate_source(immediate, 1),
            Src::Mem => 1,
        };
        let keeps_result = !matches!(alu_op, ALU_CMP | ALU_TEST);
        let result = match dst {
            Dst::Reg(reg, _) if keeps_result => {
                // Nothing can fault any more, and the new record replaces the old one.
                self.pending_flags = None;
                pinned_host(reg)
            }
            _ => 0,
        };
        if second == result {
            // `add r, r`: the record needs the old value.
            self.asm.mov(1, second);
            second = 1;
        }
        let same_register = matches!((dst, src), (Dst::Reg(a, _), Src::Reg(b, _)) if a == b);
        self.asm.write_pinned(|asm| match alu_op {
            ALU_ADD => asm.adds(result, first, second, is64),
            ALU_SUB | ALU_CMP => asm.subs(result, first, second, is64),
            ALU_AND | ALU_TEST => asm.ands(result, first, second, is64),
            // The zeroing idiom: see `alu`.
            ALU_XOR if same_register => asm.ands(result, XZR, XZR, is64),
            _ => {
                // These set no flags.
                if alu_op == ALU_OR {
                    asm.orr(result, first, second, is64);
                } else {
                    asm.eor(result, first, second, is64);
                }
                asm.tst(result, result, is64);
            }
        });
        let kind = match alu_op {
            ALU_ADD => FlagKind::Add,
            ALU_SUB | ALU_CMP => FlagKind::Sub,
            _ => FlagKind::Logic,
        };
        let stored = match dst {
            Dst::Reg(..) if keeps_result => {
                if kind == FlagKind::Logic {
                    // Only the result matters to a logic record, and that stays where it is.
                    self.defer_flag_record =
                        Some((PendingResult::Host(result), FlagOperand::Host(XZR)));
                }
                false
            }
            Dst::Mem if keeps_result => self.store_dst(dst, size, insn_index, rip),
            _ => false,
        };
        self.store_lazy_op_from(kind, size, result, second);
        stored
    }

    /// What a deferred record of `alu`'s instruction names (`PendingFlags`), when its operands
    /// are pinned registers or a constant and the values survive the instruction: the result is
    /// the destination register after it (or, for cmp and test, recomputed from the operands),
    /// the source a register the instruction does not write or the immediate. adc and sbb
    /// (carry-in in `lazy_src2`) and high-byte operands are stored as before.
    fn deferrable_record(alu_op: u8, dst: Dst, src: Src) -> Option<(PendingResult, FlagOperand)> {
        let Dst::Reg(dst_reg, false) = dst else {
            return None;
        };
        let dst_host = pinned_host(dst_reg);
        let (source, same_register) = match src {
            Src::Reg(src_reg, false) => {
                (FlagOperand::Host(pinned_host(src_reg)), src_reg == dst_reg)
            }
            Src::Imm(immediate) => (FlagOperand::Imm(immediate), false),
            Src::Mem => (FlagOperand::MemoryOperand, false),
            _ => return None,
        };
        match alu_op {
            ALU_CMP => Some((
                PendingResult::Sub(FlagOperand::Host(dst_host), source),
                source,
            )),
            ALU_TEST => Some((
                PendingResult::And(FlagOperand::Host(dst_host), source),
                source,
            )),
            ALU_ADC | ALU_SBB => None,
            // `sub r, r` and `xor r, r` leave 0 and the old value is gone, but a Sub record of
            // a zero result has no carry, overflow or AF whatever its source, and a Logic one
            // ignores it.
            ALU_SUB | ALU_XOR if same_register => {
                Some((PendingResult::Host(XZR), FlagOperand::Host(XZR)))
            }
            // `and r, r` and `or r, r` leave r; `add r, r` needs the old r, which is gone.
            ALU_AND | ALU_OR if same_register => Some((PendingResult::Host(dst_host), source)),
            ALU_ADD if same_register => None,
            _ => Some((PendingResult::Host(dst_host), source)),
        }
    }

    /// Leaves the guest CF (0 or 1) in `SAVED_EXTRA` when no host flags are live (the carry-in of
    /// `adc`/`sbb`), from the record the last flag writer left in `Cpu`.
    fn carry_from_lazy_record(&mut self) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::FlagRead);
        self.flush_flags();
        self.asm.bl_leaf(self.addrs.record_carry.address());
        self.asm.ldr(SAVED_EXTRA, SP, STUB_SCRATCH_SLOT);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// The host flags, when CF can be had from them (`carry_from_live_flags`).
    fn live_carry(&self) -> Option<LiveFlags> {
        self.live.filter(|live| live.kind != FlagKind::Result)
    }

    /// Puts the current CF (0 or 1) into `rd`. Needs the host flags (`live`); `inc`/`dec`
    /// leave CF alone, so after one the carry is the one they recorded in `lazy_src`.
    fn carry_from_live_flags(&mut self, rd: u32, live: LiveFlags) {
        self.flush_flags();
        self.live_carry_to(rd, live);
    }

    /// `carry_from_live_flags` for a caller that replaces the pending flag record: stores it only
    /// if the carry is in it.
    fn live_carry_to(&mut self, rd: u32, live: LiveFlags) {
        if matches!(live.kind, FlagKind::Inc | FlagKind::Dec)
            && self
                .pending_flags
                .is_some_and(|pending| pending.source != FlagOperand::CarryInPlace)
        {
            self.flush_flags();
        }
        match live.kind {
            FlagKind::Add | FlagKind::Adc | FlagKind::Carry => self.asm.cset(rd, CS),
            FlagKind::Product => self.asm.cset(rd, NE),
            FlagKind::Result => unreachable!("`live_carry` refuses it"),
            FlagKind::Sub
            | FlagKind::SignExtendedSub
            | FlagKind::Sbb
            | FlagKind::FloatCompare
            | FlagKind::NarrowSub => self.asm.cset(rd, CC),
            FlagKind::HostCompare => self.asm.cset(rd, LT),
            FlagKind::Logic | FlagKind::NarrowLogic => self.asm.mov_imm(rd, 0),
            FlagKind::Inc | FlagKind::Dec => {
                // The other bits may be a shift's OF (`keep_old_carry`).
                self.asm.ldrb(rd, CPU, LAZY_SRC_OFFSET);
                assert!(self.asm.and_imm(rd, rd, 1, false));
            }
        }
    }

    /// `inc`/`dec` of a register or memory operand. x86 leaves CF alone, so their record's second
    /// operand is the CF before them, which is worked out only if the record is stored
    /// (`FlagOperand::CarryOfOldRecord`).
    #[allow(clippy::too_many_arguments)]
    fn inc_dec(
        &mut self,
        insn: &Insn,
        decrement: bool,
        dst: Dst,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let (kind, lazy_op) = if decrement {
            (FlagKind::Dec, LazyFlagsOp::Dec)
        } else {
            (FlagKind::Inc, LazyFlagsOp::Inc)
        };
        let is64 = size == 8;
        if let Some(host) = dst_reg_host(dst).filter(|_| size >= 4) {
            let source = if flags_dead_after(self.insns, insn_index as usize) {
                None
            } else {
                Some(self.carry_to_keep())
            };
            // Register-only: nothing can fault before the new record replaces the old one.
            self.pending_flags = source.map(|source| PendingFlags {
                lazy_op,
                size,
                result: PendingResult::Host(host),
                source,
            });
            self.asm.write_pinned(|asm| {
                if decrement {
                    asm.subs_imm(host, host, 1, is64);
                } else {
                    asm.adds_imm(host, host, 1, is64);
                }
            });
            self.live = Some(LiveFlags { kind });
            return false;
        }
        let live = self.live_carry();
        if live.is_none() {
            // The record the CF will come from, before a store that can fault on it.
            self.flush_flags();
        }
        self.load_dst(insn, dst, 0, size, next_rip, insn_index, rip);
        let source = match live {
            Some(live) => {
                self.carry_from_live_flags(1, live);
                FlagOperand::Host(1)
            }
            None => FlagOperand::CarryOfOldRecord,
        };
        if size >= 4 {
            if decrement {
                self.asm.subs_imm(0, 0, 1, is64);
            } else {
                self.asm.adds_imm(0, 0, 1, is64);
            }
        } else {
            let shift = WORD_BITS - 8 * size as u32;
            self.asm.lsl_imm_sized(SCRATCH_A, 0, shift, false);
            self.asm.mov_imm(SCRATCH_B, 1 << shift);
            if decrement {
                self.asm.subs(SCRATCH_A, SCRATCH_A, SCRATCH_B, false);
            } else {
                self.asm.adds(SCRATCH_A, SCRATCH_A, SCRATCH_B, false);
            }
            self.asm.lsr_imm_sized(0, SCRATCH_A, shift, false);
        }
        let stored = self.store_dst(dst, size, insn_index, rip);
        self.pending_flags = Some(PendingFlags {
            lazy_op,
            size,
            result: PendingResult::Host(0),
            source,
        });
        // x0 and x1 do not outlive the instruction.
        self.flush_flags();
        self.live = Some(LiveFlags { kind });
        stored
    }

    /// The CF an `inc` or `dec` of a pinned register leaves alone, as the source of its record.
    /// The caller replaces `pending_flags`. Emits at most the capture of a live host carry.
    fn carry_to_keep(&mut self) -> FlagOperand {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::FlagRead);
        let pending = self
            .pending_flags
            .map(|pending| (pending.lazy_op, pending.source));
        let source = match (pending, self.live_carry().map(|live| live.kind)) {
            // A run of incs and decs keeps the CF from before the first.
            (Some((LazyFlagsOp::Inc | LazyFlagsOp::Dec, source)), _) => source,
            (Some((LazyFlagsOp::Logic, _)), _)
            | (_, Some(FlagKind::Logic | FlagKind::NarrowLogic)) => FlagOperand::Imm(0),
            // No record pending: theirs is in `Cpu`.
            (None, Some(FlagKind::Inc | FlagKind::Dec)) => FlagOperand::CarryInPlace,
            (_, Some(kind)) => {
                let carry = match kind {
                    FlagKind::Add | FlagKind::Adc | FlagKind::Carry => CS,
                    FlagKind::Sub
                    | FlagKind::SignExtendedSub
                    | FlagKind::Sbb
                    | FlagKind::NarrowSub
                    | FlagKind::FloatCompare => CC,
                    // Less or unordered.
                    FlagKind::HostCompare => LT,
                    FlagKind::Product => NE,
                    FlagKind::Logic
                    | FlagKind::NarrowLogic
                    | FlagKind::Inc
                    | FlagKind::Dec
                    | FlagKind::Result => unreachable!("above, or refused by `live_carry`"),
                };
                self.asm.cset(FLUSH_SCRATCH, carry);
                self.asm.str(FLUSH_SCRATCH, CPU, LAZY_SRC_OFFSET);
                FlagOperand::CarryInPlace
            }
            (_, None) => {
                self.flush_flags();
                FlagOperand::CarryOfOldRecord
            }
        };
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
        source
    }

    /// `neg`: flags are those of `0 - operand`.
    #[allow(clippy::too_many_arguments)]
    fn neg(
        &mut self,
        insn: &Insn,
        dst: Dst,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        if let Some(host) = dst_reg_host(dst).filter(|_| size >= 4) {
            self.pending_flags = None;
            self.asm
                .write_pinned(|asm| asm.subs(host, XZR, host, size == 8));
            self.defer_flag_record = Some((PendingResult::Host(host), FlagOperand::NegatedResult));
            self.store_lazy_op(FlagKind::Sub, size);
            return false;
        }
        self.load_dst(insn, dst, 0, size, next_rip, insn_index, rip);
        self.asm.mov(1, 0);
        if size >= 4 {
            self.asm.subs(0, XZR, 0, size == 8);
        } else {
            let shift = WORD_BITS - 8 * size as u32;
            self.asm.lsl_imm_sized(SCRATCH_A, 0, shift, false);
            self.asm.subs(SCRATCH_A, XZR, SCRATCH_A, false);
            self.asm.lsr_imm_sized(0, SCRATCH_A, shift, false);
        }
        let stored = self.store_dst(dst, size, insn_index, rip);
        self.store_lazy_op(FlagKind::Sub, size);
        stored
    }

    /// `not`: no flags change.
    #[allow(clippy::too_many_arguments)]
    fn not(
        &mut self,
        insn: &Insn,
        dst: Dst,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        if let Dst::Reg(reg, high) = dst {
            let source = pinned_host(reg);
            // A narrow `not` flips its bits in place and leaves the others.
            let lsb = if high { HIGH_BYTE_SHIFT } else { 0 };
            let flipped = crate::cpu::flags::mask(size) << lsb;
            self.define_gpr(reg, |asm, rd| {
                if size >= 4 {
                    asm.mvn(rd, source, size == 8);
                } else {
                    let encodable = asm.eor_imm(rd, source, flipped, true);
                    debug_assert!(encodable, "a run of ones");
                }
            });
            return false;
        }
        self.load_dst(insn, dst, 0, size, next_rip, insn_index, rip);
        self.asm.mvn(0, 0, size == 8);
        self.store_dst(dst, size, insn_index, rip)
    }

    /// Which full-width register a shift or rotate (`group 2`) can work on in place: at 32 and 64
    /// bits, where the host's shifts mask a variable count as x86 does. A count from CL needs
    /// dead flags as well, because a zero one keeps the old flags.
    fn shiftable_in_place(dst: Dst, size: u8, count: Option<u32>, flags_dead: bool) -> Option<u8> {
        match dst {
            Dst::Reg(reg, false) if size >= 4 && (count.is_some() || flags_dead) => Some(reg),
            _ => None,
        }
    }

    /// A shift or rotate of `reg` whose flags are overwritten before anything can read them
    /// (`flags_dead_after`): one host instruction, two for `rol` by CL.
    fn shift_without_flags(
        &mut self,
        operation: InPlaceShift,
        reg: u8,
        count: Option<u32>,
        size: u8,
    ) {
        let is64 = size == 8;
        // What an earlier instruction left pending is overwritten unread too.
        self.pending_flags = None;
        let value = pinned_host(reg);
        match count {
            Some(count) => self.define_gpr(reg, |asm, rd| {
                operation.emit_immediate(asm, rd, value, count, is64);
            }),
            None => {
                let mut amount = pinned_host(RCX_INDEX);
                if operation == InPlaceShift::RotateLeft {
                    // A right rotation by the complement, which `ror` takes modulo the width.
                    self.asm.sub(1, XZR, amount, false);
                    amount = 1;
                }
                self.define_gpr(reg, |asm, rd| match operation {
                    InPlaceShift::Shift(ShiftKind::Shl) => asm.lslv(rd, value, amount, is64),
                    InPlaceShift::Shift(ShiftKind::Shr) => asm.lsrv(rd, value, amount, is64),
                    InPlaceShift::Shift(ShiftKind::Sar) => asm.asrv(rd, value, amount, is64),
                    _ => asm.rorv(rd, value, amount, is64),
                });
            }
        }
        self.live = None;
    }

    /// `shift` of a 32- or 64-bit register by a constant: CF and OF come from the old value, so
    /// they are packed before the register is overwritten.
    fn shift_register(&mut self, kind: ShiftKind, reg: u8, count: u32, size: u8) {
        let is64 = size == 8;
        let bits = 8 * size as u32;
        let (flags, scratch) = (1, SCRATCH_C);
        let value = pinned_host(reg);
        // CF: the last bit shifted out.
        let carry_bit = if kind == ShiftKind::Shl {
            bits - count
        } else {
            count - 1
        };
        self.asm.ubfx(flags, value, carry_bit, 1, is64);
        match kind {
            ShiftKind::Shl => {
                // OF = CF ^ the new top bit, which is the one below the carry.
                self.asm.ubfx(scratch, value, carry_bit - 1, 1, is64);
                self.asm.eor(scratch, scratch, flags, false);
                self.asm.bfi(flags, scratch, CF_OF_OF_BIT, 1, false);
            }
            ShiftKind::Shr => {
                self.asm.ubfx(scratch, value, bits - 1, 1, is64);
                self.asm.bfi(flags, scratch, CF_OF_OF_BIT, 1, false);
            }
            ShiftKind::Sar => {}
        }
        // Nothing can fault, and the new record replaces the old one.
        self.pending_flags = None;
        let target = self.gpr_target(reg);
        self.asm.write_pinned(|asm| {
            InPlaceShift::Shift(kind).emit_immediate(asm, target, value, count, is64);
        });
        self.store_lazy_from(LazyFlagsOp::SzpCfOf, size, target, flags);
        self.live = None;
    }

    /// `shift` of a pinned register, 32 or 64 bits wide: on the register itself, with the operand
    /// parked for the flags (`FlagOperand::ShiftOut`), or no flags at all when a later instruction
    /// overwrites them first. What the next condition reads is left in the host flags when it is
    /// cheap. Returns false, emitting nothing, for anything else.
    fn shift_in_place(
        &mut self,
        kind: ShiftKind,
        dst: Dst,
        count: Option<u32>,
        size: u8,
        insn_index: u32,
    ) -> bool {
        let Some(host) = dst_reg_host(dst).filter(|_| size >= 4) else {
            return false;
        };
        let is64 = size == 8;
        let bits = 8 * size as u32;
        let rcx = pinned_host(RCX_INDEX);
        let dead = flags_dead_after(self.insns, insn_index as usize);
        if !dead && count.is_none() && host == rcx {
            // The record needs the count, which the shift overwrites.
            return false;
        }
        if !dead {
            if count.is_none() {
                // A count of zero keeps the record before.
                self.flush_flags();
            }
            #[cfg(jit_profile)]
            let outer = self.asm.enter_role(Role::FlagRecord);
            self.asm.str(host, SP, SHIFT_OPERAND_SLOT);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
        }
        // Register-only: nothing can fault before the new record replaces the old one.
        self.pending_flags = (!dead).then_some(PendingFlags {
            lazy_op: LazyFlagsOp::SzpCfOf,
            size,
            result: PendingResult::Host(host),
            source: FlagOperand::ShiftOut { kind, count },
        });
        self.live = None;
        let Some(count) = count else {
            // The host masks a variable count by the width, as x86 does.
            self.asm.write_pinned(|asm| match kind {
                ShiftKind::Shl => asm.lslv(host, host, rcx, is64),
                ShiftKind::Shr => asm.lsrv(host, host, rcx, is64),
                ShiftKind::Sar => asm.asrv(host, host, rcx, is64),
            });
            return true;
        };
        let conditions = if dead {
            0
        } else {
            conditions_read(self.insns, insn_index as usize)
        };
        const SCRATCH: u32 = 0;
        if kind == ShiftKind::Shl && conditions != 0 {
            // The last bit shifted out is the carry of doubling the rest of the shift, and a
            // change of sign there is OF as `Cpu::shift_rotate` has it.
            let mut operand = host;
            if count > 1 {
                self.asm.lsl_imm_sized(SCRATCH, host, count - 1, is64);
                operand = SCRATCH;
            }
            self.asm
                .write_pinned(|asm| asm.adds(host, operand, operand, is64));
            self.live = Some(LiveFlags {
                kind: FlagKind::Add,
            });
            return true;
        }
        let result = conditions & CONDITIONS_ON_RESULT != 0;
        if !result && conditions & CONDITIONS_ON_CARRY != 0 {
            self.asm.lsl_imm_sized(SCRATCH, host, bits - count, is64);
            self.asm.adds(XZR, SCRATCH, SCRATCH, is64);
            self.live = Some(LiveFlags {
                kind: FlagKind::Carry,
            });
        }
        self.asm.write_pinned(|asm| match kind {
            ShiftKind::Shl => asm.lsl_imm_sized(host, host, count, is64),
            ShiftKind::Shr => asm.lsr_imm_sized(host, host, count, is64),
            ShiftKind::Sar => asm.asr_imm_sized(host, host, count, is64),
        });
        if result {
            self.asm.tst(host, host, is64);
            self.live = Some(LiveFlags {
                kind: FlagKind::Result,
            });
        }
        true
    }

    /// `shift_in_place` for the low byte or word of a pinned register and an immediate count.
    fn narrow_shift_in_place(
        &mut self,
        kind: ShiftKind,
        dst: Dst,
        count: Option<u32>,
        size: u8,
        insn_index: u32,
    ) -> bool {
        const RESULT: u32 = 0;
        let (Some(host), Some(count)) = (dst_reg_host(dst).filter(|_| size < 4), count) else {
            return false;
        };
        let bits = 8 * size as u32;
        let dead = flags_dead_after(self.insns, insn_index as usize);
        if !dead {
            #[cfg(jit_profile)]
            let outer = self.asm.enter_role(Role::FlagRecord);
            self.asm.str(host, SP, SHIFT_OPERAND_SLOT);
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
        }
        self.pending_flags = (!dead).then_some(PendingFlags {
            lazy_op: LazyFlagsOp::SzpCfOf,
            size,
            result: PendingResult::Host(host),
            source: FlagOperand::ShiftOut {
                kind,
                count: Some(count),
            },
        });
        self.live = None;
        match kind {
            ShiftKind::Shl => self.asm.lsl_imm_sized(RESULT, host, count, false),
            ShiftKind::Shr => self.asm.ubfx(RESULT, host, count, bits - count, false),
            ShiftKind::Sar => self.asm.sbfm(RESULT, host, count, bits - 1, false),
        }
        self.asm
            .write_pinned(|asm| asm.bfi(host, RESULT, 0, bits, true));
        if !dead && conditions_read(self.insns, insn_index as usize) & CONDITIONS_ON_RESULT != 0 {
            self.asm.test_shifted_word(RESULT, WORD_BITS - bits);
            self.live = Some(LiveFlags {
                kind: FlagKind::Result,
            });
        }
        true
    }

    /// `shl`/`shr`/`sar` of an 8-, 16-, 32- or 64-bit operand by an immediate (`count_register`
    /// false; the count is `immediate`, already masked and non-zero) or by CL. Narrow operands
    /// run in W registers on the zero-extended value (sign-extended for `sar`): CL counts up to
    /// 31 are not masked by the width, and the W-register shifts give the interpreter's answer
    /// for counts beyond it (result 0 or the sign, CF 0 past the width) without special cases.
    /// The caller keeps immediate counts below the width, where the CF position is a fixed bit. The flags are recorded
    /// as `LazyFlagsOp::SzpCfOf` with CF and OF worked out here, the same formulas as
    /// `Cpu::shift_rotate` (OF for every count, not only 1). A CL count of zero changes
    /// neither flags nor value, which is a branch around the flag work; the destination is
    /// still written, as the interpreter does (a 32-bit destination zero-extends).
    #[allow(clippy::too_many_arguments)]
    fn shift(
        &mut self,
        insn: &Insn,
        kind: ShiftKind,
        dst: Dst,
        count: Option<u32>,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let is64 = size == 8;
        let bits = 8 * size as u32;
        let flags_dead = flags_dead_after(self.insns, insn_index as usize);
        let in_place = Self::shiftable_in_place(dst, size, count, flags_dead);
        if let Some(reg) = in_place.filter(|_| flags_dead) {
            self.shift_without_flags(InPlaceShift::Shift(kind), reg, count, size);
            return false;
        }
        if self.shift_in_place(kind, dst, count, size, insn_index)
            || self.narrow_shift_in_place(kind, dst, count, size, insn_index)
        {
            return false;
        }
        if let (Some(reg), Some(count)) = (in_place, count) {
            self.shift_register(kind, reg, count, size);
            return false;
        }
        if count.is_none() {
            // A count of zero keeps the record before.
            self.flush_flags();
        }
        self.load_dst(insn, dst, 0, size, next_rip, insn_index, rip);
        match (size, kind) {
            // A register read is raw; a count that is zero after masking still zero-extends.
            (4, _) => self.asm.uxtw(0, 0),
            (1, ShiftKind::Sar) => self.asm.sxtb(0, 0, false),
            (2, ShiftKind::Sar) => self.asm.sxth(0, 0, false),
            (1, _) => self.asm.uxtb(0, 0),
            (2, _) => self.asm.uxth(0, 0),
            _ => {}
        }
        let skip = self.asm.label();
        let (result, flags, scratch) = (SCRATCH_A, 1, SCRATCH_C);
        match count {
            Some(count) => {
                match kind {
                    ShiftKind::Shl => self.asm.lsl_imm_sized(result, 0, count, is64),
                    ShiftKind::Shr => self.asm.lsr_imm_sized(result, 0, count, is64),
                    ShiftKind::Sar => self.asm.asr_imm_sized(result, 0, count, is64),
                }
                // CF: the last bit shifted out.
                let carry_bit = if kind == ShiftKind::Shl {
                    bits - count
                } else {
                    count - 1
                };
                self.asm.ubfx(flags, 0, carry_bit, 1, is64);
                match kind {
                    ShiftKind::Shl => {
                        self.asm.ubfx(scratch, result, bits - 1, 1, is64);
                        self.asm.eor(scratch, scratch, flags, false);
                        self.asm.bfi(flags, scratch, CF_OF_OF_BIT, 1, false);
                    }
                    ShiftKind::Shr => {
                        self.asm.ubfx(scratch, 0, bits - 1, 1, is64);
                        self.asm.bfi(flags, scratch, CF_OF_OF_BIT, 1, false);
                    }
                    ShiftKind::Sar => {}
                }
                self.asm.mov(0, result);
            }
            None => {
                self.load_gpr(flags, RCX_INDEX);
                let count_mask = if is64 { 63 } else { 31 };
                assert!(self.asm.and_imm(flags, flags, count_mask, true));
                self.asm.mov(SAVED_EXTRA, flags);
                self.asm.cbz(SAVED_EXTRA, skip, true);
                // x1 = count from here on; the result lands in `result`, CF/OF in `flags`.
                let count_register = SCRATCH_B;
                self.asm.mov(count_register, flags);
                match kind {
                    ShiftKind::Shl => {
                        self.asm.lslv(result, 0, count_register, is64);
                        // CF = (value >> (bits - count)) & 1
                        self.asm.mov_imm(scratch, bits as u64);
                        self.asm.sub(scratch, scratch, count_register, false);
                        self.asm.lsrv(scratch, 0, scratch, is64);
                    }
                    ShiftKind::Shr | ShiftKind::Sar => {
                        if kind == ShiftKind::Shr {
                            self.asm.lsrv(result, 0, count_register, is64);
                        } else {
                            self.asm.asrv(result, 0, count_register, is64);
                        }
                        // CF = (value >> (count - 1)) & 1
                        self.asm.sub_imm(scratch, count_register, 1, false);
                        if kind == ShiftKind::Shr {
                            self.asm.lsrv(scratch, 0, scratch, is64);
                        } else {
                            self.asm.asrv(scratch, 0, scratch, is64);
                        }
                    }
                }
                self.asm.ubfx(flags, scratch, 0, 1, false);
                match kind {
                    ShiftKind::Shl => {
                        self.asm.ubfx(scratch, result, bits - 1, 1, is64);
                        self.asm.eor(scratch, scratch, flags, false);
                        self.asm.bfi(flags, scratch, CF_OF_OF_BIT, 1, false);
                    }
                    ShiftKind::Shr => {
                        self.asm.ubfx(scratch, 0, bits - 1, 1, is64);
                        self.asm.bfi(flags, scratch, CF_OF_OF_BIT, 1, false);
                    }
                    ShiftKind::Sar => {}
                }
                self.asm.mov(0, result);
                self.asm.bind(skip);
            }
        }
        let stored = self.store_dst(dst, size, insn_index, rip);
        if count.is_none() {
            let no_flags = self.asm.label();
            self.asm.cbz(SAVED_EXTRA, no_flags, true);
            self.store_lazy(LazyFlagsOp::SzpCfOf, size);
            self.asm.bind(no_flags);
        } else {
            self.store_lazy(LazyFlagsOp::SzpCfOf, size);
        }
        // Not mirrored by the host flags (a zero count leaves the old ones in place, so this is
        // also the right state for the CL form).
        self.live = None;
        stored
    }
    /// `imul` into a pinned register: one instruction when a later one overwrites the flags,
    /// and otherwise the record deferred with what the overflow is worked out from in a slot.
    /// Returns false, emitting nothing, for the other registers.
    fn imul_in_place(
        &mut self,
        insn: &Insn,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let dst = pinned_host(insn.reg);
        let (scratch, constant, above) = (0, 1, SCRATCH_A);
        let is64 = size == 8;
        let source = match Self::rm_src(insn, size) {
            Src::Reg(reg, _) => pinned_host(reg),
            _ => {
                self.load_operand(insn, next_rip, scratch, size, insn_index, rip);
                scratch
            }
        };
        let other = if insn.op == 0x1af {
            dst
        } else {
            self.asm
                .mov_imm(constant, Self::immediate_for(size, insn.imm));
            constant
        };
        // Nothing can fault from here on, before the new record replaces the old one.
        self.pending_flags = None;
        self.live = None;
        if flags_dead_after(self.insns, insn_index as usize) {
            self.asm
                .write_pinned(|asm| asm.mul(dst, source, other, is64));
            return true;
        }
        if is64 {
            self.asm.smulh(above, source, other);
            self.asm
                .write_pinned(|asm| asm.mul(dst, source, other, true));
        } else {
            self.asm.smull(above, source, other);
            self.asm.write_pinned(|asm| asm.uxtw(dst, above));
        }
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::FlagRecord);
        self.asm.str(above, SP, SHIFT_OPERAND_SLOT);
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
        self.pending_flags = Some(PendingFlags {
            lazy_op: LazyFlagsOp::SzpCfOf,
            size,
            result: PendingResult::Host(dst),
            source: FlagOperand::ProductOverflow,
        });
        if conditions_read(self.insns, insn_index as usize)
            & (CONDITIONS_ON_CARRY | CONDITIONS_ON_OVERFLOW)
            != 0
        {
            if is64 {
                self.asm.cmp_sign_of(above, dst);
            } else {
                self.asm.cmp_sign_extended_word(above, dst);
            }
            self.live = Some(LiveFlags {
                kind: FlagKind::Product,
            });
        }
        true
    }

    /// `imul r, r/m` and the three-operand `imul r, r/m, imm`, at 32 and 64 bits. SF/ZF/PF
    /// come from the truncated product and CF = OF is set when the full product does not fit:
    /// `LazyFlagsOp::SzpCfOf` with both bits equal.
    fn imul(&mut self, insn: &Insn, size: u8, next_rip: u64, insn_index: u32, rip: u64) {
        if self.imul_in_place(insn, size, next_rip, insn_index, rip) {
            return;
        }
        let is64 = size == 8;
        let two_operand = insn.op == 0x1af;
        let scratch = if two_operand { 1 } else { 0 };
        let first = match Self::rm_src(insn, size) {
            Src::Reg(reg, _) => pinned_host(reg),
            _ => {
                self.load_operand(insn, next_rip, scratch, size, insn_index, rip);
                scratch
            }
        };
        let second = if two_operand {
            pinned_host(insn.reg)
        } else {
            self.asm.mov_imm(1, Self::immediate_for(size, insn.imm));
            1
        };
        // Nothing can fault any more, and this replaces the whole record.
        self.pending_flags = None;
        self.live = None;
        let target = self.gpr_target(insn.reg);
        if flags_dead_after(self.insns, insn_index as usize) {
            self.asm
                .write_pinned(|asm| asm.mul(target, first, second, is64));
            return;
        }
        let check = SCRATCH_A;
        if is64 {
            self.asm.smulh(check, first, second);
            self.asm
                .write_pinned(|asm| asm.mul(target, first, second, true));
            self.asm.cmp_sign(check, target);
        } else {
            self.asm.smull(check, first, second);
            self.asm.write_pinned(|asm| asm.uxtw(target, check));
            self.asm.cmp_sxtw(check, check);
        }
        // CF = OF = (the product does not fit): the record reads bits 0 and 1.
        self.asm.csetm(1, NE);
        self.store_lazy_from(LazyFlagsOp::SzpCfOf, size, target, 1);
    }

    /// `shld`/`shrd r/m, r, imm8` at 32 and 64 bits with a count of 1 to the width minus 1 (a
    /// masked immediate of zero changes nothing and stays in the interpreter): one `extr` of the
    /// two operands. With a CL count (`count` None), two variable shifts and an `orr`. CF is the
    /// last bit shifted out of r/m, OF is set when the sign changed.
    #[allow(clippy::too_many_arguments)]
    fn double_shift(
        &mut self,
        insn: &Insn,
        left: bool,
        dst: Dst,
        count: Option<u32>,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let size = insn.opsize;
        let is64 = size == 8;
        let bits = 8 * size as u32;
        let (result, source, scratch) = (SCRATCH_A, SCRATCH_B, SCRATCH_C);
        let flags = 1;
        self.load_dst(insn, dst, 0, size, next_rip, insn_index, rip);
        if !is64 {
            self.asm.uxtw(0, 0);
        }
        self.load_gpr(source, insn.reg);
        let skip = self.asm.label();
        match count {
            Some(count) => {
                if left {
                    // (r/m:reg) >> (bits - count)
                    self.asm.extr(result, 0, source, bits - count, is64);
                    self.asm.ubfx(flags, 0, bits - count, 1, is64);
                } else {
                    // (reg:r/m) >> count
                    self.asm.extr(result, source, 0, count, is64);
                    self.asm.ubfx(flags, 0, count - 1, 1, is64);
                }
            }
            None => {
                // The count, masked as x86 masks it, waits in `SAVED_EXTRA` so that
                // after the store's slow path it still says whether to record flags: a
                // masked count of zero changes no flag, but still writes the destination (a
                // 32-bit register is zero-extended, memory must be writable).
                let complement = VALUE;
                self.load_gpr(SAVED_EXTRA, RCX_INDEX);
                assert!(
                    self.asm
                        .and_imm(SAVED_EXTRA, SAVED_EXTRA, bits as u64 - 1, true)
                );
                self.asm.mov(result, 0);
                self.asm.cbz(SAVED_EXTRA, skip, true);
                self.asm.mov_imm(complement, bits as u64);
                self.asm.sub(complement, complement, SAVED_EXTRA, false);
                if left {
                    // a << count | b >> (bits - count); CF = a >> (bits - count)
                    self.asm.lslv(result, 0, SAVED_EXTRA, is64);
                    self.asm.lsrv(scratch, source, complement, is64);
                    self.asm.orr(result, result, scratch, is64);
                    self.asm.lsrv(flags, 0, complement, is64);
                } else {
                    // a >> count | b << (bits - count); CF = a >> (count - 1)
                    self.asm.lsrv(result, 0, SAVED_EXTRA, is64);
                    self.asm.lslv(scratch, source, complement, is64);
                    self.asm.orr(result, result, scratch, is64);
                    self.asm.sub_imm(complement, SAVED_EXTRA, 1, false);
                    self.asm.lsrv(flags, 0, complement, is64);
                }
                assert!(self.asm.and_imm(flags, flags, 1, false));
            }
        }
        self.asm.eor(scratch, result, 0, is64);
        self.asm.ubfx(scratch, scratch, bits - 1, 1, is64);
        self.asm.bfi(flags, scratch, CF_OF_OF_BIT, 1, false);
        self.asm.bind(skip);
        self.asm.mov(0, result);
        let stored = self.store_dst(dst, size, insn_index, rip);
        let no_flags = self.asm.label();
        if count.is_none() {
            self.asm.cbz(SAVED_EXTRA, no_flags, true);
        }
        self.store_lazy(LazyFlagsOp::SzpCfOf, size);
        self.asm.bind(no_flags);
        self.live = None;
        stored
    }

    /// One-operand `mul` and `imul` (`group3` /4 and /5) at 32 and 64 bits: rDX:rAX = rAX * r/m.
    /// CF = OF = (the high half is not zero for `mul`, not the sign of the low half for `imul`),
    /// SF/ZF/PF from the low half: `LazyFlagsOp::SzpCfOf`, as `Cpu::mul_div` leaves them.
    fn mul_wide(&mut self, insn: &Insn, signed: bool, next_rip: u64, insn_index: u32, rip: u64) {
        let is64 = insn.opsize == 8;
        let (product, high) = (SCRATCH_A, SCRATCH_C);
        let first = self.bmi_source(insn, next_rip, insn_index, rip);
        let second = pinned_host(RAX);
        self.pending_flags = None;
        self.live = None;
        let dead = flags_dead_after(self.insns, insn_index as usize);
        if is64 {
            // rdx may be the operand, which the low half still needs.
            let straight = dead && pinned_host(RDX) != first;
            let half = |asm: &mut Asm, rd: u32| {
                if signed {
                    asm.smulh(rd, first, second);
                } else {
                    asm.umulh(rd, first, second);
                }
            };
            if straight {
                self.define_gpr(RDX, half);
                self.define_gpr(RAX, |asm, rd| asm.mul(rd, first, second, true));
                return;
            }
            half(&mut self.asm, high);
            self.define_gpr(RAX, |asm, rd| asm.mul(rd, first, second, true));
            self.define_gpr(RDX, |asm, rd| asm.mov(rd, high));
        } else {
            // Two 32-bit operands multiply exactly in 64 bits.
            if signed {
                self.asm.smull(product, first, second);
            } else {
                self.asm.umull(product, first, second);
            }
            self.define_gpr(RAX, |asm, rd| asm.uxtw(rd, product));
            self.define_gpr(RDX, |asm, rd| asm.lsr_imm(rd, product, 32));
        }
        if dead {
            return;
        }
        let low = pinned_host(RAX);
        match (is64, signed) {
            (true, true) => self.asm.cmp_sign(high, low),
            (true, false) => self.asm.cmp_imm(high, 0, true),
            (false, true) => self.asm.cmp_sxtw(product, product),
            (false, false) => {
                self.asm.lsr_imm(high, product, 32);
                self.asm.cmp_imm(high, 0, true);
            }
        }
        // CF = OF: the record reads bits 0 and 1.
        self.asm.csetm(1, NE);
        self.store_lazy_from(LazyFlagsOp::SzpCfOf, insn.opsize, low, 1);
    }

    /// The register holding the r/m operand of a multiply or a VEX BMI instruction: the guest
    /// register's own, or x0 with the bits above a memory operand clear (above a 32-bit register
    /// operand they are whatever it holds). The memory operand comes first: its slow path calls a
    /// helper that clobbers every scratch register.
    fn bmi_source(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) -> u32 {
        if insn.md == MODRM_MOD_REGISTER {
            return pinned_host(insn.rm);
        }
        self.load_operand(insn, next_rip, 0, insn.opsize, insn_index, rip);
        0
    }

    /// `bmi_source` copied to x0, for a lowering that changes it.
    fn bmi_source_copy(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) {
        let source = self.bmi_source(insn, next_rip, insn_index, rip);
        if source != 0 {
            self.asm.mov(0, source);
        }
    }

    /// shlx/shrx/sarx: ModRM.reg = r/m shifted by the count in vvvv, modulo the width, which is
    /// how the host's variable shifts read it. No flags, so the host flags stay as they are.
    fn bmi_shift(
        &mut self,
        insn: &Insn,
        kind: ShiftKind,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let is64 = insn.opsize == 8;
        let value = self.bmi_source(insn, next_rip, insn_index, rip);
        let count = pinned_host(insn.vex_v);
        self.define_gpr(insn.reg, |asm, rd| match kind {
            ShiftKind::Shl => asm.lslv(rd, value, count, is64),
            ShiftKind::Shr => asm.lsrv(rd, value, count, is64),
            ShiftKind::Sar => asm.asrv(rd, value, count, is64),
        });
    }

    /// bzhi: ModRM.reg = r/m with the bits from index (vvvv bits 7:0) up cleared; an index at or
    /// above the width leaves it whole and sets CF. SF/ZF/PF follow the result, OF and AF clear:
    /// `LazyFlagsOp::SzpCfOf` with CF in the packed word.
    fn bzhi(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) {
        let is64 = insn.opsize == 8;
        let cleared = SCRATCH_A;
        let value = self.bmi_source(insn, next_rip, insn_index, rip);
        let index = pinned_host(insn.vex_v);
        self.asm.uxtb(1, index);
        // All ones from the index up, or nothing when it is out of range: the host shifts by the
        // index modulo 64 there.
        self.asm.mov_imm(cleared, u64::MAX);
        self.asm.lslv(cleared, cleared, 1, true);
        self.asm.cmp_imm(1, 8 * insn.opsize as u32, false);
        self.asm.csel(cleared, XZR, cleared, CS);
        let target = self.gpr_target(insn.reg);
        self.asm
            .write_pinned(|asm| asm.bic(target, value, cleared, is64));
        self.asm.cset(1, CS);
        self.store_lazy_from(LazyFlagsOp::SzpCfOf, insn.opsize, target, 1);
        self.live = None;
    }

    /// rorx: ModRM.reg = r/m rotated right by imm8 modulo the width. No flags, so the host flags
    /// stay as they are. A 32-bit `ror` writes a W register, which zero-extends as x86 does.
    fn rorx(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) {
        let is64 = insn.opsize == 8;
        let value = self.bmi_source(insn, next_rip, insn_index, rip);
        let count = insn.imm as u32 & (8 * insn.opsize as u32 - 1);
        self.define_gpr(insn.reg, |asm, rd| asm.ror_imm(rd, value, count, is64));
    }

    /// andn: ModRM.reg = r/m & !vvvv, flags from the result with CF and OF clear, as `and` leaves
    /// them.
    fn andn(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) {
        let is64 = insn.opsize == 8;
        let value = self.bmi_source(insn, next_rip, insn_index, rip);
        let inverted = pinned_host(insn.vex_v);
        // Nothing can fault any more, and this replaces the whole record.
        self.pending_flags = None;
        let target = self.gpr_target(insn.reg);
        self.asm
            .write_pinned(|asm| asm.bics(target, value, inverted, is64));
        self.defer_flag_record = Some((PendingResult::Host(target), FlagOperand::Host(XZR)));
        self.store_lazy_op_from(FlagKind::Logic, insn.opsize, target, XZR);
    }

    /// What `memory_rmw` does for `insn`, if it is one of the read-modify-writes it handles (at
    /// any prefix: the caller checks LOCK and the operand size).
    fn memory_rmw_op(insn: &Insn) -> Option<RmwOp> {
        let size = rmw_operand_size(insn);
        let register = || {
            let (reg, high) = Self::named_register(insn, insn.reg, size);
            Src::Reg(reg, high)
        };
        let alu = |alu_op: u8| matches!(alu_op, ALU_ADD | ALU_OR | ALU_AND | ALU_SUB | ALU_XOR);
        match insn.op {
            // add/or/and/sub/xor r/m8, r8 and r/m, r
            0x00 | 0x08 | 0x20 | 0x28 | 0x30 | 0x01 | 0x09 | 0x21 | 0x29 | 0x31 => {
                Some(RmwOp::Alu((insn.op >> 3) as u8, register()))
            }
            0x80 | 0x81 | 0x83 if alu(insn.reg & 7) => Some(RmwOp::Alu(
                insn.reg & 7,
                Src::Imm(Self::immediate_for(size, insn.imm)),
            )),
            0xfe | 0xff if insn.reg & 7 == 0 => Some(RmwOp::Inc),
            0xfe | 0xff if insn.reg & 7 == 1 => Some(RmwOp::Dec),
            0x1c0 | 0x1c1 => Some(RmwOp::Xadd),
            0x86 | 0x87 => Some(RmwOp::Xchg),
            0x1b0 | 0x1b1 => Some(RmwOp::Cmpxchg),
            BIT_TEST_IMMEDIATE if insn.reg & 7 > GROUP8_FIRST_BIT_OP => Some(RmwOp::BitTest(
                (insn.reg & 7) - GROUP8_FIRST_BIT_OP,
                insn.imm as u32 & (8 * insn.opsize as u32 - 1),
            )),
            _ => None,
        }
    }

    /// `rep movs` and `rep stos` (`helpers::inline_rep_string`) whose rcx elements all lie in
    /// the current destination page (and source page): through TLB hits, element by element so
    /// that an overlapping copy repeats what it just wrote, as x86's does. A write-tag hit means
    /// a RAM page with no translated code that the dirty log has seen (`Cpu::translate`), so the
    /// stores need no more checks. rcx = 0 does nothing; DF set, a TLB miss, or more elements
    /// than the page holds go whole to `helper_exec` (`Cpu::rep_bulk`). All or nothing keeps
    /// the interpreter's `REP_BYTES_PER_SLICE` slices where they would be without the JIT, which
    /// `--verify` compares block by block. Each element is one iteration in `icount` and
    /// `pmu.unretired`, as `Cpu::string_iterations` counts them. With threads the loop is plain
    /// loads and stores after a `dmb ish`, like a vector store: x86 orders the string's stores
    /// after earlier ones but not among themselves.
    fn rep_string(&mut self, insn: &Insn, insn_index: u32, rip: u64) {
        let size = string_element_size(insn);
        let shift = size.trailing_zeros();
        let copies = matches!(insn.op, 0xa4 | 0xa5);
        const WIDE_STEP: u32 = 8;
        // `count`, `destination` and `bytes` live across the probes; `offset` replaces the address
        // after the last one, and `element` the count, which `bytes` has replaced by then.
        let (count, destination, source, bytes, offset, element) =
            (0, 1, SAVED_EXTRA, VALUE, ADDRESS, 0);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        let (done, wide, tail, end) = (
            self.asm.label(),
            self.asm.label(),
            self.asm.label(),
            self.asm.label(),
        );
        // In 32-bit code ECX, ESI and EDI are what count: the upper halves may hold anything
        // (compatibility mode keeps them), and the interpreter masks them off.
        self.load_gpr(count, RCX_INDEX);
        self.wrap_to_32_bits(count);
        self.asm.cbz(count, done, true);
        self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
        self.and_constant(SCRATCH_A, SCRATCH_A, DF);
        self.asm.cbnz(SCRATCH_A, slow, true);
        // The room left in each page, in bytes, then in whole elements: rcx must fit.
        self.load_gpr(ADDRESS, RDI);
        self.wrap_to_32_bits(ADDRESS);
        self.tlb_probe(1, TLB_TAG_WRITE_OFFSET, slow);
        self.asm.add(destination, ADDRESS, SCRATCH_B, true);
        self.and_constant(SCRATCH_C, ADDRESS, PAGE_MASK);
        self.asm.mov_imm(bytes, PAGE_MASK + 1);
        self.asm.sub(bytes, bytes, SCRATCH_C, true);
        if copies {
            self.load_gpr(ADDRESS, RSI);
            self.wrap_to_32_bits(ADDRESS);
            self.tlb_probe(1, TLB_TAG_READ_OFFSET, slow);
            self.asm.add(source, ADDRESS, SCRATCH_B, true);
            self.and_constant(SCRATCH_C, ADDRESS, PAGE_MASK);
            self.asm.mov_imm(SCRATCH_A, PAGE_MASK + 1);
            self.asm.sub(SCRATCH_C, SCRATCH_A, SCRATCH_C, true);
            self.asm.cmp(bytes, SCRATCH_C, true);
            self.asm.csel(bytes, bytes, SCRATCH_C, CC);
        }
        self.asm.mov_imm(SCRATCH_C, INLINE_REP_MAX_BYTES);
        self.asm.cmp(bytes, SCRATCH_C, true);
        self.asm.csel(bytes, bytes, SCRATCH_C, CC);
        self.asm.lsr_imm(bytes, bytes, shift);
        self.asm.cmp(count, bytes, true);
        self.asm.b_cond(HI, slow);
        if self.direct() {
            // What follows is committed before the first access: reach both pages now. The source
            // first, as the interpreter does: when it faults, the destination's page table entry
            // must not have become dirty.
            if copies {
                self.asm.ldrb(SCRATCH_A, source, 0);
            }
            self.prove_writable(destination, SCRATCH_A);
        }
        self.asm.add(ICOUNT, ICOUNT, count, true);
        self.asm.ldr(SCRATCH_A, CPU, PMU_UNRETIRED_OFFSET);
        self.asm.add(SCRATCH_A, SCRATCH_A, count, true);
        self.asm.str(SCRATCH_A, CPU, PMU_UNRETIRED_OFFSET);
        self.asm.lsl_imm(bytes, count, shift);
        self.store_gpr(RCX_INDEX, XZR);
        if self.ordered_memory {
            self.asm.dmb_ish();
        }
        // 8 bytes a step while 8 are left, then an element a step. A copy whose destination
        // starts less than 8 bytes above its source would read bytes the same step writes, so it
        // goes an element at a time; one below its source, or 8 or more above, cannot.
        self.asm.mov_imm(offset, 0);
        if copies {
            self.asm.sub(SCRATCH_A, destination, source, true);
            self.asm.cmp_imm(SCRATCH_A, WIDE_STEP, true);
            self.asm.b_cond(CC, tail);
        } else {
            self.load_gpr(element, RAX);
            if size < 8 {
                self.zero_extend(element, size);
                self.asm.mov_imm(SCRATCH_C, replicate_multiplier(size));
                self.asm.mul(element, element, SCRATCH_C, true);
            }
        }
        self.asm.bind(wide);
        self.bound_page_offset(offset);
        self.asm.add_imm(SCRATCH_A, offset, WIDE_STEP, true);
        self.asm.cmp(SCRATCH_A, bytes, true);
        self.asm.b_cond(HI, tail);
        let wide_value = if copies { SCRATCH_B } else { element };
        if copies {
            self.asm.ldr_r(wide_value, source, offset, 8, false);
        }
        self.asm.str_r(wide_value, destination, offset, 8);
        self.asm.mov(offset, SCRATCH_A);
        self.asm.b(wide);
        self.asm.bind(tail);
        self.bound_page_offset(offset);
        self.asm.cmp(offset, bytes, true);
        self.asm.b_cond(CS, end);
        if copies {
            self.asm.ldr_r(element, source, offset, size, false);
        }
        self.asm.str_r(element, destination, offset, size);
        self.asm.add_imm(offset, offset, size as u32, true);
        self.asm.b(tail);
        self.asm.bind(end);
        // A later load may not pass the copy's, which are plain.
        if copies && self.ordered_memory {
            self.asm.dmb_ishld();
        }
        // A 32-bit run ending at the top of the address space leaves the index at 0.
        for (register, used) in [(RDI, true), (RSI, copies)] {
            if used {
                self.load_gpr(SCRATCH_A, register);
                self.wrap_to_32_bits(SCRATCH_A);
                self.asm.add(SCRATCH_A, SCRATCH_A, bytes, true);
                self.wrap_to_32_bits(SCRATCH_A);
                self.store_gpr(register, SCRATCH_A);
            }
        }
        self.asm.bind(done);
        self.asm.bind(resume);
        self.live = None;
    }

    /// `repe`/`repne` cmps and scas in 32-bit code (`helpers::inline_rep_compare`), scanned
    /// without committing anything: element by element through TLB hits while the elements lie
    /// in the current destination page (and source page), up to ECX of them. When the scan
    /// stops on its own, because the compare ended it (ZF clear for repe, set for repne) or ECX
    /// ran out, ESI, EDI and ECX move by the elements compared, `Sub` flags of the last pair are
    /// recorded and the elements go into `icount` and `pmu.unretired`, as `string_iterations_legacy`
    /// does. When it would leave a page first, nothing has changed and the whole instruction goes
    /// to `helper_exec`: the reads have no side effects, so the scan is simply thrown away. A
    /// page holds at most `PAGE_SIZE` elements, never more than the interpreter's
    /// `REP_ITERATIONS_PER_SLICE`, so whatever completes here completes within its first slice
    /// (`repne scasb` with ECX at its maximum, the strlen idiom, never fits a page up front,
    /// which is why this scans instead of sizing the run as `rep_string` does). ECX = 0 does
    /// nothing and leaves the flags alone; DF set and a TLB miss go to the interpreter.
    fn rep_compare(&mut self, insn: &Insn, insn_index: u32, rip: u64) {
        let size = string_element_size(insn);
        let shift = size.trailing_zeros();
        let compares = matches!(insn.op, 0xa6 | 0xa7);
        // `destination`, `limit` and `count_bytes` live across the probes; `source` and `offset`
        // are set after the last one, `accumulator` too. No flag record is flushed while
        // `destination` is in use: that would take its register.
        self.flush_flags();
        let (destination, source, limit, offset, count_bytes, accumulator) = (
            FLUSH_SCRATCH,
            CALL_TARGET,
            VALUE,
            ADDRESS,
            SAVED_EXTRA,
            SCRATCH_C,
        );
        let (first, second) = (0, 1);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        let (top, stop, done) = (self.asm.label(), self.asm.label(), self.asm.label());
        self.load_gpr(count_bytes, RCX_INDEX);
        self.asm.uxtw(count_bytes, count_bytes);
        self.asm.cbz(count_bytes, done, true);
        self.asm.lsl_imm(count_bytes, count_bytes, shift);
        self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
        self.and_constant(SCRATCH_A, SCRATCH_A, DF);
        self.asm.cbnz(SCRATCH_A, slow, true);
        // The room left in each page, in bytes.
        self.load_gpr(ADDRESS, RDI);
        self.asm.uxtw(ADDRESS, ADDRESS);
        self.tlb_probe(1, TLB_TAG_READ_OFFSET, slow);
        self.asm.add(destination, ADDRESS, SCRATCH_B, true);
        self.and_constant(SCRATCH_C, ADDRESS, PAGE_MASK);
        self.asm.mov_imm(limit, PAGE_MASK + 1);
        self.asm.sub(limit, limit, SCRATCH_C, true);
        if compares {
            self.load_gpr(ADDRESS, RSI);
            self.asm.uxtw(ADDRESS, ADDRESS);
            self.tlb_probe(1, TLB_TAG_READ_OFFSET, slow);
            self.asm.add(source, ADDRESS, SCRATCH_B, true);
            self.and_constant(SCRATCH_C, ADDRESS, PAGE_MASK);
            self.asm.mov_imm(SCRATCH_A, PAGE_MASK + 1);
            self.asm.sub(SCRATCH_C, SCRATCH_A, SCRATCH_C, true);
            self.asm.cmp(limit, SCRATCH_C, true);
            self.asm.csel(limit, limit, SCRATCH_C, CC);
        } else {
            self.read_reg(accumulator, 0, false);
        }
        // Whole elements only: an element straddling the page end is not in the page.
        self.asm.lsr_imm(limit, limit, shift);
        self.asm.lsl_imm(limit, limit, shift);
        self.asm.mov_imm(offset, 0);
        self.asm.bind(top);
        self.bound_page_offset(offset);
        self.asm.cmp(offset, limit, true);
        self.asm.b_cond(CS, slow);
        if compares {
            self.asm.ldr_r(first, source, offset, size, false);
        } else {
            self.asm.mov(first, accumulator);
        }
        self.asm.ldr_r(second, destination, offset, size, false);
        self.asm.add_imm(offset, offset, size as u32, true);
        if size < 4 {
            let width_shift = WORD_BITS - 8 * size as u32;
            self.asm.lsl_imm_sized(SCRATCH_A, first, width_shift, false);
            self.asm
                .lsl_imm_sized(SCRATCH_B, second, width_shift, false);
            self.asm.subs(SCRATCH_A, SCRATCH_A, SCRATCH_B, false);
        } else {
            self.asm.subs(SCRATCH_A, first, second, false);
        }
        // repe stops on a difference, repne on equality.
        self.asm
            .b_cond(if insn.rep == PREFIX_F3 { NE } else { EQ }, stop);
        self.asm.cmp(offset, count_bytes, true);
        self.asm.b_cond(NE, top);
        self.asm.bind(stop);
        // As in `rep_string`. The elements' own loads may still pass each other, which x86 does not
        // let these instructions do: 32-bit guests' memcmp and strlen do not look.
        if self.ordered_memory {
            self.asm.dmb_ishld();
        }
        self.compare_x0_x1(size);
        self.asm.lsr_imm(SCRATCH_C, offset, shift);
        self.asm.add(ICOUNT, ICOUNT, SCRATCH_C, true);
        self.asm.ldr(SCRATCH_A, CPU, PMU_UNRETIRED_OFFSET);
        self.asm.add(SCRATCH_A, SCRATCH_A, SCRATCH_C, true);
        self.asm.str(SCRATCH_A, CPU, PMU_UNRETIRED_OFFSET);
        self.load_gpr(SCRATCH_A, RCX_INDEX);
        self.asm.sub(SCRATCH_A, SCRATCH_A, SCRATCH_C, true);
        self.asm.uxtw(SCRATCH_A, SCRATCH_A);
        self.store_gpr(RCX_INDEX, SCRATCH_A);
        for (register, used) in [(RDI, true), (RSI, compares)] {
            if used {
                self.load_gpr(SCRATCH_A, register);
                self.asm.add(SCRATCH_A, SCRATCH_A, offset, true);
                self.asm.uxtw(SCRATCH_A, SCRATCH_A);
                self.store_gpr(register, SCRATCH_A);
            }
        }
        self.asm.bind(done);
        self.asm.bind(resume);
        // The flags are in host NZCV only on the path that compared.
        self.live = None;
    }

    /// What a locked x86 instruction is on top of its atomic access: a full barrier, so no later
    /// load is satisfied before its store is visible. `ldaxr`/`stlxr` are only an acquire and a
    /// release, and the vector and partial loads that follow are plain `ldr` plus `dmb ishld`
    /// (`ordered_memory`), which a release store does not order; Linux's fully ordered LL/SC
    /// atomics end in the same `dmb ish`. Emitted on a failed compare too: x86 fences then as well.
    ///
    /// Not after an LSE `ld<op>al`, `swpal` or `casal` (`lse_rmw`): an acquire-release atomic that
    /// writes orders every access around it, as Linux's fully ordered LSE atomics rely on, and a
    /// locked `casal` that fails, which writes nothing, is redone after its own `dmb ish`. The
    /// QEMU fork dropped the same barrier (its F-794 and F-797, checked with herd7). `caspal`
    /// keeps it: herd7 has no model of it. Hardware does not show the hole either way, so
    /// `locked_instructions_order_an_earlier_store_before_a_later_load` (in `cpu/smp_tests.rs`)
    /// catches, about one run in three, an atomic that lost its acquire and release; never a missing
    /// barrier here.
    fn full_barrier_after_locked_access(&mut self) {
        if self.ordered_memory {
            self.asm.dmb_ish();
        }
    }

    /// The atomic access of `memory_rmw` as one FEAT_LSE instruction (`Gen::lse`): x0 gets the old
    /// value, and the new value and the host flags are worked out from it afterwards exactly as
    /// the exclusive loop does, so everything after the access is shared. Sub, and, inc and dec
    /// have no atomic of their own: they add the negated operand, clear its complement, add one
    /// or add minus one. Registers on entry are `memory_rmw`'s: x1 the operand, `SCRATCH_B` the
    /// host address, `ADDRESS` rax for cmpxchg. Unlike the loop this never retries on contention,
    /// which is what makes it faster with several vCPUs on one cache line.
    fn lse_rmw(&mut self, insn: &Insn, op: RmwOp) -> Option<FlagKind> {
        let size = rmw_operand_size(insn);
        let is64 = size == 8;
        let (old, operand, host, accumulator) = (0, 1, SCRATCH_B, ADDRESS);
        let combined = SCRATCH_C;
        match op {
            RmwOp::Alu(alu_op, _) => {
                let (atomic, value) = match alu_op {
                    ALU_ADD => (AtomicOp::Add, operand),
                    ALU_SUB => {
                        self.asm.sub(combined, XZR, operand, is64);
                        (AtomicOp::Add, combined)
                    }
                    ALU_AND => {
                        self.asm.mov_imm(combined, u64::MAX);
                        self.asm.eor(combined, combined, operand, is64);
                        (AtomicOp::Clear, combined)
                    }
                    ALU_OR => (AtomicOp::Set, operand),
                    _ => (AtomicOp::Xor, operand),
                };
                self.asm.ld_atomic(atomic, value, old, host, size);
                Some(match alu_op {
                    ALU_ADD => {
                        self.asm.adds(VALUE, old, operand, is64);
                        FlagKind::Add
                    }
                    ALU_SUB => {
                        self.asm.subs(VALUE, old, operand, is64);
                        FlagKind::Sub
                    }
                    ALU_AND => {
                        self.asm.ands(VALUE, old, operand, is64);
                        FlagKind::Logic
                    }
                    _ => {
                        if alu_op == ALU_OR {
                            self.asm.orr(VALUE, old, operand, is64);
                        } else {
                            self.asm.eor(VALUE, old, operand, is64);
                        }
                        self.asm.ands(XZR, VALUE, VALUE, is64);
                        FlagKind::Logic
                    }
                })
            }
            RmwOp::Inc | RmwOp::Dec => {
                let increment = if matches!(op, RmwOp::Inc) {
                    1
                } else {
                    u64::MAX
                };
                self.asm.mov_imm(combined, increment);
                self.asm.ld_atomic(AtomicOp::Add, combined, old, host, size);
                if matches!(op, RmwOp::Inc) {
                    self.asm.adds_imm(VALUE, old, 1, is64);
                    Some(FlagKind::Inc)
                } else {
                    self.asm.subs_imm(VALUE, old, 1, is64);
                    Some(FlagKind::Dec)
                }
            }
            RmwOp::Xadd => {
                self.asm.ld_atomic(AtomicOp::Add, operand, old, host, size);
                self.asm.adds(VALUE, old, operand, is64);
                Some(FlagKind::Add)
            }
            RmwOp::Xchg => {
                self.asm.swpal(operand, old, host, size);
                None
            }
            RmwOp::BitTest(operation, bit) => {
                self.asm.mov_imm(combined, 1 << bit);
                let atomic = match operation {
                    1 => AtomicOp::Set,
                    2 => AtomicOp::Clear,
                    _ => AtomicOp::Xor,
                };
                self.asm.ld_atomic(atomic, combined, old, host, size);
                None
            }
            RmwOp::Cmpxchg => {
                let (retry, done) = (self.asm.label(), self.asm.label());
                self.asm.bind(retry);
                self.asm.mov(old, accumulator);
                self.asm.casal(old, operand, host, size);
                self.asm.subs(combined, accumulator, old, is64);
                if insn.lock {
                    // As in the exclusive loop: a failed compare writes nothing, so its acquire
                    // read is not ordered after an earlier plain (vector) store, which x86's
                    // locked compare is. Compare again after a full barrier; a value that matches
                    // now starts the exchange over.
                    self.asm.b_cond(EQ, done);
                    self.asm.dmb_ish();
                    self.asm.ldar(old, host, size);
                    self.asm.subs(combined, accumulator, old, is64);
                    self.asm.b_cond(EQ, retry);
                }
                self.asm.bind(done);
                Some(FlagKind::Sub)
            }
        }
    }

    /// A read-modify-write of the memory operand of `insn`, at any size, atomic when it has to
    /// be. With threads (`ordered_memory`) it is one LSE atomic where the host has them (`lse`),
    /// else the old value is loaded exclusively and the new one stored only if nothing wrote the
    /// location in between, else it starts over, and a `dmb ish` follows
    /// (`full_barrier_after_locked_access`). With one vCPU running at a time a plain
    /// load and store are atomic already. A misaligned operand (a split lock, which raises #DB
    /// under DEBUGCTL.BLD, as Linux sets it, and cannot be exclusive on the host) and a TLB
    /// miss go to the interpreter, which does the locked access its own way.
    fn memory_rmw(
        &mut self,
        insn: &Insn,
        op: RmwOp,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        // Byte and word operands use the narrow exclusive and LSE forms, with every input
        // zero-extended to the width and every recorded value masked to it; their flags are
        // the lazy record's, never the host's (`live` ends up None).
        let size = rmw_operand_size(insn);
        let is64 = size == 8;
        let narrow = size < 4;
        let (old, operand, host, status, accumulator) = (0, 1, SCRATCH_B, SCRATCH_A, ADDRESS);
        let (named, named_high) = Self::named_register(insn, insn.reg, size);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        if matches!(op, RmwOp::BitTest(..)) {
            // Only CF changes, in `Cpu::eflags` (see `bit_test`).
            self.materialize_flags();
        }
        if matches!(op, RmwOp::Inc | RmwOp::Dec) {
            // The CF they keep, into `SAVED_EXTRA`; it may call a helper, so it comes first.
            match self.live_carry() {
                Some(live) => self.carry_from_live_flags(SAVED_EXTRA, live),
                None => self.carry_from_lazy_record(),
            }
        }
        self.effective_address(insn, next_rip, ADDRESS);
        let locked = insn.lock || matches!(op, RmwOp::Xchg);
        if size > 1 && (locked || self.ordered_memory) {
            self.and_constant(SCRATCH_A, ADDRESS, size as u64 - 1);
            self.asm.cbnz(SCRATCH_A, slow, true);
        }
        self.tlb_probe(size, TLB_TAG_WRITE_OFFSET, slow);
        self.asm.add(host, ADDRESS, host, true);
        match op {
            RmwOp::Alu(_, Src::Imm(immediate)) => self.asm.mov_imm(operand, immediate),
            RmwOp::Alu(_, Src::Reg(reg, high)) => self.read_reg(operand, reg, high),
            RmwOp::Xadd | RmwOp::Xchg | RmwOp::Cmpxchg => self.read_reg(operand, named, named_high),
            _ => {}
        }
        if matches!(op, RmwOp::Cmpxchg) {
            self.load_gpr(accumulator, RAX);
        }
        if narrow {
            self.zero_extend(operand, size);
            self.zero_extend(accumulator, size);
        }
        let kind = if self.ordered_memory && self.lse {
            self.lse_rmw(insn, op)
        } else {
            let (retry, mismatch, done) = (self.asm.label(), self.asm.label(), self.asm.label());
            self.asm.bind(retry);
            if self.ordered_memory {
                self.asm.ldaxr(old, host, size);
            } else {
                match size {
                    1 => self.asm.ldrb(old, host, 0),
                    2 => self.asm.ldrh(old, host, 0),
                    4 => self.asm.ldr_w(old, host, 0),
                    _ => self.asm.ldr(old, host, 0),
                }
            }
            // The new value into `VALUE`, the host flags as the instruction's (none for xchg).
            let kind = match op {
                RmwOp::Alu(alu_op, _) => match alu_op {
                    ALU_ADD => {
                        self.asm.adds(VALUE, old, operand, is64);
                        Some(FlagKind::Add)
                    }
                    ALU_SUB => {
                        self.asm.subs(VALUE, old, operand, is64);
                        Some(FlagKind::Sub)
                    }
                    ALU_AND => {
                        self.asm.ands(VALUE, old, operand, is64);
                        Some(FlagKind::Logic)
                    }
                    _ => {
                        if alu_op == ALU_OR {
                            self.asm.orr(VALUE, old, operand, is64);
                        } else {
                            self.asm.eor(VALUE, old, operand, is64);
                        }
                        self.asm.ands(XZR, VALUE, VALUE, is64);
                        Some(FlagKind::Logic)
                    }
                },
                RmwOp::Inc => {
                    self.asm.adds_imm(VALUE, old, 1, is64);
                    Some(FlagKind::Inc)
                }
                RmwOp::Dec => {
                    self.asm.subs_imm(VALUE, old, 1, is64);
                    Some(FlagKind::Dec)
                }
                RmwOp::Xadd => {
                    self.asm.adds(VALUE, old, operand, is64);
                    Some(FlagKind::Add)
                }
                RmwOp::Xchg => None,
                RmwOp::BitTest(operation, bit) => {
                    self.asm.mov_imm(SCRATCH_C, 1 << bit);
                    match operation {
                        1 => self.asm.orr(VALUE, old, SCRATCH_C, true),
                        2 => {
                            self.asm.orr(VALUE, old, SCRATCH_C, true);
                            self.asm.eor(VALUE, VALUE, SCRATCH_C, true);
                        }
                        _ => self.asm.eor(VALUE, old, SCRATCH_C, true),
                    }
                    None
                }
                RmwOp::Cmpxchg => {
                    self.asm.subs(SCRATCH_C, accumulator, old, is64);
                    self.asm.b_cond(NE, mismatch);
                    Some(FlagKind::Sub)
                }
            };
            let stored = match op {
                RmwOp::Xchg | RmwOp::Cmpxchg => operand,
                _ => VALUE,
            };
            if self.ordered_memory {
                self.asm.stlxr(status, stored, host, size);
                self.asm.cbnz(status, retry, false);
            } else {
                match size {
                    1 => self.asm.strb(stored, host, 0),
                    2 => self.asm.strh(stored, host, 0),
                    4 => self.asm.str_w(stored, host, 0),
                    _ => self.asm.str(stored, host, 0),
                }
            }
            if matches!(op, RmwOp::Cmpxchg) {
                self.asm.b(done);
                // A failed compare stores nothing: the old value written back (what x86 does)
                // would change nothing a reader could see. (cmpxchg16b differs: its 16-byte
                // read is atomic only with a completed `stlxp`.)
                self.asm.bind(mismatch);
                if self.direct() {
                    // The write-tag probe answered for this: x86 wants the right to write even
                    // then.
                    self.prove_writable(host, status);
                }
                if self.ordered_memory {
                    self.asm.clrex();
                    if insn.lock {
                        // x86 orders a locked compare after every earlier store, even one that
                        // fails. `ldaxr` only waits for earlier `stlr`s, and a vector or pair
                        // store is `dmb ish` plus a plain store, so the failed read may have
                        // been satisfied before such a store was visible (store buffering with
                        // the compare as the read: the QEMU fork's F-298 and CH-109). So the
                        // compare is redone after a full barrier; that result is the
                        // instruction's, and a value that matches now starts the exchange over.
                        // A compare that succeeds the first time is ordered by `stlxr` and pays
                        // nothing.
                        self.asm.dmb_ish();
                        self.asm.ldar(old, host, size);
                        self.asm.subs(SCRATCH_C, accumulator, old, is64);
                        self.asm.b_cond(EQ, retry);
                    }
                }
                self.asm.bind(done);
            }
            kind
        };
        if locked && !self.lse {
            // An LSE atomic needs no barrier after it (`full_barrier_after_locked_access`).
            self.full_barrier_after_locked_access();
        }
        // Flags and registers, all from the host flags and x0, VALUE and the operand.
        match op {
            RmwOp::Alu(..) => {
                self.asm.mov(0, VALUE);
            }
            RmwOp::Inc | RmwOp::Dec => {
                self.asm.mov(0, VALUE);
                self.asm.mov(1, SAVED_EXTRA);
            }
            RmwOp::Xadd => {
                self.write_reg(named, named_high, size, old);
                self.asm.mov(0, VALUE);
            }
            RmwOp::Xchg => self.write_reg(named, named_high, size, old),
            RmwOp::BitTest(_, bit) => {
                self.asm.ubfx(SCRATCH_C, old, bit, 1, true);
                self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
                self.asm
                    .bfi(SCRATCH_A, SCRATCH_C, CF.trailing_zeros(), 1, true);
                self.asm.str(SCRATCH_A, CPU, EFLAGS_OFFSET);
            }
            RmwOp::Cmpxchg => {
                let equal = self.asm.label();
                self.asm.b_cond(EQ, equal);
                self.write_reg(RAX, false, size, old);
                self.asm.bind(equal);
                self.asm.mov(1, old);
                self.asm.mov(0, SCRATCH_C);
            }
        }
        if narrow && kind.is_some() {
            // The 32-bit arithmetic carried past the width; the record holds the narrow result.
            self.zero_extend(0, size);
        }
        if let Some(kind) = kind {
            self.store_lazy_op(kind, size);
        }
        self.asm.bind(resume);
        // The interpreter fallback joins here with the host flags clobbered.
        self.live = None;
        true
    }

    /// Loads the `size`-byte field at `offset` in `Cpu` into `rd`, zero-extended, whether or not
    /// the offset fits a load's immediate (`multi` and `svm` lie beyond it).
    fn load_cpu_field(&mut self, rd: u32, offset: u32, size: u8) {
        self.asm.mov_imm(rd, offset as u64);
        self.asm.ldr_r(rd, CPU, rd, size, false);
    }

    /// Branches to `slow` while an SVM guest runs (its host may intercept the instruction).
    fn exit_to_interpreter_in_svm_guest(&mut self, slow: Label) {
        self.load_cpu_field(SCRATCH_A, SVM_GUEST_OFFSET, 8);
        self.asm.cbnz(SCRATCH_A, slow, true);
    }

    /// pause: nothing with one vCPU; with more, `helper_pause` (which may ask the block to end,
    /// so it is followed by the self-modifying-code exit check). In an SVM guest the interpreter
    /// runs it: the intercept and its pause filter.
    fn pause(&mut self, insn_index: u32, next_rip: u64, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.exit_to_interpreter_in_svm_guest(slow);
        self.load_cpu_field(SCRATCH_A, MULTI_OFFSET, 1);
        self.asm.cbz(SCRATCH_A, resume, false);
        self.asm.mov(0, CPU);
        self.call(self.addrs.pause);
        self.asm.bind(resume);
        self.smc_check(insn_index, next_rip);
        self.live = None;
    }

    /// rdtsc: edx:eax = the TSC, from `helper_rdtsc` after paying the block's instructions so
    /// far (the virtual clock is the instruction count). CR4.TSD above CPL 0 (#GP) and an SVM
    /// guest go to the interpreter.
    fn rdtsc(&mut self, index: usize, with_aux: bool, insn_index: u32, rip: u64) {
        self.prepay(index);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        let user = self.asm.label();
        self.exit_to_interpreter_in_svm_guest(slow);
        self.asm.ldr(SCRATCH_A, CPU, CR4_OFFSET);
        self.and_constant(SCRATCH_A, SCRATCH_A, CR4_TSD);
        self.asm.cbz(SCRATCH_A, user, true);
        self.asm.ldrb(SCRATCH_A, CPU, CPL_OFFSET);
        self.asm.cbnz(SCRATCH_A, slow, false);
        self.asm.bind(user);
        self.asm.mov(0, CPU);
        self.call(self.addrs.rdtsc);
        self.asm.uxtw(1, 0);
        self.store_gpr(RAX, 1);
        self.asm.lsr_imm(0, 0, 32);
        self.store_gpr(RDX, 0);
        if with_aux {
            self.load_cpu_field(VALUE, TSC_AUX_OFFSET, 4);
            self.store_gpr(RCX_INDEX, VALUE);
        }
        self.asm.bind(resume);
        self.live = None;
    }

    /// pushf: the flags with RF and VM clear, pushed as 8 bytes. The arithmetic flags are
    /// materialized first. An SVM guest goes to the interpreter (its host may intercept pushf).
    /// pushfw (and leave with 66) stay in the interpreter: the stack slow-path thunk is 8 bytes
    /// wide, and no 64-bit compiler emits either.
    fn pushf(&mut self, insn_index: u32, rip: u64) -> bool {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.exit_to_interpreter_in_svm_guest(slow);
        self.materialize_flags();
        let slot = self.stack_slot();
        self.load_gpr(ADDRESS, RSP);
        self.asm.sub_imm(ADDRESS, ADDRESS, slot, true);
        self.wrap_to_32_bits(ADDRESS);
        self.asm.ldr(VALUE, CPU, EFLAGS_OFFSET);
        self.and_constant(VALUE, VALUE, !PUSHF_CLEARED);
        self.stack_store_slot(insn_index, rip);
        self.store_gpr(RSP, ADDRESS);
        self.asm.bind(resume);
        self.live = None;
        true
    }

    /// popf (64-bit, or 32-bit in 32-bit code): the popped image replaces the flags this
    /// privilege may load (`Cpu::loadable_eflags`: IF only at CPL <= IOPL, IOPL only at CPL 0;
    /// RF and VM never), the rest stay, as the interpreter's popf does. It ends the block, so a
    /// pending interrupt that IF lets through is taken next. An image with TF set goes to the
    /// interpreter, which owns the single-step trap after the next instruction, and so does an
    /// SVM guest (its host may intercept popf). popfw stays there too.
    fn popf(&mut self, insn_index: u32, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.exit_to_interpreter_in_svm_guest(slow);
        self.materialize_flags();
        let slot = self.stack_slot();
        self.load_gpr(ADDRESS, RSP);
        self.wrap_to_32_bits(ADDRESS);
        self.stack_load_slot(VALUE, insn_index, rip);
        let (flags, loadable, scratch) = (SCRATCH_A, SCRATCH_B, SCRATCH_C);
        self.asm.ldr(flags, CPU, EFLAGS_OFFSET);
        self.asm.mov_imm(loadable, EFLAGS_ALWAYS_LOADABLE);
        // IF when CPL <= IOPL
        let (above_iopl, not_ring0) = (self.asm.label(), self.asm.label());
        self.asm.ubfx(scratch, flags, IOPL_SHIFT, IOPL_BITS, true);
        self.asm.ldrb(1, CPU, CPL_OFFSET);
        self.asm.cmp(1, scratch, true);
        self.asm.b_cond(HI, above_iopl);
        self.asm.mov_imm(scratch, IF);
        self.asm.orr(loadable, loadable, scratch, true);
        self.asm.bind(above_iopl);
        // IOPL at CPL 0
        self.asm.cbnz(1, not_ring0, false);
        self.asm.mov_imm(scratch, IOPL);
        self.asm.orr(loadable, loadable, scratch, true);
        self.asm.bind(not_ring0);
        // (flags & !loadable) | (image & loadable) | RESERVED_ONE
        self.asm.and(VALUE, VALUE, loadable, true);
        self.asm.and(scratch, flags, loadable, true);
        self.asm.eor(flags, flags, scratch, true);
        self.asm.orr(flags, flags, VALUE, true);
        self.asm.mov_imm(scratch, RESERVED_ONE);
        self.asm.orr(flags, flags, scratch, true);
        self.and_constant(scratch, flags, TF);
        self.asm.cbnz(scratch, slow, true);
        self.asm.str(flags, CPU, EFLAGS_OFFSET);
        self.asm.strb(XZR, CPU, LAZY_OP_OFFSET);
        self.asm.add_imm(ADDRESS, ADDRESS, slot, true);
        self.wrap_to_32_bits(ADDRESS);
        self.store_gpr(RSP, ADDRESS);
        self.asm.bind(resume);
        self.live = None;
    }

    /// cmpxchg8b m64 (`0f c7 /1` without REX.W): edx:eax against the 8 aligned bytes; equal,
    /// they become ecx:ebx and ZF is set, else edx:eax take them (zero-extended, as
    /// `Cpu::set_edx_eax` writes them) and ZF is clear, the only flag that changes, so the
    /// flags are materialized first. As in `cmpxchg16b`, a mismatch writes the value back (x86
    /// does a write cycle either way, which the write-tag probe accounts for) and with threads
    /// the access is an exclusive pair. A misaligned operand, which hardware splits under a bus
    /// lock, and a TLB miss go to the interpreter.
    fn cmpxchg8b(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) {
        const OPERAND_BYTES: u8 = 8;
        let (rax, rcx, rdx, rbx) = (
            pinned_host(RAX),
            pinned_host(RCX_INDEX),
            pinned_host(RDX),
            pinned_host(RBX),
        );
        let (expected, replacement, found, host, status, zero) =
            (0, 1, ADDRESS, SCRATCH_B, SAVED_EXTRA, VALUE);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.materialize_flags();
        self.effective_address(insn, next_rip, ADDRESS);
        self.and_constant(SCRATCH_A, ADDRESS, OPERAND_BYTES as u64 - 1);
        self.asm.cbnz(SCRATCH_A, slow, true);
        self.tlb_probe(OPERAND_BYTES, TLB_TAG_WRITE_OFFSET, slow);
        self.asm.add(host, ADDRESS, host, true);
        self.asm.uxtw(expected, rax);
        self.asm.add_lsl(expected, expected, rdx, 32);
        self.asm.uxtw(replacement, rbx);
        self.asm.add_lsl(replacement, replacement, rcx, 32);
        let (retry, mismatch, done) = (self.asm.label(), self.asm.label(), self.asm.label());
        self.asm.bind(retry);
        if self.ordered_memory {
            self.asm.ldaxr(found, host, OPERAND_BYTES);
        } else {
            self.asm.ldr(found, host, 0);
        }
        self.asm.cmp(found, expected, true);
        self.asm.b_cond(NE, mismatch);
        if self.ordered_memory {
            self.asm.stlxr(status, replacement, host, OPERAND_BYTES);
            self.asm.cbnz(status, retry, false);
        } else {
            self.asm.str(replacement, host, 0);
        }
        self.asm.mov_imm(zero, 1);
        self.asm.b(done);
        self.asm.bind(mismatch);
        if self.ordered_memory {
            self.asm.stlxr(status, found, host, OPERAND_BYTES);
            self.asm.cbnz(status, retry, false);
        } else if self.direct() {
            self.prove_writable(host, SCRATCH_C);
        }
        self.asm.uxtw(SCRATCH_A, found);
        self.store_gpr(RAX, SCRATCH_A);
        self.asm.lsr_imm(SCRATCH_A, found, 32);
        self.store_gpr(RDX, SCRATCH_A);
        self.asm.mov_imm(zero, 0);
        self.asm.bind(done);
        self.full_barrier_after_locked_access();
        self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
        self.asm.bfi(SCRATCH_A, zero, ZF.trailing_zeros(), 1, true);
        self.asm.str(SCRATCH_A, CPU, EFLAGS_OFFSET);
        self.asm.bind(resume);
        self.live = None;
    }

    /// sti at CPL <= IOPL: nothing when IF is set, else `helper_sti`, which may ask the block to
    /// end here (the exit check follows). Above IOPL (#GP, or VME/PVI's virtual flag) the
    /// interpreter runs it.
    fn sti(&mut self, insn_index: u32, next_rip: u64, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        let (flags, iopl, cpl) = (SCRATCH_A, SCRATCH_B, SCRATCH_C);
        self.asm.ldr(flags, CPU, EFLAGS_OFFSET);
        self.asm.ubfx(iopl, flags, IOPL_SHIFT, IOPL_BITS, true);
        self.asm.ldrb(cpl, CPU, CPL_OFFSET);
        self.asm.cmp(cpl, iopl, true);
        self.asm.b_cond(HI, slow);
        self.and_constant(VALUE, flags, IF);
        self.asm.cbnz(VALUE, resume, true);
        let last = insn_index as usize + 1 == self.insns.len();
        self.asm.mov_imm(1, if last { STI_ENDS_BLOCK } else { 0 });
        self.asm.mov(0, CPU);
        self.call(self.addrs.sti);
        // Not `smc_check`: that also leaves at the event deadline, where the helper may have opened
        // no shadow, and the run loop would take the timer interrupt before the next instruction.
        self.asm.ldrb(VALUE, CPU, BLOCK_EXIT_REQUESTED_OFFSET);
        let exit = self.exit_after(insn_index, next_rip);
        self.asm.cbnz(VALUE, exit, false);
        self.asm.bind(resume);
        self.live = None;
    }

    /// mov from CR0, CR2, CR3, CR4 or CR8 in 64-bit code. Above CPL 0 (#GP) and in an SVM guest (its
    /// host may intercept it) the interpreter runs it.
    fn read_control_register(&mut self, insn: &Insn, insn_index: u32, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.asm.ldrb(SCRATCH_A, CPU, CPL_OFFSET);
        self.asm.cbnz(SCRATCH_A, slow, false);
        self.exit_to_interpreter_in_svm_guest(slow);
        if insn.reg == CR8 && self.direct() {
            // The local APIC's page is not mapped in the VM.
            self.asm.b(slow);
        } else if insn.reg == CR8 {
            self.load_cpu_field(ADDRESS, TASK_PRIORITY_ADDRESS_OFFSET, 8);
            self.asm.ldrb(VALUE, ADDRESS, 0);
            self.asm.lsr_imm(VALUE, VALUE, CR8_TPR_SHIFT);
        } else {
            self.load_cpu_field(VALUE, control_register_offset(insn.reg) as u32, 8);
        }
        self.store_gpr(insn.rm, VALUE);
        self.asm.bind(resume);
        self.live = None;
    }

    /// mov to CR8 in 64-bit code that keeps or raises the task priority. Lowering it goes to the
    /// interpreter, which stops the block if that lets an interrupt through, and so do reserved
    /// bits (#GP), CPL above 0 and an SVM guest (an intercept or the virtual TPR).
    fn write_task_priority(&mut self, insn: &Insn, insn_index: u32, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.asm.ldrb(SCRATCH_A, CPU, CPL_OFFSET);
        self.asm.cbnz(SCRATCH_A, slow, false);
        self.exit_to_interpreter_in_svm_guest(slow);
        self.load_gpr(VALUE, insn.rm);
        self.asm.cmp_imm(VALUE, CR8_MASK as u32, true);
        self.asm.b_cond(HI, slow);
        if self.direct() {
            // As in `read_control_register`.
            self.asm.b(slow);
        } else {
            self.asm.lsl_imm(VALUE, VALUE, CR8_TPR_SHIFT);
            self.load_cpu_field(ADDRESS, TASK_PRIORITY_ADDRESS_OFFSET, 8);
            self.asm.ldrb(SCRATCH_A, ADDRESS, 0);
            self.asm.cmp(VALUE, SCRATCH_A, true);
            self.asm.b_cond(CC, slow);
            self.asm.strb(VALUE, ADDRESS, 0);
        }
        self.asm.bind(resume);
        self.live = None;
    }

    /// kortest (`or`) and ktest k1, k2 at 8, 16, 32 or 64 bits (66 and VEX.W pick the width):
    /// ZF and CF from the opmask registers, the other arithmetic flags clear, written straight
    /// into `Cpu::eflags`. Behind the AVX-512 state gate.
    fn opmask_test(&mut self, insn: &Insn, or: bool, insn_index: u32, rip: u64) {
        let bits = match (insn.p66, insn.opsize == 8) {
            (true, false) => 8,
            (false, false) => 16,
            (true, true) => 32,
            (false, true) => 64,
        };
        let full = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        // The gate's failure path is the only use of the fallback entry.
        let (_, resume) = self.evex_entry(VectorGate::Avx512, insn_index, rip);
        let (first, second, zero, carry, flags) = (0, 1, SCRATCH_A, SCRATCH_B, SCRATCH_C);
        self.asm.ldr(
            first,
            CPU,
            OPMASK_OFFSET + OPMASK_SIZE * (insn.reg & 7) as u32,
        );
        self.asm.ldr(
            second,
            CPU,
            OPMASK_OFFSET + OPMASK_SIZE * (insn.rm & 7) as u32,
        );
        if bits < 64 {
            self.and_constant(first, first, full);
            self.and_constant(second, second, full);
        }
        if or {
            // ZF: k1 | k2 is zero; CF: it is all ones
            self.asm.orr(first, first, second, true);
            self.asm.cmp_imm(first, 0, true);
            self.asm.cset(zero, EQ);
            self.asm.mov_imm(VALUE, full);
            self.asm.cmp(first, VALUE, true);
            self.asm.cset(carry, EQ);
        } else {
            // ZF: k1 & k2 is zero; CF: !k1 & k2 is
            self.asm.and(VALUE, first, second, true);
            self.asm.cmp_imm(VALUE, 0, true);
            self.asm.cset(zero, EQ);
            self.asm.orr(VALUE, first, second, true);
            self.asm.eor(VALUE, VALUE, first, true);
            self.asm.cmp_imm(VALUE, 0, true);
            self.asm.cset(carry, EQ);
        }
        self.asm.ldr(flags, CPU, EFLAGS_OFFSET);
        self.and_constant(flags, flags, !ARITH);
        self.asm.add_lsl(flags, flags, zero, ZF.trailing_zeros());
        self.asm.orr(flags, flags, carry, true);
        self.asm.str(flags, CPU, EFLAGS_OFFSET);
        self.asm.strb(XZR, CPU, LAZY_OP_OFFSET);
        self.asm.bind(resume);
        self.live = None;
    }

    /// The atomic part of `cmpxchg16b` with threads on an LSE host: `caspal` compares rdx:rax and
    /// writes rcx:rbx. When the compare fails the value found is written back with a second
    /// `caspal`, as the exclusive loop writes it back with `stlxp`: hardware writes it too, and a
    /// succeeding write-back makes the failed read part of an atomic read-modify-write whose
    /// release write follows every earlier store, which is the order x86's locked compare has
    /// (a bare failed `caspal` is only an acquire read). A write-back that finds yet another value
    /// starts over, since that value may now equal rdx:rax. `host` is the operand's host address;
    /// x0..x3, x5..x7 are free. Leaves ZF in `Cpu::eflags` (the flags were materialized) and the
    /// lazy op as `Eflags`.
    fn cmpxchg16b_lse(&mut self, host: u32) {
        let (rax, rcx, rdx, rbx) = (
            pinned_host(RAX),
            pinned_host(RCX_INDEX),
            pinned_host(RDX),
            pinned_host(RBX),
        );
        // `caspal` takes even register pairs: the compare/old pairs x0:x1 and x2:x3, the new
        // pair x6:x7.
        let (found, again, new, difference, zero) = (0, ADDRESS, VALUE, SCRATCH_C, SCRATCH_C);
        let (retry, mismatch, done) = (self.asm.label(), self.asm.label(), self.asm.label());
        self.asm.bind(retry);
        self.asm.mov(found, rax);
        self.asm.mov(found + 1, rdx);
        self.asm.mov(new, rbx);
        self.asm.mov(new + 1, rcx);
        self.asm.caspal(found, new, host);
        self.asm.eor(difference, found, rax, true);
        self.asm.eor(new, found + 1, rdx, true);
        self.asm.orr(difference, difference, new, true);
        self.asm.cbnz(difference, mismatch, true);
        self.asm.mov_imm(zero, 1);
        self.asm.b(done);
        self.asm.bind(mismatch);
        self.asm.mov(again, found);
        self.asm.mov(again + 1, found + 1);
        self.asm.mov(new, found);
        self.asm.mov(new + 1, found + 1);
        self.asm.caspal(again, new, host);
        self.asm.eor(difference, again, found, true);
        self.asm.eor(new, again + 1, found + 1, true);
        self.asm.orr(difference, difference, new, true);
        self.asm.cbnz(difference, retry, true);
        self.store_gpr(RAX, found);
        self.store_gpr(RDX, found + 1);
        self.asm.mov_imm(zero, 0);
        self.asm.bind(done);
        self.full_barrier_after_locked_access();
        self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
        self.asm.bfi(SCRATCH_A, zero, ZF.trailing_zeros(), 1, true);
        self.asm.str(SCRATCH_A, CPU, EFLAGS_OFFSET);
    }

    /// cmpxchg16b: rdx:rax against the 16 aligned bytes; equal, they become rcx:rbx and ZF is
    /// set, else rdx:rax takes them and ZF is clear (the only flag that changes, so the flags
    /// are materialized first). Exclusive pair accesses with threads, as `memory_rmw`; a
    /// misaligned operand (#GP) and a TLB miss go to the interpreter, and so does one that only
    /// host memory has misaligned.
    fn cmpxchg16b(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) -> bool {
        const OPERAND_BYTES: u8 = 16;
        // The guest registers are read straight from their pinned host registers.
        let (rax, rcx, rdx, rbx) = (
            pinned_host(RAX),
            pinned_host(RCX_INDEX),
            pinned_host(RDX),
            pinned_host(RBX),
        );
        let (low, high, host, status, zero) = (ADDRESS, SCRATCH_A, SCRATCH_B, SAVED_EXTRA, VALUE);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.materialize_flags();
        self.effective_address(insn, next_rip, ADDRESS);
        self.and_constant(SCRATCH_A, ADDRESS, OPERAND_BYTES as u64 - 1);
        self.asm.cbnz(SCRATCH_A, slow, true);
        self.tlb_probe(OPERAND_BYTES, TLB_TAG_WRITE_OFFSET, slow);
        self.asm.add(host, ADDRESS, host, true);
        if self.ordered_memory {
            // An allocator need not align guest RAM to 16 bytes, and the host's atomics fault on
            // what it leaves misaligned.
            self.and_constant(SCRATCH_A, host, OPERAND_BYTES as u64 - 1);
            self.asm.cbnz(SCRATCH_A, slow, true);
        }
        if self.ordered_memory && self.lse {
            self.cmpxchg16b_lse(host);
            self.asm.bind(resume);
            self.live = None;
            return true;
        }
        let (retry, mismatch, done) = (self.asm.label(), self.asm.label(), self.asm.label());
        self.asm.bind(retry);
        if self.ordered_memory {
            self.asm.ldaxp(low, high, host);
        } else {
            self.asm.ldp_off(low, high, host, 0);
        }
        self.asm.eor(SCRATCH_C, low, rax, true);
        self.asm.eor(zero, high, rdx, true);
        self.asm.orr(SCRATCH_C, SCRATCH_C, zero, true);
        self.asm.cbnz(SCRATCH_C, mismatch, true);
        if self.ordered_memory {
            self.asm.stlxp(status, rbx, rcx, host);
            self.asm.cbnz(status, retry, false);
        } else {
            self.asm.stp_off(rbx, rcx, host, 0);
        }
        self.asm.mov_imm(zero, 1);
        self.asm.b(done);
        // When they differ the old value is written back, as hardware does. Not for a write
        // fault (the write-tag probe ruled that out) but because `ldaxp` reads the 16 bytes as
        // one only when a later `stlxp` succeeds; without it rdx:rax could take halves of two
        // different writes, a value x86 never shows.
        self.asm.bind(mismatch);
        if self.ordered_memory {
            self.asm.stlxp(status, low, high, host);
            self.asm.cbnz(status, retry, false);
        } else if self.direct() {
            self.prove_writable(host, SCRATCH_C);
        }
        self.store_gpr(RAX, low);
        self.store_gpr(RDX, high);
        self.asm.mov_imm(zero, 0);
        self.asm.bind(done);
        self.full_barrier_after_locked_access();
        self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
        self.asm.bfi(SCRATCH_A, zero, ZF.trailing_zeros(), 1, true);
        self.asm.str(SCRATCH_A, CPU, EFLAGS_OFFSET);
        self.asm.bind(resume);
        self.live = None;
        true
    }

    /// Registers an out-of-line fallback that runs the instruction in the interpreter and comes
    /// back to `resume` (bind it where the inline code ends). Nothing of the instruction may be
    /// committed before a branch to the entry: the interpreter starts it over.
    fn exec_fallback(&mut self, insn_index: u32, rip: u64) -> (Label, Label) {
        let entry = self.asm.label();
        let resume = self.asm.label();
        self.slow_paths.push(SlowPath {
            entry,
            resume,
            access: SlowAccess::Exec {
                prepaid_insns: self.prepaid_insns,
            },
            address: ADDRESS,
            offset: 0,
            // The interpreter runs the whole instruction: nothing is left to want it back.
            extra_claimed: false,
            insn_index,
            rip,
            flags: self.pending_flags,
            lanes: self.vector_cache.lanes,
            resume_lanes: self.vector_cache.lanes,
            keeps_nzcv: false,
        });
        (entry, resume)
    }

    /// div and idiv r/m at 32 and 64 bits: rdx:rax (edx:eax) by r/m, quotient to rax and
    /// remainder to rdx; the flags stay as they are (the interpreter leaves them alone, which
    /// the architecture allows: they are undefined). A zero divisor and a quotient that does not
    /// fit raise #DE, which the interpreter does: so does a 64-bit dividend that needs 128 bits
    /// (rdx not zero for div, not the sign of rax for idiv), which the host cannot divide in one
    /// instruction and which compiled code does not produce (`xor edx, edx` and `cqo` come first).
    fn divide(&mut self, insn: &Insn, signed: bool, next_rip: u64, insn_index: u32, rip: u64) {
        let is64 = insn.opsize == 8;
        let (divisor, low, high, quotient, remainder) = (1, 0, SCRATCH_A, SCRATCH_B, SCRATCH_C);
        if insn.md == MODRM_MOD_REGISTER {
            self.load_gpr(divisor, insn.rm);
        } else {
            self.load_operand(insn, next_rip, divisor, insn.opsize, insn_index, rip);
        }
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.load_gpr(low, RAX);
        self.load_gpr(high, RDX);
        if is64 {
            self.asm.cbz(divisor, slow, true);
            if signed {
                self.asm.asr_imm(VALUE, low, 63);
                self.asm.cmp(high, VALUE, true);
                self.asm.b_cond(NE, slow);
                // i64::MIN / -1 is the one quotient that overflows (the host gives i64::MIN).
                let fits = self.asm.label();
                self.asm.adds_imm(VALUE, divisor, 1, true);
                self.asm.cbnz(VALUE, fits, true);
                self.asm.mov_imm(VALUE, i64::MIN as u64);
                self.asm.cmp(low, VALUE, true);
                self.asm.b_cond(EQ, slow);
                self.asm.bind(fits);
                self.asm.sdiv(quotient, low, divisor, true);
            } else {
                self.asm.cbnz(high, slow, true);
                self.asm.udiv(quotient, low, divisor, true);
            }
            self.asm.msub(remainder, quotient, divisor, low, true);
        } else {
            // The 64-bit dividend edx:eax fits a host register, so one 64-bit division gives the
            // exact quotient, which must then fit 32 bits.
            self.asm.uxtw(low, low);
            self.asm.lsl_imm(high, high, 32);
            self.asm.orr(low, low, high, true);
            if signed {
                self.asm.sxtw(divisor, divisor);
                self.asm.cbz(divisor, slow, true);
                self.asm.sdiv(quotient, low, divisor, true);
                self.asm.sxtw(VALUE, quotient);
            } else {
                self.asm.uxtw(divisor, divisor);
                self.asm.cbz(divisor, slow, true);
                self.asm.udiv(quotient, low, divisor, true);
                self.asm.uxtw(VALUE, quotient);
            }
            self.asm.cmp(VALUE, quotient, true);
            self.asm.b_cond(NE, slow);
            self.asm.msub(remainder, quotient, divisor, low, true);
            self.asm.uxtw(quotient, quotient);
            self.asm.uxtw(remainder, remainder);
        }
        self.store_gpr(RAX, quotient);
        self.store_gpr(RDX, remainder);
        self.asm.bind(resume);
        self.live = None;
    }

    /// div and idiv r/m8 (ax by r/m8, quotient to al and remainder to ah) and r/m16 (dx:ax by
    /// r/m16, to ax and dx), merged into the registers' other bits; the flags stay, as in
    /// `divide`. The dividend has at most 32 bits, so one 64-bit host division of the extended
    /// operands is exact and cannot overflow; a zero divisor and a quotient outside the operand
    /// width go to the interpreter, which raises #DE (aarch64's division would return 0 for the
    /// first rather than trap).
    fn divide_narrow(
        &mut self,
        insn: &Insn,
        size: u8,
        signed: bool,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        // `write_reg` clobbers SCRATCH_C, so neither result may live there.
        let (divisor, dividend, quotient, remainder) = (1, 0, SCRATCH_B, SCRATCH_A);
        let extend = |asm: &mut Asm, rd: u32, rn: u32, size: u8| match (size, signed) {
            (1, true) => asm.sxtb(rd, rn, true),
            (1, false) => asm.uxtb(rd, rn),
            (2, true) => asm.sxth(rd, rn, true),
            (2, false) => asm.uxth(rd, rn),
            (_, true) => asm.sxtw(rd, rn),
            (_, false) => asm.uxtw(rd, rn),
        };
        if insn.md == MODRM_MOD_REGISTER {
            let (reg, high) = Self::named_register(insn, insn.rm, size);
            self.read_reg(divisor, reg, high);
        } else {
            self.load_operand(insn, next_rip, divisor, size, insn_index, rip);
        }
        extend(&mut self.asm, divisor, divisor, size);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.load_gpr(dividend, RAX);
        if size == 1 {
            extend(&mut self.asm, dividend, dividend, 2);
        } else {
            self.load_gpr(remainder, RDX);
            self.asm.uxth(dividend, dividend);
            self.asm.bfi(dividend, remainder, 16, 16, true);
            extend(&mut self.asm, dividend, dividend, 4);
        }
        self.asm.cbz(divisor, slow, true);
        if signed {
            self.asm.sdiv(quotient, dividend, divisor, true);
        } else {
            self.asm.udiv(quotient, dividend, divisor, true);
        }
        extend(&mut self.asm, VALUE, quotient, size);
        self.asm.cmp(VALUE, quotient, true);
        self.asm.b_cond(NE, slow);
        self.asm.msub(remainder, quotient, divisor, dividend, true);
        if size == 1 {
            self.asm.bfi(quotient, remainder, HIGH_BYTE_SHIFT, 8, true);
            self.write_reg(RAX, false, 2, quotient);
        } else {
            self.write_reg(RAX, false, 2, quotient);
            self.write_reg(RDX, false, 2, remainder);
        }
        self.asm.bind(resume);
        self.live = None;
    }

    /// `bit_test` of a pinned register, or bt of memory at a fixed offset: the bit goes to
    /// `CARRY_SLOT`, for the deferred record (`FlagOperand::BitTested`), and the record before
    /// stays the one in `Cpu`.
    fn bit_test_in_place(
        &mut self,
        insn: &Insn,
        operation: u8,
        immediate_offset: Option<u32>,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const SINGLE: u32 = 0;
        let (loaded, offset, bit) = (1, 2, SCRATCH_A);
        let size = insn.opsize;
        let bits = 8 * size as u32;
        let is64 = size == 8;
        let dead = flags_dead_after(self.insns, insn_index as usize);
        if !dead {
            self.flush_flags();
        }
        let value = if insn.md == MODRM_MOD_REGISTER {
            pinned_host(insn.rm)
        } else {
            self.load_operand(insn, next_rip, loaded, size, insn_index, rip);
            loaded
        };
        let position = immediate_offset.map(|position| position & (bits - 1));
        let variable = match position {
            Some(position) => {
                if !dead {
                    self.asm.ubfx(bit, value, position, 1, is64);
                }
                XZR
            }
            None => {
                let mut variable = pinned_host(insn.reg);
                if size < 4 {
                    // The host masks a variable shift by 32 or 64 only.
                    assert!(self.asm.and_imm(offset, variable, bits as u64 - 1, false));
                    variable = offset;
                }
                if !dead {
                    self.asm.lsrv(bit, value, variable, is64);
                    assert!(self.asm.and_imm(bit, bit, 1, true));
                }
                variable
            }
        };
        if operation != BIT_TEST {
            // The pending record, if there still is one, is dead, but must not name a register
            // that no longer holds what it says.
            self.pending_flags = None;
            let width_mask = crate::cpu::flags::mask(size);
            if position.is_none() {
                self.asm.mov_imm(SINGLE, 1);
                self.asm.lslv(SINGLE, SINGLE, variable, is64);
            }
            self.asm.write_pinned(|asm| match (operation, position) {
                (BIT_SET, Some(position)) => asm.orr_imm(value, value, 1 << position, is64),
                (BIT_RESET, Some(position)) => {
                    assert!(asm.and_imm(value, value, !(1 << position) & width_mask, is64))
                }
                (_, Some(position)) => {
                    assert!(asm.eor_imm(value, value, 1 << position, is64))
                }
                (BIT_SET, None) => asm.orr(value, value, SINGLE, is64),
                (BIT_RESET, None) => asm.bic(value, value, SINGLE, is64),
                (_, None) => asm.eor(value, value, SINGLE, is64),
            });
        }
        self.live = None;
        if dead {
            return;
        }
        self.asm.str(bit, SP, CARRY_SLOT);
        self.pending_flags = Some(PendingFlags {
            lazy_op: LazyFlagsOp::Eflags,
            size: 8,
            result: PendingResult::Host(XZR),
            source: FlagOperand::BitTested,
        });
        if conditions_read(self.insns, insn_index as usize) & CONDITIONS_ON_CARRY != 0 {
            self.asm.cmp_imm(bit, 1, true);
            self.live = Some(LiveFlags {
                kind: FlagKind::Carry,
            });
        }
    }

    /// bt, bts, btr and btc (`operation` 0..3) at 16, 32 and 64 bits: CF takes the selected bit,
    /// which the last three then set, clear or flip; every other flag stays (the interpreter
    /// keeps them; the architecture leaves OF/SF/AF/PF undefined and ZF alone), so the flags are
    /// materialized first and CF is replaced in `Cpu::eflags` once the store has succeeded. With
    /// a register offset into memory the operand is the `operand size` word at the address plus
    /// the sign-extended offset divided by the width, rounded down, as for a bit string.
    fn bit_test(
        &mut self,
        insn: &Insn,
        operation: u8,
        immediate_offset: Option<u32>,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let size = insn.opsize;
        let bits = 8 * size as u32;
        let (value, bit, carry, flags) = (0, 1, SCRATCH_A, SCRATCH_B);
        let memory = insn.md != MODRM_MOD_REGISTER;
        let in_place = if memory {
            operation == BIT_TEST && immediate_offset.is_some()
        } else {
            size >= 4 || operation == BIT_TEST
        };
        if in_place {
            self.bit_test_in_place(insn, operation, immediate_offset, next_rip, insn_index, rip);
            return false;
        }
        self.materialize_flags();
        if memory {
            self.effective_address(insn, next_rip, ADDRESS);
            match immediate_offset {
                Some(offset) => self.asm.mov_imm(bit, offset as u64),
                None => {
                    self.load_gpr(bit, insn.reg);
                    match size {
                        2 => self.asm.sxth(bit, bit, true),
                        4 => self.asm.sxtw(bit, bit),
                        _ => {}
                    }
                    self.asm.asr_imm(SCRATCH_A, bit, bits.trailing_zeros());
                    self.asm
                        .add_lsl(ADDRESS, ADDRESS, SCRATCH_A, size.trailing_zeros());
                    // The bit offset moves the 32-bit offset, which wraps at 4 GiB again
                    // (`legacy_inlinable` keeps FS and GS out of these forms).
                    self.wrap_to_32_bits(ADDRESS);
                }
            }
            // The load keeps x1, the bit offset.
            self.mem_load(value, size, false, insn_index, rip);
        } else {
            match immediate_offset {
                Some(offset) => self.asm.mov_imm(bit, offset as u64),
                None => self.load_gpr(bit, insn.reg),
            }
            self.load_gpr(value, insn.rm);
        }
        assert!(self.asm.and_imm(bit, bit, bits as u64 - 1, true));
        self.asm.lsrv(carry, value, bit, true);
        assert!(self.asm.and_imm(carry, carry, 1, true));
        let mut stored = false;
        if operation != BIT_TEST {
            self.asm.mov_imm(SCRATCH_C, 1);
            self.asm.lslv(SCRATCH_C, SCRATCH_C, bit, true);
            match operation {
                BIT_SET => self.asm.orr(value, value, SCRATCH_C, true),
                BIT_RESET => {
                    self.asm.orr(value, value, SCRATCH_C, true);
                    self.asm.eor(value, value, SCRATCH_C, true);
                }
                _ => self.asm.eor(value, value, SCRATCH_C, true),
            }
            // A 32-bit register result is zero-extended. A 16-bit one is the whole register with
            // one bit below 16 changed, which keeps bits 63:16 as a word write must.
            if size == 4 {
                self.asm.uxtw(value, value);
            }
            if memory {
                // A slow-path store keeps x0 and x1, so the carry rides in x1.
                self.asm.mov(bit, carry);
                // Not `store_dst`: a register offset moved the address off the operand's.
                self.store_access(value, size, insn_index, rip, false);
                stored = true;
                self.asm.mov(carry, bit);
            } else {
                self.store_gpr(insn.rm, value);
            }
        }
        self.asm.ldr(flags, CPU, EFLAGS_OFFSET);
        self.asm.bfi(flags, carry, CF.trailing_zeros(), 1, true);
        self.asm.str(flags, CPU, EFLAGS_OFFSET);
        self.load_live_flags_from_eflags(flags, carry);
        stored
    }

    /// Sets the host NZCV to the guest flags in `eflags_register` as a `subs` would leave them
    /// (N = SF, Z = ZF, C = not CF, V = OF) and makes them `live` as `FlagKind::Sub`, so a
    /// jcc, setcc or cmov that follows tests them in place instead of calling the condition
    /// stub; only PF has no host flag. The record in `Cpu` must already be `Eflags` with these
    /// values (the host flags then describe it, as `live` requires). `carry_register` holds CF
    /// alone (0 or 1). Clobbers x0 and x1.
    fn load_live_flags_from_eflags(&mut self, eflags_register: u32, carry_register: u32) {
        const NZCV_V_BIT: u32 = 28;
        const NZCV_C_BIT: u32 = 29;
        const NZCV_Z_BIT: u32 = 30;
        // ZF and SF are adjacent in EFLAGS in the order Z and N are in NZCV.
        const _: () = assert!(SF == ZF << 1);
        let (nzcv, bit) = (0, 1);
        self.asm
            .ubfx(nzcv, eflags_register, ZF.trailing_zeros(), 2, true);
        self.asm.lsl_imm(nzcv, nzcv, NZCV_Z_BIT);
        self.asm
            .ubfx(bit, eflags_register, OF.trailing_zeros(), 1, true);
        self.asm.lsl_imm(bit, bit, NZCV_V_BIT);
        self.asm.orr(nzcv, nzcv, bit, true);
        self.asm.mov_imm(bit, 1);
        self.asm.eor(bit, bit, carry_register, true);
        self.asm.lsl_imm(bit, bit, NZCV_C_BIT);
        self.asm.orr(nzcv, nzcv, bit, true);
        self.asm.msr_nzcv(nzcv);
        self.live = Some(LiveFlags {
            kind: FlagKind::Sub,
        });
    }

    /// mulx: vvvv and ModRM.reg get the low and high halves of rdx times r/m, unsigned, flags
    /// untouched (so is the host NZCV: `live` stays as it is). The high half is written last, so
    /// it wins when both name the same register, as on hardware.
    fn mulx(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) {
        let scratch = SCRATCH_A;
        let first = self.bmi_source(insn, next_rip, insn_index, rip);
        let second = pinned_host(RDX);
        // The high half goes last: it wins when both destinations are one register.
        let (low, high) = (insn.vex_v, insn.reg);
        if insn.opsize != 8 {
            self.asm.umull(scratch, first, second);
            self.define_gpr(low, |asm, rd| asm.uxtw(rd, scratch));
            self.define_gpr(high, |asm, rd| asm.lsr_imm(rd, scratch, 32));
            return;
        }
        let overwrites_operand = |reg: u8| [first, second].contains(&pinned_host(reg));
        if low == high {
            self.define_gpr(high, |asm, rd| asm.umulh(rd, first, second));
        } else if !overwrites_operand(low) {
            self.define_gpr(low, |asm, rd| asm.mul(rd, first, second, true));
            self.define_gpr(high, |asm, rd| asm.umulh(rd, first, second));
        } else if !overwrites_operand(high) {
            self.define_gpr(high, |asm, rd| asm.umulh(rd, first, second));
            self.define_gpr(low, |asm, rd| asm.mul(rd, first, second, true));
        } else {
            self.asm.umulh(scratch, first, second);
            self.define_gpr(low, |asm, rd| asm.mul(rd, first, second, true));
            self.define_gpr(high, |asm, rd| asm.mov(rd, scratch));
        }
    }

    /// Makes `Cpu::eflags` hold the arithmetic flags (`Addrs::record_eflags`), unless they
    /// already do (`lazy_op` is `Eflags`, 0). Clobbers `SCRATCH_A` and `FLUSH_SCRATCH`.
    fn materialize_flags(&mut self) {
        #[cfg(jit_profile)]
        let outer = self.asm.enter_role(Role::FlagRead);
        self.flush_flags();
        let done = self.asm.label();
        self.asm.ldrb(SCRATCH_A, CPU, LAZY_OP_OFFSET);
        self.asm.cbz(SCRATCH_A, done, false);
        self.count_transition(Transition::Materialization);
        self.asm.bl_leaf(self.addrs.record_eflags.address());
        self.asm.bind(done);
        self.live = None;
        #[cfg(jit_profile)]
        self.asm.leave_role(outer);
    }

    /// adcx (`overflow` false) and adox: ModRM.reg += r/m + CF (OF), and only that flag takes
    /// the carry out. Bignum code interleaves long chains of the two, so the two stay in the
    /// frame from one to the next (`FlagOperand::SplitCarries`) and the flags are materialized
    /// once, before the first.
    fn add_carry_chain(
        &mut self,
        insn: &Insn,
        overflow: bool,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let is64 = insn.opsize == 8;
        let size = if is64 { 8 } else { 4 };
        let chained = self
            .pending_flags
            .is_some_and(|pending| pending.source == FlagOperand::SplitCarries);
        if !chained {
            #[cfg(jit_profile)]
            let outer = self.asm.enter_role(Role::FlagRead);
            self.materialize_flags();
            self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
            for (slot, flag) in SPLIT_CARRIES {
                self.asm
                    .ubfx(SCRATCH_B, SCRATCH_A, flag.trailing_zeros(), 1, true);
                self.asm.str(SCRATCH_B, SP, slot);
            }
            self.pending_flags = Some(PendingFlags {
                lazy_op: LazyFlagsOp::Eflags,
                size: 8,
                result: PendingResult::Host(XZR),
                source: FlagOperand::SplitCarries,
            });
            #[cfg(jit_profile)]
            self.asm.leave_role(outer);
        }
        let source = if insn.md == MODRM_MOD_REGISTER {
            pinned_host(insn.rm)
        } else {
            self.load_operand(insn, next_rip, 1, size, insn_index, rip);
            1
        };
        let (slot, _) = SPLIT_CARRIES[overflow as usize];
        let carry = SCRATCH_A;
        self.asm.ldr(carry, SP, slot);
        // Host C = carry (carry - 1 borrows exactly when carry is 0), then one add with carry.
        self.asm.cmp_imm(carry, 1, true);
        let host = pinned_host(insn.reg);
        self.asm
            .write_pinned(|asm| asm.adcs(host, host, source, is64));
        self.asm.cset(carry, CS);
        self.asm.str(carry, SP, slot);
        self.live = None;
    }

    /// movd/movq xmm, r/m (`to_vector`: the low 32 or 64 bits, the rest of the 128 cleared and
    /// anything above left alone, as legacy SSE does) or r/m, xmm. A memory operand is one
    /// naturally sized access through the TLB probe; a miss goes to the interpreter.
    fn movd(
        &mut self,
        insn: &Insn,
        to_vector: bool,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let size: u8 = if insn.opsize == 8 { 8 } else { 4 };
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = XMM_OFFSET + XMM_SIZE * insn.reg as u32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        if memory {
            let tag = if to_vector {
                TLB_TAG_READ_OFFSET
            } else {
                TLB_TAG_WRITE_OFFSET
            };
            self.effective_address(insn, next_rip, ADDRESS);
            self.tlb_probe(size, tag, slow);
            self.asm.add(SCRATCH_B, ADDRESS, SCRATCH_B, true);
        }
        if to_vector {
            if memory {
                if self.ordered_memory {
                    self.load_acquire(VALUE, SCRATCH_B, size);
                } else if size == 8 {
                    self.asm.ldr(VALUE, SCRATCH_B, 0);
                } else {
                    self.asm.ldr_w(VALUE, SCRATCH_B, 0);
                }
            } else {
                self.load_gpr(VALUE, insn.rm);
                if size == 4 {
                    self.asm.uxtw(VALUE, VALUE);
                }
            }
            // The value is zero-extended and `fmov` zeroes the rest of the lane. In one store: a
            // later read of the lane from two would wait for both.
            let destination = self.lane_destination(xmm);
            self.asm.fmov_d_x(destination, VALUE);
            self.lane_zero_above(xmm, size == 8);
        } else {
            let source = self.lane_source(xmm);
            self.asm.fmov_general_from_vector(VALUE, source, size == 8);
            if memory {
                if self.ordered_memory {
                    self.asm.stlr(VALUE, SCRATCH_B, size);
                } else if size == 8 {
                    self.asm.str(VALUE, SCRATCH_B, 0);
                } else {
                    self.asm.str_w(VALUE, SCRATCH_B, 0);
                }
            } else {
                self.store_gpr(insn.rm, VALUE);
            }
        }
        self.asm.bind(resume);
        self.live = None;
        memory && !to_vector
    }

    /// blsr, blsmsk and blsi (`group` 1, 2 and 3): vvvv = r/m with its lowest set bit cleared,
    /// the mask up to and including it, or just it. Flags from the result; CF is set when the
    /// source is zero (blsr, blsmsk) or not zero (blsi).
    fn lowest_set_bit(&mut self, insn: &Insn, group: u8, next_rip: u64, insn_index: u32, rip: u64) {
        let is64 = insn.opsize == 8;
        let neighbor = SCRATCH_A;
        let source = self.bmi_source(insn, next_rip, insn_index, rip);
        self.asm.cmp_imm(source, 0, is64);
        self.asm
            .cset(1, if group == BMI_GROUP_BLSI { NE } else { EQ });
        if group == BMI_GROUP_BLSI {
            self.asm.sub(neighbor, XZR, source, is64);
        } else {
            self.asm.sub_imm(neighbor, source, 1, is64);
        }
        let target = self.gpr_target(insn.vex_v);
        self.asm.write_pinned(|asm| {
            if group == BMI_GROUP_BLSMSK {
                asm.eor(target, source, neighbor, is64);
            } else {
                asm.and(target, source, neighbor, is64);
            }
        });
        self.store_lazy_from(LazyFlagsOp::SzpCfOf, insn.opsize, target, 1);
        self.live = None;
    }

    /// The operand of popcnt, tzcnt and lzcnt: its pinned register, or x0.
    fn count_source(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) -> u32 {
        if insn.md == MODRM_MOD_REGISTER {
            return pinned_host(insn.rm);
        }
        self.bmi_source(insn, next_rip, insn_index, rip);
        0
    }

    /// Defers the record of an instruction whose flags follow from its result in the pinned
    /// register `result`, and leaves ZF and SF in the host flags if a condition that follows
    /// reads them. The old record must be gone already.
    fn defer_result_flags(
        &mut self,
        insn_index: u32,
        size: u8,
        lazy_op: LazyFlagsOp,
        result: u32,
        source: FlagOperand,
    ) {
        self.live = None;
        if flags_dead_after(self.insns, insn_index as usize) {
            return;
        }
        self.pending_flags = Some(PendingFlags {
            lazy_op,
            size,
            result: PendingResult::Host(result),
            source,
        });
        if conditions_read(self.insns, insn_index as usize) & CONDITIONS_ON_RESULT != 0 {
            self.asm.tst(result, result, size == 8);
            self.live = Some(LiveFlags {
                kind: FlagKind::Result,
            });
        }
    }

    /// `rd` = the number of zeros below the lowest one of `rn`.
    fn count_trailing_zeros(&mut self, rd: u32, rn: u32, is64: bool) {
        if self.cssc {
            self.asm.write_pinned(|asm| asm.ctz(rd, rn, is64));
        } else {
            self.asm.rbit(0, rn, is64);
            self.asm.write_pinned(|asm| asm.clz(rd, 0, is64));
        }
    }

    /// bsf, bsr, tzcnt and lzcnt of a 32- or 64-bit operand. tzcnt/lzcnt write the count (the
    /// width for a zero source) with CF = (source is zero) and SF/ZF/PF from the count; bsf/bsr
    /// leave the destination alone for a zero source, else write the bit index, and take
    /// SF/ZF/PF from the source with CF clear. Both are `LazyFlagsOp::SzpCfOf`, which is what the
    /// interpreter leaves (every flag but ZF is undefined for bsf/bsr, and QEMU does the same).
    fn bit_scan(&mut self, insn: &Insn, scan: BitScan, next_rip: u64, insn_index: u32, rip: u64) {
        let dst = pinned_host(insn.reg);
        let is64 = insn.opsize == 8;
        let index = 2;
        const SCRATCH_SOURCE: u32 = 0;
        let source = self.count_source(insn, next_rip, insn_index, rip);
        // Nothing can fault from here on, before the new record replaces the old one.
        self.pending_flags = None;
        match scan {
            BitScan::Tzcnt | BitScan::Lzcnt => {
                if scan == BitScan::Tzcnt {
                    self.count_trailing_zeros(dst, source, is64);
                } else {
                    self.asm.write_pinned(|asm| asm.clz(dst, source, is64));
                }
                self.defer_result_flags(
                    insn_index,
                    insn.opsize,
                    LazyFlagsOp::SzpCfOf,
                    dst,
                    FlagOperand::FullCount,
                );
            }
            BitScan::Bsf | BitScan::Bsr => {
                // The flags are those of `test source, source`.
                let skip_record = flags_dead_after(self.insns, insn_index as usize);
                let mut tested = FlagOperand::Host(source);
                if !skip_record && (source == dst || source == SCRATCH_SOURCE) {
                    self.park_memory_operand(source);
                    tested = FlagOperand::MemoryOperand;
                }
                self.asm.tst(source, source, is64);
                if scan == BitScan::Bsf {
                    self.count_trailing_zeros(index, source, is64);
                } else {
                    self.asm.clz(index, source, is64);
                    // width - 1 - count, the count being below the width.
                    assert!(
                        self.asm
                            .eor_imm(index, index, 8 * insn.opsize as u64 - 1, false)
                    );
                }
                // All 64 bits also in a 32-bit form, whose upper half stays with a zero source too
                // (the interpreter does the same).
                self.asm.write_pinned(|asm| asm.csel(dst, dst, index, EQ));
                self.live = Some(LiveFlags {
                    kind: FlagKind::Logic,
                });
                if !skip_record {
                    self.pending_flags = Some(PendingFlags {
                        lazy_op: LazyFlagsOp::Logic,
                        size: insn.opsize,
                        result: PendingResult::And(tested, tested),
                        source: tested,
                    });
                }
            }
        }
    }

    /// crc32: the CRC-32C of the source (a byte for f0, else the operand size) accumulated into
    /// the low 32 bits of ModRM.reg, which gets the result zero-extended (to 64 bits too under
    /// REX.W). `crc32c*` is the same function. No flags change, so `live` stays as it is.
    fn crc32(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) {
        let size = if insn.op == CRC32_BYTE {
            1
        } else {
            insn.opsize
        };
        let value = if insn.md == MODRM_MOD_REGISTER {
            let (reg, high) = Self::named_register(insn, insn.rm, size);
            self.reg_source(reg, high, 0)
        } else {
            self.load_operand(insn, next_rip, 0, size, insn_index, rip);
            0
        };
        let accumulator = pinned_host(insn.reg);
        self.define_gpr(insn.reg, |asm, rd| asm.crc32c(rd, accumulator, value, size));
    }

    /// popcnt of a 32- or 64-bit operand. aarch64 has no general-register popcount before
    /// FEAT_CSSC, so the count goes through v0: per-byte `cnt`, then `addv` sums the bytes. Every
    /// arithmetic flag is cleared but ZF, which reports a zero source. No lazy record has that
    /// (a zero result always has PF set), so the flags go straight into `Cpu::eflags`, as for
    /// kortest; nothing needs materializing first, since all of them are replaced.
    fn popcnt(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) {
        if insn.opsize >= 4 {
            let dst = pinned_host(insn.reg);
            let is64 = insn.opsize == 8;
            let source = self.count_source(insn, next_rip, insn_index, rip);
            self.pending_flags = None;
            if self.cssc {
                self.asm.write_pinned(|asm| asm.cnt(dst, source, is64));
            } else {
                if is64 {
                    self.asm.fmov_d_x(0, source);
                } else {
                    self.asm.fmov_s_w(0, source);
                }
                self.asm.cnt_8b(0, 0);
                self.asm.addv_8b(0, 0);
                self.asm.write_pinned(|asm| asm.umov_byte(dst, 0, 0));
            }
            self.defer_result_flags(
                insn_index,
                8,
                LazyFlagsOp::Eflags,
                dst,
                FlagOperand::OnlyZeroFlag,
            );
            return;
        }
        let (count, zero, flags) = (ADDRESS, SCRATCH_A, SCRATCH_B);
        self.bmi_source_copy(insn, next_rip, insn_index, rip);
        match insn.opsize {
            2 => self.asm.uxth(0, 0),
            4 => self.asm.uxtw(0, 0),
            _ => {}
        }
        self.asm.fmov_d_x(0, 0);
        self.asm.cnt_8b(0, 0);
        self.asm.addv_8b(0, 0);
        self.asm.umov_byte(count, 0, 0);
        self.write_reg(insn.reg, false, insn.opsize, count);
        self.only_zero_flag(count, zero, flags);
    }

    /// The flags of popcnt and bextr: ZF from `result` (64 bits), every other arithmetic flag
    /// clear. No lazy record makes a zero result with PF clear, so they go straight into
    /// `Cpu::eflags` and the lazy op becomes `Eflags`. `zero` and `flags` are scratch.
    fn only_zero_flag(&mut self, result: u32, zero: u32, flags: u32) {
        self.pending_flags = None;
        self.asm.cmp_imm(result, 0, true);
        self.asm.cset(zero, EQ);
        self.asm.ldr(flags, CPU, EFLAGS_OFFSET);
        self.and_constant(flags, flags, !ARITH);
        self.asm.add_lsl(flags, flags, zero, ZF.trailing_zeros());
        self.asm.str(flags, CPU, EFLAGS_OFFSET);
        self.asm.strb(XZR, CPU, LAZY_OP_OFFSET);
        self.live = None;
    }

    /// bextr: ModRM.reg = r/m shifted right by start (vvvv bits 7:0) with only its low length
    /// (vvvv bits 15:8) bits kept. A start at or above the width gives zero and a length of 64 or
    /// more keeps everything; the host shifts modulo 64, so both are selected in after. Only ZF
    /// can be set.
    fn bextr(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) {
        let (start, length, cleared) = (ADDRESS, SCRATCH_A, SCRATCH_B);
        let mut value = self.bmi_source(insn, next_rip, insn_index, rip);
        // The shift below is 64 bits wide. Only a load has cleared the upper half: a register
        // read is raw, in x0 too, which is where one that is not pinned arrives.
        if insn.opsize != 8 && insn.md == MODRM_MOD_REGISTER {
            self.asm.uxtw(0, value);
            value = 0;
        }
        let control = pinned_host(insn.vex_v);
        self.asm.uxtb(start, control);
        self.asm.ubfx(
            length,
            control,
            BEXTR_LENGTH_SHIFT,
            BEXTR_FIELD_MASK.count_ones(),
            false,
        );
        self.asm.lsrv(0, value, start, true);
        self.asm.cmp_imm(start, 8 * insn.opsize as u32, false);
        self.asm.csel(0, XZR, 0, CS);
        self.asm.mov_imm(cleared, u64::MAX);
        self.asm.lslv(cleared, cleared, length, true);
        self.asm.cmp_imm(length, u64::BITS, false);
        self.asm.csel(cleared, XZR, cleared, CS);
        self.asm.bic(0, 0, cleared, true);
        self.store_gpr(insn.reg, 0);
        self.only_zero_flag(0, start, length);
    }

    /// `rol`/`ror` of a 32- or 64-bit operand by an immediate or CL. The rotation is inline; CF
    /// and OF are packed (CF in bit 0, OF in bit 1) for `helper_set_rotate_flags`, which merges
    /// them into the guest flags because rotates keep SF/ZF/PF/AF, so the host flags stop
    /// mirroring the guest's afterwards. As for shifts, a CL count that is zero after masking
    /// changes no flag and no value, but a 32-bit destination is still zero-extended. OF is
    /// computed for every count, as in `Cpu::shift_rotate`. Without `merge_flags`
    /// (`flags_dead_after`: a later instruction of the block overwrites every flag first) the
    /// helper is not called, and the guest's CF and OF keep their old values that nothing reads.
    /// Only a register destination may skip it: a store can end the block right after the
    /// rotate (a write to a page with code), where an interrupt frame or `--verify` reads the
    /// flags.
    #[allow(clippy::too_many_arguments)]
    fn rotate(
        &mut self,
        insn: &Insn,
        left: bool,
        dst: Dst,
        count: Option<u32>,
        size: u8,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
        merge_flags: bool,
    ) -> bool {
        let is64 = size == 8;
        let bits = 8 * size as u32;
        // A byte or word operand is copied into every byte or word of a W register: a 32-bit
        // rotation of that by any count up to 31 (the masked narrow count) leaves the narrow
        // rotation by count modulo the width in the low bits, which is all the store and the
        // flag bits read. So the rotation itself is always 32 or 64 bits wide.
        let rotation_bits = bits.max(u32::BITS);
        if !merge_flags && let Some(reg) = Self::shiftable_in_place(dst, size, count, true) {
            let operation = if left {
                InPlaceShift::RotateLeft
            } else {
                InPlaceShift::RotateRight
            };
            self.shift_without_flags(operation, reg, count, size);
            return false;
        }
        // The merge reads the record, and a memory operand can fault with it.
        self.flush_flags();
        self.load_dst(insn, dst, 0, size, next_rip, insn_index, rip);
        match size {
            1 => {
                self.asm.uxtb(0, 0);
                self.asm.add_lsl(0, 0, 0, u8::BITS);
                self.asm.add_lsl(0, 0, 0, u16::BITS);
            }
            2 => {
                self.asm.uxth(0, 0);
                self.asm.add_lsl(0, 0, 0, u16::BITS);
            }
            4 => self.asm.uxtw(0, 0),
            _ => {}
        }
        let skip = self.asm.label();
        let (result, flags, scratch) = (SCRATCH_A, 1, SCRATCH_C);
        match count {
            // A left rotation is a right rotation by the complement.
            // A 16-bit rotation by 8 either way swaps the two bytes (`htons`).
            Some(BYTE_SWAP_ROTATE_COUNT) if size == 2 => self.asm.rev16(result, 0),
            Some(count) => {
                let amount = if left { rotation_bits - count } else { count };
                self.asm.ror_imm(result, 0, amount, is64);
            }
            None => {
                self.load_gpr(flags, RCX_INDEX);
                assert!(
                    self.asm
                        .and_imm(flags, flags, rotation_bits as u64 - 1, true)
                );
                self.asm.mov(SAVED_EXTRA, flags);
                self.asm.cbz(SAVED_EXTRA, skip, true);
                if left {
                    self.asm.mov_imm(scratch, rotation_bits as u64);
                    self.asm.sub(scratch, scratch, flags, false);
                    self.asm.rorv(result, 0, scratch, is64);
                } else {
                    self.asm.rorv(result, 0, flags, is64);
                }
            }
        }
        if merge_flags {
            if left {
                // CF = the new low bit, OF = new msb ^ CF
                self.asm.ubfx(flags, result, 0, 1, is64);
                self.asm.ubfx(scratch, result, bits - 1, 1, is64);
            } else {
                // CF = the new msb, OF = new msb ^ the bit below it
                self.asm.ubfx(flags, result, bits - 1, 1, is64);
                self.asm.ubfx(scratch, result, bits - 2, 1, is64);
            }
            self.asm.eor(scratch, scratch, flags, false);
            self.asm.bfi(flags, scratch, CF_OF_OF_BIT, 1, false);
        }
        self.asm.mov(0, result);
        if count.is_none() {
            self.asm.bind(skip);
        }
        let stored = self.store_dst(dst, size, insn_index, rip);
        if merge_flags {
            let no_flags = self.asm.label();
            if count.is_none() {
                self.asm.cbz(SAVED_EXTRA, no_flags, true);
            }
            // x1 still holds the packed CF/OF.
            let helper = self.asm.label();
            self.merge_rotate_flags_inline(helper, no_flags);
            self.asm.bind(helper);
            self.asm.mov(0, CPU);
            self.call(self.addrs.rotate_flags);
            self.asm.bind(no_flags);
        }
        self.live = None;
        stored
    }

    /// What `helper_set_rotate_flags` does with the packed CF/OF in x1, inline for the records
    /// where it is a rewrite, then a branch to `done`; anything else branches to `helper`. A
    /// logic or `SzpCfOf` record has AF clear and SF, ZF and PF from its result, so the merged
    /// flags are an `SzpCfOf` record of the same result and size with the new CF and OF; an
    /// `Eflags` record gets the two bits replaced. The record is in `Cpu`: a rotate never runs
    /// with one pending (`keeps_pending_flags`). Clobbers x0 and x2.
    fn merge_rotate_flags_inline(&mut self, helper: Label, done: Label) {
        const _: () = assert!(LazyFlagsOp::Eflags as u8 == 0 && CF_OF_OF_BIT == 1);
        debug_assert!(self.pending_flags.is_none());
        let rewrite = self.asm.label();
        self.asm.ldrb(0, CPU, LAZY_OP_OFFSET);
        self.asm.cmp_imm(0, LazyFlagsOp::Logic as u32, false);
        self.asm.b_cond(EQ, rewrite);
        self.asm.cmp_imm(0, LazyFlagsOp::SzpCfOf as u32, false);
        self.asm.b_cond(EQ, rewrite);
        self.asm.cbnz(0, helper, false);
        self.asm.ldr(0, CPU, EFLAGS_OFFSET);
        self.asm.bfi(0, 1, CF.trailing_zeros(), 1, true);
        self.asm.ubfx(2, 1, CF_OF_OF_BIT, 1, false);
        self.asm.bfi(0, 2, OF.trailing_zeros(), 1, true);
        self.asm.str(0, CPU, EFLAGS_OFFSET);
        self.asm.b(done);
        self.asm.bind(rewrite);
        // The size byte above the op stays.
        self.asm.mov_imm(0, LazyFlagsOp::SzpCfOf as u64);
        self.asm.strb(0, CPU, LAZY_OP_OFFSET);
        self.asm.ubfx(2, 1, 0, 2, false);
        self.asm.str(2, CPU, LAZY_SRC_OFFSET);
        self.asm.b(done);
    }

    /// With no live host flags, sets them from the record the previous flag writer left in `Cpu`
    /// when it was a `sub` or `cmp`: `lazy_dst` is the result and `lazy_src` the subtrahend, so
    /// `(dst + src) << s` and `src << s`, with `s` aligning the operand width to 64 bits, compare
    /// exactly as the guest did. Any other record jumps to `generic`. A conditional branch that
    /// starts a block (the second of two on one compare) would otherwise call `helper_cond`.
    /// Clobbers x0..x3.
    fn rebuild_flags_from_sub(&mut self, generic: Label) {
        self.flush_flags();
        self.asm.ldrh(0, CPU, LAZY_OP_OFFSET);
        assert!(self.asm.and_imm(1, 0, 0xff, false));
        self.asm.cmp_imm(1, LazyFlagsOp::Sub as u32, false);
        self.asm.b_cond(NE, generic);
        self.asm.lsr_imm(0, 0, LAZY_SIZE_SHIFT);
        self.asm.mov_imm(1, 8);
        self.asm.sub(0, 1, 0, false);
        self.asm.lsl_imm(0, 0, 3);
        self.asm.ldr(2, CPU, LAZY_DST_OFFSET);
        self.asm.ldr(3, CPU, LAZY_SRC_OFFSET);
        self.asm.add(2, 2, 3, true);
        self.asm.lslv(2, 2, 0, true);
        self.asm.lslv(3, 3, 0, true);
        self.asm.cmp(2, 3, true);
    }

    /// Branch condition for x86 condition code `cc` from the host flags: the live ones when
    /// they can express it, otherwise `helper_cond` over the lazy flags and a compare of its
    /// result. Either way the host flags afterwards are not the guest's any more only in the
    /// second case, which is why that one clears `live`. Clobbers x0..x1 and the other
    /// caller-saved registers in the helper case.
    fn host_condition(&mut self, cc: u8) -> CondMap {
        if let Some(map) = self.live.and_then(|live| cond_map(live.kind, cc)) {
            return map;
        }
        let merged = self.asm.label();
        if let Some(CondMap::Cond(condition)) = cond_map(FlagKind::Sub, cc) {
            let generic = self.asm.label();
            self.rebuild_flags_from_sub(generic);
            self.asm.cset(0, condition);
            self.asm.b(merged);
            self.asm.bind(generic);
        }
        self.asm.mov(0, CPU);
        self.asm.mov_imm(1, cc as u64);
        self.call(self.addrs.cond);
        self.asm.bind(merged);
        self.asm.cmp_imm(0, 0, true);
        self.live = None;
        CondMap::Cond(NE)
    }

    /// Conditional branch. As the block's last instruction both outcomes exit with `retired`
    /// instructions done; before it (blocks run on past conditional branches,
    /// `blocks::decode_block`) the taken side is a side exit emitted out of line by `emit_slows`
    /// and the not-taken side falls through into the rest of the block, host flags untouched.
    fn jcc(&mut self, condition: u8, target: u64, next_rip: u64, retired: u32, last: bool) {
        let chaining = self.addrs.chain != 0;
        if chaining && last {
            // Both outcomes retire the same instructions, so pay once, ahead of the branch.
            self.pay_icount(retired);
        }
        let taken = self.asm.label();
        match self.live.and_then(|live| cond_map(live.kind, condition)) {
            Some(CondMap::Cond(cond)) => self.asm.b_cond(cond, taken),
            Some(CondMap::EqualOrUnordered) => {
                self.asm.b_cond(EQ, taken);
                self.asm.b_cond(VS, taken);
            }
            Some(CondMap::NotEqual) => {
                let not_taken = self.asm.label();
                self.asm.b_cond(EQ, not_taken);
                self.asm.b_cond(VC, taken);
                self.asm.bind(not_taken);
            }
            Some(CondMap::Always) => self.asm.b(taken),
            Some(CondMap::Never) => {}
            None => {
                self.count_transition(Transition::LazyCondition);
                let resume = self.asm.label();
                if let Some(CondMap::Cond(host_condition)) = cond_map(FlagKind::Sub, condition) {
                    let generic = self.asm.label();
                    self.rebuild_flags_from_sub(generic);
                    self.asm.b_cond(host_condition, taken);
                    self.asm.b(resume);
                    self.asm.bind(generic);
                }
                // helper_cond(cpu, cc) -> 0 or 1, from the lazy flags in `Cpu`
                self.asm.mov(0, CPU);
                self.asm.mov_imm(1, condition as u64);
                self.call(self.addrs.cond);
                self.asm.cbnz(0, taken, true);
                self.asm.bind(resume);
                // The rebuild and the helper call clobbered NZCV, which `live` may still describe
                // (a live kind this condition has no mapping for): a later jcc of this block,
                // past the branch, must not test them.
                self.live = None;
            }
        }
        self.branch_exits(taken, target, next_rip, retired, last);
    }

    /// `jrcxz`/`jecxz`: a jcc whose condition is the count register being zero, which `cbz` on
    /// the pinned rcx tests without touching NZCV, so `live` still holds for what follows.
    fn jrcxz(&mut self, insn: &Insn, target: u64, next_rip: u64, retired: u32, last: bool) {
        if self.addrs.chain != 0 && last {
            self.pay_icount(retired);
        }
        let taken = self.asm.label();
        let rcx = pinned_host(RCX_INDEX);
        self.asm.cbz(rcx, taken, !insn.addr32);
        self.branch_exits(taken, target, next_rip, retired, last);
    }

    /// The two ways out of a conditional branch whose taken side jumps to `taken`: a side exit
    /// when the block goes on past it, else exits to both successors (icount already paid when
    /// chaining, see `jcc`).
    fn branch_exits(&mut self, taken: Label, target: u64, next_rip: u64, retired: u32, last: bool) {
        let index = retired as usize - 1;
        if let Some(target_index) = self.plan.targets[index] {
            self.internal_branch(taken, index, target_index);
            return;
        }
        if !last {
            let loop_state = self
                .is_vector_loop_branch(target)
                .then(|| self.join_state());
            self.side_exits.push(SideExit {
                label: taken,
                target,
                next_rip,
                retired,
                prepaid: self.prepaid_insns,
                flags: self.pending_flags,
                lanes: self.vector_cache.lanes,
                loop_state,
            });
            return;
        }
        let flags = self.pending_flags;
        if self.addrs.chain != 0 {
            self.count_exit(ExitSource::FallThrough, next_rip, next_rip);
            self.fixed_exit(next_rip);
            self.asm.bind(taken);
            #[cfg(jit_profile)]
            self.profile_begin(None, "taken exit");
            self.pending_flags = flags;
            self.count_exit(ExitSource::Branch, next_rip, target);
            self.fixed_exit(target);
        } else {
            self.chain_to(next_rip, retired);
            self.asm.bind(taken);
            self.pending_flags = flags;
            self.chain_to(target, retired);
        }
    }

    /// A branch from instruction `index` to instruction `target` of the same region, which jumps
    /// to `label`: `emit_slows` binds it to code that stores the deferred flag record and makes
    /// the accounting what the target's join expects (`enter_join`), then jumps there.
    fn internal_branch(&mut self, label: Label, index: usize, target: usize) {
        let state = self.join_state();
        self.internal_branches.push(InternalBranch {
            label,
            index: index + self.first_join,
            target: target + self.first_join,
            prepaid_insns: self.prepaid_insns,
            state,
        });
    }

    /// What a join keeps when every way in agrees on it (`enter_join`).
    fn join_state(&mut self) -> JoinState {
        self.sync_translations();
        JoinState {
            translations: self.translations,
            checked_bases: self.checked_bases,
            live: self.live,
            pending_flags: self.pending_flags,
            sse_gated: self.sse_gated,
            mmx_gated: self.mmx_gated,
            evex_gated: self.evex_gated,
            vex_gated: self.vex_gated,
            float_armed: self.float_armed,
            vector_cache: self.vector_cache,
        }
    }

    /// Starts instruction `index`, a join of the region (`RegionPlan::joins`). It keeps what every
    /// way in agrees on (`JoinState`): live host flags of one kind, one deferred flag record (a
    /// formula over registers that hold, on each way in, the values it was made from) and the
    /// gates checked, and the vector cache's common slots. Otherwise the record is stored on each
    /// way in and the flags are not live. Keeping live flags matters: the fall-through had them
    /// before regions, and dropping them sent the next flag reader to the condition stub. The
    /// branch stubs leave NZCV alone, and so do `flush_flags` and `prepay`.
    ///
    /// `icount` accounting in a region counts list positions, which is what every exit and
    /// prepayment already does with the instruction index. A branch that jumps over `s`
    /// instructions takes them back off `icount` (`emit_slows`), so the count stays right on
    /// every path, and is short of them only until the next payment (`Cpu::now_ns` allows for
    /// that). The join's `prepaid_insns` is the largest any way in brings; the fall-through pays
    /// up to it here, a branch in its stub.
    fn enter_join(&mut self, index: usize) {
        let falls_into = self.plan.falls_into[index];
        let mut prepaid = if falls_into { self.prepaid_insns } else { 0 };
        let mut state = falls_into.then(|| self.join_state());
        for branch in self
            .internal_branches
            .iter()
            .filter(|b| b.target == index + self.first_join)
        {
            prepaid = prepaid.max(branch.prepaid_insns);
            state = Some(state.map_or(branch.state, |state| state.meet(branch.state)));
        }
        let state = state.unwrap_or_default();
        // Flags that are overwritten next need no record on any way in.
        let stores_no_record =
            state.pending_flags.is_some() || flags_dead_before(&self.insns[index..]);
        if falls_into {
            if !stores_no_record {
                self.flush_flags();
            }
            if prepaid > self.prepaid_insns {
                self.prepay(prepaid as usize);
            }
            let lanes = self.vector_cache.lanes;
            let lanes = lanes.left_behind(&state.vector_cache.lanes);
            self.write_back_lanes(&lanes);
        }
        // Not `sync_translations`: with no fall-through, the code just above is not on any way in.
        let written = core::mem::take(&mut self.asm.written);
        let calls = core::mem::replace(&mut self.translations_calls, self.asm.calls);
        self.translations = state.translations;
        self.checked_bases = state.checked_bases;
        if falls_into {
            self.sync_checked_bases(written, calls != self.asm.calls, &[]);
            for (held, host) in self.translations.iter_mut().zip(TRANSLATION_HOSTS) {
                if calls != self.asm.calls || written >> host & 1 != 0 {
                    *held = None;
                }
            }
        }
        let label = self.asm.label();
        self.asm.bind(label);
        self.joins[index + self.first_join] =
            Some((label, prepaid, stores_no_record, state.vector_cache.lanes));
        self.prepaid_insns = prepaid;
        self.pending_flags = state.pending_flags;
        self.live = state.live;
        self.take_checked_state(&state);
    }

    /// Goes on from what `state` says about vector registers and the checks they need.
    fn take_checked_state(&mut self, state: &JoinState) {
        self.sse_gated = state.sse_gated;
        self.mmx_gated = state.mmx_gated;
        self.evex_gated = state.evex_gated;
        self.vex_gated = state.vex_gated;
        self.float_armed = state.float_armed;
        self.vector_cache = state.vector_cache;
    }

    /// Emits instruction `index` inline and returns true, or emits nothing and returns false if
    /// it has no inline lowering (or an unsupported form), in which case the caller uses
    /// `helper`. 8- and 16-bit forms need partial-register merging (`write_reg`) and are lowered
    /// only where an arm says so; the rest go to the interpreter.
    fn try_inline(&mut self, index: usize, rip: u64, next_rip: u64) -> bool {
        // Outside 64-bit mode only the forms checked for it (docs/plans/42-legacy-jit.md).
        if !inlinable_in_mode(&self.insns[index]) {
            return false;
        }
        let insn: Insn = self.insns[index];
        // The 4-byte entries of a 32-bit shadow stack are the interpreter's.
        if self.legacy32 && self.shadow_stack && is_near_call_or_return(&insn) {
            return false;
        }
        self.skip_flag_record = !self.flag_record_needed[index];
        let insn_index = index as u32;
        let retired = insn_index + 1;
        let operand_size = insn.opsize;
        let is_memory = insn.md != MODRM_MOD_REGISTER;
        // A 67 prefix only changes how a memory operand's address is formed, so a register form
        // with one (compilers pad with it) is the same instruction.
        let register_form = insn.has_modrm && !is_memory;
        let addressing_ok = plain_address_size(&insn) || register_form;
        // No LOCK, 66 or effective 67 prefix and a 32- or 64-bit operand size.
        let wide_operand =
            addressing_ok && !insn.lock && !insn.p66 && (operand_size == 4 || operand_size == 8);
        let memory_ok = Self::memory_inlinable(&insn);
        // No LOCK prefix, nor a 67 one on a memory operand, so memory operands can use the
        // inline access path.
        let plain = addressing_ok && !insn.lock;
        // A 66 prefix alone: a 16-bit operation (REX.W would have made it 64-bit).
        let word_operand = plain && insn.p66 && operand_size == 2;
        let mut is_store = false;
        let first_slow = self.slow_paths.len();
        let first_unmerged = self.unmerged_accesses.len();
        match insn.op {
            // add/or/adc/sbb/and/sub/xor/cmp and test (`Lowering::Alu`), 8- and
            // 16-bit mul and imul (`Lowering::NarrowMultiply`)
            _ if Lowering::of(&insn).is_some() => {
                let Some(stored) = lower::emit(self, &insn, next_rip, insn_index, rip) else {
                    return false;
                };
                is_store = stored;
            }
            // shld/shrd r/m, r, imm8 or cl at 32 and 64 bits
            0x1a4 | 0x1ac | 0x1a5 | 0x1ad if wide_operand && plain => {
                let count = if insn.op & 1 == 0 {
                    Some(insn.imm as u32 & (8 * operand_size as u32 - 1))
                } else {
                    None
                };
                if count == Some(0) {
                    return false;
                }
                is_store = self.double_shift(
                    &insn,
                    matches!(insn.op, 0x1a4 | 0x1a5),
                    Self::rm_dst(&insn, operand_size),
                    count,
                    next_rip,
                    insn_index,
                    rip,
                );
            }
            // rep movs and rep stos, forward and within a page
            0xa4 | 0xa5 | 0xaa | 0xab if inline_rep_string(&insn) => {
                self.rep_string(&insn, insn_index, rip);
                is_store = true;
            }
            // repe/repne cmps and scas in 32-bit code, when they end within a page
            0xa6 | 0xa7 | 0xae | 0xaf if inline_rep_compare(&insn) => {
                self.rep_compare(&insn, insn_index, rip);
            }
            // Memory read-modify-writes with LOCK (add/or/and/sub/xor, inc/dec, xadd, cmpxchg),
            // xchg with memory (always locked), and cmpxchg/xadd with memory without one, at
            // every operand size
            _ if is_memory
                && plain_address_size(&insn)
                && Self::memory_rmw_op(&insn).is_some_and(|op| {
                    insn.lock || matches!(op, RmwOp::Xadd | RmwOp::Xchg | RmwOp::Cmpxchg)
                }) =>
            {
                let op = Self::memory_rmw_op(&insn).unwrap();
                is_store = self.memory_rmw(&insn, op, next_rip, insn_index, rip);
            }
            // mov r/m, sreg: the selector, into a register at the operand size (zero-extended at
            // 32 and 64 bits, merged at 16) or 2 bytes of memory
            0x8c if insn.reg & 7 <= SEG_GS as u8 && plain => {
                let selector = SEG_SELECTOR_OFFSET + SEG_STRIDE * (insn.reg & 7) as u32;
                self.asm.ldrh(VALUE, CPU, selector);
                if is_memory {
                    self.store_operand(&insn, next_rip, VALUE, 2, insn_index, rip);
                    is_store = true;
                } else {
                    self.write_reg(insn.rm, false, operand_size.max(2), VALUE);
                }
            }
            // cld / std: only DF changes; the string instructions read it from `Cpu::eflags`
            0xfc | 0xfd if !insn.lock => {
                self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
                if insn.op == 0xfc {
                    self.and_constant(SCRATCH_A, SCRATCH_A, !DF);
                } else {
                    self.asm.mov_imm(SCRATCH_B, DF);
                    self.asm.orr(SCRATCH_A, SCRATCH_A, SCRATCH_B, true);
                }
                self.asm.str(SCRATCH_A, CPU, EFLAGS_OFFSET);
            }
            // pause (f3 90)
            0x90 if insn.rep == PREFIX_F3 && insn.rex & REX_B == 0 && !insn.p66 => {
                self.pause(insn_index, next_rip, rip);
            }
            // rdtsc, and rdtscp, which also reads IA32_TSC_AUX into ecx
            0x131 => self.rdtsc(index, false, insn_index, rip),
            0x101 if insn.modrm == MODRM_RDTSCP && !insn.lock => {
                self.rdtsc(index, true, insn_index, rip)
            }
            // rdpkru: eax = PKRU, edx = 0. Without CR4.PKE (#UD) or with ecx not zero (#GP) the
            // interpreter runs it.
            0x101 if insn.modrm == MODRM_RDPKRU && !insn.lock => {
                let (slow, resume) = self.exec_fallback(insn_index, rip);
                self.asm.ldr(SCRATCH_A, CPU, CR4_OFFSET);
                self.and_constant(SCRATCH_A, SCRATCH_A, CR4_PKE);
                self.asm.cbz(SCRATCH_A, slow, true);
                self.load_gpr(SCRATCH_A, RCX_INDEX);
                self.asm.uxtw(SCRATCH_A, SCRATCH_A);
                self.asm.cbnz(SCRATCH_A, slow, true);
                self.load_cpu_field(VALUE, PKRU_OFFSET, 4);
                self.store_gpr(RAX, VALUE);
                self.store_gpr(RDX, XZR);
                self.asm.bind(resume);
            }
            // pushf (64-bit operand, or 32-bit in 32-bit code)
            0x9c if !insn.p66 => {
                is_store = self.pushf(insn_index, rip);
            }
            0xfb if !insn.lock => self.sti(insn_index, next_rip, rip),
            0x122 if insn.mode == CodeMode::Long64 && !insn.lock && insn.reg == CR8 => {
                self.write_task_priority(&insn, insn_index, rip)
            }
            // mov r64, cr0/cr2/cr3/cr4/cr8
            0x120
                if insn.mode == CodeMode::Long64
                    && !insn.lock
                    && (insn.reg == CR8 || PLAIN_CONTROL_REGISTERS.contains(&insn.reg)) =>
            {
                self.read_control_register(&insn, insn_index, rip)
            }
            // popf; it ends the block (`ends_block`), which `compile` does with an exit to the run
            // loop, where an interrupt that IF lets in is taken
            0x9d if !insn.p66 && !insn.lock => self.popf(insn_index, rip),
            // vzeroupper / vzeroall: bits 511:128 (vzeroall: all) of zmm0-15 cleared
            // Elsewhere only registers 0-7 are cleared, which the interpreter does.
            VZERO
                if insn.vex
                    && insn.rep == 0
                    && !insn.p66
                    && insn.vex_v == 0
                    && insn.mode == CodeMode::Long64 =>
            {
                let (_, resume) = self.evex_entry(VectorGate::Avx, insn_index, rip);
                const VECTOR_REGISTERS: u8 = 16;
                for register in 0..VECTOR_REGISTERS {
                    self.zero_vector_lanes(register, if insn.vex_l { 0 } else { 1 });
                }
                self.asm.bind(resume);
                self.live = None;
            }
            // kortest and ktest k, k
            KORTEST | KTEST if insn.vex && insn.rep == 0 && !insn.vex_l && !is_memory => {
                self.opmask_test(&insn, insn.op == KORTEST, insn_index, rip);
            }
            // cmpxchg16b m128 (REX.W 0f c7 /1), with or without LOCK
            0x1c7 if is_memory && insn.reg & 7 == 1 && operand_size == 8 && !insn.addr32 => {
                is_store = self.cmpxchg16b(&insn, next_rip, insn_index, rip);
            }
            // cmpxchg8b m64 (0f c7 /1), with or without LOCK
            0x1c7
                if is_memory
                    && insn.reg & 7 == 1
                    && operand_size != 8
                    && insn.rep == 0
                    && plain_address_size(&insn) =>
            {
                self.cmpxchg8b(&insn, next_rip, insn_index, rip);
                is_store = true;
            }
            // group 3 /6 div and /7 idiv r/m at 32 and 64 bits
            0xf7 if wide_operand && plain && matches!(insn.reg & 7, GROUP3_DIV | GROUP3_IDIV) => {
                self.divide(
                    &insn,
                    insn.reg & 7 == GROUP3_IDIV,
                    next_rip,
                    insn_index,
                    rip,
                );
            }
            // group 3 /6 div and /7 idiv r/m8, and r/m16 (66, no REX.W)
            0xf6 | 0xf7
                if plain
                    && (insn.op == 0xf6 || operand_size == 2)
                    && matches!(insn.reg & 7, GROUP3_DIV | GROUP3_IDIV) =>
            {
                let size = if insn.op == 0xf6 { 1 } else { 2 };
                self.divide_narrow(
                    &insn,
                    size,
                    insn.reg & 7 == GROUP3_IDIV,
                    next_rip,
                    insn_index,
                    rip,
                );
            }
            // bt/bts/btr/btc r/m, r and r/m, imm8 at 16, 32 and 64 bits
            0x1a3 | 0x1ab | 0x1b3 | 0x1bb if wide_operand && plain || word_operand => {
                let operation = BIT_TEST_REGISTER_OFFSET
                    .iter()
                    .position(|&op| op == insn.op)
                    .unwrap() as u8;
                is_store = self.bit_test(&insn, operation, None, next_rip, insn_index, rip);
            }
            BIT_TEST_IMMEDIATE
                if (wide_operand && plain || word_operand)
                    && insn.reg & 7 >= GROUP8_FIRST_BIT_OP =>
            {
                let operation = (insn.reg & 7) - GROUP8_FIRST_BIT_OP;
                let offset = insn.imm as u32 & (8 * operand_size as u32 - 1);
                is_store = self.bit_test(&insn, operation, Some(offset), next_rip, insn_index, rip);
            }
            // leave: rsp = rbp, then pop rbp. The load comes first, so a faulting one changes
            // neither register.
            0xc9 if !insn.p66 => {
                let slot = self.stack_slot();
                self.load_gpr(ADDRESS, RBP);
                self.wrap_to_32_bits(ADDRESS);
                self.stack_load_slot(VALUE, insn_index, rip);
                self.asm.add_imm(ADDRESS, ADDRESS, slot, true);
                self.wrap_to_32_bits(ADDRESS);
                self.store_gpr(RSP, ADDRESS);
                self.store_gpr(RBP, VALUE);
            }
            // bswap r32 / r64 (the 16-bit form is undefined and stays in the interpreter)
            0x1c8..=0x1cf if wide_operand => {
                let reg = opcode_register(&insn);
                let source = pinned_host(reg);
                self.define_gpr(reg, |asm, rd| asm.rev(rd, source, operand_size == 8));
            }
            // xchg r8, r8 (86 register form), high bytes included
            0x86 if !is_memory && !insn.lock => {
                let (first, first_high) = Self::named_register(&insn, insn.reg, 1);
                let (second, second_high) = Self::named_register(&insn, insn.rm, 1);
                self.read_reg(0, first, first_high);
                let incoming = self.reg_source(second, second_high, 1);
                self.write_reg(first, first_high, 1, incoming);
                self.write_reg(second, second_high, 1, 0);
            }
            // xchg r, r (87 register form) and xchg rax, r (91..97, or 90 with REX.B) at 32 and
            // 64 bits. The memory form is a locked access and stays in the interpreter.
            0x87 | 0x90..=0x97
                if wide_operand
                    && (insn.op != 0x87 || !is_memory)
                    && (insn.op != 0x90 || insn.rex & REX_B != 0 && insn.rep == 0) =>
            {
                let (first, second) = if insn.op == 0x87 {
                    (insn.reg, insn.rm)
                } else {
                    (RAX, opcode_register(&insn))
                };
                let outgoing = pinned_host(first);
                let incoming = pinned_host(second);
                if operand_size == 4 {
                    self.asm.uxtw(0, outgoing);
                    self.define_gpr(first, |asm, rd| asm.uxtw(rd, incoming));
                    self.store_gpr(second, 0);
                } else if first != second {
                    self.asm.mov(0, outgoing);
                    self.store_gpr(first, incoming);
                    self.store_gpr(second, 0);
                }
            }
            // group 3 /4 mul and /5 imul r/m, one operand, at 32 and 64 bits
            0xf7 if wide_operand && plain && matches!(insn.reg & 7, 4 | 5) => {
                self.mul_wide(&insn, insn.reg & 7 == 5, next_rip, insn_index, rip);
            }
            0xf6 | 0xf7 if plain && matches!(insn.reg & 7, 0 | 2 | 3) => {
                let size = if insn.op == 0xf6 { 1 } else { operand_size };
                let dst = Self::rm_dst(&insn, size);
                is_store = match insn.reg & 7 {
                    0 => {
                        let immediate = Self::immediate_for(size, insn.imm);
                        self.alu(
                            &insn,
                            ALU_TEST,
                            dst,
                            Src::Imm(immediate),
                            size,
                            next_rip,
                            insn_index,
                            rip,
                        )
                    }
                    2 => self.not(&insn, dst, size, next_rip, insn_index, rip),
                    _ => self.neg(&insn, dst, size, next_rip, insn_index, rip),
                };
            }
            // group 4/5 /0 inc, /1 dec
            0xfe | 0xff if plain && insn.reg & 7 <= 1 => {
                let size = if insn.op == 0xfe { 1 } else { operand_size };
                is_store = self.inc_dec(
                    &insn,
                    insn.reg & 7 == 1,
                    Self::rm_dst(&insn, size),
                    size,
                    next_rip,
                    insn_index,
                    rip,
                );
            }
            // rol/ror r/m8 and r/m16 by imm8 | 1 | cl (a zero immediate count, after the 5-bit
            // mask x86 applies at every narrow width, goes to the interpreter)
            0xc0 | 0xc1 | 0xd0 | 0xd1 | 0xd2 | 0xd3
                if plain && insn.reg & 7 <= 1 && (insn.op & 1 == 0 || word_operand) =>
            {
                let size = if insn.op & 1 == 0 { 1 } else { 2 };
                let count = match insn.op {
                    0xc0 | 0xc1 => Some(insn.imm as u32 & NARROW_ROTATE_COUNT_MASK),
                    0xd0 | 0xd1 => Some(1),
                    _ => None,
                };
                if count == Some(0) {
                    return false;
                }
                is_store = self.rotate(
                    &insn,
                    insn.reg & 7 == 0,
                    Self::rm_dst(&insn, size),
                    count,
                    size,
                    next_rip,
                    insn_index,
                    rip,
                    insn.md != 3 || !flags_dead_after(self.insns, insn_index as usize),
                );
            }
            // rol/ror r/m, imm8 | 1 | cl at 32 and 64 bits (a zero immediate count goes to the
            // interpreter)
            0xc1 | 0xd1 | 0xd3 if wide_operand && insn.reg & 7 <= 1 => {
                let count = match insn.op {
                    0xc1 => Some(insn.imm as u32 & (8 * operand_size as u32 - 1)),
                    0xd1 => Some(1),
                    _ => None,
                };
                if count == Some(0) {
                    return false;
                }
                is_store = self.rotate(
                    &insn,
                    insn.reg & 7 == 0,
                    Self::rm_dst(&insn, operand_size),
                    count,
                    operand_size,
                    next_rip,
                    insn_index,
                    rip,
                    insn.md != 3 || !flags_dead_after(self.insns, insn_index as usize),
                );
            }
            // shl/shr/sar r/m8 and r/m16 by imm8 | 1 | cl. An immediate count of zero or at least
            // the width goes to the interpreter: it is rare, and CF there is not a fixed bit.
            0xc0 | 0xc1 | 0xd0 | 0xd1 | 0xd2 | 0xd3
                if plain
                    && matches!(insn.reg & 7, SHIFT_SHL..=SHIFT_SAR)
                    && (insn.op & 1 == 0 || (insn.p66 && operand_size == 2)) =>
            {
                let size = if insn.op & 1 == 0 { 1 } else { 2 };
                let count = match insn.op {
                    0xc0 | 0xc1 => Some(insn.imm as u32 & NARROW_SHIFT_COUNT_MASK),
                    0xd0 | 0xd1 => Some(1),
                    _ => None,
                };
                if count.is_some_and(|count| count == 0 || count >= 8 * size as u32) {
                    return false;
                }
                let kind = match insn.reg & 7 {
                    SHIFT_SHL | SHIFT_SAL_ALIAS => ShiftKind::Shl,
                    SHIFT_SHR => ShiftKind::Shr,
                    _ => ShiftKind::Sar,
                };
                is_store = self.shift(
                    &insn,
                    kind,
                    Self::rm_dst(&insn, size),
                    count,
                    size,
                    next_rip,
                    insn_index,
                    rip,
                );
            }
            // shl/shr/sar r/m, imm8 | 1 | cl at 32 and 64 bits (/6 is the alias of /4). Rotates
            // and a zero immediate count go to the interpreter.
            0xc1 | 0xd1 | 0xd3 if wide_operand && matches!(insn.reg & 7, SHIFT_SHL..=SHIFT_SAR) => {
                let kind = match insn.reg & 7 {
                    SHIFT_SHL | SHIFT_SAL_ALIAS => ShiftKind::Shl,
                    SHIFT_SHR => ShiftKind::Shr,
                    _ => ShiftKind::Sar,
                };
                let count = match insn.op {
                    0xc1 => Some(insn.imm as u32 & (8 * operand_size as u32 - 1)),
                    0xd1 => Some(1),
                    _ => None,
                };
                if count == Some(0) {
                    return false;
                }
                is_store = self.shift(
                    &insn,
                    kind,
                    Self::rm_dst(&insn, operand_size),
                    count,
                    operand_size,
                    next_rip,
                    insn_index,
                    rip,
                );
            }
            // mov r/m8,r8 (88), r/m,r (89), r8,r/m8 (8a), r,r/m (8b)
            0x88..=0x8b if plain => {
                let size = if insn.op & 1 == 0 { 1 } else { operand_size };
                let named = Self::named_register(&insn, insn.reg, size);
                let store = insn.op < 0x8a;
                if !is_memory {
                    let other = Self::named_register(&insn, insn.rm, size);
                    let (dst, src) = if store {
                        (other, named)
                    } else {
                        (named, other)
                    };
                    self.move_register(dst, src, size);
                } else if store {
                    let value = self.reg_source(named.0, named.1, VALUE);
                    self.store_operand(&insn, next_rip, value, size, insn_index, rip);
                    is_store = true;
                } else {
                    self.load_to_gpr(
                        &insn,
                        next_rip,
                        named.0,
                        named.1,
                        size,
                        size,
                        Extension::Zero,
                        insn_index,
                        rip,
                    );
                }
            }
            // group 11 /0: mov r/m8, imm8 (c6) and mov r/m, imm (c7)
            0xc6 | 0xc7 if plain && insn.reg & 7 == 0 => {
                let size = if insn.op == 0xc6 { 1 } else { operand_size };
                let immediate = Self::immediate_for(size, insn.imm);
                match Self::rm_dst(&insn, size) {
                    Dst::Mem => {
                        let value = self.immediate_source(immediate, VALUE);
                        self.store_operand(&insn, next_rip, value, size, insn_index, rip);
                        is_store = true;
                    }
                    Dst::Reg(reg, high) => self.move_immediate(reg, high, size, immediate),
                }
            }
            // mov r8, imm8 and mov r, imm32/imm64
            0xb0..=0xbf if plain => {
                let size = if insn.op < 0xb8 { 1 } else { operand_size };
                let (reg, high) = Self::named_register(&insn, opcode_register(&insn), size);
                self.move_immediate(reg, high, size, Self::immediate_for(size, insn.imm));
            }
            // setcc r/m8
            0x190..=0x19f if plain => {
                match self.host_condition((insn.op & 15) as u8) {
                    CondMap::Cond(condition) => self.asm.cset(VALUE, condition),
                    CondMap::EqualOrUnordered => {
                        self.asm.cset(VALUE, EQ);
                        self.asm.cset(0, VS);
                        self.asm.orr(VALUE, VALUE, 0, false);
                    }
                    CondMap::NotEqual => {
                        self.asm.cset(VALUE, NE);
                        self.asm.csel(VALUE, VALUE, XZR, VC);
                    }
                    CondMap::Always => self.asm.mov_imm(VALUE, 1),
                    CondMap::Never => self.asm.mov_imm(VALUE, 0),
                }
                match Self::rm_dst(&insn, 1) {
                    Dst::Reg(reg, high) => self.write_reg(reg, high, 1, VALUE),
                    Dst::Mem => {
                        self.store_operand(&insn, next_rip, VALUE, 1, insn_index, rip);
                        is_store = true;
                    }
                }
            }
            // cmovcc r, r/m at 16, 32 and 64 bits. The source is always read (it can fault), a
            // 32-bit destination is zero-extended whether or not it moves, and a 16-bit one
            // keeps bits 63:16 either way (`write_reg` merges the low word of the pick).
            0x140..=0x14f if wide_operand || word_operand => {
                let condition = self.host_condition((insn.op & 15) as u8);
                let moved = match Self::rm_src(&insn, operand_size) {
                    Src::Reg(reg, _) => pinned_host(reg),
                    _ => {
                        self.load_operand(&insn, next_rip, VALUE, operand_size, insn_index, rip);
                        VALUE
                    }
                };
                let kept = pinned_host(insn.reg);
                let is64 = operand_size != 4;
                let select = |asm: &mut Asm, rd: u32| {
                    let picked = match condition {
                        CondMap::Cond(condition) => {
                            asm.csel_sized(rd, moved, kept, condition, is64);
                            return;
                        }
                        // `rd` may be either operand: the first pick goes elsewhere.
                        CondMap::EqualOrUnordered => {
                            asm.csel_sized(SCRATCH_A, moved, kept, EQ, is64);
                            asm.csel_sized(rd, moved, SCRATCH_A, VS, is64);
                            return;
                        }
                        CondMap::NotEqual => {
                            asm.csel_sized(SCRATCH_A, moved, kept, NE, is64);
                            asm.csel_sized(rd, SCRATCH_A, kept, VC, is64);
                            return;
                        }
                        CondMap::Always => moved,
                        CondMap::Never => kept,
                    };
                    if is64 {
                        asm.mov(rd, picked);
                    } else {
                        asm.uxtw(rd, picked);
                    }
                };
                if operand_size == 2 {
                    select(&mut self.asm, VALUE);
                    self.write_reg(insn.reg, false, 2, VALUE);
                } else {
                    self.define_gpr(insn.reg, select);
                }
            }
            // imul r, r/m and imul r, r/m, imm at 32 and 64 bits
            0x1af | 0x69 | 0x6b if wide_operand => {
                self.imul(&insn, operand_size, next_rip, insn_index, rip);
            }
            // group 5 /2 call near, /4 jmp near (r/m64), /6 push r/m64; r/m32 in 32-bit code
            0xff if plain && !insn.p66 && matches!(insn.reg & 7, 2 | 4 | 6) => {
                let slot = self.stack_slot();
                match Self::rm_src(&insn, slot as u8) {
                    Src::Reg(reg, _) => {
                        self.load_gpr(VALUE, reg);
                        self.wrap_to_32_bits(VALUE);
                    }
                    _ => {
                        self.load_operand(&insn, next_rip, VALUE, slot as u8, insn_index, rip);
                    }
                }
                match insn.reg & 7 {
                    2 => {
                        // The target is read before the push, so `call [rsp + n]` sees the old
                        // rsp. It waits in `SAVED_EXTRA`, which nothing below touches.
                        self.asm.mov(SAVED_EXTRA, VALUE);
                        if insn.is_call_through_memory() {
                            self.push_past_operand(next_rip, insn_index, rip);
                        } else {
                            self.return_slot_address();
                            self.rip_to(VALUE, next_rip);
                            self.stack_store_slot(insn_index, rip);
                            self.shadow_stack_push(next_rip, insn_index, rip);
                        }
                        self.store_gpr(RSP, ADDRESS);
                        self.push_return(next_rip);
                        self.asm.mov(1, SAVED_EXTRA);
                        self.count_transition(Transition::Indirect);
                        self.chain_exit(retired);
                        self.inlined += 1;
                        return true;
                    }
                    4 => {
                        self.asm.mov(1, VALUE);
                        self.count_transition(Transition::Indirect);
                        self.chain_exit(retired);
                        self.inlined += 1;
                        return true;
                    }
                    _ => {
                        self.load_gpr(ADDRESS, RSP);
                        self.asm.sub_imm(ADDRESS, ADDRESS, slot, true);
                        self.wrap_to_32_bits(ADDRESS);
                        self.stack_store_slot(insn_index, rip);
                        self.store_gpr(RSP, ADDRESS);
                        is_store = true;
                    }
                }
            }
            // lfence, mfence, sfence: one CPU, so ordering is free. With threads, mfence is the
            // store-to-load barrier that `ldapr` loads (unlike `ldar`) do not give after an `stlr`.
            0x1ae
                if insn.md == MODRM_MOD_REGISTER
                    && insn.rep == 0
                    && matches!(insn.reg & 7, 5..=7) =>
            {
                if insn.reg & 7 == 6 && self.ordered_memory {
                    self.asm.dmb_ish();
                }
            }
            // cdqe / cwde
            0x98 if wide_operand => {
                let source = pinned_host(RAX);
                self.define_gpr(RAX, |asm, rd| {
                    if operand_size == 8 {
                        asm.sxtw(rd, source);
                    } else {
                        asm.sxth(rd, source, false);
                    }
                });
            }
            // cqo / cdq: rdx (edx, zero-extended) gets the sign of rax (eax)
            0x99 if wide_operand => {
                let source = pinned_host(RAX);
                let sign_bit = 8 * operand_size as u32 - 1;
                self.define_gpr(RDX, |asm, rd| {
                    asm.asr_imm_sized(rd, source, sign_bit, operand_size == 8)
                });
            }
            // movs, cmps, stos, lods and scas without a rep prefix in 32-bit code, and in 64-bit
            // code without FS or GS
            0xa4..=0xa7 | 0xaa..=0xaf
                if (self.legacy32 && insn.rep == 0 && !insn.lock && insn.addr32)
                    || inline_long_string(&insn) =>
            {
                is_store = self.legacy_string(&insn, insn_index, rip);
            }
            // mov al/eax, [moffs] and mov [moffs], al/eax in 32-bit code: an absolute offset in
            // the immediate (the decoder's moffs is 8 bytes in 64-bit code, left to the
            // interpreter)
            0xa0..=0xa3 if self.legacy32 && !insn.lock && insn.addr32 => {
                let size = if insn.op & 1 == 0 { 1 } else { operand_size };
                self.asm.mov_imm(ADDRESS, insn.imm as u32 as u64);
                self.legacy_segment(&insn, ADDRESS);
                if insn.op < 0xa2 {
                    self.mem_load(VALUE, size, false, insn_index, rip);
                    self.write_reg(0, false, size, VALUE);
                } else {
                    self.read_reg(VALUE, 0, false);
                    self.mem_store(size, insn_index, rip);
                    is_store = true;
                }
            }
            // lea: the segment base is not part of the result, so 64-bit FS/GS forms fall back
            // (`effective_address` would add it); a 32-bit one adds no base
            0x8d if wide_operand && is_memory => {
                if has_segment_base(&insn) && !self.legacy32 {
                    return false;
                }
                self.lea(&insn, next_rip);
            }
            // movsxd r64, r/m32 (REX.W only)
            0x63 if operand_size == 8
                && !insn.addr32
                && !insn.lock
                && !insn.p66
                && (!is_memory || memory_ok) =>
            {
                if is_memory {
                    self.load_to_gpr(
                        &insn,
                        next_rip,
                        insn.reg,
                        false,
                        8,
                        4,
                        Extension::SignTo64,
                        insn_index,
                        rip,
                    );
                } else {
                    let source = pinned_host(insn.rm);
                    self.define_gpr(insn.reg, |asm, rd| asm.sxtw(rd, source));
                }
            }
            // movzx/movsx r, r/m8 and r/m16 (0f b6, 0f b7, 0f be, 0f bf); a 16-bit destination
            // (66) keeps bits 63:16
            0x1b6 | 0x1b7 | 0x1be | 0x1bf
                if (wide_operand || word_operand) && (!is_memory || memory_ok) =>
            {
                let source_size: u8 = if insn.op & 1 == 0 { 1 } else { 2 };
                let signed = insn.op >= 0x1b8;
                if is_memory {
                    let extension = match (signed, operand_size) {
                        (false, _) => Extension::Zero,
                        (true, 8) => Extension::SignTo64,
                        (true, _) => Extension::SignTo32,
                    };
                    self.load_to_gpr(
                        &insn,
                        next_rip,
                        insn.reg,
                        false,
                        operand_size,
                        source_size,
                        extension,
                        insn_index,
                        rip,
                    );
                } else {
                    // Without REX, byte registers 4..7 are ah, ch, dh and bh.
                    let (source, high) = Self::named_register(&insn, insn.rm, source_size);
                    let source = pinned_host(source);
                    let lsb = if high { HIGH_BYTE_SHIFT } else { 0 };
                    let last_bit = lsb + 8 * source_size as u32 - 1;
                    let extend = |asm: &mut Asm, rd: u32| {
                        if signed {
                            asm.sbfm(rd, source, lsb, last_bit, operand_size == 8);
                        } else {
                            asm.ubfm(rd, source, lsb, last_bit, false);
                        }
                    };
                    if operand_size == 2 {
                        extend(&mut self.asm, VALUE);
                        self.write_reg(insn.reg, false, 2, VALUE);
                    } else {
                        self.define_gpr(insn.reg, extend);
                    }
                }
            }
            // BMI1/BMI2 (VEX.LZ, map 0f38): shlx/shrx/sarx f7 with 66/F2/F3, bzhi f5, andn f2,
            // the blsr/blsmsk/blsi group f3, mulx f6 and bextr f7, and rorx (map 0f3a f0). pdep
            // and pext go to the interpreter.
            VEX_BMI_SHIFT_OR_BEXTR
            | VEX_BMI_BZHI_PEXT_PDEP
            | VEX_BMI_ANDN
            | VEX_BMI_GROUP17
            | VEX_BMI_MULX
            | VEX_BMI_RORX
                if insn.vex
                    && !insn.vex_l
                    && !insn.lock
                    && (operand_size == 4 || operand_size == 8)
                    && (!is_memory || memory_ok) =>
            {
                match (insn.op, insn.rep, insn.p66) {
                    (VEX_BMI_SHIFT_OR_BEXTR, 0, true) => {
                        self.bmi_shift(&insn, ShiftKind::Shl, next_rip, insn_index, rip)
                    }
                    (VEX_BMI_SHIFT_OR_BEXTR, 2, false) => {
                        self.bmi_shift(&insn, ShiftKind::Shr, next_rip, insn_index, rip)
                    }
                    (VEX_BMI_SHIFT_OR_BEXTR, 1, false) => {
                        self.bmi_shift(&insn, ShiftKind::Sar, next_rip, insn_index, rip)
                    }
                    (VEX_BMI_BZHI_PEXT_PDEP, 0, false) => {
                        self.bzhi(&insn, next_rip, insn_index, rip)
                    }
                    (VEX_BMI_SHIFT_OR_BEXTR, 0, false) => {
                        self.bextr(&insn, next_rip, insn_index, rip)
                    }
                    (VEX_BMI_ANDN, 0, false) => self.andn(&insn, next_rip, insn_index, rip),
                    (VEX_BMI_MULX, PREFIX_F2, false) => self.mulx(&insn, next_rip, insn_index, rip),
                    // A nonzero vvvv is #UD, which the interpreter raises.
                    (VEX_BMI_RORX, PREFIX_F2, false) if insn.vex_v == 0 => {
                        self.rorx(&insn, next_rip, insn_index, rip)
                    }
                    (VEX_BMI_GROUP17, 0, false)
                        if matches!(
                            insn.reg & 7,
                            BMI_GROUP_BLSR | BMI_GROUP_BLSMSK | BMI_GROUP_BLSI
                        ) =>
                    {
                        self.lowest_set_bit(&insn, insn.reg & 7, next_rip, insn_index, rip)
                    }
                    _ => return false,
                }
            }
            // crc32 r, r/m8 and r, r/m16/32/64 (F2), on the host's own crc32c
            CRC32_BYTE | CRC32
                if !insn.vex
                    && !insn.evex
                    && !insn.lock
                    && memory_ok
                    && insn.rep == PREFIX_F2
                    && host_has_crc32() =>
            {
                self.crc32(&insn, next_rip, insn_index, rip);
            }
            // adcx (66) and adox (F3) r, r/m at 32 and 64 bits. The 66 is part of the opcode, so
            // the operand size is 64 with REX.W and 32 otherwise.
            ADCX_ADOX
                if !insn.vex
                    && !insn.evex
                    && memory_ok
                    && matches!((insn.p66, insn.rep), (true, 0) | (false, PREFIX_F3)) =>
            {
                self.add_carry_chain(&insn, insn.rep == PREFIX_F3, next_rip, insn_index, rip);
            }
            // movd/movq between an xmm register and a general register or memory
            MOVD_TO_VECTOR | MOVD_FROM_VECTOR if plain && insn.p66 && insn.rep == 0 => {
                is_store = self.movd(&insn, insn.op == MOVD_TO_VECTOR, next_rip, insn_index, rip);
            }
            // bsf/bsr (no prefix) and tzcnt/lzcnt (F3) at 32 and 64 bits
            0x1bc | 0x1bd if wide_operand && plain && matches!(insn.rep, 0 | 1) => {
                let scan = match (insn.op, insn.rep) {
                    (0x1bc, 0) => BitScan::Bsf,
                    (0x1bd, 0) => BitScan::Bsr,
                    (0x1bc, _) => BitScan::Tzcnt,
                    _ => BitScan::Lzcnt,
                };
                self.bit_scan(&insn, scan, next_rip, insn_index, rip);
            }
            // popcnt r, r/m at 32 and 64 bits (F3; the opcode does not exist without it)
            0x1b8 if (wide_operand || word_operand) && insn.rep == PREFIX_F3 => {
                self.popcnt(&insn, next_rip, insn_index, rip);
            }
            // push r64. rsp is written back only after the store, so a faulting push leaves it
            // unchanged; the value is read from the register file, so `push rsp` pushes the old rsp.
            0x50..=0x57 if !insn.p66 => {
                let reg = opcode_register(&insn);
                let slot = self.stack_slot();
                self.load_gpr(ADDRESS, RSP);
                self.asm.sub_imm(ADDRESS, ADDRESS, slot, true);
                self.wrap_to_32_bits(ADDRESS);
                self.load_gpr(VALUE, reg);
                self.stack_store_slot(insn_index, rip);
                self.store_gpr(RSP, ADDRESS);
                is_store = true;
            }
            // swapgs, clac, stac and cli: the kernel's syscall entry and exit. Only CPL 0 is
            // lowered; anywhere else the interpreter raises the fault.
            0x101 if !insn.lock && matches!(insn.modrm, MODRM_SWAPGS | MODRM_CLAC | MODRM_STAC) => {
                self.ring0_system(&insn, insn_index, rip)
            }
            0xfa if !insn.lock => self.ring0_system(&insn, insn_index, rip),
            // push imm32 / imm8, sign-extended to 64 bits by the decoder. The kernel's syscall
            // and interrupt entries build their frames with these.
            0x68 | 0x6a if !insn.p66 && !insn.lock => {
                let slot = self.stack_slot();
                self.load_gpr(ADDRESS, RSP);
                self.asm.sub_imm(ADDRESS, ADDRESS, slot, true);
                self.wrap_to_32_bits(ADDRESS);
                self.asm.mov_imm(VALUE, insn.imm as u64);
                self.stack_store_slot(insn_index, rip);
                self.store_gpr(RSP, ADDRESS);
                is_store = true;
            }
            // pop r64. rsp is stored before the destination so `pop rsp` ends up with the
            // popped value.
            0x58..=0x5f if !insn.p66 => {
                let reg = opcode_register(&insn);
                let slot = self.stack_slot();
                self.load_gpr(ADDRESS, RSP);
                self.wrap_to_32_bits(ADDRESS);
                self.stack_load_slot(VALUE, insn_index, rip);
                self.asm.add_imm(ADDRESS, ADDRESS, slot, true);
                self.wrap_to_32_bits(ADDRESS);
                self.store_gpr(RSP, ADDRESS);
                self.store_gpr(reg, VALUE);
            }
            // prefetchnta/t0/t1/t2 (0f 18 /0-3), prefetch and prefetchw (0f 0d /0-1)
            0x118 | 0x10d if insn.md != MODRM_MOD_REGISTER && insn.reg < 4 => {
                self.prefetch(&insn, next_rip);
            }
            // nop, the other hint-nops (`xchg r8, rax` with REX.B is not a nop)
            0x90 | 0x10d | 0x118..=0x11f => {
                // `f3 90` is pause: an SVM guest can intercept it, so it goes through `exec`
                if insn.op == 0x90 && (insn.rex & REX_B != 0 || insn.rep != 0) || is_rdssp(&insn) {
                    return false;
                }
            }
            // jcc rel8 / rel32
            0x70..=0x7f | 0x180..=0x18f => {
                let target = next_rip.wrapping_add(insn.imm as u64);
                let last = index + 1 == self.insns.len() && !self.ends_vector_loop;
                self.jcc((insn.op & 15) as u8, target, next_rip, retired, last);
                self.inlined += 1;
                return true;
            }
            // jrcxz rel8, or jecxz with 67
            JRCXZ => {
                let target = next_rip.wrapping_add(insn.imm as u64);
                let last = index + 1 == self.insns.len() && !self.ends_vector_loop;
                self.jrcxz(&insn, target, next_rip, retired, last);
                self.inlined += 1;
                return true;
            }
            // jmp rel32 / rel8
            0xe9 | 0xeb => {
                if let Some(target_index) = self.plan.targets[index] {
                    // Into the region: nothing at all when the target is next in the list.
                    if !self.plan.falls_to_target(index) {
                        let branch = self.asm.label();
                        self.asm.b(branch);
                        self.internal_branch(branch, index, target_index);
                    }
                    self.inlined += 1;
                    return true;
                }
                let target = next_rip.wrapping_add(insn.imm as u64);
                self.count_exit(ExitSource::Jump, next_rip, target);
                self.chain_to(target, retired);
                self.inlined += 1;
                return true;
            }
            // call rel32. The block ends here, so no `smc_check` is needed after the push: the chain
            // stub looks at `block_exit_requested` itself.
            0xe8 if !(self.legacy32 && insn.p66) => {
                self.return_slot_address();
                self.rip_to(VALUE, next_rip);
                self.stack_store_slot(insn_index, rip);
                // `call` to the next instruction (getting rip) leaves the shadow stack alone.
                if insn.imm != 0 {
                    self.shadow_stack_push(next_rip, insn_index, rip);
                }
                self.store_gpr(RSP, ADDRESS);
                if insn.imm != 0 {
                    self.push_return(next_rip);
                }
                let target = next_rip.wrapping_add(insn.imm as u64);
                // The link to a forward target in this page skips its entry checks
                // (`LinkSite::entry`), and the slot that a push into the target's page just
                // unlinked may still be fetched as it was: nothing ran an `isb` on this core.
                self.smc_check(insn_index, target);
                self.count_exit(ExitSource::Call, next_rip, target);
                self.chain_to(target, retired);
                self.inlined += 1;
                return true;
            }
            // ret
            0xc3 if !(self.legacy32 && insn.p66) => {
                let slot = self.stack_slot();
                self.load_gpr(ADDRESS, RSP);
                self.wrap_to_32_bits(ADDRESS);
                self.stack_load_slot(1, insn_index, rip);
                self.shadow_stack_pop(insn_index, rip);
                self.pop_from_address(slot);
                self.return_exit(retired);
                self.inlined += 1;
                return true;
            }
            // ret imm16 in 32-bit code (stdcall's callee pops its arguments): the slot and the
            // immediate come off the stack after the load, which a fault leaves undone.
            0xc2 if self.legacy32 && !insn.p66 => {
                self.load_gpr(ADDRESS, RSP);
                self.wrap_to_32_bits(ADDRESS);
                self.stack_load_slot(1, insn_index, rip);
                self.pop_from_address(4 + (insn.imm as u32 & 0xffff));
                self.return_exit(retired);
                self.inlined += 1;
                return true;
            }
            // movups/movupd, movaps/movapd, movntps/movntpd, movntdq(a), movdqa/movdqu
            0x110 | 0x111 | 0x128 | 0x129 | MOVNTPS | MOVNTDQ | MOVNTDQA | 0x16f | 0x17f
                if plain && vector_move(&insn).is_some() =>
            {
                let form = vector_move(&insn).unwrap();
                is_store = self.vector_move(&insn, form, next_rip, insn_index, rip);
            }
            // MMX moves, lane arithmetic, punpckl* and pshufw (`MmxForm`): the
            // same opcodes as the 66 forms below, without the prefix
            _ if plain && mmx_form(&insn).is_some() => {
                let form = mmx_form(&insn).unwrap();
                is_store = self.mmx(&insn, form, next_rip, insn_index, rip);
            }
            // pxor/por/pand/pandn, pcmpeq*, pminub/pmaxub, padd*, psub*, pmovmskb (66 prefix)
            0x1d4
            | 0x1d7
            | 0x1da
            | 0x1db
            | 0x1de
            | 0x1df
            | 0x1eb
            | 0x1ef
            | 0x174..=0x176
            | 0x1f8..=0x1fe
                if plain =>
            {
                let Some(form) = vector_alu(&insn) else {
                    return false;
                };
                // pmovmskb has no memory form (the decoder-level #UD stays with the interpreter)
                if form.op == VectorOp::MoveMask && is_memory {
                    return false;
                }
                is_store = self.vector_alu(&insn, form, next_rip, insn_index, rip);
            }
            // psrlq/psllq/psrldq/pslldq xmm, imm8 (66 0f 73 /2 /6 /3 /7)
            PSHIFT_QUADWORD_IMMEDIATE if plain => {
                let Some((shift, count)) = vector_shift(&insn) else {
                    return false;
                };
                self.vector_shift(&insn, shift, count, insn_index, rip);
            }
            // movq xmm/m64, xmm (66 0f d6)
            MOVQ_STORE if plain && is_movq_store(&insn) => {
                is_store = self.movq_store(&insn, next_rip, insn_index, rip);
            }
            // movss/movsd, movlps/movlpd, movhps/movhpd and movq xmm, xmm/m64 (`partial_move`)
            _ if plain && partial_move(&insn).is_some() => {
                let form = partial_move(&insn).unwrap();
                is_store = self.partial_move(&insn, form, next_rip, insn_index, rip);
            }
            // movmskps/movmskpd (`float_move_mask`)
            _ if plain && float_move_mask_form(&insn).is_some() => {
                let form = float_move_mask_form(&insn).unwrap();
                self.float_move_mask(&insn, form, insn_index, rip);
            }
            // pinsrb/w/d/q, pextrb/w/d/q, insertps and extractps (`insert_extract`)
            _ if plain && insert_extract_form(&insn).is_some() => {
                let form = insert_extract_form(&insn).unwrap();
                is_store = self.insert_extract(&insn, form, next_rip, insn_index, rip);
            }
            // pmovzx/pmovsx in every encoding (`extend`)
            _ if plain && extend_form(&insn).is_some() => {
                let form = extend_form(&insn).unwrap();
                self.extend(&insn, form, next_rip, insn_index, rip);
            }
            // vpsllv/vpsrlv/vpsrav (`variable_shift`)
            _ if plain && variable_shift_form(&insn).is_some() => {
                let form = variable_shift_form(&insn).unwrap();
                self.variable_shift(&insn, form, next_rip, insn_index, rip);
            }
            // EVEX integer and floating-point compares into an opmask (`mask_compare`)
            _ if plain && mask_compare_form(&insn).is_some() => {
                let form = mask_compare_form(&insn).unwrap();
                self.mask_compare(&insn, form, next_rip, insn_index, rip);
            }
            // AES-NI and PCLMULQDQ (`crypto`)
            _ if plain && crypto_form(&insn).is_some() && host_has_aes() => {
                let form = crypto_form(&insn).unwrap();
                self.crypto(&insn, form, next_rip, insn_index, rip);
            }
            // vpternlogd/q (`ternary_logic`)
            _ if plain && ternary_logic_form(&insn).is_some() => {
                let form = ternary_logic_form(&insn).unwrap();
                self.ternary_logic(&insn, form, next_rip, insn_index, rip);
            }
            // Lane-engine and floating-point forms with an EVEX.b broadcast memory operand
            _ if plain && evex_broadcast_form(&insn).is_some() => {
                let form = evex_broadcast_form(&insn).unwrap();
                is_store = self.evex(
                    &insn,
                    form.form,
                    Some(form.element_log2),
                    next_rip,
                    insn_index,
                    rip,
                );
            }
            _ if plain && float_broadcast_form(&insn).is_some() => {
                let form = float_broadcast_form(&insn).unwrap();
                if self.host_float {
                    self.host_float_vector(&insn, form, true, next_rip, insn_index, rip);
                } else {
                    self.float_vector(&insn, form, true, next_rip, insn_index, rip);
                }
            }
            // ucomis/comis and the scalar conversions in every encoding (`scalar_float`)
            _ if plain && scalar_float_form(&insn).is_some() => {
                let form = scalar_float_form(&insn).unwrap();
                if self.host_float {
                    self.host_scalar_float(&insn, form, next_rip, insn_index, rip);
                } else {
                    self.scalar_float(&insn, form, next_rip, insn_index, rip);
                }
            }
            // Packed conversions between dwords, singles and doubles (`float_convert`)
            _ if plain && convert_form(&insn).is_some() => {
                let form = convert_form(&insn).unwrap();
                if self.host_float {
                    self.host_float_convert(&insn, form, next_rip, insn_index, rip);
                } else {
                    self.float_convert(&insn, form, next_rip, insn_index, rip);
                }
            }
            // Floating-point sqrt/add/mul/sub/min/div/max/cmp in every encoding (`float_vector`)
            _ if plain && float_form(&insn).is_some() => {
                let form = float_form(&insn).unwrap();
                if self.host_float {
                    self.host_float_vector(&insn, form, false, next_rip, insn_index, rip);
                } else if form.scalar && form.op.rounds() {
                    self.scalar_arithmetic(&insn, form, next_rip, insn_index, rip);
                } else {
                    self.float_vector(&insn, form, false, next_rip, insn_index, rip);
                }
            }
            // The legacy SSE forms of the lane engine (`vector::legacy_form`): arithmetic, packs,
            // unpacks, shuffles, blends and shifts the paths above do not take
            _ if plain && legacy_form(&insn).is_some() => {
                let form = legacy_form(&insn).unwrap();
                is_store = self.evex(&insn, form, None, next_rip, insn_index, rip);
            }
            // The SHA extensions, pshufd, palignr, pshufb, the SSE2 integer instructions that
            // `vector_alu` leaves, pshuflw/pshufhw, pblendw, movhlps/movlhps: see `whole_vector`
            _ if plain && whole_vector(&insn).is_some() => {
                let form = whole_vector(&insn).unwrap();
                is_store = self.whole_vector(&insn, form, next_rip, insn_index, rip);
            }
            // vextracti128 and its kin between registers (`lane_extract_form`)
            _ if plain && lane_extract_form(&insn).is_some() => {
                let (insn, form) = lane_extract_form(&insn).unwrap();
                self.evex(&insn, form, None, next_rip, insn_index, rip);
            }
            // AVX and AVX-512 data movement, integer logic, arithmetic and compares, byte compares
            // into an opmask register, vpmovmskb, broadcasts from a general register and kmov
            // (see `evex_form`)
            _ if insn.evex || insn.vex => {
                let Some(form) = evex_form(&insn) else {
                    return false;
                };
                // A memory operand needs the inline access path (no 67 prefix, no LOCK)
                if is_memory && !plain {
                    return false;
                }
                is_store = self.evex(&insn, form, None, next_rip, insn_index, rip);
            }
            _ => return false,
        }
        if is_store {
            self.defer_code_check(first_slow, first_unmerged, insn_index, next_rip);
        }
        self.inlined += 1;
        true
    }

    /// Lowers a run of pushes, pops and register instructions among them (`stack_run`) with one
    /// TLB probe for all its slots: function prologues and epilogues, mostly. Past the probe
    /// nothing can fault or leave the block, so rsp is written once at the end, or before an
    /// instruction that may read it, and neighbouring slots move in one `stp` or `ldp`. With
    /// `ordered_memory` each slot is its own release store or acquire load: a pair orders neither
    /// its two halves nor them after earlier accesses, which x86 TSO needs once another vCPU can
    /// look.
    ///
    /// A miss (another page, a run that crosses pages or is not aligned, MMIO, a fault, a page
    /// holding code) runs the instructions as they lower alone, out of line (`stack_fallback`):
    /// a fault in the middle is reported at its instruction with the earlier ones done, and a
    /// push into code leaves the block after it. The fast path never writes a page holding code
    /// (those miss the write tag).
    fn stack_run(&mut self, index: usize, run: StackRun) {
        let fallback = StackFallback {
            entry: self.asm.label(),
            resume: self.asm.label(),
            index,
            instructions: run.instructions,
            pending_flags: self.pending_flags,
            live: self.live,
            prepaid_insns: self.prepaid_insns,
            lanes: self.vector_cache.lanes,
            float_armed: self.float_armed,
            pending_at_resume: None,
            live_at_resume: None,
            translations_at_resume: 0,
        };
        let slow_paths = self.slow_paths.len();
        let leaves = stack_step(&self.insns[index]) == Some(StackStep::Leave);
        let start = if leaves { RBP } else { RSP };
        let direct = self.direct();
        let (address, host) = if direct {
            let first = stack_step(&self.insns[index]);
            let loads_first =
                run.stores && matches!(first, Some(StackStep::Pop(_) | StackStep::Leave));
            let base = self.direct_stack_run(start, &run, leaves, loads_first, fallback.entry);
            (base, StackHost::Base(base))
        } else {
            let start = pinned_host(start);
            let address = if run.low == 0 {
                start
            } else {
                self.asm
                    .sub_imm(ADDRESS, start, run.low.unsigned_abs() as u32, true);
                ADDRESS
            };
            // From the first slot to the last. A stack is aligned; what is not is only slower.
            let to_last = run.span - SLOT;
            self.probe_stack_entry(address, to_last, run.stores, fallback.entry, SLOT as u64);
            (address, StackHost::Sum(address, SCRATCH_B))
        };
        self.in_stack_run = true;
        let mut cursor = StackCursor {
            host,
            low: run.low,
            offset: 0,
            applied: 0,
            held: None,
        };
        // In a direct block the first access is what may fail, so nothing may change before it.
        let mut accessed = !direct;
        if !direct && (run.accesses > 1 || self.ordered_memory) {
            // The register instructions among the accesses use the scratch registers; none of
            // them uses this one.
            self.asm.add(SAVED_EXTRA, address, SCRATCH_B, true);
            cursor.host = StackHost::Base(SAVED_EXTRA);
        }
        for at in index..index + run.instructions {
            let insn = self.insns[at];
            match stack_step(&insn).expect("a run holds only its own steps") {
                StackStep::PushRegister(register) => {
                    cursor.offset -= SLOT;
                    self.stack_run_push(&mut cursor, register);
                }
                StackStep::PushImmediate(value) => {
                    cursor.offset -= SLOT;
                    self.finish_held_access(&mut cursor);
                    let source = if value == 0 {
                        XZR
                    } else {
                        self.asm.mov_imm(VALUE, value as u64);
                        VALUE
                    };
                    self.stack_run_store(&cursor, source, cursor.offset);
                }
                StackStep::Pop(register) => {
                    self.stack_run_pop(&mut cursor, register);
                    cursor.offset += SLOT;
                }
                StackStep::Leave => {
                    if direct {
                        self.stack_run_pop(&mut cursor, RBP);
                        self.finish_held_access(&mut cursor);
                        accessed = true;
                        self.write_stack_pointer(address, SLOT - run.low);
                    } else {
                        // rsp comes from rbp, which the load is about to replace.
                        let source = pinned_host(RBP);
                        self.write_stack_pointer(source, SLOT);
                        self.stack_run_pop(&mut cursor, RBP);
                    }
                    (cursor.offset, cursor.applied) = (SLOT, SLOT);
                }
                StackStep::Compute(written) => {
                    let conflicts = match cursor.held {
                        Some(HeldAccess::Store { value, .. }) => {
                            written.map(pinned_host) == Some(value)
                        }
                        Some(HeldAccess::Load { register, .. }) => {
                            stack_run::mentions(&insn, register)
                        }
                        None => false,
                    };
                    if conflicts || !accessed {
                        self.finish_held_access(&mut cursor);
                        accessed = true;
                    }
                    if stack_run::mentions(&insn, RSP) {
                        self.apply_stack_offset(&mut cursor);
                    }
                    let rip = self.rips[at];
                    self.current = (at as u32, rip);
                    let inline =
                        self.try_inline(at, rip, blocks::next_rip(self.insns, &self.rips, at));
                    debug_assert!(inline, "register instructions of a run always lower");
                    continue;
                }
            }
            self.inlined += 1;
        }
        self.finish_held_access(&mut cursor);
        self.apply_stack_offset(&mut cursor);
        self.in_stack_run = false;
        debug_assert_eq!(self.slow_paths.len(), slow_paths, "a run has no slow path");
        self.asm.bind(fallback.resume);
        self.stack_fallbacks.push(StackFallback {
            pending_at_resume: self.pending_flags,
            live_at_resume: self.live,
            ..fallback
        });
    }

    /// A push at the cursor's offset, paired with the push held from before or held itself.
    fn stack_run_push(&mut self, cursor: &mut StackCursor, register: u8) {
        let value = pinned_host(register);
        match (cursor.held, cursor.host) {
            (Some(HeldAccess::Store { value: above, slot }), StackHost::Base(base))
                if slot == cursor.offset + SLOT && !self.ordered_memory =>
            {
                cursor.held = None;
                let offset = (cursor.offset - cursor.low) as i32;
                self.asm.stp_off(value, above, base, offset);
            }
            _ => {
                self.finish_held_access(cursor);
                cursor.held = Some(HeldAccess::Store {
                    value,
                    slot: cursor.offset,
                });
            }
        }
    }

    /// A pop from the cursor's offset, like `stack_run_push`. The loads go straight to the
    /// pinned registers.
    fn stack_run_pop(&mut self, cursor: &mut StackCursor, register: u8) {
        let host = pinned_host(register);
        match (cursor.held, cursor.host) {
            // Not twice the same register: `ldp` with both the same is UNPREDICTABLE.
            (
                Some(HeldAccess::Load {
                    register: first,
                    slot,
                }),
                StackHost::Base(base),
            ) if slot + SLOT == cursor.offset && first != register && !self.ordered_memory => {
                cursor.held = None;
                let first = pinned_host(first);
                self.release_host(first);
                self.release_host(host);
                let offset = (slot - cursor.low) as i32;
                self.asm
                    .write_pinned(|asm| asm.ldp_off(first, host, base, offset));
            }
            _ => {
                self.finish_held_access(cursor);
                cursor.held = Some(HeldAccess::Load {
                    register,
                    slot: cursor.offset,
                });
            }
        }
    }

    /// Emits the held access, if any, alone.
    fn finish_held_access(&mut self, cursor: &mut StackCursor) {
        match cursor.held.take() {
            Some(HeldAccess::Store { value, slot }) => self.stack_run_store(cursor, value, slot),
            Some(HeldAccess::Load { register, slot }) => {
                let host = pinned_host(register);
                self.release_host(host);
                self.stack_run_load(cursor, host, slot);
            }
            None => {}
        }
    }

    fn stack_run_store(&mut self, cursor: &StackCursor, value: u32, slot: i64) {
        let offset = (slot - cursor.low) as u32;
        match cursor.host {
            StackHost::Base(base) if !self.ordered_memory => self.asm.str(value, base, offset),
            StackHost::Base(base) if offset == 0 => self.asm.stlr(value, base, SLOT as u8),
            StackHost::Base(base) if self.rcpc2 => {
                self.asm.stlur(value, base, offset as i64, SLOT as u8)
            }
            StackHost::Base(base) => {
                self.asm.add_imm(SCRATCH_B, base, offset, true);
                self.asm.stlr(value, SCRATCH_B, SLOT as u8);
            }
            StackHost::Sum(address, addend) => {
                self.asm.str_r(value, address, addend, SLOT as u8);
            }
        }
    }

    /// Loads a slot into `rd`, which may be a pinned register (its flag record flushed).
    fn stack_run_load(&mut self, cursor: &StackCursor, rd: u32, slot: i64) {
        let offset = (slot - cursor.low) as u32;
        let base = match cursor.host {
            StackHost::Base(base) if !self.ordered_memory => {
                self.asm.write_pinned(|asm| asm.ldr(rd, base, offset));
                return;
            }
            StackHost::Sum(address, addend) => {
                self.asm
                    .write_pinned(|asm| asm.ldr_r(rd, address, addend, SLOT as u8, false));
                return;
            }
            StackHost::Base(base) if offset != 0 && self.rcpc2 => {
                self.asm
                    .write_pinned(|asm| asm.ldapur(rd, base, offset as i64, SLOT as u8, false));
                return;
            }
            StackHost::Base(base) if offset != 0 => {
                self.asm.add_imm(SCRATCH_B, base, offset, true);
                SCRATCH_B
            }
            StackHost::Base(base) => base,
        };
        if self.rcpc {
            self.asm.write_pinned(|asm| asm.ldapr(rd, base, SLOT as u8));
        } else {
            self.asm.write_pinned(|asm| asm.ldar(rd, base, SLOT as u8));
        }
    }

    /// Brings rsp up to the steps emitted so far.
    fn apply_stack_offset(&mut self, cursor: &mut StackCursor) {
        let moved = cursor.offset - cursor.applied;
        cursor.applied = cursor.offset;
        if moved != 0 {
            let rsp = pinned_host(RSP);
            self.write_stack_pointer(rsp, moved);
        }
    }

    /// rsp = the register `source` + `moved`. Leaves the host flags alone.
    fn write_stack_pointer(&mut self, source: u32, moved: i64) {
        let distance = moved.unsigned_abs() as u32;
        let add = |asm: &mut Asm, rd: u32| {
            if moved < 0 {
                asm.sub_imm(rd, source, distance, true);
            } else {
                asm.add_imm(rd, source, distance, true);
            }
        };
        self.define_gpr(RSP, add);
    }

    /// The out-of-line half of `stack_run`: its instructions one by one, from the state the
    /// generator had at the probe, then back to where the fast path ends. Both ways the same
    /// instructions update the generator's flag state, so they agree there on the host flags;
    /// a record that only the fast path wrote to `Cpu` is written here too.
    fn stack_fallback(&mut self, fallback: StackFallback) {
        let (inlined, skipped, prepaid) =
            (self.inlined, self.flag_records_skipped, self.prepaid_insns);
        self.asm.bind(fallback.entry);
        #[cfg(jit_profile)]
        self.profile_begin(None, "stack run fallback");
        self.pending_flags = fallback.pending_flags;
        self.live = fallback.live;
        self.prepaid_insns = fallback.prepaid_insns;
        self.translations = Default::default();
        let checked_bases = core::mem::take(&mut self.checked_bases);
        let written = core::mem::take(&mut self.asm.written);
        let lanes = core::mem::replace(&mut self.vector_cache.lanes, fallback.lanes);
        self.in_stack_run = true;
        for index in fallback.index..fallback.index + fallback.instructions {
            let rip = self.rips[index];
            self.current = (index as u32, rip);
            let next_rip = blocks::next_rip(self.insns, &self.rips, index);
            let inline = self.try_inline(index, rip, next_rip);
            debug_assert!(inline, "a run's instructions always lower alone");
            let assumptions = Assumptions {
                float_armed: fallback.float_armed,
                ..Default::default()
            };
            self.slow_path_assumptions
                .resize(self.slow_paths.len(), assumptions);
        }
        self.in_stack_run = false;
        if fallback.pending_at_resume.is_none() {
            self.flush_flags();
        } else if cfg!(test) {
            // What the record at `resume` has in the frame was put there before the run.
            let saved = |flags: Option<PendingFlags>| flags.map_or(0, |flags| flags.saved_slots());
            assert_eq!(
                saved(fallback.pending_at_resume) & !saved(fallback.pending_flags),
                0,
                "a stack run saved part of the flag record"
            );
        }
        self.pending_flags = None;
        // The code at `resume` still trusts these. No lowering of a run's instructions makes a
        // translation or uses such a register where the fast path did not, and slow paths zero
        // them; one that starts to must `zero_translations` here. A test on every host and in
        // every profile, as in `Asm::put`: a wrong host address would be silent.
        let written = core::mem::replace(&mut self.asm.written, written);
        if cfg!(test) {
            assert_eq!(
                written & fallback.translations_at_resume,
                0,
                "a stack run's fallback overwrote a live translation"
            );
        }
        self.asm.b(fallback.resume);
        debug_assert_eq!(self.live, fallback.live_at_resume);
        self.vector_cache.lanes = lanes;
        self.checked_bases = checked_bases;
        self.prepaid_insns = prepaid;
        self.inlined = inlined;
        self.flag_records_skipped = skipped;
    }

    /// swapgs, clac, stac or cli, inline at CPL 0. At any other CPL (or, for cli, CPL > IOPL,
    /// which CPL 0 never is) the out-of-line interpreter fallback raises #GP or #UD. None of the
    /// four can be intercepted by an SVM guest's host, so a nested guest runs them here too.
    /// clac also goes out of line while the TLB holds translations only AC allows, for the
    /// interpreter to empty them (`Cpu::forget_ac_translations`).
    fn ring0_system(&mut self, insn: &Insn, insn_index: u32, rip: u64) {
        let (entry, resume) = self.exec_fallback(insn_index, rip);
        self.asm.ldrb(SCRATCH_A, CPU, CPL_OFFSET);
        self.asm.cbnz(SCRATCH_A, entry, false);
        if insn.op == 0x101 && insn.modrm == MODRM_CLAC {
            self.asm.ldrb(SCRATCH_A, CPU, TLB_HOLDS_AC_OFFSET);
            self.asm.cbnz(SCRATCH_A, entry, false);
        }
        if insn.op == 0x101 && insn.modrm == MODRM_SWAPGS {
            self.asm.ldr(SCRATCH_A, CPU, GS_BASE_OFFSET);
            self.asm.ldr(SCRATCH_B, CPU, KGSBASE_OFFSET);
            self.asm.str(SCRATCH_B, CPU, GS_BASE_OFFSET);
            self.asm.str(SCRATCH_A, CPU, KGSBASE_OFFSET);
        } else {
            self.asm.ldr(SCRATCH_A, CPU, EFLAGS_OFFSET);
            match (insn.op, insn.modrm) {
                (0xfa, _) => self.and_constant(SCRATCH_A, SCRATCH_A, !IF),
                (_, MODRM_CLAC) => self.and_constant(SCRATCH_A, SCRATCH_A, !AC),
                _ => {
                    self.asm.mov_imm(SCRATCH_B, AC);
                    self.asm.orr(SCRATCH_A, SCRATCH_A, SCRATCH_B, true);
                }
            }
            self.asm.str(SCRATCH_A, CPU, EFLAGS_OFFSET);
        }
        self.asm.bind(resume);
        // The fallback's call clobbered host NZCV.
        self.live = None;
    }

    /// Starts an inline SSE instruction: registers its out-of-line interpreter fallback and, for
    /// the first one of the block, checks the SSE gate (#UD for CR0.EM or no CR4.OSFXSR, #NM for
    /// CR0.TS), jumping to the fallback so the interpreter raises the exception. Returns the
    /// fallback's entry and the label to bind where the inline code ends.
    fn sse_entry(&mut self, insn_index: u32, rip: u64) -> (Label, Label) {
        self.make_room(insn_index);
        let (entry, resume) = self.exec_fallback(insn_index, rip);
        if !self.sse_gated {
            self.sse_gated = true;
            self.mmx_gated = true;
            self.asm.ldr(SCRATCH_A, CPU, CR0_OFFSET);
            self.and_constant(SCRATCH_A, SCRATCH_A, CR0_EM | CR0_TS);
            self.asm.cbnz(SCRATCH_A, entry, true);
            self.asm.ldr(SCRATCH_A, CPU, CR4_OFFSET);
            self.and_constant(SCRATCH_A, SCRATCH_A, CR4_OSFXSR);
            self.asm.cbz(SCRATCH_A, entry, true);
        }
        (entry, resume)
    }

    /// Starts an inline AVX or AVX-512 instruction: registers its out-of-line interpreter fallback
    /// and, for the first one of the block that needs `gate`, checks `Cpu::vex_gate` (`Avx`) or
    /// `Cpu::evex_gate` (`Avx512`): #UD without CR4.OSXSAVE or the state in XCR0, #NM under
    /// CR0.TS, jumping to the fallback so the interpreter raises the exception. A passed AVX-512
    /// check covers later AVX ones, not the reverse. Like the SSE gate it holds for the whole
    /// block: whatever changes CR0, CR4 or XCR0 ends it.
    fn evex_entry(&mut self, gate: VectorGate, insn_index: u32, rip: u64) -> (Label, Label) {
        if gate == VectorGate::Sse {
            return self.sse_entry(insn_index, rip);
        }
        self.make_room(insn_index);
        let (entry, resume) = self.exec_fallback(insn_index, rip);
        if gate == VectorGate::Mmx {
            if !self.mmx_gated {
                self.mmx_gated = true;
                self.asm.ldr(SCRATCH_A, CPU, CR0_OFFSET);
                self.and_constant(SCRATCH_A, SCRATCH_A, CR0_EM | CR0_TS);
                self.asm.cbnz(SCRATCH_A, entry, true);
            }
            // A pending x87 exception is #MF. Not once a block: x87 instructions of the same block
            // can leave one.
            self.load_cpu_field(SCRATCH_A, FSW_OFFSET, 2);
            self.and_constant(SCRATCH_A, SCRATCH_A, FSW_ERROR_SUMMARY as u64);
            self.asm.cbnz(SCRATCH_A, entry, true);
            return (entry, resume);
        }
        let (gated, state) = match gate {
            VectorGate::Avx512 => (self.evex_gated, XCR0_EVEX_STATE),
            VectorGate::Avx | VectorGate::Sse | VectorGate::Mmx => {
                (self.vex_gated || self.evex_gated, XCR0_VEX_STATE)
            }
        };
        if !gated {
            self.vex_gated = true;
            self.evex_gated |= gate == VectorGate::Avx512;
            self.asm.ldr(SCRATCH_A, CPU, CR4_OFFSET);
            self.and_constant(SCRATCH_A, SCRATCH_A, CR4_OSXSAVE);
            self.asm.cbz(SCRATCH_A, entry, true);
            self.asm.ldr(SCRATCH_A, CPU, XCR0_OFFSET);
            self.and_constant(SCRATCH_A, SCRATCH_A, state);
            self.asm.sub_imm(SCRATCH_A, SCRATCH_A, state as u32, true);
            self.asm.cbnz(SCRATCH_A, entry, true);
            self.asm.ldr(SCRATCH_A, CPU, CR0_OFFSET);
            self.and_constant(SCRATCH_A, SCRATCH_A, CR0_TS);
            self.asm.cbnz(SCRATCH_A, entry, true);
        }
        (entry, resume)
    }

    /// Zeroes the 128-bit lanes `from..4` of vector register `register`: every VEX or EVEX write
    /// of a vector shorter than 512 bits clears the rest of the register.
    fn zero_vector_lanes(&mut self, register: u8, from: u32) {
        for lane in from..VECTOR_LANES {
            let offset = vector_lane_offset(register, lane) as u32;
            self.vector_cache.lanes.set_zero(offset);
        }
    }

    /// Points `SCRATCH_B` at the host address of the memory operand, `bytes` long and inside one
    /// page, for a read or a write; anything else (an `aligned` operand off a `bytes` boundary,
    /// a TLB miss, a page crossing) jumps to `slow`, the interpreter. The operand's compressed
    /// disp8 is scaled by the vector length, as in `Cpu::evex_address`.
    fn evex_memory(
        &mut self,
        insn: &Insn,
        bytes: u32,
        aligned: bool,
        write: bool,
        next_rip: u64,
        slow: Label,
    ) {
        let host = self.vector_memory(insn, bytes, aligned, write, next_rip, slow);
        self.finish_host_address(host);
        // For the ordered accesses of `insert_extract`, which are up to 8 bytes.
        self.tlb_probe_alignment(SCRATCH_B, None, bytes as u8, slow);
    }

    /// `evex_memory`, but where the host address is left to `read_vector` and `write_vector`.
    fn vector_memory(
        &mut self,
        insn: &Insn,
        bytes: u32,
        aligned: bool,
        write: bool,
        next_rip: u64,
        slow: Label,
    ) -> HostAddress {
        let mut insn = *insn;
        if insn.evex_disp8 {
            insn.disp *= bytes as i64;
        }
        let alignment = if aligned { bytes as u64 } else { 1 };
        self.host_address(&insn, next_rip, bytes as u8, write, alignment, slow)
    }

    /// Reads the `bytes` at `host` (`vector_memory`) into `targets`, one host
    /// vector register per 16 bytes, or zero-extended into the first when they are fewer.
    fn read_vector(&mut self, host: HostAddress, bytes: u32, targets: &[u32]) {
        if bytes <= XMM_SIZE {
            let (base, addend) = host.operands();
            self.asm
                .ldr_vector_r(bytes.trailing_zeros(), targets[0], base, addend);
        } else {
            self.finish_host_address(host);
            for (pair, targets) in targets[..(bytes / XMM_SIZE) as usize].chunks(2).enumerate() {
                let offset = 2 * XMM_SIZE * pair as u32;
                if let (&[low, high], false) = (targets, self.ordered_memory) {
                    self.asm.ldp_q(low, high, SCRATCH_B, offset as i32);
                    continue;
                }
                // x86 processors with AVX make each aligned 16 bytes atomic, which `ldr` of a q
                // register does and `ldp` of two is not promised to.
                for (lane, &target) in targets.iter().enumerate() {
                    self.asm
                        .ldr_q(target, SCRATCH_B, offset + XMM_SIZE * lane as u32);
                }
            }
        }
        if self.ordered_memory {
            // Loads are acquires (see `ordered_memory`); `ldar` has no 128-bit form and takes no
            // unaligned address.
            self.asm.dmb_ishld();
        }
    }

    /// Writes `sources`, 16 bytes each, to `host` (`vector_memory`).
    fn write_vector(&mut self, host: HostAddress, sources: &[u32]) {
        if self.ordered_memory {
            // A release (see `ordered_memory`) that, unlike `stlr`, takes the unaligned vectors
            // glibc stores.
            self.asm.dmb_ish();
        }
        if let &[source] = sources {
            let (base, addend) = host.operands();
            self.asm
                .str_vector_r(XMM_SIZE.trailing_zeros(), source, base, addend);
            return;
        }
        self.finish_host_address(host);
        for (pair, sources) in sources.chunks(2).enumerate() {
            let offset = 2 * XMM_SIZE * pair as u32;
            if let (&[low, high], false) = (sources, self.ordered_memory) {
                self.asm.stp_q(low, high, SCRATCH_B, offset as i32);
                continue;
            }
            // Atomic like the loads (`read_vector`).
            for (lane, &source) in sources.iter().enumerate() {
                self.asm
                    .str_q(source, SCRATCH_B, offset + XMM_SIZE * lane as u32);
            }
        }
    }

    /// `out` = `predicate` (as for `compare_bytes`) of `a` against `b`, elements of
    /// `1 << element_log2` bytes, all ones where it holds. `out` may be `a` or `b`.
    fn compare_elements(
        &mut self,
        element_log2: u32,
        signed: bool,
        predicate: u8,
        out: u32,
        a: u32,
        b: u32,
    ) {
        let (greater, greater_equal) = if signed {
            (VEC_CMGT, VEC_CMGE)
        } else {
            (VEC_CMHI, VEC_CMHS)
        };
        let size = element_log2;
        match predicate {
            VPCMP_EQUAL => self.asm.vec_op(VEC_CMEQ, size, out, a, b),
            // a < b is b > a
            VPCMP_LESS => self.asm.vec_op(greater, size, out, b, a),
            VPCMP_LESS_EQUAL => self.asm.vec_op(greater_equal, size, out, b, a),
            VPCMP_FALSE => self.asm.vec_zero(out),
            VPCMP_NOT_EQUAL => {
                self.asm.vec_op(VEC_CMEQ, size, out, a, b);
                self.asm.vec_unary(VEC_NOT, 0, out, out);
            }
            VPCMP_NOT_LESS => self.asm.vec_op(greater_equal, size, out, a, b),
            VPCMP_NOT_LESS_EQUAL => self.asm.vec_op(greater, size, out, a, b),
            _ => self.asm.vec_op(VEC_CMEQ, 0, out, a, a),
        }
    }

    /// The sign bit of every element of `inputs` (elements of `1 << element_log2` bytes, one
    /// input per 128-bit lane) as consecutive bits of x0, zero-extended. With `masks` every
    /// element is all ones or zero. Clobbers `VALUE`, `SCRATCH_A` and v4..v7; `inputs` may be
    /// v4..v7 and stay as they are otherwise.
    fn gather_signs(&mut self, inputs: &[u32], element_log2: u32, masks: bool) {
        const FOLDED: [u32; VECTOR_LANES as usize] = [4, 5, 6, 7];
        if let &[input] = inputs {
            self.gather_lane_signs(input, element_log2);
            return;
        }
        let elements = inputs.len() as u32 * (XMM_SIZE >> element_log2);
        let mut lanes = [0; VECTOR_LANES as usize];
        lanes[..inputs.len()].copy_from_slice(inputs);
        let mut count = inputs.len();
        // The high half of each element, which has its sign, until they are bytes.
        for size in (0..element_log2).rev() {
            let halved = count.div_ceil(2);
            for k in 0..halved {
                let (low, high) = (lanes[2 * k], lanes[(2 * k + 1).min(count - 1)]);
                self.asm.vec_op(VEC_UZP2, size, FOLDED[k], low, high);
                lanes[k] = FOLDED[k];
            }
            count = halved;
        }
        let bits = self.constant(VectorConstant::ByteBits);
        for k in 0..count {
            let mut mask = lanes[k];
            if !masks {
                self.asm.vec_unary(VEC_CMLT_ZERO, 0, FOLDED[k], mask);
                mask = FOLDED[k];
            }
            self.asm.vec_op(VEC_AND, 0, FOLDED[k], mask, bits);
        }
        // Sums of eight neighbours, each a different bit, are the mask's bytes.
        if elements <= u8::BITS {
            self.asm.addv_8b(FOLDED[0], FOLDED[0]);
            self.asm.umov_byte(0, FOLDED[0], 0);
            if elements < u8::BITS {
                // Narrowing repeated them.
                self.asm.ubfx(0, 0, 0, elements, false);
            }
            return;
        }
        for _ in 0..u8::BITS.trailing_zeros() {
            let halved = count.div_ceil(2);
            for k in 0..halved {
                let (low, high) = (FOLDED[2 * k], FOLDED[(2 * k + 1).min(count - 1)]);
                self.asm.vec_op(VEC_ADDP, 0, FOLDED[k], low, high);
            }
            count = halved;
        }
        const WORD_LOG2: u32 = 1;
        match elements {
            u64::BITS => self.asm.fmov_general_from_vector(0, FOLDED[0], true),
            u32::BITS => self.asm.fmov_general_from_vector(0, FOLDED[0], false),
            _ => self.asm.umov_general(0, FOLDED[0], WORD_LOG2, 0),
        }
    }

    /// `gather_signs` of one lane. Clobbers `VECTOR_DST`.
    ///
    /// Each element's sign moves to its bit 0, then each pair of neighbors folds into the wider
    /// element above (`usra` by the narrower width minus one bit position each round), until a
    /// 64-bit half holds its elements' bits in its low byte.
    fn gather_lane_signs(&mut self, input: u32, element_log2: u32) {
        let element_bits = u8::BITS << element_log2;
        let bits_per_half = XMM_HALF >> element_log2;
        self.asm
            .vec_ushr(VECTOR_DST, input, element_bits, element_bits - 1);
        let (mut width, mut shift) = (element_bits, element_bits - 1);
        while width < u64::BITS {
            self.asm.vec_usra(VECTOR_DST, VECTOR_DST, 2 * width, shift);
            width *= 2;
            shift *= 2;
        }
        self.asm.umov_byte(VALUE, VECTOR_DST, 0);
        self.asm.umov_byte(SCRATCH_A, VECTOR_DST, XMM_HALF);
        self.asm.add_lsl(0, VALUE, SCRATCH_A, bits_per_half);
    }

    /// Loads the write mask register of `insn` for `commit_vector_lane_from`, which spreads its
    /// bits over elements of `1 << element_log2` bytes: into the low bytes of v3, repeated in
    /// every element when one is wide enough for all the bits.
    fn begin_masked_write(&mut self, insn: &Insn, element_log2: u32) {
        const QUADWORD_LOG2: u32 = 3;
        const DWORD_LOG2: u32 = 2;
        self.asm.ldr_vector_scalar(
            QUADWORD_LOG2,
            OPMASK_BITS,
            CPU,
            OPMASK_OFFSET + OPMASK_SIZE * insn.evex_mask as u32,
        );
        if element_log2 >= DWORD_LOG2 {
            self.asm
                .dup_element(element_log2, OPMASK_BITS, OPMASK_BITS, 0);
        }
    }

    /// `select` = all ones in the elements of 128-bit `lane` whose bit of the write mask is set
    /// (`begin_masked_write` came first), zero in the others.
    fn select_masked_elements(&mut self, select: u32, element_log2: u32, lane: u32) {
        const WORD_LOG2: u32 = 1;
        let elements = XMM_SIZE >> element_log2;
        let first_bit = lane * elements;
        let element_bits = u8::BITS << element_log2;
        // What each element tests: its own bit, in the element of `OPMASK_BITS` it is compared
        // with.
        let (tested, bit_base) = match element_log2 {
            // The mask's byte `first_bit / 8` in the low eight bytes, the next in the others.
            0 => {
                let low = first_bit as u64 / 8 * 0x0101_0101_0101_0101;
                let literal = self.asm.literal_pair(low, low + 0x0101_0101_0101_0101);
                self.asm.ldr_q_literal(select, literal);
                self.asm.tbl(select, OPMASK_BITS, select);
                let bits = self.constant(VectorConstant::ByteBits);
                self.asm.vec_op(VEC_CMTST, 0, select, select, bits);
                return;
            }
            WORD_LOG2 => {
                self.asm
                    .dup_element(WORD_LOG2, OPMASK_LANE_BITS, OPMASK_BITS, first_bit / 16);
                (OPMASK_LANE_BITS, first_bit % 16)
            }
            _ => (OPMASK_BITS, first_bit),
        };
        let mut bits = 0u128;
        for element in 0..elements {
            bits |= 1 << (element * element_bits + bit_base + element);
        }
        let literal = self.asm.literal_pair(bits as u64, (bits >> 64) as u64);
        self.asm.ldr_q_literal(select, literal);
        self.asm
            .vec_op(VEC_CMTST, element_log2, select, select, tested);
    }

    /// Stores the lane in host vector register `value` to lane `lane` of vector register
    /// `register`, under the write mask when the instruction has one (`begin_masked_write` came
    /// first): elements whose mask bit is clear keep the old value, or become zero with EVEX.z.
    /// `value` is not one the masked path uses (v2, v3, `OPMASK_LANE_BITS`); unmasked it may be
    /// the lane's own slot, from `lane_destination`.
    fn commit_vector_lane_from(
        &mut self,
        value: u32,
        insn: &Insn,
        element_log2: u32,
        register: u8,
        lane: u32,
    ) {
        const SELECT: u32 = VECTOR_TEMPORARY;
        let offset = vector_lane_offset(register, lane) as u32;
        if insn.evex_mask == 0 {
            self.store_lane(value, offset);
            return;
        }
        self.select_masked_elements(SELECT, element_log2, lane);
        if insn.evex_zeroing {
            let destination = self.lane_destination(offset);
            self.asm.vec_op(VEC_AND, 0, destination, value, SELECT);
        } else {
            let destination = self.lane_in_place(offset);
            self.asm.vec_op(VEC_BIT, 0, destination, value, SELECT);
        }
    }

    /// `lane_destination` for an instruction that changes part of the lane: the register holds
    /// the old value.
    fn lane_in_place(&mut self, offset: u32) -> u32 {
        let old = self.lane_source(offset);
        let destination = self.lane_destination(offset);
        self.copy_vector(destination, old);
        destination
    }

    /// Where to compute lane `lane` of vector register `register` in one or more host
    /// instructions: the lane's own slot, or `temporary` when a write mask chooses elements of
    /// the result, or when the slot is one of `sources`, which the instructions read after
    /// writing the result. `commit_vector_lane_from` finishes either.
    fn lane_result(
        &mut self,
        insn: &Insn,
        register: u8,
        lane: u32,
        sources: &[u32],
        temporary: u32,
    ) -> u32 {
        if insn.evex_mask != 0 {
            return temporary;
        }
        let destination = self.lane_destination(vector_lane_offset(register, lane) as u32);
        if sources.contains(&destination) {
            temporary
        } else {
            destination
        }
    }

    /// The registers of the first `lanes` lanes of a vector register, to read (`lane_source`).
    fn lane_sources(&mut self, register: u8, lanes: u32) -> [u32; VECTOR_LANES as usize] {
        core::array::from_fn(|lane| {
            if lane < lanes as usize {
                self.lane_source(vector_lane_offset(register, lane as u32) as u32)
            } else {
                0
            }
        })
    }

    /// The registers to write the first `lanes` lanes of a vector register to
    /// (`lane_destination`).
    fn lane_destinations(&mut self, register: u8, lanes: u32) -> [u32; VECTOR_LANES as usize] {
        core::array::from_fn(|lane| {
            if lane < lanes as usize {
                self.lane_destination(vector_lane_offset(register, lane as u32) as u32)
            } else {
                0
            }
        })
    }

    /// `out = a op b` lane by lane (`VectorOp`, lanes of `1 << lane_log2` bytes). `out` may be
    /// `a` or `b`, which otherwise keep their values; v2 and v3 are scratch.
    fn lane_alu(&mut self, op: VectorOp, lane_log2: u32, out: u32, a: u32, b: u32) {
        let (low, high) = (2, 3);
        let simple = |base| Some((base, lane_log2));
        let three_same = match op {
            VectorOp::And => Some((VEC_AND, 0)),
            VectorOp::Or => Some((VEC_ORR, 0)),
            VectorOp::Xor => Some((VEC_EOR, 0)),
            VectorOp::CompareEqual => simple(VEC_CMEQ),
            VectorOp::CompareGreater => simple(VEC_CMGT),
            VectorOp::MinUnsigned => simple(VEC_UMIN),
            VectorOp::MaxUnsigned => simple(VEC_UMAX),
            VectorOp::MinSigned => simple(VEC_SMIN),
            VectorOp::MaxSigned => simple(VEC_SMAX),
            VectorOp::Add => simple(VEC_ADD),
            VectorOp::Subtract => simple(VEC_SUB),
            VectorOp::AddSaturateSigned => simple(VEC_SQADD),
            VectorOp::AddSaturateUnsigned => simple(VEC_UQADD),
            VectorOp::SubtractSaturateSigned => simple(VEC_SQSUB),
            VectorOp::SubtractSaturateUnsigned => simple(VEC_UQSUB),
            VectorOp::Average => simple(VEC_URHADD),
            VectorOp::MultiplyLow => simple(VEC_MUL),
            _ => None,
        };
        if let Some((base, size)) = three_same {
            self.asm.vec_op(base, size, out, a, b);
            return;
        }
        match op {
            // bic computes its first operand & !second: second & !first
            VectorOp::AndNot => self.asm.vec_op(VEC_BIC, 0, out, b, a),
            VectorOp::MultiplyHighSigned | VectorOp::MultiplyHighUnsigned => {
                // 32-bit products of the low and high four words, then their high halves
                let multiply = if op == VectorOp::MultiplyHighSigned {
                    VEC_SMULL
                } else {
                    VEC_UMULL
                };
                self.asm.vec_op(multiply, 1, low, a, b);
                self.asm.vec_op(multiply | VEC_HIGH_HALF, 1, high, a, b);
                self.asm.vec_op(VEC_UZP2, 1, out, low, high);
            }
            VectorOp::MultiplyEvenUnsigned | VectorOp::MultiplyEvenSigned => {
                // the low dword of each quadword, multiplied into the quadword
                let multiply = if op == VectorOp::MultiplyEvenSigned {
                    VEC_SMULL
                } else {
                    VEC_UMULL
                };
                self.asm.vec_unary(VEC_XTN, 2, low, a);
                self.asm.vec_unary(VEC_XTN, 2, high, b);
                self.asm.vec_op(multiply, 2, out, low, high);
            }
            VectorOp::MultiplyAddWords => {
                self.asm.vec_op(VEC_SMULL, 1, low, a, b);
                self.asm.vec_op(VEC_SMULL | VEC_HIGH_HALF, 1, high, a, b);
                self.asm.vec_op(VEC_ADDP, 2, out, low, high);
            }
            VectorOp::ShuffleBytes => {
                let kept = self.constant(VectorConstant::ShuffleIndex);
                self.asm.vec_op(VEC_AND, 0, low, b, kept);
                self.asm.tbl(out, a, low);
            }
            VectorOp::PackSigned | VectorOp::PackUnsigned => {
                let narrow = if op == VectorOp::PackSigned {
                    VEC_SQXTN
                } else {
                    VEC_SQXTUN
                };
                // The first half is written before `b` is read.
                let packed = if out == b { low } else { out };
                // the size is the narrowed lane's
                self.asm.vec_unary(narrow, lane_log2 - 1, packed, a);
                self.asm
                    .vec_unary(narrow | VEC_HIGH_HALF, lane_log2 - 1, packed, b);
                self.copy_vector(out, packed);
            }
            _ => unreachable!("{op:?} is not a lane operation"),
        }
    }

    /// The host vector register that holds 128-bit lane `source.lane` of an operand of a
    /// lane-engine instruction, to read: a register's slot (`EvexForm::first`, or ModRM.rm) or
    /// the memory operand in `MEMORY_LANES`, whose first register stands for them all with
    /// `broadcast`.
    fn operand_lane(
        &mut self,
        insn: &Insn,
        form: &EvexForm,
        source: ShuffleSource,
        broadcast: bool,
    ) -> u32 {
        let register = match source.operand {
            ShuffleOperand::First => form.first(insn),
            ShuffleOperand::Second if insn.md == MODRM_MOD_REGISTER => insn.rm,
            ShuffleOperand::Second if broadcast => return MEMORY_LANES[0],
            ShuffleOperand::Second => return MEMORY_LANES[source.lane as usize],
        };
        self.lane_source(vector_lane_offset(register, source.lane as u32) as u32)
    }

    /// The shuffles, shifts by an immediate and absolute values of the lane engine. Every lane is
    /// computed straight into its slot, unless a later lane reads one that would be overwritten
    /// (the cross-lane vpermq, vperm2i128, vinserti128) or a write mask applies: then all are
    /// computed into v4..v7 first.
    fn lane_rearrange(&mut self, insn: &Insn, form: &EvexForm, lanes: u32, broadcast: bool) {
        let destination = form.destination(insn);
        let sources = |lane: u32| match form.kind {
            EvexKind::Shuffle(Shuffle { sources, .. }) => sources[lane as usize],
            _ => {
                [ShuffleSource {
                    operand: ShuffleOperand::Second,
                    lane: lane as u8,
                }; 2]
            }
        };
        let is_destination = |operand: ShuffleOperand| match operand {
            ShuffleOperand::First => form.first(insn) == destination,
            ShuffleOperand::Second => insn.md == MODRM_MOD_REGISTER && insn.rm == destination,
        };
        let in_place = insn.evex_mask == 0
            && (0..lanes).all(|lane| {
                sources(lane)
                    .iter()
                    .all(|source| source.lane as u32 >= lane || !is_destination(source.operand))
            });
        let mut results = FOUR_RESULTS;
        for lane in 0..lanes {
            let [first, other] = sources(lane);
            let first = self.operand_lane(insn, form, first, broadcast);
            let other = self.operand_lane(insn, form, other, broadcast);
            let result = &mut results[lane as usize];
            if in_place {
                *result = self.lane_destination(vector_lane_offset(destination, lane) as u32);
            }
            let result = *result;
            match form.kind {
                EvexKind::Shuffle(shuffle) => {
                    if lane > 0
                        && shuffle.sources[0] == shuffle.sources[lane as usize]
                        && shuffle.tables[0] == shuffle.tables[lane as usize]
                    {
                        self.copy_vector(result, results[0]);
                        continue;
                    }
                    let mut table = shuffle.tables[lane as usize];
                    if insn.md != MODRM_MOD_REGISTER && !broadcast && form.memory_bytes < XMM_SIZE {
                        // The load cleared what is past the operand, as the table asks for with
                        // explicit zeros: name them alike. A broadcast element fills the lane.
                        for (byte, entry) in table.iter_mut().enumerate() {
                            if *entry >= 2 * XMM_SIZE as u8 && byte as u32 >= form.memory_bytes {
                                *entry = XMM_SIZE as u8 + byte as u8;
                            }
                        }
                    }
                    self.shuffle_bytes(result, first, other, table);
                }
                EvexKind::Shift {
                    shift,
                    element_log2,
                    count,
                } => {
                    let bits = 8 << element_log2;
                    let count = count as u32;
                    match shift {
                        ElementShift::Left => self.asm.vec_shl(result, other, bits, count),
                        ElementShift::RightLogical => self.asm.vec_ushr(result, other, bits, count),
                        ElementShift::RightArithmetic => {
                            self.asm.vec_sshr(result, other, bits, count)
                        }
                    }
                }
                EvexKind::Absolute { lane_log2 } => {
                    self.asm.vec_unary(VEC_ABS, lane_log2, result, other);
                }
                _ => unreachable!("not a rearranging lane form"),
            }
        }
        for lane in 0..lanes {
            self.commit_vector_lane_from(
                results[lane as usize],
                insn,
                form.element_log2,
                destination,
                lane,
            );
        }
    }

    /// Byte `k` of `out` = byte `table[k]` of the 32 bytes `second:first` (`first` low), or zero
    /// past 31: one host instruction when there is one for it (`Permute`), else one and an
    /// insert, a select or a table lookup. `out` may be `first` or `second`, which otherwise
    /// keep their values; `VECTOR_DST`, `VECTOR_SRC` and `VECTOR_TEMPORARY` are scratch.
    fn shuffle_bytes(&mut self, out: u32, first: u32, second: u32, table: [u8; 16]) {
        const DWORD_LOG2: u32 = 2;
        const QWORD_LOG2: u32 = 3;
        let table = table.map(|entry| {
            if entry >= SHUFFLED_ZERO {
                SHUFFLED_ZERO
            } else if first == second {
                entry % XMM_SIZE as u8
            } else {
                entry
            }
        });
        let sources = [first, second];
        if table == [SHUFFLED_ZERO; 16] {
            self.asm.vec_zero(out);
            return;
        }
        if let Some(permute) = Permute::of(&table) {
            self.permute(out, permute, sources);
            return;
        }
        // The low 4 or 8 bytes of a source alone: a scalar move clears the rest.
        for size in [DWORD_LOG2, QWORD_LOG2] {
            let source = table[0] / XMM_SIZE as u8;
            if table.iter().enumerate().all(|(byte, &entry)| {
                if byte < 1 << size {
                    entry == source * XMM_SIZE as u8 + byte as u8
                } else {
                    entry == SHUFFLED_ZERO
                }
            }) {
                self.asm
                    .fmov_scalar(out, sources[source as usize], size == QWORD_LOG2);
                return;
            }
        }
        if let Some((permute, size, element, from)) = Permute::with_insert(&table) {
            let from_register = sources[from as usize / XMM_SIZE as usize];
            let mut index = (from as u32 % XMM_SIZE) >> size;
            let keeps = matches!(permute, Permute::Copy(source) if sources[source as usize] == out);
            let mut built = out;
            if from_register == out && !keeps {
                // The permute overwrites what the insert reads, but may have put it elsewhere.
                let bytes = |index: u32| &table[(index as usize) << size..][..1 << size];
                let copy = (0..XMM_SIZE >> size)
                    .find(|&other| other != element && bytes(other) == bytes(element));
                match copy {
                    Some(copy) => index = copy,
                    None => built = VECTOR_TEMPORARY,
                }
            }
            self.permute(built, permute, sources);
            self.asm
                .ins_element(size, built, element, from_register, index);
            self.copy_vector(out, built);
            return;
        }
        let literal = |this: &mut Self, register: u32, bytes: [u8; 16]| {
            let bits = u128::from_le_bytes(bytes);
            let literal = this.asm.literal_pair(bits as u64, (bits >> 64) as u64);
            this.asm.ldr_q_literal(register, literal);
        };
        let is_blend = (0u8..)
            .zip(&table)
            .all(|(byte, &entry)| entry != SHUFFLED_ZERO && entry % XMM_SIZE as u8 == byte);
        if is_blend {
            let from_second = table.map(|entry| if entry < XMM_SIZE as u8 { 0 } else { u8::MAX });
            if out == first {
                literal(self, VECTOR_TEMPORARY, from_second);
                self.asm.vec_op(VEC_BIT, 0, out, second, VECTOR_TEMPORARY);
            } else if out == second {
                literal(self, VECTOR_TEMPORARY, from_second);
                self.asm.vec_op(VEC_BIF, 0, out, first, VECTOR_TEMPORARY);
            } else {
                literal(self, out, from_second);
                self.asm.vec_op(VEC_BSL, 0, out, second, first);
            }
            return;
        }
        let one_source = |source: u8| {
            table
                .iter()
                .all(|&entry| entry == SHUFFLED_ZERO || entry / XMM_SIZE as u8 == source)
        };
        if let Some(source) = (0..2).find(|&source| one_source(source)) {
            let indices = table.map(|entry| {
                if entry == SHUFFLED_ZERO {
                    entry
                } else {
                    entry % XMM_SIZE as u8
                }
            });
            literal(self, VECTOR_TEMPORARY, indices);
            self.asm
                .tbl(out, sources[source as usize], VECTOR_TEMPORARY);
            return;
        }
        literal(self, VECTOR_TEMPORARY, table);
        self.copy_vector(VECTOR_DST, first);
        self.copy_vector(VECTOR_SRC, second);
        self.asm.tbl2(out, VECTOR_DST, VECTOR_TEMPORARY);
    }

    fn permute(&mut self, out: u32, permute: Permute, sources: [u32; 2]) {
        let source = |this: &mut Self, source: u8| match sources.get(source as usize) {
            Some(&register) => register,
            None => this.constant(VectorConstant::Zero),
        };
        match permute {
            Permute::Copy(from) => {
                let from = source(self, from);
                self.copy_vector(out, from);
            }
            Permute::Extract { low, high, count } => {
                let (low, high) = (source(self, low), source(self, high));
                self.asm.ext_16b(out, low, high, count as u32);
            }
            Permute::Pair {
                pairing,
                size,
                a,
                b,
            } => {
                let (a, b) = (source(self, a), source(self, b));
                self.asm.vec_op(pairing.base(), size as u32, out, a, b);
            }
            Permute::Duplicate {
                size,
                from,
                element,
            } => {
                let from = source(self, from);
                self.asm.dup_element(size as u32, out, from, element as u32);
            }
            Permute::Reverse {
                container,
                size,
                from,
            } => {
                let base = match container {
                    3 => VEC_REV64,
                    2 => VEC_REV32,
                    _ => VEC_REV16,
                };
                let from = source(self, from);
                self.asm.vec_unary(base, size as u32, out, from);
            }
        }
    }

    /// An inline SSE, AVX or AVX-512 instruction (`EvexForm`): whole 128, 256 or 512-bit vectors
    /// processed one 128-bit lane at a time, from the slots of the operands' lanes to the slots
    /// of the destination's (`VectorCache`). A memory operand that is
    /// misaligned (for the aligned moves), misses the TLB or crosses a page, and a failing gate,
    /// run the instruction in the interpreter, which also owns every fault and the partial-write
    /// rules. A masked load reads the whole vector inside the page the TLB vouches for, which
    /// cannot fault, so the elements the mask drops are read and discarded. With `broadcast`
    /// (`vector::evex_broadcast_form`, whose `memory_bytes` is the element) the memory operand
    /// is that one element of `1 << broadcast` bytes, read once into every element of
    /// `MEMORY_LANES[0]`. Returns whether the instruction stores to memory.
    fn evex(
        &mut self,
        insn: &Insn,
        form: EvexForm,
        broadcast: Option<u32>,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let memory = insn.md != MODRM_MOD_REGISTER;
        let lanes = form.bytes / XMM_SIZE;
        let masked = insn.evex_mask != 0;
        let opmask =
            |register: u8| OPMASK_OFFSET + OPMASK_SIZE * (register & OPMASK_REGISTER_MASK) as u32;
        let mut is_store = false;
        if memory && !matches!(form.kind, EvexKind::Move { .. }) {
            if let Some(element_log2) = broadcast {
                self.broadcast_or_vector_memory(
                    insn,
                    true,
                    element_log2,
                    form.memory_bytes,
                    MEMORY_LANES,
                    next_rip,
                    slow,
                );
            } else {
                let aligned = form.aligned_memory();
                let host =
                    self.vector_memory(insn, form.memory_bytes, aligned, false, next_rip, slow);
                self.read_vector(host, form.memory_bytes, &MEMORY_LANES);
            }
        }
        match form.kind {
            EvexKind::Shuffle(_) | EvexKind::Shift { .. } | EvexKind::Absolute { .. } => {
                if masked {
                    self.begin_masked_write(insn, form.element_log2);
                }
                self.lane_rearrange(insn, &form, lanes, broadcast.is_some());
                if !form.keeps_upper_lanes() {
                    self.zero_vector_lanes(form.destination(insn), lanes);
                }
            }
            EvexKind::MaskToGeneral { bits } => {
                self.asm.ldr(VALUE, CPU, opmask(insn.rm));
                if bits < u64::BITS {
                    self.and_constant(VALUE, VALUE, (1 << bits) - 1);
                }
                let size = if bits == u64::BITS { 8 } else { 4 };
                self.write_reg(insn.reg, false, size, VALUE);
            }
            EvexKind::GeneralToMask { bits } => {
                self.read_reg(VALUE, insn.rm & GENERAL_REGISTER_MASK, false);
                if bits < u64::BITS {
                    self.and_constant(VALUE, VALUE, (1 << bits) - 1);
                }
                self.asm.str(VALUE, CPU, opmask(insn.reg));
            }
            EvexKind::BroadcastGeneral => {
                // `dup` ignores the register bits above the element.
                self.read_reg(VALUE, insn.rm & GENERAL_REGISTER_MASK, false);
                let first = self.lane_result(insn, insn.reg, 0, &[], VECTOR_DST);
                self.asm.vec_dup_general(first, VALUE, form.element_log2);
                if masked {
                    self.begin_masked_write(insn, form.element_log2);
                }
                for lane in 0..lanes {
                    self.commit_vector_lane_from(first, insn, form.element_log2, insn.reg, lane);
                }
                self.zero_vector_lanes(insn.reg, lanes);
            }
            EvexKind::MoveMaskBytes => {
                let sources = self.lane_sources(insn.rm, lanes);
                self.gather_signs(&sources[..lanes as usize], 0, false);
                self.write_reg(insn.reg, false, 4, 0);
            }
            EvexKind::Move { load, aligned } => {
                let count = lanes as usize;
                if memory && !load {
                    let host = self.vector_memory(insn, form.bytes, aligned, true, next_rip, slow);
                    let sources = self.lane_sources(insn.reg, lanes);
                    self.write_vector(host, &sources[..count]);
                    is_store = true;
                } else {
                    let (from, to) = if load {
                        (insn.rm, insn.reg)
                    } else {
                        (insn.reg, insn.rm)
                    };
                    let sources = if memory {
                        let host =
                            self.vector_memory(insn, form.bytes, aligned, false, next_rip, slow);
                        let targets = if masked {
                            MEMORY_LANES
                        } else {
                            self.lane_destinations(to, lanes)
                        };
                        self.read_vector(host, form.bytes, &targets[..count]);
                        targets
                    } else {
                        self.lane_sources(from, lanes)
                    };
                    if masked {
                        self.begin_masked_write(insn, form.element_log2);
                    }
                    for (lane, source) in (0..lanes).zip(sources) {
                        self.commit_vector_lane_from(source, insn, form.element_log2, to, lane);
                    }
                    self.zero_vector_lanes(to, lanes);
                }
            }
            EvexKind::Alu { op, lane_log2 } => {
                let mut results = [0; VECTOR_LANES as usize];
                for lane in 0..lanes {
                    let [a, b] = self.lane_operands(insn, &form, lane, broadcast.is_some());
                    let temporary = FOUR_RESULTS[lane as usize];
                    let result = self.lane_result(insn, insn.reg, lane, &[], temporary);
                    self.lane_alu(op, lane_log2, result, a, b);
                    results[lane as usize] = result;
                }
                // After the last operation, whose scratch registers the write mask takes.
                if masked {
                    self.begin_masked_write(insn, form.element_log2);
                }
                for (lane, result) in (0..lanes).zip(results) {
                    self.commit_vector_lane_from(result, insn, form.element_log2, insn.reg, lane);
                }
                if !form.keeps_upper_lanes() {
                    self.zero_vector_lanes(insn.reg, lanes);
                }
            }
            EvexKind::CompareEqualBytes
            | EvexKind::TestBytes
            | EvexKind::TestNotBytes
            | EvexKind::CompareBytes { .. } => {
                for lane in 0..lanes {
                    let [a, b] = self.lane_operands(insn, &form, lane, broadcast.is_some());
                    let out = FOUR_RESULTS[lane as usize];
                    match form.kind {
                        EvexKind::CompareEqualBytes => self.asm.vec_op(VEC_CMEQ, 0, out, a, b),
                        EvexKind::CompareBytes { signed, predicate } => {
                            self.compare_elements(0, signed, predicate, out, a, b)
                        }
                        EvexKind::TestBytes => self.asm.vec_op(VEC_CMTST, 0, out, a, b),
                        _ => {
                            self.asm.vec_op(VEC_CMTST, 0, out, a, b);
                            self.asm.vec_unary(VEC_NOT, 0, out, out);
                        }
                    }
                }
                self.gather_signs(&FOUR_RESULTS[..lanes as usize], 0, true);
                if masked {
                    self.asm.ldr(SCRATCH_A, CPU, opmask(insn.evex_mask));
                    self.asm.and(0, 0, SCRATCH_A, true);
                }
                self.asm.str(0, CPU, opmask(insn.reg));
            }
        }
        self.asm.bind(resume);
        // The slow path's call clobbered host NZCV.
        self.live = None;
        is_store
    }

    /// Both operands' 128-bit `lane` (`operand_lane`).
    fn lane_operands(
        &mut self,
        insn: &Insn,
        form: &EvexForm,
        lane: u32,
        broadcast: bool,
    ) -> [u32; 2] {
        [ShuffleOperand::First, ShuffleOperand::Second].map(|operand| {
            let lane = lane as u8;
            self.operand_lane(insn, form, ShuffleSource { operand, lane }, broadcast)
        })
    }

    /// The memory operand of an EVEX instruction that may broadcast, into `targets`: with
    /// `broadcast` one element of `1 << element_log2` bytes (its disp8 scaled by that) into every
    /// element of the first, else `bytes` bytes. Returns the register each lane of it is in.
    #[allow(clippy::too_many_arguments)]
    fn broadcast_or_vector_memory(
        &mut self,
        insn: &Insn,
        broadcast: bool,
        element_log2: u32,
        bytes: u32,
        targets: [u32; VECTOR_LANES as usize],
        next_rip: u64,
        slow: Label,
    ) -> [u32; VECTOR_LANES as usize] {
        if broadcast {
            self.evex_memory(insn, 1 << element_log2, false, false, next_rip, slow);
            self.asm.ld1r(element_log2, targets[0], SCRATCH_B);
            if self.ordered_memory {
                self.asm.dmb_ishld();
            }
            [targets[0]; VECTOR_LANES as usize]
        } else {
            let host = self.vector_memory(insn, bytes, false, false, next_rip, slow);
            self.read_vector(host, bytes, &targets);
            targets
        }
    }

    /// The second operand's 128-bit `lane` of an EVEX instruction whose first operand is vvvv, to
    /// read: ModRM.rm's lane where it lives, or `memory`'s.
    fn second_operand_lane(
        &mut self,
        insn: &Insn,
        memory: Option<[u32; VECTOR_LANES as usize]>,
        lane: u32,
    ) -> u32 {
        match memory {
            Some(lanes) => lanes[lane as usize],
            None => self.lane_source(vector_lane_offset(insn.rm, lane) as u32),
        }
    }

    /// EVEX compares into an opmask (`MaskCompareForm`): every element of vvvv against ModRM.rm,
    /// memory or a broadcast element, one bit per element gathered a 128-bit lane at a time into
    /// x0, which is ANDed with the write mask (masked-off elements give 0, not the old bit) and
    /// stored to opmask ModRM.reg; bits past the vector length are zero. The floating-point
    /// compares refuse NaN and denormal operands in every element, masked or not, as
    /// `float_vector`'s do, so the relation is ordered and raises nothing under any MXCSR; the
    /// check comes before the opmask is written.
    fn mask_compare(
        &mut self,
        insn: &Insn,
        form: MaskCompareForm,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (slow, resume) = self.evex_entry(VectorGate::Avx512, insn_index, rip);
        let lanes = form.bytes / XMM_SIZE;
        let size = form.element_log2;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let float = matches!(form.predicate, MaskPredicate::Float(_));
        let host_float = float && self.host_float;
        if host_float {
            self.arm_float();
        }
        // The float checks have `MEMORY_LANES`. A lane's result may replace its operand, but not
        // one all lanes share.
        let targets = if form.broadcast {
            [VECTOR_SRC; VECTOR_LANES as usize]
        } else {
            FOUR_RESULTS
        };
        let second = memory.then(|| {
            self.broadcast_or_vector_memory(
                insn,
                form.broadcast,
                size,
                form.bytes,
                targets,
                next_rip,
                slow,
            )
        });
        let float = float && !host_float;
        let double = size == 3;
        if float {
            self.begin_float_checks(double);
        }
        if host_float && insn.evex_mask != 0 {
            self.begin_masked_write(insn, size);
        }
        for lane in 0..lanes {
            let a = self.lane_source(vector_lane_offset(insn.vex_v, lane) as u32);
            let b = self.second_operand_lane(insn, second, lane);
            let out = FOUR_RESULTS[lane as usize];
            match form.predicate {
                MaskPredicate::Integer { signed, predicate } => {
                    self.compare_elements(size, signed, predicate, out, a, b)
                }
                MaskPredicate::Test { negate } => {
                    self.asm.vec_op(VEC_CMTST, size, out, a, b);
                    if negate {
                        self.asm.vec_unary(VEC_NOT, 0, out, out);
                    }
                }
                MaskPredicate::Float(_) if host_float => {
                    let (a, b) = if insn.evex_mask != 0 {
                        self.mask_compare_operands(size, lane, (a, b))
                    } else {
                        (a, b)
                    };
                    self.host_compare(insn.imm as u8, double, false, out, a, b);
                }
                MaskPredicate::Float(relation) => {
                    self.refuse_float_operand(a, double, true);
                    self.refuse_float_operand(b, double, true);
                    // The float size field: 0 singles, 1 doubles.
                    let float_size = size - 2;
                    match relation {
                        CompareRelation::Equal => self.asm.vec_op(VEC_FCMEQ, float_size, out, a, b),
                        CompareRelation::Less => self.asm.vec_op(VEC_FCMGT, float_size, out, b, a),
                        CompareRelation::LessOrEqual => {
                            self.asm.vec_op(VEC_FCMGE, float_size, out, b, a)
                        }
                        CompareRelation::Never => self.asm.vec_zero(out),
                        CompareRelation::NotEqual => {
                            self.asm.vec_op(VEC_FCMEQ, float_size, out, a, b);
                            self.asm.vec_unary(VEC_NOT, 0, out, out);
                        }
                        CompareRelation::GreaterOrEqual => {
                            self.asm.vec_op(VEC_FCMGE, float_size, out, a, b)
                        }
                        CompareRelation::Greater => {
                            self.asm.vec_op(VEC_FCMGT, float_size, out, a, b)
                        }
                        CompareRelation::Always => self.asm.vec_op(VEC_CMEQ, 0, out, a, a),
                    }
                }
            }
        }
        if float {
            self.asm.umaxv_bytes(FLOAT_REFUSED, FLOAT_REFUSED);
            self.asm
                .fmov_general_from_vector(SCRATCH_A, FLOAT_REFUSED, false);
            self.asm.cbnz(SCRATCH_A, slow, true);
        }
        self.gather_signs(&FOUR_RESULTS[..lanes as usize], size, true);
        if insn.evex_mask != 0 {
            self.asm.ldr(
                SCRATCH_A,
                CPU,
                OPMASK_OFFSET + OPMASK_SIZE * insn.evex_mask as u32,
            );
            self.asm.and(0, 0, SCRATCH_A, true);
        }
        self.asm.str(
            0,
            CPU,
            OPMASK_OFFSET + OPMASK_SIZE * (insn.reg & OPMASK_REGISTER_MASK) as u32,
        );
        self.asm.bind(resume);
        self.live = None;
    }

    /// `out` = the bitwise function of `b` and `c` whose truth table is the low four bits of
    /// `table`, bit `(b << 1) | c` (half of a vpternlog immediate). `out` may be either.
    fn two_input_logic(&mut self, table: u8, out: u32, b: u32, c: u32) {
        const NONE: u8 = 0x0;
        const NOR: u8 = 0x1;
        const C_AND_NOT_B: u8 = 0x2;
        const NOT_B: u8 = 0x3;
        const B_AND_NOT_C: u8 = 0x4;
        const NOT_C: u8 = 0x5;
        const XOR: u8 = 0x6;
        const NAND: u8 = 0x7;
        const AND: u8 = 0x8;
        const XNOR: u8 = 0x9;
        const C: u8 = 0xa;
        const C_OR_NOT_B: u8 = 0xb;
        const B: u8 = 0xc;
        const B_OR_NOT_C: u8 = 0xd;
        const OR: u8 = 0xe;
        const TABLE_MASK: u8 = 0xf;
        match table & TABLE_MASK {
            NONE => self.asm.vec_zero(out),
            NOR => {
                self.asm.vec_op(VEC_ORR, 0, out, b, c);
                self.asm.vec_unary(VEC_NOT, 0, out, out);
            }
            C_AND_NOT_B => self.asm.vec_op(VEC_BIC, 0, out, c, b),
            NOT_B => self.asm.vec_unary(VEC_NOT, 0, out, b),
            B_AND_NOT_C => self.asm.vec_op(VEC_BIC, 0, out, b, c),
            NOT_C => self.asm.vec_unary(VEC_NOT, 0, out, c),
            XOR => self.asm.vec_op(VEC_EOR, 0, out, b, c),
            NAND => {
                self.asm.vec_op(VEC_AND, 0, out, b, c);
                self.asm.vec_unary(VEC_NOT, 0, out, out);
            }
            AND => self.asm.vec_op(VEC_AND, 0, out, b, c),
            XNOR => {
                self.asm.vec_op(VEC_EOR, 0, out, b, c);
                self.asm.vec_unary(VEC_NOT, 0, out, out);
            }
            C => self.asm.vec_op(VEC_ORR, 0, out, c, c),
            C_OR_NOT_B => self.asm.vec_op(VEC_ORN, 0, out, c, b),
            B => self.asm.vec_op(VEC_ORR, 0, out, b, b),
            B_OR_NOT_C => self.asm.vec_op(VEC_ORN, 0, out, b, c),
            OR => self.asm.vec_op(VEC_ORR, 0, out, b, c),
            // all ones: cmeq of a register with itself
            _ => self.asm.vec_op(VEC_CMEQ, 0, out, b, b),
        }
    }

    /// vpternlogd/q (`TernaryLogicForm`): the immediate is a truth table indexed by
    /// `(A << 2) | (B << 1) | C`, A the destination's old bit, B vvvv's, C ModRM.rm's (or
    /// memory, or the broadcast element), which `TernaryPlan` finds host instructions for.
    fn ternary_logic(
        &mut self,
        insn: &Insn,
        form: TernaryLogicForm,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (slow, resume) = self.evex_entry(VectorGate::Avx512, insn_index, rip);
        let lanes = form.bytes / XMM_SIZE;
        let memory = (insn.md != MODRM_MOD_REGISTER).then(|| {
            self.broadcast_or_vector_memory(
                insn,
                form.broadcast,
                form.element_log2,
                form.bytes,
                MEMORY_LANES,
                next_rip,
                slow,
            )
        });
        let plan = TernaryPlan::of(form.table, self.sha3);
        let mut results = FOUR_RESULTS;
        for lane in 0..lanes {
            let offset = vector_lane_offset(insn.reg, lane) as u32;
            let b = self.lane_source(vector_lane_offset(insn.vex_v, lane) as u32);
            let c = self.second_operand_lane(insn, memory, lane);
            let a = if insn.evex_mask == 0 {
                self.lane_in_place(offset)
            } else {
                self.lane_source(offset)
            };
            let result = &mut results[lane as usize];
            if insn.evex_mask == 0 && !matches!(plan, TernaryPlan::Split { .. }) {
                *result = a;
            }
            let result = *result;
            self.ternary_lane(plan, result, [a, b, c]);
        }
        self.commit_results(insn, form.element_log2, lanes, results, false);
        self.asm.bind(resume);
        self.live = None;
    }

    /// `out` = the function `plan` was made for of `operands` A, B and C. `out` may be one of
    /// them, except for a `Split`.
    fn ternary_lane(&mut self, plan: TernaryPlan, out: u32, operands: [u32; 3]) {
        let [a, b, c] = operands;
        let operand = |index: u8| operands[index as usize];
        match plan {
            TernaryPlan::WithoutFirst(table) => self.two_input_logic(table, out, b, c),
            TernaryPlan::Select { by, set, clear } => {
                let (by, set, clear) = (operand(by), operand(set), operand(clear));
                if out == clear {
                    self.asm.vec_op(VEC_BIT, 0, out, set, by);
                } else if out == set {
                    self.asm.vec_op(VEC_BIF, 0, out, clear, by);
                } else {
                    self.copy_vector(out, by);
                    self.asm.vec_op(VEC_BSL, 0, out, set, clear);
                }
            }
            TernaryPlan::Xor3 => self.asm.eor3(out, a, b, c),
            TernaryPlan::XorAndNot {
                flipped,
                kept,
                cleared,
            } => self
                .asm
                .bcax(out, operand(flipped), operand(kept), operand(cleared)),
            TernaryPlan::One(step) => {
                self.asm
                    .vec_op(step.op.base(), 0, out, operand(step.x), operand(step.y));
            }
            TernaryPlan::Two {
                first,
                second,
                other,
                other_first,
            } => {
                let between = VECTOR_TEMPORARY;
                let (x, y) = (operand(first.x), operand(first.y));
                self.asm.vec_op(first.op.base(), 0, between, x, y);
                let (x, y) = if other_first {
                    (operand(other), between)
                } else {
                    (between, operand(other))
                };
                self.asm.vec_op(second.base(), 0, out, x, y);
            }
            TernaryPlan::Split {
                where_set,
                where_clear,
            } => {
                self.two_input_logic(where_clear, out, b, c);
                self.two_input_logic(where_set, VECTOR_TEMPORARY, b, c);
                self.asm.vec_op(VEC_BIT, 0, out, VECTOR_TEMPORARY, a);
            }
        }
    }

    /// AES-NI and PCLMULQDQ (`CryptoForm`) on the host's FEAT_AES and FEAT_PMULL
    /// (`host_has_aes`), lane by lane. aarch64
    /// cuts the AES round elsewhere than x86: `aese` adds the key first and then does SubBytes
    /// and ShiftRows, MixColumns being a separate `aesmc`, where aesenc does ShiftRows, SubBytes
    /// and MixColumns and adds the key last. So every round runs `aese`/`aesd` on a zero key and
    /// XORs the guest's key afterwards; feeding it the key directly is right only for a zero key.
    /// aeskeygenassist is `aese` on a zero key, a `tbl` that undoes ShiftRows and picks the
    /// words (`KEY_ASSIST_INDICES`), and the round constant XORed into dwords 1 and 3.
    /// pclmulqdq is `pmull` of the low quadwords or `pmull2` of the high ones, with `ext`
    /// bringing one operand's high quadword down when the selector mixes them.
    fn crypto(&mut self, insn: &Insn, form: CryptoForm, next_rip: u64, insn_index: u32, rip: u64) {
        const ROUND_CONSTANT: u32 = VECTOR_DST;
        const KEY_ASSIST_TABLE: u32 = VECTOR_TEMPORARY;
        const FIRST_HIGH_QUADWORD: u8 = 1 << 0;
        const SECOND_HIGH_QUADWORD: u8 = 1 << 4;
        const QUADWORD_BYTES: u32 = 8;
        const QUADWORD_LOG2: u32 = 3;
        // aeskeygenassist XORs its constant into the low byte of dwords 1 and 3: bit 32 of each
        // quadword.
        const ROUND_CONSTANT_SHIFT: u32 = 32;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let legacy = form.gate == VectorGate::Sse;
        let memory = (insn.md != MODRM_MOD_REGISTER).then(|| {
            let bytes = form.lanes * XMM_SIZE;
            let host = self.vector_memory(insn, bytes, legacy, false, next_rip, slow);
            self.read_vector(host, bytes, &MEMORY_LANES);
            MEMORY_LANES
        });
        let first = if legacy { insn.reg } else { insn.vex_v };
        match form.op {
            CryptoOp::KeyGenerationAssist(constant) => {
                self.asm.mov_imm(VALUE, KEY_ASSIST_INDICES as u64);
                self.asm.fmov_d_x(KEY_ASSIST_TABLE, VALUE);
                self.asm
                    .mov_imm(VALUE, (KEY_ASSIST_INDICES >> u64::BITS) as u64);
                self.asm.ins_d1(KEY_ASSIST_TABLE, VALUE);
                self.asm
                    .mov_imm(VALUE, u64::from(constant) << ROUND_CONSTANT_SHIFT);
                self.asm
                    .vec_dup_general(ROUND_CONSTANT, VALUE, QUADWORD_LOG2);
            }
            CryptoOp::Round(_) | CryptoOp::InverseMixColumns | CryptoOp::CarrylessMultiply(_) => {}
        }
        let mut results = FOUR_RESULTS;
        for lane in 0..form.lanes {
            let second = self.second_operand_lane(insn, memory, lane);
            let state = self.lane_source(vector_lane_offset(first, lane) as u32);
            let zero_key = self.constant(VectorConstant::Zero);
            let read_late = if matches!(form.op, CryptoOp::Round(_)) {
                second
            } else {
                zero_key
            };
            let result = &mut results[lane as usize];
            *result = self.lane_result(insn, insn.reg, lane, &[read_late], *result);
            let result = *result;
            match form.op {
                CryptoOp::Round(opcode) => {
                    self.copy_vector(result, state);
                    if matches!(opcode, AESENC_OPCODE | AESENCLAST_OPCODE) {
                        self.asm.aese(result, zero_key);
                    } else {
                        self.asm.aesd(result, zero_key);
                    }
                    match opcode {
                        AESENC_OPCODE => self.asm.aesmc(result, result),
                        AESDEC_OPCODE => self.asm.aesimc(result, result),
                        _ => {}
                    }
                    self.asm.vec_op(VEC_EOR, 0, result, result, second);
                }
                CryptoOp::InverseMixColumns => self.asm.aesimc(result, second),
                CryptoOp::KeyGenerationAssist(_) => {
                    self.copy_vector(result, second);
                    self.asm.aese(result, zero_key);
                    self.asm.tbl(result, result, KEY_ASSIST_TABLE);
                    self.asm.vec_op(VEC_EOR, 0, result, result, ROUND_CONSTANT);
                }
                CryptoOp::CarrylessMultiply(selector) => {
                    let first_high = selector & FIRST_HIGH_QUADWORD != 0;
                    let second_high = selector & SECOND_HIGH_QUADWORD != 0;
                    if first_high == second_high {
                        self.asm.pmull_quadword(first_high, result, state, second);
                    } else if first_high {
                        self.asm
                            .ext_16b(VECTOR_TEMPORARY, state, state, QUADWORD_BYTES);
                        self.asm
                            .pmull_quadword(false, result, VECTOR_TEMPORARY, second);
                    } else {
                        self.asm
                            .ext_16b(VECTOR_TEMPORARY, second, second, QUADWORD_BYTES);
                        self.asm
                            .pmull_quadword(false, result, state, VECTOR_TEMPORARY);
                    }
                }
            }
        }
        // No write mask (`crypto_form`), so the element size does not matter.
        self.commit_results(insn, 0, form.lanes, results, legacy);
        self.asm.bind(resume);
        self.live = None;
    }

    /// Writes the results of a lane engine instruction from `results` to vector register
    /// ModRM.reg under the write mask (elements of `1 << element_log2` bytes), clearing the rest
    /// of the register unless `keeps_upper_lanes` (legacy SSE). Every check that could send the
    /// instruction to the interpreter must already have been made.
    fn commit_results(
        &mut self,
        insn: &Insn,
        element_log2: u32,
        lanes: u32,
        results: [u32; VECTOR_LANES as usize],
        keeps_upper_lanes: bool,
    ) {
        if insn.evex_mask != 0 {
            self.begin_masked_write(insn, element_log2);
        }
        for (lane, result) in (0..lanes).zip(results) {
            self.commit_vector_lane_from(result, insn, element_log2, insn.reg, lane);
        }
        if !keeps_upper_lanes {
            self.zero_vector_lanes(insn.reg, lanes);
        }
    }

    /// vpsllv/vpsrlv/vpsrav (`VariableShiftForm`): every element of vvvv shifted by the same
    /// element of ModRM.rm (memory, a broadcast element), the whole element being the count.
    /// `ushl`/`sshl` shift by the signed low byte of each element, left when positive, so a
    /// right shift negates the counts, and a count of at least the width, whose low byte means
    /// something else, is caught by an unsigned compare against `width - 1`: zero for the
    /// logical shifts, the sign in every bit for the arithmetic one.
    fn variable_shift(
        &mut self,
        insn: &Insn,
        form: VariableShiftForm,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        /// `width - 1` in every element.
        const LARGEST_COUNT: u32 = 3;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let size = form.element_log2;
        let lanes = form.bytes / XMM_SIZE;
        let memory = (insn.md != MODRM_MOD_REGISTER).then(|| {
            self.broadcast_or_vector_memory(
                insn,
                form.broadcast,
                size,
                form.bytes,
                MEMORY_LANES,
                next_rip,
                slow,
            )
        });
        let element_bits = u8::BITS << size;
        self.asm.mov_imm(VALUE, element_bits as u64 - 1);
        self.asm.vec_dup_general(LARGEST_COUNT, VALUE, size);
        let mut results = FOUR_RESULTS;
        for lane in 0..lanes {
            let value = self.lane_source(vector_lane_offset(insn.vex_v, lane) as u32);
            let counts = self.second_operand_lane(insn, memory, lane);
            let result = &mut results[lane as usize];
            *result = self.lane_result(insn, insn.reg, lane, &[value, counts], *result);
            let result = *result;
            let too_far = VECTOR_DST;
            match form.shift {
                ElementShift::Left => self.asm.vec_op(VEC_USHL, size, result, value, counts),
                ElementShift::RightLogical | ElementShift::RightArithmetic => {
                    let shift = if form.shift == ElementShift::RightLogical {
                        VEC_USHL
                    } else {
                        VEC_SSHL
                    };
                    self.asm.vec_unary(VEC_NEG, size, VECTOR_TEMPORARY, counts);
                    self.asm
                        .vec_op(shift, size, result, value, VECTOR_TEMPORARY);
                }
            }
            self.asm
                .vec_op(VEC_CMHI, size, too_far, counts, LARGEST_COUNT);
            if form.shift == ElementShift::RightArithmetic {
                self.asm
                    .vec_sshr(VECTOR_TEMPORARY, value, element_bits, element_bits - 1);
                self.asm
                    .vec_op(VEC_BIT, 0, result, VECTOR_TEMPORARY, too_far);
            } else {
                self.asm.vec_op(VEC_BIC, 0, result, result, too_far);
            }
        }
        self.commit_results(insn, size, lanes, results, false);
        self.asm.bind(resume);
        self.live = None;
    }

    /// pmovzx/pmovsx (`ExtendForm`): result lane `n` widens source bytes
    /// `n * 16 / ratio..`, brought to the bottom of a register with `ext` and widened by
    /// `ushll`/`sshll` once per doubling. The source is ModRM.rm's low lanes or
    /// `ExtendForm::source_bytes` of memory. The last lane comes first: the source may be the
    /// destination, and no lane reads one above it.
    fn extend(&mut self, insn: &Insn, form: ExtendForm, next_rip: u64, insn_index: u32, rip: u64) {
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let lanes = form.bytes / XMM_SIZE;
        let source_bytes = form.source_bytes();
        let per_lane = XMM_SIZE >> form.ratio_log2();
        let memory = insn.md != MODRM_MOD_REGISTER;
        if memory {
            let host = self.vector_memory(insn, source_bytes, false, false, next_rip, slow);
            self.read_vector(host, source_bytes, &MEMORY_LANES);
        }
        let mut results = FOUR_RESULTS;
        for lane in (0..lanes).rev() {
            let start = lane * per_lane;
            let (piece, offset) = (start / XMM_SIZE, start % XMM_SIZE);
            let mut from = if memory {
                MEMORY_LANES[piece as usize]
            } else {
                self.lane_source(vector_lane_offset(insn.rm, piece) as u32)
            };
            let result = &mut results[lane as usize];
            *result = self.lane_result(insn, insn.reg, lane, &[], *result);
            let result = *result;
            let upper = offset == XMM_HALF;
            if offset != 0 && !upper {
                self.asm.ext_16b(result, from, from, offset);
                from = result;
            }
            for step in 0..form.ratio_log2() {
                self.asm.vec_extend_long(
                    form.signed,
                    form.from_log2 + step,
                    upper && step == 0,
                    result,
                    from,
                );
                from = result;
            }
        }
        self.commit_results(insn, form.to_log2, lanes, results, form.legacy());
        self.asm.bind(resume);
        self.live = None;
    }

    /// pinsrb/w/d/q, pextrb/w/d/q, insertps and extractps (`InsertExtractForm`): one element of
    /// the low 128 bits with `ins`/`umov` (insertps's zero mask as `ins` from `xzr`). An
    /// extract to a general register writes 32 bits, zero-extended (64 for pextrq); one to
    /// memory stores just the element. Returns whether it stored.
    fn insert_extract(
        &mut self,
        insn: &Insn,
        form: InsertExtractForm,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        const DWORDS: u32 = 2;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let element_bytes = 1u8 << form.element_log2;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let vector = vector_lane_offset(form.vector_source(insn), 0) as u32;
        if memory {
            self.evex_memory(
                insn,
                element_bytes as u32,
                false,
                !form.insert,
                next_rip,
                slow,
            );
        }
        if form.insert {
            let register_source = (!memory).then_some(form.vector_element).flatten();
            if register_source.is_some() {
                // insertps from a register, below
            } else if !memory {
                self.load_gpr(VALUE, insn.rm & GENERAL_REGISTER_MASK);
            } else if self.ordered_memory {
                self.load_acquire(VALUE, SCRATCH_B, element_bytes);
            } else {
                match element_bytes {
                    1 => self.asm.ldrb(VALUE, SCRATCH_B, 0),
                    2 => self.asm.ldrh(VALUE, SCRATCH_B, 0),
                    4 => self.asm.ldr_w(VALUE, SCRATCH_B, 0),
                    _ => self.asm.ldr(VALUE, SCRATCH_B, 0),
                }
            }
            let inserted =
                register_source.map(|_| self.lane_source(vector_lane_offset(insn.rm, 0) as u32));
            let written = vector_lane_offset(insn.reg, 0) as u32;
            let old = if form.zero_rest {
                self.constant(VectorConstant::Zero)
            } else {
                self.lane_source(vector)
            };
            let destination = self.lane_destination(written);
            if let (Some(element), Some(inserted)) = (register_source, inserted) {
                let mut from = inserted;
                if inserted == destination && old != destination {
                    from = VECTOR_TEMPORARY;
                    self.copy_vector(from, inserted);
                }
                self.copy_vector(destination, old);
                self.asm
                    .ins_element(DWORDS, destination, form.index, from, element);
            } else {
                self.copy_vector(destination, old);
                self.asm
                    .ins_general(destination, VALUE, form.element_log2, form.index);
            }
            for element in (0..4).filter(|element| form.zero_mask >> element & 1 != 0) {
                self.asm.ins_general(destination, XZR, DWORDS, element);
            }
            if !form.legacy() {
                self.zero_vector_lanes(insn.reg, 1);
            }
        } else {
            let source = self.lane_source(vector);
            self.asm
                .umov_general(VALUE, source, form.element_log2, form.index);
            if !memory {
                let general = if form.general_in_reg {
                    insn.reg
                } else {
                    insn.rm
                };
                // `umov` zero-extends the element to 64 bits, which is the 32-bit write's
                // zero-extension too: the whole register in both cases.
                self.write_reg(general & GENERAL_REGISTER_MASK, false, 8, VALUE);
            } else if self.ordered_memory {
                self.asm.stlr(VALUE, SCRATCH_B, element_bytes);
            } else {
                match element_bytes {
                    1 => self.asm.strb(VALUE, SCRATCH_B, 0),
                    2 => self.asm.strh(VALUE, SCRATCH_B, 0),
                    4 => self.asm.str_w(VALUE, SCRATCH_B, 0),
                    _ => self.asm.str(VALUE, SCRATCH_B, 0),
                }
            }
        }
        self.asm.bind(resume);
        self.live = None;
        memory && !form.insert
    }

    /// movmskps/movmskpd (`FloatMoveMaskForm`): the sign bits of ModRM.rm's singles or doubles
    /// into general register ModRM.reg, zero-extended.
    fn float_move_mask(&mut self, insn: &Insn, form: FloatMoveMaskForm, insn_index: u32, rip: u64) {
        const SINGLES: u32 = 2;
        const DOUBLES: u32 = 3;
        let (_, resume) = self.evex_entry(form.gate, insn_index, rip);
        let element_log2 = if form.double { DOUBLES } else { SINGLES };
        let lanes = form.bytes / XMM_SIZE;
        let sources = self.lane_sources(insn.rm, lanes);
        self.gather_signs(&sources[..lanes as usize], element_log2, false);
        self.write_reg(insn.reg, false, 4, 0);
        self.asm.bind(resume);
        self.live = None;
    }

    /// Branches to `slow` unless MXCSR has every bit of `bits` as in `MXCSR_HOST_EXACT`.
    fn require_mxcsr(&mut self, bits: u32, slow: Label) {
        self.asm.ldr_w(SCRATCH_A, CPU, MXCSR_OFFSET);
        self.and_constant(SCRATCH_A, SCRATCH_A, bits as u64);
        self.asm
            .mov_imm(CALL_TARGET, (MXCSR_HOST_EXACT & bits) as u64);
        self.asm.eor(SCRATCH_A, SCRATCH_A, CALL_TARGET, false);
        self.asm.cbnz(SCRATCH_A, slow, false);
    }

    /// ucomis/comis, cvtsi2ss/sd, cvt(t)ss2si/sd2si, cvtss2sd and cvtsd2ss (`ScalarFloatForm`)
    /// on the host, inside the domain where they raise no MXCSR flag the guest could see and the
    /// host gives the soft engine's bits (see `float_vector`):
    /// - compares and cvtss2sd: operands that are zero or normal (cvtss2sd also infinite), so
    ///   no invalid or denormal flag and nothing to round, under any MXCSR;
    /// - cvtsi2ss/sd: integers the format holds exactly (below 2^24 or 2^53 in magnitude), so
    ///   nothing rounds, under any MXCSR;
    /// - cvttss2si/sd2si: ordinary operands below 2^31 (2^63) in magnitude, which truncate to an
    ///   integer in range; inexact ones raise only the precision flag, so MXCSR must have it
    ///   sticky and masked (RC does not matter);
    /// - cvtss2si/sd2si: the same below 2^30 (2^62), so that rounding up stays in range, with
    ///   the full `MXCSR_HOST_EXACT` (nearest-even);
    /// - cvtsd2ss: an ordinary operand whose rounded result is normal and above the smallest
    ///   normal (no overflow or underflow), with the full `MXCSR_HOST_EXACT`.
    ///
    /// Anything else runs in the interpreter, before anything is written.
    fn scalar_float(
        &mut self,
        insn: &Insn,
        form: ScalarFloatForm,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const DOUBLE_LOG2: u32 = 3;
        const SINGLE_LOG2: u32 = 2;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let memory = insn.md != MODRM_MOD_REGISTER;
        let double = form.double;
        let wide = form.integer_bytes == 8;
        let lane = |register: u8| vector_lane_offset(register, 0) as u32;
        // Whether the source operand's element is a double (cvtsi2ss/sd has none).
        let source_double = match form.op {
            ScalarFloatOp::Widen => false,
            ScalarFloatOp::Narrow => true,
            _ => double,
        };
        if memory {
            self.evex_memory(insn, form.memory_bytes(), false, false, next_rip, slow);
        }
        // The source operand: `VALUE` for cvtsi2ss/sd, else a host vector register.
        let mut source = VECTOR_SRC;
        if form.op == ScalarFloatOp::FromInteger {
            if !memory {
                self.read_reg(VALUE, insn.rm & GENERAL_REGISTER_MASK, false);
            } else if wide {
                self.asm.ldr(VALUE, SCRATCH_B, 0);
            } else {
                self.asm.ldr_w(VALUE, SCRATCH_B, 0);
            }
        } else if memory {
            let log2 = if source_double {
                DOUBLE_LOG2
            } else {
                SINGLE_LOG2
            };
            self.asm.ldr_vector_scalar(log2, VECTOR_SRC, SCRATCH_B, 0);
        } else {
            source = self.lane_source(lane(insn.rm));
        }
        if memory && self.ordered_memory {
            // An acquire (see `ordered_memory`).
            self.asm.dmb_ishld();
        }
        let source_register = (!memory).then_some(insn.rm);
        // The host flags the code after the instruction may use.
        let mut live = None;
        match form.op {
            ScalarFloatOp::Compare { .. } => {
                let first = self.lane_source(lane(insn.reg));
                self.refuse_denormal(first, Some(insn.reg), double, slow);
                self.refuse_denormal(source, source_register, double, slow);
                self.asm.fcmp_scalar(first, source, double);
                // Unordered: PF, and the invalid flag for comis or a signaling NaN.
                self.asm.b_cond(VS, slow);
                // Ordered, so only ZF (equal: Z) and CF (less: N) can be set.
                self.asm.cset(SCRATCH_C, EQ);
                self.asm.cset(VALUE, MI);
                self.asm
                    .add_lsl(VALUE, VALUE, SCRATCH_C, ZF.trailing_zeros());
                self.asm.ldr(SCRATCH_C, CPU, EFLAGS_OFFSET);
                self.and_constant(SCRATCH_C, SCRATCH_C, !ARITH);
                self.asm.orr(SCRATCH_C, SCRATCH_C, VALUE, true);
                self.asm.str(SCRATCH_C, CPU, EFLAGS_OFFSET);
                // `LazyFlagsOp::Eflags` (0): the flags are the ones in `Cpu::eflags`. The size
                // byte above it stays, as `flags::compute` wants a real one for any record.
                self.asm.strb(XZR, CPU, LAZY_OP_OFFSET);
                live = Some(LiveFlags {
                    kind: FlagKind::FloatCompare,
                });
                self.assumptions.float_compare = true;
            }
            ScalarFloatOp::ToInteger { truncate } => {
                if truncate {
                    // Rounds toward zero whatever RC says.
                    self.asm.ldr_w(SCRATCH_A, CPU, MXCSR_OFFSET);
                    self.asm
                        .tst_imm(SCRATCH_A, MXCSR_PRECISION_MASK as u64, false);
                    self.asm.b_cond(EQ, slow);
                } else {
                    self.load_mxcsr_for_rounding(slow);
                }
                // |x| below 2^(bits - 1), or 2^(bits - 2) when rounding can carry it up a unit:
                // the biased exponent from 1 up to one less than that power's, or a zero.
                let limit = 8 * form.integer_bytes - if truncate { 1 } else { 2 };
                let (_, exponent_bits) = float_layout(double);
                let bias = (1 << (exponent_bits - 1)) - 1;
                self.asm.fmov_general_from_vector(VALUE, source, double);
                self.exponent_field(SCRATCH_C, VALUE, double);
                self.asm.sub_imm(SCRATCH_C, SCRATCH_C, 1, false);
                self.asm.cmp_imm(SCRATCH_C, bias + limit - 2, false);
                self.branch_to_float_check(HI, slow, double, FloatCheckKind::Operand);
                self.asm
                    .float_to_signed(VALUE, source, double, wide, truncate);
                let kind = FloatCheckKind::IntegerPrecision { source, wide };
                self.check_precision_flag(double, kind, slow);
                self.write_reg(
                    insn.reg & GENERAL_REGISTER_MASK,
                    false,
                    form.integer_bytes as u8,
                    VALUE,
                );
            }
            ScalarFloatOp::FromInteger | ScalarFloatOp::Widen | ScalarFloatOp::Narrow => {
                match form.op {
                    ScalarFloatOp::FromInteger => {
                        // Exact: |x| <= 2^24 (single) or 2^53 (double), sign-extended first.
                        let exact_bits = if double {
                            f64::MANTISSA_DIGITS
                        } else {
                            f32::MANTISSA_DIGITS
                        };
                        if !wide {
                            self.asm.sxtw(VALUE, VALUE);
                        }
                        if wide || !double {
                            self.asm.mov_imm(CALL_TARGET, 1 << exact_bits);
                            self.asm.add(SCRATCH_A, VALUE, CALL_TARGET, true);
                            self.asm.lsl_imm(CALL_TARGET, CALL_TARGET, 1);
                            self.asm.cmp(SCRATCH_A, CALL_TARGET, true);
                            self.asm.b_cond(HI, slow);
                        }
                        self.asm.scvtf(SCALAR_RESULT, VALUE, double, true);
                    }
                    ScalarFloatOp::Widen => {
                        self.refuse_denormal(source, source_register, false, slow);
                        self.asm.fcvt_scalar(SCALAR_RESULT, source, true);
                        // A NaN keeps its payload by x86's rules, and a signaling one raises.
                        self.asm.fcmp_scalar(SCALAR_RESULT, SCALAR_RESULT, true);
                        self.asm.b_cond(VS, slow);
                    }
                    _ => {
                        self.load_mxcsr_for_rounding(slow);
                        self.refuse_denormal(source, source_register, true, slow);
                        self.asm.fcvt_scalar(SCALAR_RESULT, source, false);
                        // Zero only from a zero: the rule of a quotient and its dividend.
                        let kind = FloatCheckKind::NarrowResult { source };
                        self.check_rounded_result(false, kind, slow);
                        let kind = FloatCheckKind::NarrowPrecision { source };
                        self.check_precision_flag(false, kind, slow);
                    }
                }
                // Element 0 is the result; the rest of the lane is vvvv's (legacy: the
                // destination's own).
                let rest = if form.legacy() { insn.reg } else { insn.vex_v };
                let written_double = form.op != ScalarFloatOp::Narrow && double;
                self.commit_element(insn.reg, rest, written_double);
                if !form.legacy() {
                    self.zero_vector_lanes(insn.reg, 1);
                }
            }
        }
        self.asm.bind(resume);
        self.live = live;
    }

    /// Leaves for `slow` if element 0 of host vector register `operand`, the low lane of guest
    /// register `register` (none for a memory operand), is denormal, unless the block knows.
    fn refuse_denormal(&mut self, operand: u32, register: Option<u8>, double: bool, slow: Label) {
        let facts = register.and_then(|register| {
            self.vector_cache
                .facts_of(vector_lane_offset(register, 0) as u32)
        });
        if let Some(facts) = facts {
            if facts.not_denormal(double) {
                return;
            }
            let register = 1 << register.unwrap();
            if double {
                facts.double_not_denormal = true;
                self.assumptions.doubles |= register;
            } else {
                facts.single_not_denormal = true;
                self.assumptions.singles |= register;
            }
        }
        self.asm.fmov_general_from_vector(VALUE, operand, double);
        self.asm.tst_imm(VALUE, exponent_mask(double), double);
        self.branch_to_float_check(EQ, slow, double, FloatCheckKind::Operand);
    }

    /// `kind` out of line if `condition`, then on here.
    fn branch_to_float_check(
        &mut self,
        condition: u32,
        slow: Label,
        double: bool,
        kind: FloatCheckKind,
    ) {
        let entry = self.asm.label();
        let resume = self.asm.label();
        self.asm.b_cond(condition, entry);
        self.asm.bind(resume);
        self.float_checks.push(FloatCheck {
            entry,
            resume,
            slow,
            double,
            kind,
        });
    }

    /// `SCRATCH_A` = MXCSR, checked for nearest rounding and a masked precision exception.
    fn load_mxcsr_for_rounding(&mut self, slow: Label) {
        self.asm.ldr_w(SCRATCH_A, CPU, MXCSR_OFFSET);
        if !self.vector_cache.mxcsr_control_checked {
            self.check_mxcsr_control(slow);
            self.vector_cache.mxcsr_control_checked = true;
            self.assumptions.mxcsr_control = true;
        }
    }

    /// Goes on for a rounded `SCALAR_RESULT` whose exponent is not one of the two lowest or the
    /// highest, and to `kind` (a `Result`) for the others. The lowest normals go the way of the
    /// denormals: `float_vector` refuses only the smallest of them, but they are as rare.
    fn check_rounded_result(&mut self, double: bool, kind: FloatCheckKind, slow: Label) {
        const LOWEST_EXPONENT: u32 = 2;
        let (_, exponent_bits) = float_layout(double);
        let highest_exponent = (1 << exponent_bits) - 2;
        self.asm
            .fmov_general_from_vector(VALUE, SCALAR_RESULT, double);
        self.exponent_field(VALUE, VALUE, double);
        self.asm.sub_imm(VALUE, VALUE, LOWEST_EXPONENT, false);
        self.asm
            .cmp_imm(VALUE, highest_exponent - LOWEST_EXPONENT, false);
        self.branch_to_float_check(HI, slow, double, kind);
    }

    /// To `kind` if the precision flag is clear in MXCSR, in `SCRATCH_A`.
    fn check_precision_flag(&mut self, double: bool, kind: FloatCheckKind, slow: Label) {
        self.asm
            .tst_imm(SCRATCH_A, MXCSR_PRECISION_FLAG as u64, false);
        self.branch_to_float_check(EQ, slow, double, kind);
    }

    /// xmm `register` = `SCALAR_RESULT` in element 0 below the other elements of xmm `rest`. A
    /// host scalar operation zeroes what is above its result, which saves the merge when those
    /// elements are zero anyway. The result is not denormal, as the fast path knows.
    fn commit_element(&mut self, register: u8, rest: u8, double: bool) {
        let lane = |register: u8| vector_lane_offset(register, 0) as u32;
        let zero_above = self
            .vector_cache
            .facts_of(lane(rest))
            .is_some_and(|facts| facts.zero_above(double));
        if zero_above {
            self.store_lane(SCALAR_RESULT, lane(register));
        } else {
            self.load_lane(VECTOR_DST, lane(rest));
            self.asm
                .insert_low_element(VECTOR_DST, SCALAR_RESULT, double);
            self.store_lane(VECTOR_DST, lane(register));
        }
        if let Some(facts) = self.vector_cache.facts_of(lane(register)) {
            *facts = ElementFacts {
                single_not_denormal: !double,
                double_not_denormal: double,
                zero_above_single: zero_above && !double,
                zero_above_double: zero_above,
            };
            let register = 1 << register;
            if double {
                self.assumptions.doubles |= register;
            } else {
                self.assumptions.singles |= register;
            }
        }
    }

    /// The scalar forms of `float_vector` that round, one element at a time: the same domain,
    /// checked in general registers, which leaves the host's few vector units to the arithmetic
    /// (three checks as vectors took some 20 vector instructions around one `fadd`). What the
    /// block already knows is not checked again (`ElementFacts`): the result of one instruction
    /// is an operand of the next. The unlikely cases that can still be settled here are out of
    /// line (`FloatCheckKind`), among them a clear precision flag, which whole numbers in doubles
    /// (awk, JavaScript) never set: its instruction finds out whether it rounded.
    ///
    /// The host's own flags would not do instead of the checks: `mrs fpsr` waits for the
    /// arithmetic before it and holds up what follows (2.4 ns on an M5, clearing it 10 ns), and
    /// without FPCR.FZ nothing in it tells of a denormal operand.
    fn scalar_arithmetic(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let double = form.double;
        let memory = insn.md != MODRM_MOD_REGISTER;
        if memory {
            self.evex_memory(insn, form.memory_bytes(), false, false, next_rip, slow);
            self.asm
                .ldr_vector_scalar(form.element_log2(), VECTOR_SRC, SCRATCH_B, 0);
        }
        self.load_mxcsr_for_rounding(slow);
        let lane = |register: u8| vector_lane_offset(register, 0) as u32;
        let first_register = form.first(insn);
        let first = self.lane_source(lane(first_register));
        let (second, second_register) = if memory {
            (VECTOR_SRC, None)
        } else {
            (self.lane_source(lane(insn.rm)), Some(insn.rm))
        };
        // A square root has one operand; `first` only gives the elements above the result.
        if form.op != FloatOp::SquareRoot {
            self.refuse_denormal(first, Some(first_register), double, slow);
        }
        self.refuse_denormal(second, second_register, double, slow);
        match form.op {
            FloatOp::Add => self
                .asm
                .float_scalar(FP_ADD, double, SCALAR_RESULT, first, second),
            FloatOp::Subtract => {
                self.asm
                    .float_scalar(FP_SUB, double, SCALAR_RESULT, first, second)
            }
            FloatOp::Multiply => {
                self.asm
                    .float_scalar(FP_MUL, double, SCALAR_RESULT, first, second)
            }
            FloatOp::Divide => self
                .asm
                .float_scalar(FP_DIV, double, SCALAR_RESULT, first, second),
            FloatOp::SquareRoot => self
                .asm
                .float_scalar(FP_SQRT, double, SCALAR_RESULT, second, 0),
            FloatOp::Fused {
                order,
                negate_product,
                negate_addend,
            } => {
                let held = self.lane_source(lane(insn.reg));
                self.refuse_denormal(held, Some(insn.reg), double, slow);
                let (multiplicand, multiplier, addend) = match order {
                    FusedOrder::First => (held, second, first),
                    FusedOrder::Second => (first, held, second),
                    FusedOrder::Third => (first, second, held),
                };
                let base = match (negate_product, negate_addend) {
                    (false, false) => FP_MADD,
                    (true, false) => FP_MSUB,
                    (true, true) => FP_NMADD,
                    (false, true) => FP_NMSUB,
                };
                self.asm.float_fused(
                    base,
                    double,
                    SCALAR_RESULT,
                    multiplicand,
                    multiplier,
                    addend,
                );
            }
            _ => unreachable!("only the forms that round get here"),
        }
        let op = form.op;
        let kind = FloatCheckKind::Result { op, first, second };
        self.check_rounded_result(double, kind, slow);
        let kind = FloatCheckKind::Precision { op, first, second };
        self.check_precision_flag(double, kind, slow);
        if memory && self.ordered_memory {
            // An acquire, as for the other vector loads (see `ordered_memory`).
            self.asm.dmb_ishld();
        }
        // The elements above the result are the first operand's, an FMA's its destination's.
        let rest = if matches!(op, FloatOp::Fused { .. }) {
            insn.reg
        } else {
            first_register
        };
        self.commit_element(insn.reg, rest, double);
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, 1);
        }
        self.asm.bind(resume);
        self.live = None;
    }

    /// Takes the elements of `FLOAT_BELOW` (a result at or below the smallest normal, whose
    /// doubled bits are in `FLOAT_DOUBLED`) back out where the result is a zero that is exact by
    /// construction (`docs/plans/31-host-fpu.md`): it raises nothing on x86 and has the same
    /// sign on every host under nearest-even. The host never flushes, so a sum, difference or
    /// square root is zero only when it is exact; a product or quotient is also zero when it
    /// underflowed past the smallest denormal (UE and PE on x86), so those need a zero factor
    /// or dividend. A zero divisor or an infinite factor with a zero made a NaN, which the
    /// caller refuses whatever this does. An FMA keeps every zero refused: its product can
    /// underflow to nothing on its own.
    fn accept_exact_zeros(&mut self, op: FloatOp, first: u32, second: u32, double: bool) {
        let (lane_bits, integer_size) = if double { (64, 3) } else { (32, 2) };
        let zero_operands: &[u32] = match op {
            FloatOp::Add | FloatOp::Subtract | FloatOp::SquareRoot => &[],
            FloatOp::Multiply => &[first, second],
            FloatOp::Divide => &[first],
            _ => return,
        };
        if zero_operands.is_empty() {
            self.asm
                .vec_unary(VEC_CMEQ_ZERO, integer_size, FLOAT_DOUBLED, FLOAT_DOUBLED);
            self.asm
                .vec_op(VEC_BIC, 0, FLOAT_BELOW, FLOAT_BELOW, FLOAT_DOUBLED);
        }
        for &operand in zero_operands {
            self.asm.vec_shl(FLOAT_DOUBLED, operand, lane_bits, 1);
            self.asm
                .vec_unary(VEC_CMEQ_ZERO, integer_size, FLOAT_DOUBLED, FLOAT_DOUBLED);
            self.asm
                .vec_op(VEC_BIC, 0, FLOAT_BELOW, FLOAT_BELOW, FLOAT_DOUBLED);
        }
    }

    /// Loads the bounds `refuse_float_operand` compares against, for singles or doubles, and
    /// clears `FLOAT_REFUSED`.
    fn begin_float_checks(&mut self, double: bool) {
        let (min_normal, infinity) = if double {
            (DOUBLE_MIN_NORMAL_DOUBLED, DOUBLE_INFINITY_DOUBLED)
        } else {
            let splat = |value: u32| value as u64 * 0x1_0000_0001;
            (
                splat(SINGLE_MIN_NORMAL_DOUBLED),
                splat(SINGLE_INFINITY_DOUBLED),
            )
        };
        let literal = self.asm.literal_pair(min_normal, min_normal);
        self.asm.ldr_q_literal(FLOAT_MIN_NORMAL, literal);
        let literal = self.asm.literal_pair(infinity, infinity);
        self.asm.ldr_q_literal(FLOAT_INFINITY, literal);
        self.asm.vec_zero(FLOAT_REFUSED);
    }

    /// Sets the elements of `FLOAT_REFUSED` where `operand` (singles or doubles) is denormal,
    /// and with `nan` also where it is a NaN (`begin_float_checks` came first). The doubled bit
    /// pattern drops the sign and orders zero, denormals, normals, infinity and NaNs as
    /// unsigned integers.
    fn refuse_float_operand(&mut self, operand: u32, double: bool, nan: bool) {
        let (lane_bits, integer_size) = if double { (64, 3) } else { (32, 2) };
        self.asm.vec_shl(FLOAT_DOUBLED, operand, lane_bits, 1);
        self.asm.vec_op(
            VEC_CMHI,
            integer_size,
            FLOAT_BELOW,
            FLOAT_MIN_NORMAL,
            FLOAT_DOUBLED,
        );
        if nan {
            self.asm.vec_op(
                VEC_CMHI,
                integer_size,
                FLOAT_ABOVE,
                FLOAT_DOUBLED,
                FLOAT_INFINITY,
            );
            self.asm
                .vec_op(VEC_ORR, 0, FLOAT_REFUSED, FLOAT_REFUSED, FLOAT_ABOVE);
        }
        self.asm
            .vec_unary(VEC_CMEQ_ZERO, integer_size, FLOAT_DOUBLED, FLOAT_DOUBLED);
        self.asm
            .vec_op(VEC_BIC, 0, FLOAT_BELOW, FLOAT_BELOW, FLOAT_DOUBLED);
        self.asm
            .vec_op(VEC_ORR, 0, FLOAT_REFUSED, FLOAT_REFUSED, FLOAT_BELOW);
    }

    /// sqrt/add/mul/sub/div and the FMAs ps/pd, min/max and the compares also ss/sd (`FloatForm`;
    /// `scalar_arithmetic` has the scalar forms that round) on the host's own floating point,
    /// inside the host-exact domain of `docs/plans/31-host-fpu.md`, where every host computes the
    /// soft engine's bits: operands that are zero or normal (or, for the rounding operations,
    /// anything whose result is then refused: a NaN or infinite operand always gives a NaN,
    /// infinite or zero result) and, for the rounding ones, results that are normal and above
    /// the smallest normal, under the MXCSR of `MXCSR_HOST_EXACT`. min and max are `fcmgt` and a
    /// select, which is exactly x86's "first < second ? first : second" (a NaN or two zeros give
    /// the second) and raises nothing without NaN or denormal operands, under any MXCSR.
    ///
    /// Every lane is computed and checked before any is written: outside the domain nothing has
    /// happened yet, and the interpreter runs the whole instruction. A scalar form checks
    /// element 0 alone; the other elements of its lanes are whatever the operands held.
    ///
    /// With `broadcast` (`vector::float_broadcast_form`) the memory operand is one element,
    /// read once into every element of `VECTOR_SRC`.
    fn float_vector(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        broadcast: bool,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const RESULT_FIRST: u32 = 4;
        const MIN_NORMAL: u32 = FLOAT_MIN_NORMAL;
        const INFINITY: u32 = FLOAT_INFINITY;
        const REFUSED: u32 = FLOAT_REFUSED;
        const DOUBLED: u32 = FLOAT_DOUBLED;
        const BELOW: u32 = FLOAT_BELOW;
        const ABOVE: u32 = FLOAT_ABOVE;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let rounds = form.op.rounds();
        if rounds {
            self.asm.ldr_w(SCRATCH_A, CPU, MXCSR_OFFSET);
            self.and_constant(SCRATCH_A, SCRATCH_A, MXCSR_HOST_EXACT_BITS as u64);
            self.asm.mov_imm(CALL_TARGET, MXCSR_HOST_EXACT as u64);
            self.asm.eor(SCRATCH_A, SCRATCH_A, CALL_TARGET, false);
            self.asm.cbnz(SCRATCH_A, slow, false);
        }
        let memory = insn.md != MODRM_MOD_REGISTER;
        let integer_size = form.element_log2();
        if memory && broadcast {
            self.evex_memory(insn, 1 << integer_size, false, false, next_rip, slow);
            self.asm.ld1r(integer_size, VECTOR_SRC, SCRATCH_B);
        } else if memory {
            self.evex_memory(
                insn,
                form.memory_bytes(),
                form.aligned_memory(),
                false,
                next_rip,
                slow,
            );
        }
        let double = form.double;
        let (size, lane_bits) = if double { (1, 64) } else { (0, 32) };
        self.begin_float_checks(double);
        // An operand that is denormal (or, for min and max, NaN) is refused.
        let check_operand = |this: &mut Self, operand: u32| {
            this.refuse_float_operand(operand, double, !rounds);
        };
        let lanes = form.bytes / XMM_SIZE;
        let first = form.first(insn);
        let unary = form.op == FloatOp::SquareRoot;
        let fused = matches!(form.op, FloatOp::Fused { .. });
        // The FMA destination is also an operand.
        for lane in 0..lanes {
            let result = RESULT_FIRST + lane;
            // The operands are read where they are, register operands in their cache slots,
            // and never written.
            let a = if !unary || form.scalar {
                self.lane_source(vector_lane_offset(first, lane) as u32)
            } else {
                VECTOR_DST
            };
            let destination = if fused {
                let held = self.lane_source(vector_lane_offset(insn.reg, lane) as u32);
                check_operand(self, held);
                held
            } else {
                VECTOR_TEMPORARY
            };
            let b = if !memory {
                self.lane_source(vector_lane_offset(insn.rm, lane) as u32)
            } else if broadcast {
                VECTOR_SRC
            } else if form.scalar {
                self.asm
                    .ldr_vector_scalar(integer_size, VECTOR_SRC, SCRATCH_B, 0);
                VECTOR_SRC
            } else {
                self.asm.ldr_q(VECTOR_SRC, SCRATCH_B, lane * XMM_SIZE);
                VECTOR_SRC
            };
            if !unary {
                check_operand(self, a);
            }
            check_operand(self, b);
            match form.op {
                FloatOp::Add => self.asm.vec_op(VEC_FADD, size, result, a, b),
                FloatOp::Subtract => self.asm.vec_op(VEC_FSUB, size, result, a, b),
                FloatOp::Multiply => self.asm.vec_op(VEC_FMUL, size, result, a, b),
                FloatOp::Divide => self.asm.vec_op(VEC_FDIV, size, result, a, b),
                FloatOp::SquareRoot => self.asm.vec_unary(VEC_FSQRT, size, result, b),
                // min: a < b ? a : b, the mask b > a; max: a > b ? a : b
                FloatOp::Minimum | FloatOp::Maximum => {
                    let (left, right) = if form.op == FloatOp::Minimum {
                        (b, a)
                    } else {
                        (a, b)
                    };
                    self.asm.vec_op(VEC_FCMGT, size, result, left, right);
                    self.asm.vec_op(VEC_BSL, 0, result, a, b);
                }
                // NaNs and denormals were refused, so the relation is ordered and signals
                // nothing. Integer cmeq of a register with itself is all ones.
                FloatOp::Compare(relation) => match relation {
                    CompareRelation::Equal => self.asm.vec_op(VEC_FCMEQ, size, result, a, b),
                    CompareRelation::Less => self.asm.vec_op(VEC_FCMGT, size, result, b, a),
                    CompareRelation::LessOrEqual => self.asm.vec_op(VEC_FCMGE, size, result, b, a),
                    CompareRelation::Never => self.asm.vec_zero(result),
                    CompareRelation::NotEqual => {
                        self.asm.vec_op(VEC_FCMEQ, size, result, a, b);
                        self.asm.vec_unary(VEC_NOT, 0, result, result);
                    }
                    CompareRelation::GreaterOrEqual => {
                        self.asm.vec_op(VEC_FCMGE, size, result, a, b)
                    }
                    CompareRelation::Greater => self.asm.vec_op(VEC_FCMGT, size, result, a, b),
                    CompareRelation::Always => self.asm.vec_op(VEC_CMEQ, 0, result, a, a),
                },
                // The addend into the result, then `fmla` (+ product) or `fmls` (- product): the
                // exact value of x86's, so the same single rounding. Negating the addend is exact.
                FloatOp::Fused {
                    order,
                    negate_product,
                    negate_addend,
                } => {
                    let (multiplicand, multiplier, addend) = match order {
                        FusedOrder::First => (destination, b, a),
                        FusedOrder::Second => (a, destination, b),
                        FusedOrder::Third => (a, b, destination),
                    };
                    if negate_addend {
                        self.asm.vec_unary(VEC_FNEG, size, result, addend);
                    } else {
                        self.asm.vec_op(VEC_ORR, 0, result, addend, addend);
                    }
                    let accumulate = if negate_product { VEC_FMLS } else { VEC_FMLA };
                    self.asm
                        .vec_op(accumulate, size, result, multiplicand, multiplier);
                }
            }
            if rounds {
                // Refused: zero, denormal or the smallest normal (below or at `MIN_NORMAL`),
                // infinite or NaN (at or above `INFINITY`), except a zero that is exact.
                self.asm.vec_shl(DOUBLED, result, lane_bits, 1);
                self.asm
                    .vec_op(VEC_CMHS, integer_size, BELOW, MIN_NORMAL, DOUBLED);
                self.asm
                    .vec_op(VEC_CMHS, integer_size, ABOVE, DOUBLED, INFINITY);
                self.asm.vec_op(VEC_ORR, 0, REFUSED, REFUSED, ABOVE);
                self.accept_exact_zeros(form.op, a, b, double);
                self.asm.vec_op(VEC_ORR, 0, REFUSED, REFUSED, BELOW);
            }
            if form.scalar {
                // The rest of the destination is the first operand's (`DOUBLED` is free once
                // the result is checked).
                self.asm.vec_op(VEC_ORR, 0, DOUBLED, a, a);
                self.asm.insert_low_element(DOUBLED, result, double);
                self.asm.vec_op(VEC_ORR, 0, result, DOUBLED, DOUBLED);
            }
        }
        if form.scalar {
            self.asm
                .fmov_general_from_vector(SCRATCH_A, REFUSED, double);
        } else {
            self.asm.umaxv_bytes(REFUSED, REFUSED);
            self.asm.fmov_general_from_vector(SCRATCH_A, REFUSED, false);
        }
        self.asm.cbnz(SCRATCH_A, slow, true);
        if memory && self.ordered_memory {
            // An acquire, as for the other vector loads (see `ordered_memory`).
            self.asm.dmb_ishld();
        }
        if insn.evex_mask != 0 {
            self.begin_masked_write(insn, form.element_log2());
        }
        for lane in 0..lanes {
            self.commit_vector_lane_from(
                RESULT_FIRST + lane,
                insn,
                form.element_log2(),
                insn.reg,
                lane,
            );
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, lanes);
        }
        self.asm.bind(resume);
        self.live = None;
    }

    /// cvtdq2ps, cvt(t)ps2dq, cvtdq2pd, cvtps2pd, cvtpd2ps and cvt(t)pd2dq (`ConvertForm`) on
    /// the host, inside the domain where the host's bits and flags are the soft engine's (see
    /// `float_vector` and `scalar_float`):
    /// - cvtdq2pd: always exact, nothing to check;
    /// - cvtps2pd: exact unless an operand is denormal (DE) or NaN (IE for a signaling one, and
    ///   the payload rules), which are refused; infinities convert exactly;
    /// - cvtdq2ps: exact for integers of at most 2^24 in magnitude; a larger one rounds, so it
    ///   needs `MXCSR_HOST_EXACT` (nearest, precision flag sticky and masked);
    /// - cvt(t)ps2dq, cvt(t)pd2dq: operands zero or normal and below 2^31 in magnitude (2^30
    ///   for the rounding double form, which can round up past 2^31 - 1), so no invalid
    ///   result; the result may be inexact, so the precision flag must be sticky and masked,
    ///   and for the rounding forms the rounding nearest;
    /// - cvtpd2ps: operands zero or in [2^-125, 2^127), so the single is normal (strictly above
    ///   the smallest normal, see `float_vector`) and finite, under `MXCSR_HOST_EXACT`.
    ///
    /// Each 128-bit lane of the result is built in v4..v7 and every check is made before the
    /// first one is written; anything refused runs the whole instruction in the interpreter.
    fn float_convert(
        &mut self,
        insn: &Insn,
        form: ConvertForm,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const RESULT_FIRST: u32 = 4;
        const LOW_BOUND: u32 = 16;
        const HIGH_BOUND: u32 = 17;
        const REFUSED: u32 = 18;
        const DOUBLED: u32 = 19;
        const BELOW: u32 = 20;
        const CONVERTED: u32 = 21;
        /// Doubled (sign dropped) bit patterns of the bounds above.
        const SINGLE_TWO_POW_31_DOUBLED: u32 = 0x4f00_0000 << 1;
        const DOUBLE_TWO_POW_31_DOUBLED: u64 = (1023 + 31) << 53;
        const DOUBLE_TWO_POW_30_DOUBLED: u64 = (1023 + 30) << 53;
        const DOUBLE_TWO_POW_MINUS_125_DOUBLED: u64 = (1023 - 125) << 53;
        const DOUBLE_TWO_POW_127_DOUBLED: u64 = (1023 + 127) << 53;
        /// cvtdq2ps converts dwords up to this magnitude exactly.
        const SINGLE_EXACT_INTEGER: u32 = 1 << f32::MANTISSA_DIGITS;
        const SINGLE_LANES: u32 = 0;
        const DOUBLE_LANES: u32 = 1;
        const DWORD_ELEMENTS: u32 = 2;
        const QWORD_ELEMENTS: u32 = 3;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        match form.op {
            ConvertOp::SingleToInt { truncate } | ConvertOp::DoubleToInt { truncate } => {
                let bits = if truncate {
                    MXCSR_PRECISION_FLAG | MXCSR_PRECISION_MASK
                } else {
                    MXCSR_HOST_EXACT_BITS
                };
                self.require_mxcsr(bits, slow);
            }
            ConvertOp::DoubleToSingle => self.require_mxcsr(MXCSR_HOST_EXACT_BITS, slow),
            ConvertOp::IntToSingle | ConvertOp::IntToDouble | ConvertOp::SingleToDouble => {}
        }
        let memory = insn.md != MODRM_MOD_REGISTER;
        if memory {
            let aligned = form.legacy() && form.source_bytes == XMM_SIZE;
            self.evex_memory(insn, form.source_bytes, aligned, false, next_rip, slow);
        }
        let splat_singles = |value: u32| value as u64 * 0x1_0000_0001;
        // The bounds each operand is checked against, as doubled bit patterns of its own
        // width: refused when nonzero and below `LOW_BOUND`, or at or above `HIGH_BOUND`.
        let bounds = match form.op {
            ConvertOp::IntToDouble => None,
            // Signed integer bounds, not bit patterns: refused below -2^24 or above 2^24.
            ConvertOp::IntToSingle => Some((
                splat_singles(SINGLE_EXACT_INTEGER.wrapping_neg()),
                splat_singles(SINGLE_EXACT_INTEGER),
            )),
            ConvertOp::SingleToDouble => Some((
                splat_singles(SINGLE_MIN_NORMAL_DOUBLED),
                // Infinity converts exactly: only NaNs are above it.
                splat_singles(SINGLE_INFINITY_DOUBLED + 1),
            )),
            ConvertOp::SingleToInt { .. } => Some((
                splat_singles(SINGLE_MIN_NORMAL_DOUBLED),
                splat_singles(SINGLE_TWO_POW_31_DOUBLED),
            )),
            ConvertOp::DoubleToInt { truncate } => Some((
                DOUBLE_MIN_NORMAL_DOUBLED,
                if truncate {
                    DOUBLE_TWO_POW_31_DOUBLED
                } else {
                    DOUBLE_TWO_POW_30_DOUBLED
                },
            )),
            ConvertOp::DoubleToSingle => {
                Some((DOUBLE_TWO_POW_MINUS_125_DOUBLED, DOUBLE_TWO_POW_127_DOUBLED))
            }
        };
        if let Some((low, high)) = bounds {
            let literal = self.asm.literal_pair(low, low);
            self.asm.ldr_q_literal(LOW_BOUND, literal);
            let literal = self.asm.literal_pair(high, high);
            self.asm.ldr_q_literal(HIGH_BOUND, literal);
        }
        self.asm.vec_zero(REFUSED);
        let source_is_double = matches!(
            form.op,
            ConvertOp::DoubleToSingle | ConvertOp::DoubleToInt { .. }
        );
        let (source_elements, source_bits) = if source_is_double {
            (QWORD_ELEMENTS, 64)
        } else {
            (DWORD_ELEMENTS, 32)
        };
        // Loads the `index`th `bytes`-long piece of the source into `VECTOR_SRC` (a piece of 8
        // bytes into its low half, the rest zeroed) and checks it.
        let load = |this: &mut Self, index: u32, bytes: u32| {
            if bytes == XMM_SIZE {
                if memory {
                    this.asm.ldr_q(VECTOR_SRC, SCRATCH_B, index * XMM_SIZE);
                } else {
                    this.load_lane(VECTOR_SRC, vector_lane_offset(insn.rm, index) as u32);
                }
            } else if memory {
                this.asm
                    .ldr_vector_scalar(QWORD_ELEMENTS, VECTOR_SRC, SCRATCH_B, index * bytes);
            } else {
                let lane = index * bytes / XMM_SIZE;
                let source = this.lane_source(vector_lane_offset(insn.rm, lane) as u32);
                this.asm
                    .dup_element(QWORD_ELEMENTS, VECTOR_SRC, source, index % 2);
            }
            match form.op {
                ConvertOp::IntToDouble => {}
                ConvertOp::IntToSingle => {
                    this.asm
                        .vec_op(VEC_CMGT, source_elements, BELOW, VECTOR_SRC, HIGH_BOUND);
                    this.asm.vec_op(VEC_ORR, 0, REFUSED, REFUSED, BELOW);
                    this.asm
                        .vec_op(VEC_CMGT, source_elements, BELOW, LOW_BOUND, VECTOR_SRC);
                    this.asm.vec_op(VEC_ORR, 0, REFUSED, REFUSED, BELOW);
                }
                _ => {
                    this.asm.vec_shl(DOUBLED, VECTOR_SRC, source_bits, 1);
                    this.asm
                        .vec_op(VEC_CMHS, source_elements, BELOW, DOUBLED, HIGH_BOUND);
                    this.asm.vec_op(VEC_ORR, 0, REFUSED, REFUSED, BELOW);
                    this.asm
                        .vec_op(VEC_CMHI, source_elements, BELOW, LOW_BOUND, DOUBLED);
                    this.asm
                        .vec_unary(VEC_CMEQ_ZERO, source_elements, DOUBLED, DOUBLED);
                    this.asm.vec_op(VEC_BIC, 0, BELOW, BELOW, DOUBLED);
                    this.asm.vec_op(VEC_ORR, 0, REFUSED, REFUSED, BELOW);
                }
            }
        };
        let result_lanes = form.destination_bytes.div_ceil(XMM_SIZE);
        for lane in 0..result_lanes {
            let result = RESULT_FIRST + lane;
            match form.op {
                ConvertOp::IntToSingle => {
                    load(self, lane, XMM_SIZE);
                    self.asm
                        .vec_unary(VEC_SCVTF, SINGLE_LANES, result, VECTOR_SRC);
                }
                ConvertOp::SingleToInt { truncate } => {
                    load(self, lane, XMM_SIZE);
                    let convert = if truncate { VEC_FCVTZS } else { VEC_FCVTNS };
                    self.asm
                        .vec_unary(convert, SINGLE_LANES, result, VECTOR_SRC);
                }
                ConvertOp::IntToDouble => {
                    load(self, lane, XMM_SIZE / 2);
                    self.asm
                        .vec_unary(VEC_SXTL_DWORDS, 0, CONVERTED, VECTOR_SRC);
                    self.asm
                        .vec_unary(VEC_SCVTF, DOUBLE_LANES, result, CONVERTED);
                }
                ConvertOp::SingleToDouble => {
                    load(self, lane, XMM_SIZE / 2);
                    self.asm.vec_unary(VEC_FCVTL, 0, result, VECTOR_SRC);
                }
                ConvertOp::DoubleToSingle | ConvertOp::DoubleToInt { .. } => {
                    // Two source lanes make one result lane: the first into its low half (the
                    // high half zeroed), the second, if the source has one, into its high half.
                    for half in 0..2 {
                        let index = lane * 2 + half;
                        if index * XMM_SIZE >= form.source_bytes {
                            break;
                        }
                        load(self, index, XMM_SIZE);
                        let upper = if half == 1 { VEC_UPPER_HALF } else { 0 };
                        match form.op {
                            ConvertOp::DoubleToInt { truncate } => {
                                let convert = if truncate { VEC_FCVTZS } else { VEC_FCVTNS };
                                self.asm
                                    .vec_unary(convert, DOUBLE_LANES, CONVERTED, VECTOR_SRC);
                                self.asm.vec_unary(
                                    VEC_XTN | upper,
                                    DWORD_ELEMENTS,
                                    result,
                                    CONVERTED,
                                );
                            }
                            _ => self.asm.vec_unary(VEC_FCVTN | upper, 0, result, VECTOR_SRC),
                        }
                    }
                }
            }
        }
        self.asm.umaxv_bytes(REFUSED, REFUSED);
        self.asm.fmov_general_from_vector(SCRATCH_A, REFUSED, false);
        if form.op == ConvertOp::IntToSingle {
            // Large integers round: allowed under `MXCSR_HOST_EXACT` only.
            let exact = self.asm.label();
            self.asm.cbz(SCRATCH_A, exact, false);
            self.require_mxcsr(MXCSR_HOST_EXACT_BITS, slow);
            self.asm.bind(exact);
        } else {
            self.asm.cbnz(SCRATCH_A, slow, true);
        }
        if memory && self.ordered_memory {
            // An acquire, as for the other vector loads (see `ordered_memory`).
            self.asm.dmb_ishld();
        }
        for lane in 0..result_lanes {
            self.commit_vector_lane_from(RESULT_FIRST + lane, insn, DWORD_ELEMENTS, insn.reg, lane);
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, result_lanes);
        }
        self.asm.bind(resume);
        self.live = None;
    }

    /// A 128-bit whole-register move (`VectorMove`). The fast path needs the memory operand
    /// inside one page and, for the aligned forms, 16-byte aligned; anything else, and the SSE
    /// gate (#UD/#NM) failing, runs the instruction in the interpreter so faults and the
    /// partial-store rules (`Cpu::write128` probes both pages first) stay in one place. Returns
    /// whether the instruction stores to memory (the caller then polls for self-modifying code).
    fn vector_move(
        &mut self,
        insn: &Insn,
        form: VectorMove,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = |reg: u8| XMM_OFFSET + XMM_SIZE * reg as u32;
        let memory_is_store = !form.load;
        if insn.md == MODRM_MOD_REGISTER {
            // The register form: movaps xmm1, xmm2 and friends copy the whole register.
            let (from, to) = if form.load {
                (insn.rm, insn.reg)
            } else {
                (insn.reg, insn.rm)
            };
            let source = self.lane_source(xmm(from));
            let facts = self.vector_cache.facts_of(xmm(from)).copied();
            self.store_lane(source, xmm(to));
            if let (Some(to), Some(facts)) = (self.vector_cache.facts_of(xmm(to)), facts) {
                *to = facts;
            }
            self.asm.bind(resume);
            self.live = None;
            return false;
        }
        let host = self.vector_memory(
            insn,
            XMM_SIZE,
            form.aligned,
            memory_is_store,
            next_rip,
            slow,
        );
        let register = xmm(insn.reg);
        if memory_is_store {
            let source = self.lane_source(register);
            self.write_vector(host, &[source]);
        } else {
            let destination = self.lane_destination(register);
            self.read_vector(host, XMM_SIZE, &[destination]);
        }
        self.asm.bind(resume);
        // The slow path's call clobbered host NZCV.
        self.live = None;
        memory_is_store
    }

    /// A lane-wise integer vector instruction (`VectorAlu`) on xmm registers, the source being a
    /// register or a 16-byte aligned memory operand (misaligned, page-crossing and gate failures
    /// run in the interpreter, as for `vector_move`). Register operands come from the vector
    /// cache (`VectorCache`).
    fn vector_alu(
        &mut self,
        insn: &Insn,
        form: VectorAlu,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = |reg: u8| XMM_OFFSET + XMM_SIZE * reg as u32;
        if form.op == VectorOp::MoveMask {
            let source = self.lane_source(xmm(insn.rm));
            self.gather_signs(&[source], 0, false);
            self.write_reg(insn.reg, false, 4, 0);
            self.asm.bind(resume);
            self.live = None;
            return false;
        }
        let first = self.lane_source(xmm(insn.reg));
        let second = self.aligned_operand(insn, next_rip, slow);
        let destination = self.lane_destination(xmm(insn.reg));
        self.lane_alu(form.op, form.lane_log2, destination, first, second);
        self.asm.bind(resume);
        self.live = None;
        false
    }

    /// The second operand of a legacy SSE instruction, to read: xmm ModRM.rm's slot, or the 16
    /// bytes of memory, which must be aligned (else the interpreter raises #GP), in `VECTOR_SRC`.
    fn aligned_operand(&mut self, insn: &Insn, next_rip: u64, slow: Label) -> u32 {
        if insn.md == MODRM_MOD_REGISTER {
            return self.lane_source(vector_lane_offset(insn.rm, 0) as u32);
        }
        let host = self.vector_memory(insn, XMM_SIZE, true, false, next_rip, slow);
        self.read_vector(host, XMM_SIZE, &[VECTOR_SRC]);
        VECTOR_SRC
    }

    /// An `MmxForm`. The mm registers are the low 8 bytes of the 10-byte `Cpu::st` entries,
    /// whose offsets are not multiples of 8, so they move through register-offset loads and
    /// stores. Values go through general registers, and through v0 and v1 for the lane forms;
    /// the vector cache holds xmm registers only and stays as it is. Memory operands take the
    /// TLB probe at any alignment, as `partial_move`'s. Returns whether it stores to memory.
    fn mmx(
        &mut self,
        insn: &Insn,
        form: MmxForm,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        const MMX_REGISTER_MASK: u8 = 7;
        const X87_REGISTER_BYTES: u32 = 10;
        const QUADWORD_BYTES: u32 = 8;
        const MMX_EXPONENT_FIELD: u64 = 0xffff;
        const FSW_TOP_MASK: u64 = 7 << 11;
        const ALL_X87_REGISTERS_VALID: u64 = 0xff;
        const WORD_BITS: u32 = 16;
        let (slow, resume) = self.evex_entry(VectorGate::Mmx, insn_index, rip);
        let mm = |reg: u8| ST_OFFSET + X87_REGISTER_BYTES * (reg & MMX_REGISTER_MASK) as u32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let bytes = form.memory_bytes(insn);
        let stores = memory && form.stores();
        // SCRATCH_C holds Cpu offsets for the register-offset accesses.
        let load_mm = |this: &mut Self, rt: u32, reg: u8| {
            this.asm.mov_imm(SCRATCH_C, mm(reg) as u64);
            this.asm
                .ldr_r(rt, CPU, SCRATCH_C, QUADWORD_BYTES as u8, false);
        };
        if memory {
            let host = self.host_address(insn, next_rip, bytes, stores, 1, slow);
            self.finish_host_address(host);
        }
        // The r/m operand into `rt`, zero-extended from its size: memory, or an mm register
        // (`FromGeneral`: a general one).
        let load_source = |this: &mut Self, rt: u32| {
            if memory {
                this.asm.ldr_r(rt, SCRATCH_B, XZR, bytes, false);
                if this.ordered_memory {
                    // An acquire (see `ordered_memory`).
                    this.asm.dmb_ishld();
                }
            } else if form == MmxForm::FromGeneral {
                this.load_gpr(rt, insn.rm);
                if bytes == 4 {
                    this.asm.ubfx(rt, rt, 0, u32::BITS, true);
                }
            } else {
                load_mm(this, rt, insn.rm);
            }
        };
        // The mm register written, if any, and its new value in VALUE.
        let mut written = None;
        match form {
            MmxForm::Load | MmxForm::FromGeneral => {
                load_source(self, VALUE);
                written = Some(insn.reg);
            }
            MmxForm::Store | MmxForm::ToGeneral => {
                load_mm(self, VALUE, insn.reg);
                if memory {
                    if self.ordered_memory {
                        // A release (see `ordered_memory`).
                        self.asm.dmb_ish();
                    }
                    self.asm.str_r(VALUE, SCRATCH_B, XZR, bytes);
                } else if form == MmxForm::ToGeneral {
                    if bytes == 4 {
                        self.asm.ubfx(VALUE, VALUE, 0, u32::BITS, true);
                    }
                    self.store_gpr(insn.rm, VALUE);
                } else {
                    written = Some(insn.rm);
                }
            }
            MmxForm::Alu(alu) => {
                load_mm(self, VALUE, insn.reg);
                load_source(self, SCRATCH_A);
                self.asm.fmov_d_x(VECTOR_DST, VALUE);
                self.asm.fmov_d_x(VECTOR_SRC, SCRATCH_A);
                self.lane_alu(alu.op, alu.lane_log2, VECTOR_DST, VECTOR_DST, VECTOR_SRC);
                self.asm.fmov_general_from_vector(VALUE, VECTOR_DST, true);
                written = Some(insn.reg);
            }
            MmxForm::UnpackLow(lane_log2) => {
                load_mm(self, VALUE, insn.reg);
                load_source(self, SCRATCH_A);
                self.asm.fmov_d_x(VECTOR_DST, VALUE);
                self.asm.fmov_d_x(VECTOR_SRC, SCRATCH_A);
                // Only the low 4 bytes of each feed the low 8 of the result.
                self.asm
                    .vec_op(VEC_ZIP1, lane_log2, VECTOR_DST, VECTOR_DST, VECTOR_SRC);
                self.asm.fmov_general_from_vector(VALUE, VECTOR_DST, true);
                written = Some(insn.reg);
            }
            MmxForm::ShuffleWords => {
                load_source(self, SCRATCH_A);
                let selectors = insn.imm as u8 as u32;
                for word in 0..4 {
                    let selected = (selectors >> (2 * word)) & 3;
                    self.asm
                        .ubfx(SCRATCH_C, SCRATCH_A, WORD_BITS * selected, WORD_BITS, true);
                    self.asm
                        .bfi(VALUE, SCRATCH_C, WORD_BITS * word, WORD_BITS, true);
                }
                written = Some(insn.reg);
            }
        }
        if let Some(reg) = written {
            self.asm.mov_imm(SCRATCH_C, mm(reg) as u64);
            self.asm.str_r(VALUE, CPU, SCRATCH_C, QUADWORD_BYTES as u8);
            self.asm
                .mov_imm(SCRATCH_C, (mm(reg) + QUADWORD_BYTES) as u64);
            self.asm.mov_imm(VALUE, MMX_EXPONENT_FIELD);
            self.asm.str_r(VALUE, CPU, SCRATCH_C, 2);
        }
        // MMX state: TOP = 0 and every tag valid (`Cpu::mmx_enter`), after the memory access.
        self.load_cpu_field(SCRATCH_A, FSW_OFFSET, 2);
        self.and_constant(SCRATCH_A, SCRATCH_A, !FSW_TOP_MASK);
        self.asm.mov_imm(SCRATCH_C, FSW_OFFSET as u64);
        self.asm.str_r(SCRATCH_A, CPU, SCRATCH_C, 2);
        self.asm.mov_imm(SCRATCH_A, ALL_X87_REGISTERS_VALID);
        self.asm.mov_imm(SCRATCH_C, FTW_OFFSET as u64);
        self.asm.str_r(SCRATCH_A, CPU, SCRATCH_C, 2);
        self.asm.bind(resume);
        self.live = None;
        stores
    }

    /// psrlq/psllq (`ushr`/`shl` of the two quadwords) and psrldq/pslldq (`ext` against a zero
    /// vector) of xmm `rm` by an immediate. A count of 0 leaves the register as it is, one past
    /// the width clears it; neither is encodable as a NEON shift, so both are decided here.
    fn vector_shift(
        &mut self,
        insn: &Insn,
        shift: VectorShift,
        count: u8,
        insn_index: u32,
        rip: u64,
    ) {
        const QUADWORD_BITS: u32 = 64;
        let (_, resume) = self.sse_entry(insn_index, rip);
        let xmm = XMM_OFFSET + XMM_SIZE * insn.rm as u32;
        let count = count as u32;
        if shift.clears(count as u8) {
            self.vector_cache.lanes.set_zero(xmm);
            if let Some(facts) = self.vector_cache.facts_of(xmm) {
                *facts = ElementFacts::default();
            }
        } else if count != 0 {
            let source = self.lane_source(xmm);
            let zero = match shift {
                VectorShift::RightBytes | VectorShift::LeftBytes => {
                    self.constant(VectorConstant::Zero)
                }
                _ => source,
            };
            let destination = self.lane_destination(xmm);
            match shift {
                VectorShift::RightQuadwords => {
                    self.asm.vec_ushr(destination, source, QUADWORD_BITS, count)
                }
                VectorShift::LeftQuadwords => {
                    self.asm.vec_shl(destination, source, QUADWORD_BITS, count)
                }
                // bytes count..16 of the source, then zeros
                VectorShift::RightBytes => self.asm.ext_16b(destination, source, zero, count),
                // `count` zero bytes, then bytes 0..16 - count of the source
                VectorShift::LeftBytes => {
                    self.asm
                        .ext_16b(destination, zero, source, XMM_SIZE - count)
                }
            }
        }
        self.asm.bind(resume);
        self.live = None;
    }

    /// movq xmm/m64, xmm (`is_movq_store`): the low quadword of xmm `reg` to memory inside one
    /// page (no alignment rule; a miss or a page crossing runs in the interpreter), or to xmm `rm`
    /// with its high quadword cleared. Returns whether it stores to memory.
    fn movq_store(&mut self, insn: &Insn, next_rip: u64, insn_index: u32, rip: u64) -> bool {
        const QUADWORD_BYTES: u8 = 8;
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = |reg: u8| XMM_OFFSET + XMM_SIZE * reg as u32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        if memory {
            let host = self.host_address(insn, next_rip, QUADWORD_BYTES, true, 1, slow);
            self.finish_host_address(host);
            self.tlb_probe_alignment(SCRATCH_B, None, QUADWORD_BYTES, slow);
            let source = self.lane_source(xmm(insn.reg));
            if self.ordered_memory {
                self.asm.fmov_general_from_vector(VALUE, source, true);
                self.asm.stlr(VALUE, SCRATCH_B, QUADWORD_BYTES);
            } else {
                self.asm
                    .str_vector_scalar(QUADWORD_BYTES.trailing_zeros(), source, SCRATCH_B, 0);
            }
        } else {
            let source = self.lane_source(xmm(insn.reg));
            let destination = self.lane_destination(xmm(insn.rm));
            self.asm.fmov_scalar(destination, source, true);
            self.lane_zero_above(xmm(insn.rm), true);
        }
        self.asm.bind(resume);
        self.live = None;
        memory
    }

    /// A `PartialMove`: 4 or 8 bytes between part of an xmm register and memory (one access
    /// through the TLB probe, any alignment that stays in the page) or another xmm register,
    /// behind the SSE gate.
    fn partial_move(
        &mut self,
        insn: &Insn,
        form: PartialMove,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = |reg: u8| XMM_OFFSET + XMM_SIZE * reg as u32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let bytes = form.bytes;
        let load = |this: &mut Self, rt: u32, base: u32, offset: u32| {
            if bytes == 8 {
                this.asm.ldr(rt, base, offset);
            } else {
                this.asm.ldr_w(rt, base, offset);
            }
        };
        if memory {
            // Plain accesses with barriers below, at any alignment: glibc's movlpd/movhpd and
            // movsd operands often are not.
            let host = self.host_address(insn, next_rip, bytes, form.from_register, 1, slow);
            self.finish_host_address(host);
        }
        let double = bytes == 8;
        if memory && form.from_register {
            const QWORD_LOG2: u32 = 3;
            let source = self.lane_source(xmm(insn.reg));
            if self.ordered_memory {
                // A release (see `ordered_memory`).
                self.asm.dmb_ish();
            }
            if form.offset == 0 {
                self.asm
                    .str_vector_scalar(bytes.trailing_zeros(), source, SCRATCH_B, 0);
            } else {
                self.asm
                    .umov_general(VALUE, source, QWORD_LOG2, form.offset as u32 / XMM_HALF);
                self.asm.str(VALUE, SCRATCH_B, 0);
            }
        } else if memory {
            // Whole lanes through the cache: writing part of one in `Cpu` would make the next
            // read of it wait for both stores.
            let destination = xmm(insn.reg);
            if form.zero_rest {
                let whole = self.lane_destination(destination);
                self.asm
                    .ldr_vector_scalar(bytes.trailing_zeros(), whole, SCRATCH_B, 0);
            } else {
                load(self, VALUE, SCRATCH_B, 0);
            }
            if self.ordered_memory {
                // An acquire (see `ordered_memory`).
                self.asm.dmb_ishld();
            }
            if !form.zero_rest {
                const QWORD_LOG2: u32 = 3;
                let index = form.offset as u32 / XMM_HALF;
                let lane = self.lane_in_place(destination);
                self.asm.ins_general(lane, VALUE, QWORD_LOG2, index);
            }
            if form.zero_rest {
                self.lane_zero_above(destination, double);
            }
        } else {
            let (from, to) = if form.from_register {
                (insn.reg, insn.rm)
            } else {
                (insn.rm, insn.reg)
            };
            let source = self.lane_source(xmm(from));
            let known = self
                .vector_cache
                .facts_of(xmm(from))
                .is_some_and(|facts| facts.not_denormal(double));
            let zero_above = form.zero_rest
                || self
                    .vector_cache
                    .facts_of(xmm(to))
                    .is_some_and(|facts| facts.zero_above(double));
            if form.zero_rest {
                let destination = self.lane_destination(xmm(to));
                self.asm.fmov_scalar(destination, source, double);
            } else {
                let destination = self.lane_in_place(xmm(to));
                self.asm.insert_low_element(destination, source, double);
            }
            if let Some(facts) = self.vector_cache.facts_of(xmm(to)) {
                *facts = ElementFacts {
                    single_not_denormal: known && !double,
                    double_not_denormal: known && double,
                    zero_above_single: zero_above && !double,
                    zero_above_double: zero_above,
                };
            }
        }
        self.asm.bind(resume);
        self.live = None;
        memory && form.from_register
    }

    /// A `WholeVector` instruction (the SHA extensions, pshufd, palignr, pshufb), the source being
    /// a register or a 16-byte aligned memory operand with the fallbacks of `vector_alu`. palignr,
    /// pshufd and pshufb are one NEON permute; sha256msg1 and sha256msg2 are the host's own SHA-256
    /// schedule instructions where the build targets them (`sha2`, which every Apple Silicon has).
    /// sha256rnds2 is made of the host's four-round instructions (`sha256_rounds`). The rest
    /// (SHA-1, or all of SHA on a build without `sha2`) load the source into argument registers
    /// and call `helper_whole_vector`, which skips the interpreter's decode and dispatch.
    fn whole_vector(
        &mut self,
        insn: &Insn,
        form: WholeVector,
        next_rip: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        const PACKED_ARGUMENT: u32 = 1;
        const SOURCE_LOW_ARGUMENT: u32 = 2;
        const SOURCE_HIGH_ARGUMENT: u32 = 3;
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = |reg: u8| XMM_OFFSET + XMM_SIZE * reg as u32;
        let is_register = insn.md == MODRM_MOD_REGISTER;
        // Every one of these needs a 16-byte aligned memory operand (legacy SSE).
        let memory =
            (!is_register).then(|| self.vector_memory(insn, XMM_SIZE, true, false, next_rip, slow));
        let native = matches!(
            form.op,
            WholeVectorOp::ShuffleDwords | WholeVectorOp::AlignRight | WholeVectorOp::ShuffleBytes
        ) || (cfg!(target_feature = "sha2")
            && matches!(
                form.op,
                WholeVectorOp::Sha256Rounds2
                    | WholeVectorOp::Sha256Message1
                    | WholeVectorOp::Sha256Message2
            ));
        if !native {
            // The helper reads and writes the registers in `Cpu`.
            self.forget_vector_registers();
            if let Some(host) = memory {
                self.finish_host_address(host);
                self.asm
                    .ldp_off(SOURCE_LOW_ARGUMENT, SOURCE_HIGH_ARGUMENT, SCRATCH_B, 0);
                if self.ordered_memory {
                    // An acquire, as for `vector_move`.
                    self.asm.dmb_ishld();
                }
            } else {
                self.asm.ldr(SOURCE_LOW_ARGUMENT, CPU, xmm(insn.rm));
                self.asm
                    .ldr(SOURCE_HIGH_ARGUMENT, CPU, xmm(insn.rm) + XMM_HALF);
            }
            // The slow path stores its own copy, and both come together with none pending.
            self.flush_flags();
            self.asm.mov_imm(PACKED_ARGUMENT, form.packed(insn.reg));
            self.asm.mov(0, CPU);
            self.call(self.addrs.whole_vector);
            self.asm.bind(resume);
            self.live = None;
            return false;
        }
        if form.op == WholeVectorOp::Sha256Rounds2
            && self.next_sha256_rounds.take() == Some(insn_index as usize)
        {
            if let Some(state) = &mut self.vector_cache.lanes.sha256 {
                if cfg!(test) {
                    assert!(state.halfway && state.goes_on_with(insn));
                }
                // The state after both halves is the one the slots have; only the old one goes.
                state.halfway = false;
                for lane in [Sha256Lane::AbcdBefore, Sha256Lane::EfghBefore] {
                    self.vector_cache.lanes.forget(lane.offset());
                }
                self.forget_facts(insn.reg);
                if cfg!(test) {
                    // For the test that looks there to see that the rounds were computed ahead.
                    let abcd = self.lane_source(Sha256Lane::Abcd.offset());
                    let efgh = self.lane_source(Sha256Lane::Efgh.offset());
                    self.guest_sha256_half(VECTOR_TEMPORARY, efgh, abcd, false);
                    self.asm
                        .str_q(VECTOR_TEMPORARY, CPU, SHA256_NEXT_ROUNDS_OFFSET);
                }
                self.asm.bind(resume);
                self.live = None;
                return false;
            }
            let result = self.lane_source(SHA256_NEXT_ROUNDS_OFFSET);
            self.store_lane(result, xmm(insn.reg));
            // Nothing reads the scratch lane again, so it need not reach `Cpu`; but a test looks
            // there to see that the rounds were computed ahead.
            if !cfg!(test) {
                self.vector_cache.lanes.forget(SHA256_NEXT_ROUNDS_OFFSET);
            }
            self.asm.bind(resume);
            self.live = None;
            return false;
        }
        if let Some(host) = memory {
            self.read_vector(host, XMM_SIZE, &[VECTOR_SRC]);
        }
        if form.op == WholeVectorOp::Sha256Rounds2 {
            self.sha256_rounds(insn, insn_index as usize);
            self.asm.bind(resume);
            self.live = None;
            return false;
        }
        let first = self.lane_source(xmm(insn.reg));
        let second = if is_register {
            self.lane_source(xmm(insn.rm))
        } else {
            VECTOR_SRC
        };
        let result;
        match form.op {
            WholeVectorOp::AlignRight | WholeVectorOp::ShuffleDwords => {
                let shuffle = if form.op == WholeVectorOp::AlignRight {
                    super::vector::align_right(form.imm)
                } else {
                    super::vector::shuffle_dwords(form.imm)
                };
                result = self.lane_destination(xmm(insn.reg));
                self.shuffle_bytes(result, first, second, shuffle.tables[0]);
            }
            WholeVectorOp::ShuffleBytes => {
                result = self.lane_destination(xmm(insn.reg));
                self.lane_alu(VectorOp::ShuffleBytes, 0, result, first, second);
            }
            WholeVectorOp::Sha256Message1 => {
                result = self.lane_in_place(xmm(insn.reg));
                self.asm.sha256su0(result, second);
            }
            WholeVectorOp::Sha256Message2 => {
                // sha256su1 also adds W[t-7] from its middle operand and lane 0 of its last one;
                // sha256msg2 leaves that to software, so both are zero.
                let zero = self.constant(VectorConstant::Zero);
                self.copy_vector(VECTOR_SRC, second);
                self.asm.clear_low_dword(VECTOR_SRC);
                result = self.lane_in_place(xmm(insn.reg));
                self.asm.sha256su1(result, zero, VECTOR_SRC);
            }
            _ => unreachable!("only the native forms get here"),
        }
        self.store_lane(result, xmm(insn.reg));
        self.asm.bind(resume);
        self.live = None;
        false
    }

    /// The register form of `sha256rnds2` (`Sha256Rounds2`) or the memory one, whose operand is
    /// in `VECTOR_SRC`. The host's `sha256h`/`sha256h2` do four rounds, after which C, D, G and H
    /// are the A, B, E and F of two rounds earlier: the result, whatever schedule words rounds 2
    /// and 3 used. Those are the upper half of xmm0, and with the right ones in it the four-round
    /// A, B, E and F are the result of the guest's next sha256rnds2, which keeps the dependency
    /// chain through the state (what bounds SHA-256's speed) half as long. If the block goes on
    /// to it, the state stays in the host's order (`Sha256State`), in which the next four rounds
    /// may find it again. Only a register form does this: the interpreter can run a memory one,
    /// on a TLB miss, and come back without having written the lane the next result has in `Cpu`
    /// (a register form's only fallback is the SSE gate, which raises).
    fn sha256_rounds(&mut self, insn: &Insn, index: usize) {
        const DWORD_LOG2: u32 = 2;
        const QWORD_LOG2: u32 = 3;
        const ABCD: u32 = 3;
        const EFGH: u32 = 4;
        const ABCD_BEFORE: u32 = 5;
        const EFGH_BEFORE: u32 = 6;
        let xmm = |register: u8| vector_lane_offset(register, 0) as u32;
        let next = super::vector::next_sha256_rounds(self.insns, index, |k| self.plan.joins[k]);
        self.next_sha256_rounds = next;
        let schedule = self.lane_source(XMM_OFFSET);
        let state = self.vector_cache.lanes.sha256;
        let kept = state.is_some_and(|state| !state.halfway && state.goes_on_with(insn));
        if cfg!(test) {
            // The slow path is registered: too late to settle it, and its registers would be lost.
            assert!(
                kept || state.is_none(),
                "`leaves_sha256` kept another state"
            );
        }
        if !kept {
            let cdgh = self.lane_source(xmm(insn.reg));
            let abef = if insn.md == MODRM_MOD_REGISTER {
                self.lane_source(xmm(insn.rm))
            } else {
                VECTOR_SRC
            };
            self.asm.vec_unary(VEC_REV64, DWORD_LOG2, VECTOR_DST, cdgh);
            self.asm.vec_unary(VEC_REV64, DWORD_LOG2, VECTOR_SRC, abef);
        }
        let mut registers = [ABCD, EFGH, ABCD_BEFORE, EFGH_BEFORE];
        if next.is_some() {
            let lanes = &mut self.vector_cache.lanes;
            // An older result there would be stored over the one `write_back_sha256` stores.
            lanes.forget(SHA256_NEXT_ROUNDS_OFFSET);
            if kept {
                for (from, to) in [
                    (Sha256Lane::Abcd, Sha256Lane::AbcdBefore),
                    (Sha256Lane::Efgh, Sha256Lane::EfghBefore),
                ] {
                    let slot = lanes.slot_of(from.offset()).expect("the state's slots");
                    lanes.slots[slot] = Some(to.offset() as u16);
                }
            } else {
                lanes.forget(xmm(insn.reg));
                lanes.forget(xmm(insn.rm));
            }
            lanes.sha256 = Some(Sha256State {
                cdgh: insn.reg,
                abef: insn.rm,
                halfway: true,
            });
            registers = [
                Sha256Lane::Abcd,
                Sha256Lane::Efgh,
                Sha256Lane::AbcdBefore,
                Sha256Lane::EfghBefore,
            ]
            .map(|lane| self.lane_destination(lane.offset()));
            self.forget_facts(insn.reg);
        }
        let [abcd, efgh, abcd_before, efgh_before] = registers;
        if !kept {
            // The host wants A in lane 0 where x86 has it on top.
            let (abef, cdgh) = (VECTOR_SRC, VECTOR_DST);
            self.asm
                .vec_op(VEC_ZIP2, QWORD_LOG2, abcd_before, abef, cdgh);
            self.asm
                .vec_op(VEC_ZIP1, QWORD_LOG2, efgh_before, abef, cdgh);
        }
        self.copy_vector(abcd, abcd_before);
        self.copy_vector(efgh, efgh_before);
        self.asm
            .sha256_four_rounds(true, efgh, abcd_before, schedule);
        self.asm
            .sha256_four_rounds(false, abcd, efgh_before, schedule);
        if next.is_none() {
            let result = self.lane_destination(xmm(insn.reg));
            self.guest_sha256_half(result, efgh, abcd, true);
        }
    }

    /// Where the code and the out-of-line lists stand: an instruction whose emission moved only
    /// the first two can have kept the host flags.
    fn flag_marks(&self) -> [usize; 4] {
        [
            self.asm.code.len(),
            self.slow_paths.len(),
            self.float_checks.len(),
            self.asm.calls as usize,
        ]
    }

    /// Makes `live` hold again after an instruction x86 leaves the flags alone in, when the code
    /// emitted for it since `marks` does so too: most vector instructions. Their lowerings end
    /// with `live = None` because the interpreter fallback returns with other host flags; the
    /// fallbacks registered since then save them instead.
    fn keep_host_flags(&mut self, live: LiveFlags, marks: [usize; 4]) {
        let [code, slow_paths, float_checks, calls] = marks;
        if self.float_checks.len() != float_checks
            || self.asm.calls as usize != calls
            || self.assumptions != Assumptions::default()
            || self.asm.code[code..].iter().any(|&word| writes_nzcv(word))
        {
            return;
        }
        for slow in &mut self.slow_paths[slow_paths..] {
            slow.keeps_nzcv = matches!(slow.access, SlowAccess::Exec { .. });
        }
        self.live = Some(live);
    }

    /// Compiles the whole block. `rips[k]` is the offset in the block's page of instruction `k`
    /// and `end_rip` the offset after the last one (past 4096 for an instruction that straddles
    /// the page end). A block ends after a terminator (see
    /// `ends_block`), or by falling off the end (instruction limit or page boundary), in which case
    /// it exits to `end_rip`.
    pub fn compile(&mut self, rips: &[u64], end_rip: u64) {
        let count = self.insns.len();
        self.entry_rip = rips[0];
        self.plan.set(self.insns, rips);
        self.joins.resize(count, None);
        self.asm.expect_instructions(count);
        self.slow_paths.reserve(count);
        self.rips.extend_from_slice(rips);
        #[cfg(jit_profile)]
        self.profile_begin(None, "link entry");
        if self.addrs.chain != 0 {
            self.link_entry();
        }
        #[cfg(jit_profile)]
        self.profile_end();
        self.body_offset = (self.asm.here() - self.asm.base()) as u32;
        self.compile_body(rips, end_rip);
        self.vector_loop(rips, end_rip);
        self.emit_slows();
    }

    /// Whether the generator is at a branch back to the block's start, `target`, that
    /// `vector_loop` can keep something across. Never without chaining, where one block is one
    /// step (`--verify`).
    fn is_vector_loop_branch(&self, target: u64) -> bool {
        let lanes = &self.vector_cache.lanes;
        self.addrs.chain != 0
            && target == self.entry_rip
            && lanes.sha256.is_none()
            && (lanes.zero != 0
                || lanes.slots.iter().any(Option::is_some)
                || self.pending_flags.is_some() && !flags_dead_before(self.insns))
    }

    /// If the block just generated branches back to its own start with vector lanes in slots, or
    /// with a deferred flag record that something in it may look at before it is overwritten,
    /// generates it a second time from the state at that branch, for all rounds of the loop but
    /// the first: what the first left in the slots or did not store stays there, and the state
    /// gates it passed and the lanes it zeroed need no second look. The loop stores its registers
    /// only where it leaves.
    ///
    /// The first copy is the only way in, so nothing has to establish that state but the branch
    /// itself. Whatever leaves the generated code in the middle of the loop comes back to the
    /// first copy.
    fn vector_loop(&mut self, rips: &[u64], end_rip: u64) {
        let Some(first) = self
            .side_exits
            .iter()
            .position(|exit| exit.loop_state.is_some())
        else {
            return;
        };
        let exit = self.side_exits.remove(first);
        let state = exit.loop_state.expect("just found");
        #[cfg(jit_profile)]
        self.profile_begin(None, "loop entry");
        self.asm.bind(exit.label);
        self.vector_cache = VectorCache::default();
        self.pending_flags = exit.flags;
        self.prepaid_insns = exit.prepaid;
        self.pay_icount(exit.retired);
        self.count_exit(ExitSource::Branch, exit.next_rip, exit.target);
        self.loop_checks(exit.lanes);
        let start = self.asm.label();
        self.asm.bind(start);
        #[cfg(jit_profile)]
        self.profile_end();

        self.prepaid_insns = 0;
        self.first_join = self.insns.len();
        self.joins.resize(2 * self.insns.len(), None);
        self.live = None;
        self.next_sha256_rounds = None;
        // Drops what was written and called up to here with them.
        self.sync_translations();
        self.translations = Default::default();
        self.checked_bases = Default::default();
        self.take_checked_state(&state);
        self.later_rounds = Some((start, state));
        // The statistics count guest instructions, not copies.
        let counted = (self.inlined, self.flag_records_skipped);
        self.compile_body(rips, end_rip);
        (self.inlined, self.flag_records_skipped) = counted;
    }

    /// Generates every instruction once, up to and with the block's last exit.
    fn compile_body(&mut self, rips: &[u64], end_rip: u64) {
        let count = self.insns.len();
        // How many of the next instructions a stack run already lowered.
        let mut joined_to_run = 0;
        for index in 0..count {
            #[cfg(jit_profile)]
            self.profile_end();
            if joined_to_run > 0 {
                joined_to_run -= 1;
                #[cfg(jit_profile)]
                self.profile.joined_previous(index);
                continue;
            }
            let rip = rips[index];
            let next_rip = blocks::next_rip(self.insns, rips, index);
            if let Some(state) = self.vector_cache.lanes.sha256
                && !self.leaves_sha256(index, state)
            {
                self.settle_sha256();
            }
            if self.plan.joins[index] {
                self.enter_join(index);
            }
            #[cfg(jit_profile)]
            self.profile_begin(Some(index), "");
            let terminal = ends_block(&self.insns[index]);
            let conditional = is_conditional_branch(&self.insns[index]);
            self.ends_vector_loop = conditional
                && index + 1 == count
                && self.is_vector_loop_branch(next_rip.wrapping_add(self.insns[index].imm as u64));
            let runs_on = conditional && (index + 1 < count || self.ends_vector_loop);
            // Direct branches store it themselves, on each way out that needs it.
            if self.pending_flags.is_some()
                && (terminal && !runs_on || !keeps_pending_flags(&self.insns[index]))
                && !blocks::is_direct_branch(&self.insns[index])
            {
                self.flush_flags();
            }
            if terminal && !runs_on {
                self.flush_vectors();
                if self.plan.targets[index].is_none() {
                    // Nothing after it to keep the slots for.
                    self.vector_cache.clear();
                }
            }
            self.current = (index as u32, rip);
            if let Some(run) = stack_run::stack_run(self.insns, &self.plan, index) {
                self.stack_run(index, run);
                // General registers and the stack only, and no slow path of its own.
                self.after_instruction(index, run.instructions);
                let held = self.held_translations();
                if let Some(fallback) = self.stack_fallbacks.last_mut() {
                    fallback.translations_at_resume = held;
                }
                joined_to_run = run.instructions - 1;
                continue;
            }
            let kept_flags = self
                .live
                .filter(|_| neither_reads_nor_writes_flags(&self.insns[index]))
                .map(|live| (live, self.flag_marks()));
            self.no_record_store = neither_reads_nor_writes_flags(&self.insns[index]);
            let inline = self.try_inline(index, rip, next_rip);
            self.no_record_store = false;
            if let Some(resume) = self.segment_resume.take() {
                assert!(inline, "a declined form emitted a segment check");
                // The interpreter fallback comes back here, with no host flags. It has stored the
                // instruction's flags, which a record still pending here would replace with one
                // made of registers it left something else in.
                if !neither_reads_nor_writes_flags(&self.insns[index]) {
                    self.flush_flags();
                }
                self.asm.bind(resume);
                self.live = None;
            } else if let Some((live, marks)) = kept_flags.filter(|_| inline) {
                self.keep_host_flags(live, marks);
            }
            if !inline {
                self.helper(index, rip, terminal);
            }
            self.after_instruction(index, 1);
            if inline {
                if is_inline_terminator(&self.insns[index]) && !runs_on {
                    if index + 1 == count {
                        return;
                    }
                    // The rest of the region is reached by its internal branches.
                    continue;
                }
                if terminal && !is_inline_terminator(&self.insns[index]) {
                    // An inline instruction the run loop must see the effect of (popf): back to
                    // it, not on to the next block.
                    self.flush_flags();
                    self.set_rip(next_rip);
                    self.exit_ok(index as u32 + 1);
                    if index + 1 == count {
                        return;
                    }
                }
                continue;
            }
            if terminal && index + 1 == count {
                return;
            }
        }
        self.flush_vectors();
        self.count_exit(ExitSource::FallThrough, end_rip, end_rip);
        self.chain_to(end_rip, count as u32);
    }
}

/// Whether a flag record pending at instruction `index` is replaced further down the block with
/// nothing in between that stores it on the way there: a call, a join (whose other ways in mostly
/// have another record), or an exit. The side exits before that store it if they are taken. Only
/// a guess at what is cheaper.
///
/// Asked for the few registers a record is taken out of, and usually answered by the next
/// instructions: working it out for every instruction of every block cost a boot 2%.
fn flag_record_replaced(insns: &[Insn], plan: &RegionPlan, index: usize) -> bool {
    for (at, insn) in insns.iter().enumerate().skip(index) {
        if at > index && plan.joins[at] {
            return false;
        }
        if replaces_all_flags(insn) {
            return true;
        }
        let runs_on = !ends_block(insn) || is_conditional_branch(insn);
        if !runs_on || !keeps_pending_flags(insn) {
            return false;
        }
    }
    false
}

/// call rel32 and r/m, ret and ret imm16.
fn is_near_call_or_return(insn: &Insn) -> bool {
    const CALL_ROW: u8 = 2;
    matches!(insn.op, 0xe8 | 0xc2 | 0xc3) || insn.op == 0xff && insn.reg & 7 == CALL_ROW
}

/// The instructions a deferred flag record (`Gen::pending_flags`) may stay pending across:
/// moves, lea, push and pop, the ALU group and inc/dec without LOCK (adc and sbb take its
/// carry with `carry_from_*` or from the host flags), imul, neg,
/// shifts and rotates, jcc, setcc and cmovcc. Their lowerings only reach `Cpu`'s flag record
/// through `store_lazy`, `call`, `carry_from_*` and `rebuild_flags_from_sub`, which flush or
/// replace it, and write pinned registers only through `store_gpr`/`write_reg`. Adding an opcode here means checking its
/// lowering for the same.
fn keeps_pending_flags(insn: &Insn) -> bool {
    // adcx and adox carry the record on (`FlagOperand::SplitCarries`).
    let carry_chain = insn.op == ADCX_ADOX && (insn.p66 || insn.rep == PREFIX_F3);
    // popcnt, bsf, bsr, tzcnt and lzcnt
    let counts = matches!((insn.op, insn.rep), (0x1b8, 1) | (0x1bc | 0x1bd, 0 | 1));
    // bt, bts, btr and btc
    let bits = !insn.vex && matches!(insn.op, 0x1a3 | 0x1ab | 0x1b3 | 0x1bb | 0x1ba);
    if carry_chain || neither_reads_nor_writes_flags(insn) || !insn.lock && (counts || bits) {
        return true;
    }
    if insn.lock {
        return false;
    }
    // The one-byte opcodes, most of all code, have none: four decoders are too many to ask.
    if insn.op > 0xff && is_float_operation(insn) {
        return true;
    }
    if insn.vex {
        // shlx and its kin, rorx and mulx, and andn, which replaces the record
        return match insn.op {
            VEX_BMI_SHIFT_OR_BEXTR => insn.rep != 0 || insn.p66,
            VEX_BMI_RORX | VEX_BMI_MULX | VEX_BMI_ANDN => true,
            _ => false,
        };
    }
    if insn.rep != 0 {
        return false;
    }
    let group_row = insn.reg & 7;
    match insn.op {
        0x00..=0x3f => insn.op & 7 < 6,
        0x80 | 0x81 | 0x83 => true,
        // imul r, r/m and imul r, r/m, imm
        0x69 | 0x6b | 0x1af => true,
        0x84 | 0x85 | 0xa8 | 0xa9 => true,
        // test r/m, imm, not and neg
        0xf6 | 0xf7 => group_row <= 3,
        // cdqe, cqo and bswap
        0x98 | 0x99 | 0x1c8..=0x1cf => true,
        // cmovcc and setcc read the host flags, or flush the record first (`host_condition`)
        0x140..=0x14f | 0x190..=0x19f => true,
        // inc, dec
        0xfe | 0xff => group_row <= 1,
        0x88..=0x8b | 0x8d | 0xb0..=0xbf | 0x50..=0x5f | 0x63 | 0x68 | 0x6a | 0x90 => true,
        0xc6 | 0xc7 => group_row == 0,
        // rol and ror (0, 1) and the shifts (4 to 7) store the record themselves when they keep
        // some of it: the rotates' other flags, a count of zero in cl. A zero immediate count goes
        // to the interpreter, whose call stores it.
        0xc0 | 0xc1 | 0xd0..=0xd3 => !matches!(group_row, 2 | 3),
        0x1b6 | 0x1b7 | 0x1be | 0x1bf => true,
        0x70..=0x7f | 0x180..=0x18f => true,
        // movs, stos and lods
        0xa4 | 0xa5 | 0xaa..=0xad => inline_long_string(insn),
        _ => false,
    }
}

/// The floating-point arithmetic and conversions, whose lowerings clobber the host flags but have
/// only stubs that keep the registers and `Gen::exec_fallback`, which stores its own copy of the
/// record. Not ucomis and comis.
fn is_float_operation(insn: &Insn) -> bool {
    float_form(insn).is_some()
        || float_broadcast_form(insn).is_some()
        || convert_form(insn).is_some()
        || scalar_float_form(insn)
            .is_some_and(|form| !matches!(form.op, ScalarFloatOp::Compare { .. }))
}

/// Instructions x86 leaves the flags alone in whose lowerings reach neither `Cpu`'s flag record
/// nor, with one pending, a call (`Gen::call` would store it on a path that may not be the only
/// one): moves, extensions, mulx and the vector forms made of host vector instructions.
fn neither_reads_nor_writes_flags(insn: &Insn) -> bool {
    if insn.lock {
        return false;
    }
    match insn.op & !VEX_OP_FLAG {
        // cwde/cdqe, cdq/cqo; not
        0x98 | 0x99 => true,
        0xf6 | 0xf7 => insn.reg & 7 == 2,
        // movups, movaps, unpck, shufps; and, andn, or, xor
        0x110 | 0x111 | 0x114 | 0x115 | 0x128 | 0x129 | 0x154..=0x157 | 0x1c6 => true,
        // the SSE2 integer forms: moves, packs, shuffles, compares, shifts, logic, add, multiply
        0x160..=0x176 | 0x17e | 0x17f | 0x1d1..=0x1df | 0x1e0..=0x1e5 | 0x1e7..=0x1ef => true,
        0x1f1..=0x1f6 | 0x1f8..=0x1fe | 0x1d0 => true,
        // pshufb, aes, sha, palignr
        0x200 | 0x2db..=0x2df | 0x2c8..=0x2cd | 0x30f => true,
        // mulx, not adcx and adox
        0x2f6 => insn.op == VEX_BMI_MULX && insn.rep == PREFIX_F2,
        0x1c8..=0x1cf => true,
        _ => false,
    }
}

/// The shared forms (`lower.rs`), each through this generator's own lowering.
impl Lower for Gen<'_> {
    fn accepts(&self, lowering: &Lowering) -> bool {
        match lowering {
            Lowering::Alu(_) | Lowering::NarrowMultiply(_) => true,
        }
    }

    fn alu(&mut self, insn: &Insn, alu: Alu, next: u64, index: u32, rip: u64) -> bool {
        Gen::alu(
            self, insn, alu.op, alu.dst, alu.src, alu.size, next, index, rip,
        )
    }

    fn narrow_multiply(
        &mut self,
        insn: &Insn,
        multiply: NarrowMultiply,
        next: u64,
        index: u32,
        rip: u64,
    ) {
        let NarrowMultiply { size, signed, .. } = multiply;
        let bits = 8 * size as u32;
        let (factor, other, product) = (0, SCRATCH_A, SCRATCH_C);
        let extension = if signed {
            Extension::SignTo64
        } else {
            Extension::Zero
        };
        let extend = |asm: &mut Asm, rd: u32, reg: u8, high: bool| {
            let lsb = if high { HIGH_BYTE_SHIFT } else { 0 };
            if signed {
                asm.sbfx(rd, pinned_host(reg), lsb, bits);
            } else {
                asm.ubfx(rd, pinned_host(reg), lsb, bits, false);
            }
        };
        match multiply.factor {
            Src::Reg(reg, high) => extend(&mut self.asm, factor, reg, high),
            _ => self.load_operand_extended(insn, next, factor, size, extension, index, rip),
        }
        match multiply.other {
            Src::Reg(reg, high) => extend(&mut self.asm, other, reg, high),
            Src::Imm(value) => self.asm.mov_imm(other, value),
            Src::Mem => unreachable!("only the first factor is in memory"),
        }
        self.asm.mul(product, factor, other, false);
        // These flags replace a deferred record whole.
        self.pending_flags = None;
        self.live = None;
        match (multiply.product, size) {
            (Product::Low(reg), _) => self.write_reg(reg, false, size, product),
            // AX is written as one word: AL and AH of the product are where they belong.
            (Product::Accumulator, 1) => self.write_reg(RAX, false, 2, product),
            (Product::Accumulator, _) => {
                self.write_reg(RAX, false, 2, product);
                self.asm.lsr_imm_sized(factor, product, bits, false);
                self.write_reg(RDX, false, 2, factor);
            }
        }
        if flags_dead_after(self.insns, index as usize) {
            return;
        }
        let low = other;
        if signed {
            self.asm.sbfx(low, product, 0, bits);
        } else {
            self.asm.ubfx(low, product, 0, bits, false);
        }
        self.asm.cmp(low, product, false);
        // CF = OF: the record reads bits 0 and 1.
        self.asm.csetm(1, NE);
        self.store_lazy_from(LazyFlagsOp::SzpCfOf, size, low, 1);
    }
}

#[cfg(test)]
mod tests {
    //! The pure helpers of the aarch64 block compiler: the x86-condition to NZCV mapping (checked
    //! against a model of both flag definitions), the constant-mask fallback, and small decoders.

    use super::*;
    use crate::cpu::SEG_FS;
    use crate::cpu::decode::NO_SEG;
    use crate::cpu::flags::{self, CF, OF, PF, SF, ZF};
    use crate::sys::ExecMem;

    fn size_in_bits(size: u8) -> u32 {
        size as u32 * 8
    }

    /// aarch64 NZCV after the instruction `kind` corresponds to (`adds`, `subs`, `ands`) at `size`.
    struct Nzcv {
        n: bool,
        z: bool,
        c: bool,
        v: bool,
    }

    fn nzcv_after(kind: FlagKind, size: u8, a: u64, b: u64) -> (u64, Nzcv) {
        let bits = size_in_bits(size);
        let mask = flags::mask(size);
        let sign = 1u64 << (bits - 1);
        let (a, b) = (a & mask, b & mask);
        let (result, c, v) = match kind {
            FlagKind::Add => {
                let sum = a as u128 + b as u128;
                let result = (sum as u64) & mask;
                (
                    result,
                    sum >> bits != 0,
                    (!(a ^ b) & (a ^ result)) & sign != 0,
                )
            }
            FlagKind::Sub => {
                let result = a.wrapping_sub(b) & mask;
                // aarch64 carry is "no borrow"
                (result, a >= b, ((a ^ b) & (a ^ result)) & sign != 0)
            }
            FlagKind::Logic => ((a & b) & mask, false, false),
            FlagKind::Adc | FlagKind::Sbb => unreachable!("see nzcv_after_with_carry_in"),
            FlagKind::SignExtendedSub => unreachable!("sets the flags of a wider subtraction"),
            FlagKind::FloatCompare | FlagKind::HostCompare => unreachable!("compares no integers"),
            FlagKind::Result
            | FlagKind::Carry
            | FlagKind::Product
            | FlagKind::NarrowSub
            | FlagKind::NarrowLogic => {
                unreachable!("subsets of the others' conditions")
            }
            // The host op is `adds`/`subs` with the immediate 1; the caller passes b = 1.
            FlagKind::Inc => {
                let result = a.wrapping_add(1) & mask;
                (result, false, (!(a ^ 1) & (a ^ result)) & sign != 0)
            }
            FlagKind::Dec => {
                let result = a.wrapping_sub(1) & mask;
                (result, false, ((a ^ 1) & (a ^ result)) & sign != 0)
            }
        };
        (
            result,
            Nzcv {
                n: result & sign != 0,
                z: result == 0,
                c,
                v,
            },
        )
    }

    /// `nzcv_after` for `adcs` and `sbcs` with the carry-in `carry` (0 or 1).
    fn nzcv_after_with_carry_in(
        kind: FlagKind,
        size: u8,
        a: u64,
        b: u64,
        carry: u64,
    ) -> (u64, Nzcv) {
        let bits = size_in_bits(size);
        let mask = flags::mask(size);
        let sign = 1u64 << (bits - 1);
        let (a, b) = (a & mask, b & mask);
        let (result, c, v) = match kind {
            FlagKind::Adc => {
                let sum = a as u128 + b as u128 + carry as u128;
                let result = (sum as u64) & mask;
                (
                    result,
                    sum >> bits != 0,
                    (!(a ^ b) & (a ^ result)) & sign != 0,
                )
            }
            FlagKind::Sbb => {
                let result = a.wrapping_sub(b).wrapping_sub(carry) & mask;
                // aarch64 carry is "no borrow"
                (
                    result,
                    a as u128 >= b as u128 + carry as u128,
                    ((a ^ b) & (a ^ result)) & sign != 0,
                )
            }
            _ => unreachable!(),
        };
        (
            result,
            Nzcv {
                n: result & sign != 0,
                z: result == 0,
                c,
                v,
            },
        )
    }

    fn aarch64_condition_holds(condition: u32, f: &Nzcv) -> bool {
        match condition {
            EQ => f.z,
            NE => !f.z,
            CS => f.c,
            CC => !f.c,
            MI => f.n,
            PL => !f.n,
            VS => f.v,
            VC => !f.v,
            HI => f.c && !f.z,
            LS => !f.c || f.z,
            GE => f.n == f.v,
            LT => f.n != f.v,
            GT => !f.z && f.n == f.v,
            LE => f.z || f.n != f.v,
            other => panic!("condition {other}"),
        }
    }

    /// The x86 condition codes (low nibble of Jcc) evaluated from EFLAGS.
    fn x86_condition_holds(condition: u8, eflags: u64) -> bool {
        let (of, cf, zf, sf, pf) = (
            eflags & OF != 0,
            eflags & CF != 0,
            eflags & ZF != 0,
            eflags & SF != 0,
            eflags & PF != 0,
        );
        match condition {
            0 => of,
            1 => !of,
            2 => cf,
            3 => !cf,
            4 => zf,
            5 => !zf,
            6 => cf || zf,
            7 => !(cf || zf),
            8 => sf,
            9 => !sf,
            10 => pf,
            11 => !pf,
            12 => sf != of,
            13 => sf == of,
            14 => zf || sf != of,
            _ => !zf && sf == of,
        }
    }

    const OPERAND_VALUES: [u64; 12] = [
        0,
        1,
        2,
        0x7f,
        0x80,
        0xff,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_ffff,
        0x7fff_ffff_ffff_ffff,
        0x8000_0000_0000_0000,
        u64::MAX,
    ];

    fn lazy_op(kind: FlagKind) -> LazyFlagsOp {
        match kind {
            FlagKind::Add => LazyFlagsOp::Add,
            FlagKind::Sub | FlagKind::SignExtendedSub => LazyFlagsOp::Sub,
            FlagKind::Adc => LazyFlagsOp::Adc,
            FlagKind::Sbb => LazyFlagsOp::Sbb,
            FlagKind::Logic => LazyFlagsOp::Logic,
            FlagKind::Inc => LazyFlagsOp::Inc,
            FlagKind::Dec => LazyFlagsOp::Dec,
            FlagKind::FloatCompare => LazyFlagsOp::Eflags,
            FlagKind::HostCompare => LazyFlagsOp::HostCompare,
            FlagKind::Result | FlagKind::Carry | FlagKind::Product => LazyFlagsOp::SzpCfOf,
            FlagKind::NarrowSub => LazyFlagsOp::Sub,
            FlagKind::NarrowLogic => LazyFlagsOp::Logic,
        }
    }

    /// `fcmp` of an ordered pair (Arm ARM, FPCompare: less N, equal Z and C, greater C) against
    /// the ZF and CF of ucomis, which clears the other flags.
    #[test]
    fn float_compare_conditions_match_the_x86_flags() {
        for (less, equal) in [(true, false), (false, true), (false, false)] {
            let nzcv = Nzcv {
                n: less,
                z: equal,
                c: !less,
                v: false,
            };
            let eflags = if less { CF } else { 0 } | if equal { ZF } else { 0 };
            for kind in [FlagKind::FloatCompare, FlagKind::HostCompare] {
                for condition in 0..16u8 {
                    if let Some(offered) = offered_condition(kind, condition, &nzcv) {
                        assert_eq!(
                            offered,
                            x86_condition_holds(condition, eflags),
                            "{kind:?} less {less}, equal {equal}: condition {condition}"
                        );
                    }
                }
            }
        }
        // Unordered sets C and V, and ZF, PF and CF.
        let nzcv = Nzcv {
            n: false,
            z: false,
            c: true,
            v: true,
        };
        for condition in 0..16u8 {
            assert_eq!(
                offered_condition(FlagKind::HostCompare, condition, &nzcv),
                Some(x86_condition_holds(condition, CF | ZF | PF)),
                "unordered: condition {condition}"
            );
        }
    }

    /// Whether the host condition offered for x86 `condition` after `kind` holds.
    fn offered_condition(kind: FlagKind, condition: u8, nzcv: &Nzcv) -> Option<bool> {
        Some(match cond_map(kind, condition)? {
            CondMap::Cond(host) => aarch64_condition_holds(host, nzcv),
            CondMap::Always => true,
            CondMap::Never => false,
            CondMap::EqualOrUnordered => nzcv.z || nzcv.v,
            CondMap::NotEqual => !nzcv.z && !nzcv.v,
        })
    }

    /// The conditions offered after `adcs`/`sbcs` are the `Add`/`Sub` ones; they must hold for
    /// either carry-in, as the x86 flags of the same `adc`/`sbb` say.
    #[test]
    fn adc_and_sbb_conditions_match_the_x86_flags_for_either_carry_in() {
        for kind in [FlagKind::Adc, FlagKind::Sbb] {
            for size in [4u8, 8] {
                for a in OPERAND_VALUES {
                    for b in OPERAND_VALUES {
                        for carry in [0, 1] {
                            let (result, nzcv) = nzcv_after_with_carry_in(kind, size, a, b, carry);
                            let eflags = flags::compute(lazy_op(kind), size, result, b, carry, 0);
                            for condition in 0..16u8 {
                                let expected = x86_condition_holds(condition, eflags);
                                if let Some(CondMap::Cond(host)) = cond_map(kind, condition) {
                                    assert_eq!(
                                        aarch64_condition_holds(host, &nzcv),
                                        expected,
                                        "{kind:?} size {size} {a:#x}, {b:#x}, carry {carry}: condition {condition}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// A byte or word `adc`/`sbb` runs as a W-register `adcs`/`sbcs` on operands shifted to the
    /// top, with the carry-in rippled up through ones filled in below the second operand (`alu`).
    /// Modelled here bit for bit: the result shifted back down and every offered condition must
    /// be the narrow x86 operation's.
    #[test]
    fn narrow_adc_and_sbb_on_shifted_operands_match_the_x86_flags() {
        for kind in [FlagKind::Adc, FlagKind::Sbb] {
            for size in [1u8, 2] {
                let shift = WORD_BITS - 8 * size as u32;
                for a in OPERAND_VALUES {
                    for b in OPERAND_VALUES {
                        for carry in [0u64, 1] {
                            let mask = flags::mask(size);
                            let fill = (carry << shift) - carry;
                            let shifted_a = (a & mask) << shift;
                            let shifted_b = ((b & mask) << shift) | fill;
                            // sbcs adds the complement, its C meaning "no borrow"
                            let (addend, host_carry) = match kind {
                                FlagKind::Adc => (shifted_b, carry),
                                _ => (!shifted_b & u32::MAX as u64, 1 - carry),
                            };
                            let sum = shifted_a + addend + host_carry;
                            let word = sum & u32::MAX as u64;
                            let sign = 1u64 << 31;
                            let nzcv = Nzcv {
                                n: word & sign != 0,
                                z: word == 0,
                                c: sum >> 32 != 0,
                                v: (!(shifted_a ^ addend) & (shifted_a ^ word)) & sign != 0,
                            };
                            let result = word >> shift;
                            let (expected_result, _) =
                                nzcv_after_with_carry_in(kind, size, a, b, carry);
                            assert_eq!(result, expected_result, "{kind:?} size {size}");
                            let eflags = flags::compute(lazy_op(kind), size, result, b, carry, 0);
                            for condition in 0..16u8 {
                                if let Some(CondMap::Cond(host)) = cond_map(kind, condition) {
                                    assert_eq!(
                                        aarch64_condition_holds(host, &nzcv),
                                        x86_condition_holds(condition, eflags),
                                        "{kind:?} size {size} {a:#x}, {b:#x}, carry {carry}: condition {condition}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_mapped_condition_matches_the_x86_flags_the_same_operation_produces() {
        for kind in [FlagKind::Add, FlagKind::Sub, FlagKind::Logic] {
            for size in [4u8, 8] {
                for a in OPERAND_VALUES {
                    for b in OPERAND_VALUES {
                        let (result, nzcv) = nzcv_after(kind, size, a, b);
                        let eflags = flags::compute(lazy_op(kind), size, result, b, 0, 0);
                        for condition in 0..16u8 {
                            let expected = x86_condition_holds(condition, eflags);
                            match cond_map(kind, condition) {
                                Some(CondMap::Cond(host)) => assert_eq!(
                                    aarch64_condition_holds(host, &nzcv),
                                    expected,
                                    "{kind:?} size {size} {a:#x}, {b:#x}: condition {condition}"
                                ),
                                Some(CondMap::Always) => {
                                    assert!(expected, "{kind:?} cond {condition}")
                                }
                                Some(CondMap::Never) => {
                                    assert!(!expected, "{kind:?} cond {condition}")
                                }
                                Some(CondMap::EqualOrUnordered | CondMap::NotEqual) => {
                                    panic!("only floats compare unordered")
                                }
                                None => {}
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_sign_extended_subtraction_answers_for_every_pair_of_bytes() {
        const KIND: FlagKind = FlagKind::SignExtendedSub;
        for a in 0..=u8::MAX {
            for b in 0..=u8::MAX {
                let wide = |byte: u8| byte as i8 as i32 as u32 as u64;
                let (_, nzcv) = nzcv_after(FlagKind::Sub, 4, wide(a), wide(b));
                let result = a.wrapping_sub(b) as u64;
                let eflags = flags::compute(lazy_op(KIND), 1, result, b as u64, 0, 0);
                for condition in 0..16u8 {
                    match cond_map(KIND, condition) {
                        Some(CondMap::Cond(host)) => assert_eq!(
                            aarch64_condition_holds(host, &nzcv),
                            x86_condition_holds(condition, eflags),
                            "{a:#x}, {b:#x}: condition {condition}"
                        ),
                        Some(_) => panic!("condition {condition} is not constant"),
                        None => assert!([0, 1, 8, 9, 10, 11].contains(&condition)),
                    }
                }
            }
        }
    }

    /// `inc`/`dec` keep CF whatever it was, so every condition the map offers must hold for both
    /// incoming carries; the ones that read CF must not be offered at all.
    #[test]
    fn inc_and_dec_conditions_are_right_for_either_incoming_carry() {
        for kind in [FlagKind::Inc, FlagKind::Dec] {
            for size in [4u8, 8] {
                for a in OPERAND_VALUES {
                    let (result, nzcv) = nzcv_after(kind, size, a, 1);
                    for carry in [0, 1] {
                        let eflags = flags::compute(lazy_op(kind), size, result, carry, 0, 0);
                        for condition in 0..16u8 {
                            let expected = x86_condition_holds(condition, eflags);
                            match cond_map(kind, condition) {
                                Some(CondMap::Cond(host)) => assert_eq!(
                                    aarch64_condition_holds(host, &nzcv),
                                    expected,
                                    "{kind:?} size {size} {a:#x} carry {carry}: condition {condition}"
                                ),
                                Some(_) => panic!("{kind:?} condition {condition} is not constant"),
                                None => {}
                            }
                        }
                    }
                }
            }
            for condition in [2, 3, 6, 7, 10, 11] {
                assert!(cond_map(kind, condition).is_none(), "{kind:?} {condition}");
            }
        }
    }

    #[test]
    fn parity_and_add_below_or_equal_have_no_host_condition() {
        for kind in [FlagKind::Add, FlagKind::Sub, FlagKind::Logic] {
            assert!(cond_map(kind, 10).is_none(), "{kind:?} p");
            assert!(cond_map(kind, 11).is_none(), "{kind:?} np");
        }
        assert!(
            cond_map(FlagKind::Add, 6).is_none(),
            "add: be needs CF | ZF"
        );
        assert!(
            cond_map(FlagKind::Add, 7).is_none(),
            "add: a needs !CF & !ZF"
        );
        assert!(cond_map(FlagKind::Sub, 6).is_some());
        assert!(cond_map(FlagKind::Logic, 6).is_some());
    }

    #[test]
    fn logic_never_overflows_or_carries() {
        assert!(
            matches!(cond_map(FlagKind::Logic, 0), Some(CondMap::Never)),
            "o"
        );
        assert!(
            matches!(cond_map(FlagKind::Logic, 1), Some(CondMap::Always)),
            "no"
        );
        assert!(
            matches!(cond_map(FlagKind::Logic, 2), Some(CondMap::Never)),
            "b"
        );
        assert!(
            matches!(cond_map(FlagKind::Logic, 3), Some(CondMap::Always)),
            "ae"
        );
    }

    #[test]
    fn cond_map_uses_only_the_low_four_bits_of_the_condition() {
        for condition in 0..16u8 {
            let high = condition | 0x70;
            assert_eq!(
                format!(
                    "{:?}",
                    cond_map(FlagKind::Sub, condition).map(|m| matches!(m, CondMap::Cond(_)))
                ),
                format!(
                    "{:?}",
                    cond_map(FlagKind::Sub, high).map(|m| matches!(m, CondMap::Cond(_)))
                ),
            );
        }
    }

    #[test]
    fn the_flag_kinds_map_to_the_lazy_ops_the_interpreter_understands() {
        // `store_lazy_op` writes these discriminants into `Cpu::lazy_op`; they must stay the
        // `LazyFlagsOp` values the interpreter decodes (Add = 1, Sub = 3, Logic = 5).
        assert_eq!(LazyFlagsOp::Add as u8, 1);
        assert_eq!(LazyFlagsOp::Sub as u8, 3);
        assert_eq!(LazyFlagsOp::Logic as u8, 5);
    }

    fn insn_with(op: u16, rex: u8, seg: u8) -> Insn {
        Insn {
            op,
            rex,
            seg,
            ..Default::default()
        }
    }

    #[test]
    fn opcode_register_combines_the_opcode_bits_with_rex_b() {
        for low in 0..8u16 {
            assert_eq!(opcode_register(&insn_with(0x50 + low, 0, 0xff)), low as u8);
            assert_eq!(
                opcode_register(&insn_with(0x58 + low, REX_B, 0xff)),
                8 + low as u8
            );
        }
        assert_eq!(
            opcode_register(&insn_with(0xbf, 0x4f & 0xf, 0xff)),
            15,
            "REX.W/R/X do not matter, only B"
        );
    }

    #[test]
    fn only_fs_and_gs_overrides_add_a_segment_base() {
        for seg in [0u8, 1, 2, 3, NO_SEG] {
            assert!(!has_segment_base(&insn_with(0, 0, seg)), "seg {seg}");
        }
        assert!(has_segment_base(&insn_with(0, 0, SEG_FS as u8)));
        assert!(has_segment_base(&insn_with(0, 0, SEG_GS as u8)));
    }

    #[test]
    fn immediates_are_sign_extended_for_64_bit_operations_and_truncated_for_32_bit() {
        assert_eq!(Gen::immediate_for(8, -1), u64::MAX);
        assert_eq!(Gen::immediate_for(4, -1), 0xffff_ffff);
        assert_eq!(Gen::immediate_for(8, 0x7fff_ffff), 0x7fff_ffff);
        assert_eq!(Gen::immediate_for(4, i32::MIN as i64), 0x8000_0000);
    }

    #[test]
    fn memory_operands_with_address_size_override_or_lock_stay_out_of_line() {
        let plain = Insn::default();
        assert!(Gen::memory_inlinable(&plain));
        assert!(!Gen::memory_inlinable(&Insn {
            addr32: true,
            ..Default::default()
        }));
        assert!(!Gen::memory_inlinable(&Insn {
            lock: true,
            ..Default::default()
        }));
        for seg in [0u8, 3, 4, 5, NO_SEG] {
            assert!(
                Gen::memory_inlinable(&Insn {
                    seg,
                    ..Default::default()
                }),
                "seg {seg}"
            );
        }
    }

    const DUMMY_ADDRESSES: Addrs = Addrs {
        exec: Stub::DUMMY,
        sti: Stub::DUMMY,
        cond: Stub::DUMMY,
        rotate_flags: Stub::DUMMY,
        whole_vector: Stub::DUMMY,
        record_carry: Stub::DUMMY,
        record_eflags: Stub::DUMMY,
        rdtsc: Stub::DUMMY,
        pause: Stub::DUMMY,
        exit_ok: 0,
        exit_fail: 0,
        chain: 0,
        cross_page_check: 0,
        load: [Stub::DUMMY; 4],
        load_signed: [Stub::DUMMY; 3],
        load_stack: [Stub::DUMMY; 2],
        store: [Stub::DUMMY; 4],
        store_stack: [Stub::DUMMY; 2],
        displaced_probe: [[Stub::DUMMY; PROBE_ALIGNMENTS]; 2],
        stack_refill: [[Stub::DUMMY; PROBE_ALIGNMENTS]; 2],
        arm_float: Stub::DUMMY,
        direct: false,
    };

    /// How many host instructions the middle of a block spends on the instruction `bytes`.
    #[track_caller]
    fn host_instructions(bytes: &[u8]) -> usize {
        let insns = [crate::cpu::decode::decode(bytes).unwrap()];
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.joins = vec![None];
        assert!(generator.try_inline(0, 0, bytes.len() as u64));
        generator.asm.code.len()
    }

    /// `movaps xmm3, xmm1; paddd xmm3, [rdi]` and then `rest`, up to the entry of the second
    /// instruction's slow path: the first leaves xmm3's slot unwritten.
    fn with_an_unwritten_lane(rest: &[&[u8]], test: impl FnOnce(&mut Gen, &Insn, Label)) {
        const MOVAPS: &[u8] = &[0x0f, 0x28, 0xd9];
        const PADDD: &[u8] = &[0x66, 0x0f, 0xfe, 0x1f];
        let mut insns = Vec::new();
        let mut rips = Vec::new();
        let mut rip = 0;
        for bytes in [MOVAPS, PADDD].iter().chain(rest) {
            insns.push(crate::cpu::decode::decode(bytes).unwrap());
            rips.push(rip);
            rip += bytes.len() as u64;
        }
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.joins = vec![None; insns.len()];
        generator.plan = RegionPlan::of(&insns, &rips);
        assert!(generator.try_inline(0, 0, rips[1]));
        generator.current = (1, rips[1]);
        generator.rips = rips;
        let (slow, _) = generator.sse_entry(1, generator.rips[1]);
        test(&mut generator, &insns[1], slow);
        generator.check_lane_writes();
    }

    const XMM3_OFFSET: u32 = XMM_OFFSET + 3 * XMM_SIZE;
    const AFTER_PADDD: u64 = 7;

    /// The probe's branch reaches the slow path by way of `emit_displaced_probes`.
    #[test]
    #[should_panic(expected = "before its last branch to a slow path")]
    fn a_lane_written_before_a_vector_probe_is_caught() {
        with_an_unwritten_lane(&[], |generator, insn, slow| {
            generator.lane_destination(XMM3_OFFSET);
            generator.aligned_operand(insn, AFTER_PADDD, slow);
            assert!(generator.unmerged_accesses.is_empty());
        });
    }

    #[test]
    fn a_lane_written_after_a_vector_probe_is_right() {
        with_an_unwritten_lane(&[], |generator, insn, slow| {
            generator.aligned_operand(insn, AFTER_PADDD, slow);
            generator.lane_destination(XMM3_OFFSET);
        });
    }

    /// `movaps xmm4, [rdi+16]; pxor xmm4, [rdi+32]`: enough for `paddd`'s probe to be shared.
    const MORE_OF_THE_PAGE: [&[u8]; 2] =
        [&[0x0f, 0x28, 0x67, 0x10], &[0x66, 0x0f, 0xef, 0x67, 0x20]];

    /// A shared probe's branch goes through an unmerged access as well, which is listed only
    /// after the write.
    #[test]
    #[should_panic(expected = "before its last branch to a slow path")]
    fn a_lane_written_before_a_shared_probe_is_caught() {
        with_an_unwritten_lane(&MORE_OF_THE_PAGE, |generator, insn, slow| {
            generator.lane_destination(XMM3_OFFSET);
            generator.aligned_operand(insn, AFTER_PADDD, slow);
            assert!(generator.unmerged_accesses[0].missed.is_some());
        });
    }

    /// The same where the access uses a translation the block holds.
    #[test]
    #[should_panic(expected = "before its last branch to a slow path")]
    fn a_lane_written_before_the_check_of_a_translation_is_caught() {
        with_an_unwritten_lane(&MORE_OF_THE_PAGE, |generator, insn, slow| {
            let earlier = generator.asm.label();
            generator.aligned_operand(insn, AFTER_PADDD, earlier);
            generator.lane_destination(XMM3_OFFSET);
            generator.aligned_operand(insn, AFTER_PADDD, slow);
            assert!(generator.unmerged_accesses[1].missed.is_none());
        });
    }

    #[test]
    fn a_lane_written_after_a_shared_probe_is_right() {
        with_an_unwritten_lane(&MORE_OF_THE_PAGE, |generator, insn, slow| {
            generator.aligned_operand(insn, AFTER_PADDD, slow);
            generator.lane_destination(XMM3_OFFSET);
            assert!(generator.unmerged_accesses[0].missed.is_some());
        });
    }

    /// The register forms that are one instruction on both machines stay one.
    #[test]
    fn register_moves_are_one_instruction() {
        let forms: [(&str, &[u8]); 26] = [
            ("mov rax, rcx", &[0x48, 0x89, 0xc8]),
            ("mov eax, ecx", &[0x89, 0xc8]),
            ("mov ax, cx", &[0x66, 0x89, 0xc8]),
            ("mov al, cl", &[0x88, 0xc8]),
            ("mov ah, cl", &[0x88, 0xcc]),
            ("mov al, ch", &[0x88, 0xe8]),
            ("mov eax, 5", &[0xb8, 5, 0, 0, 0]),
            ("mov eax, -2", &[0xb8, 0xfe, 0xff, 0xff, 0xff]),
            ("mov rax, -2", &[0x48, 0xc7, 0xc0, 0xfe, 0xff, 0xff, 0xff]),
            ("mov ax, 0x1234", &[0x66, 0xb8, 0x34, 0x12]),
            ("mov al, 0", &[0xb0, 0]),
            ("movzx eax, cl", &[0x0f, 0xb6, 0xc1]),
            ("movzx eax, ch", &[0x0f, 0xb6, 0xc5]),
            ("movzx eax, cx", &[0x0f, 0xb7, 0xc1]),
            ("movsx eax, cl", &[0x0f, 0xbe, 0xc1]),
            ("movsx rax, cx", &[0x48, 0x0f, 0xbf, 0xc1]),
            ("movsxd rax, ecx", &[0x48, 0x63, 0xc1]),
            ("cdqe", &[0x48, 0x98]),
            ("cwde", &[0x98]),
            ("cqo", &[0x48, 0x99]),
            ("cdq", &[0x99]),
            ("bswap eax", &[0x0f, 0xc8]),
            ("lea eax, [rcx + rdx*4]", &[0x8d, 0x04, 0x91]),
            ("lea rax, [rcx - 8]", &[0x48, 0x8d, 0x41, 0xf8]),
            ("lea eax, [rcx*8 + 0]", &[0x8d, 0x04, 0xcd, 0, 0, 0, 0]),
            ("lea rax, [rip + 16]", &[0x48, 0x8d, 0x05, 0x10, 0, 0, 0]),
        ];
        for (name, bytes) in forms {
            assert_eq!(host_instructions(bytes), 1, "{name}");
        }
    }

    #[test]
    fn register_operations_without_flags_are_one_instruction() {
        let forms: [(&str, &[u8]); 9] = [
            ("not rax", &[0x48, 0xf7, 0xd0]),
            ("not eax", &[0xf7, 0xd0]),
            ("not ax", &[0x66, 0xf7, 0xd0]),
            ("not ah", &[0xf6, 0xd4]),
            ("shlx rax, rcx, rdx", &[0xc4, 0xe2, 0xe9, 0xf7, 0xc1]),
            ("sarx eax, ecx, edx", &[0xc4, 0xe2, 0x6a, 0xf7, 0xc1]),
            ("rorx rax, rcx, 41", &[0xc4, 0xe3, 0xfb, 0xf0, 0xc1, 41]),
            ("rorx eax, ecx, 7", &[0xc4, 0xe3, 0x7b, 0xf0, 0xc1, 7]),
            ("crc32 rax, rcx", &[0xf2, 0x48, 0x0f, 0x38, 0xf1, 0xc1]),
        ];
        for (name, bytes) in forms {
            assert_eq!(host_instructions(bytes), 1, "{name}");
        }
        assert_eq!(
            host_instructions(&[0xc4, 0xe2, 0xf3, 0xf6, 0xc6]),
            2,
            "mulx"
        );
    }

    #[test]
    fn narrow_compares_of_registers_use_them_where_they_are() {
        let forms: [(&str, &[u8], usize); 10] = [
            ("test al, al", &[0x84, 0xc0], 1),
            ("test al, 0x0f", &[0xa8, 0x0f], 1),
            ("test cl, 0x80", &[0xf6, 0xc1, 0x80], 1),
            ("test al, cl", &[0x84, 0xc8], 2),
            ("cmp al, cl", &[0x38, 0xc8], 2),
            ("cmp al, 0", &[0x3c, 0], 1),
            ("cmp cl, 0x20", &[0x80, 0xf9, 0x20], 2),
            ("cmp cl, -1", &[0x80, 0xf9, 0xff], 2),
            ("test ax, ax", &[0x66, 0x85, 0xc0], 1),
            ("cmp ax, cx", &[0x66, 0x39, 0xc8], 2),
        ];
        for (name, bytes, expected) in forms {
            assert_eq!(host_instructions(bytes), expected, "{name}");
        }
    }

    /// The flags of the first instruction are overwritten by the `xor eax, ecx` after it.
    #[test]
    fn shifts_with_dead_flags_are_one_instruction() {
        const XOR_EAX_ECX: [u8; 2] = [0x31, 0xc8];
        let forms: [(&str, &[u8], usize); 8] = [
            ("shl edx, 5", &[0xc1, 0xe2, 5], 1),
            ("shr rdx, 5", &[0x48, 0xc1, 0xea, 5], 1),
            ("sar rdx, 1", &[0x48, 0xd1, 0xfa], 1),
            ("rol edx, 12", &[0xc1, 0xc2, 12], 1),
            ("ror rdx, 14", &[0x48, 0xc1, 0xca, 14], 1),
            ("shl rdx, cl", &[0x48, 0xd3, 0xe2], 1),
            ("ror edx, cl", &[0xd3, 0xca], 1),
            ("rol edx, cl", &[0xd3, 0xc2], 2),
        ];
        for (name, bytes, expected) in forms {
            let insns = [bytes, &XOR_EAX_ECX].map(|b| crate::cpu::decode::decode(b).unwrap());
            let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
            generator.joins = vec![None; insns.len()];
            assert!(generator.try_inline(0, 0, bytes.len() as u64));
            assert_eq!(generator.asm.code.len(), expected, "{name}");
        }
    }

    /// Each encodable constant gives the carry and overflow of the instruction it stands for.
    #[test]
    fn add_sub_immediates_cover_negated_and_shifted_constants() {
        let encoded = |constant: u64, is64: bool| {
            add_sub_immediate(constant, is64)
                .map(|immediate| (immediate.negated, immediate.imm12, immediate.shifted_by_12))
        };
        assert_eq!(encoded(0, true), Some((false, 0, false)));
        assert_eq!(encoded(0xfff, true), Some((false, 0xfff, false)));
        assert_eq!(encoded(0x1000, true), Some((false, 1, true)));
        assert_eq!(encoded(0xff_f000, false), Some((false, 0xfff, true)));
        assert_eq!(encoded(-8i64 as u64, true), Some((true, 8, false)));
        assert_eq!(encoded(-8i32 as u32 as u64, false), Some((true, 8, false)));
        assert_eq!(encoded(-0x1000i64 as u64, true), Some((true, 1, true)));
        assert_eq!(encoded(-8i32 as u32 as u64, true), None);
        for constant in [0x1001, 0x100_0000, i64::MIN as u64] {
            assert_eq!(encoded(constant, true), None);
        }
    }

    /// What another branch's lowering would do by mistake: use a pinned host register as scratch.
    #[test]
    #[should_panic(expected = "reserved for a guest register")]
    fn block_code_cannot_use_a_pinned_register_as_scratch() {
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.asm.mov_imm(pinned_host(1), 5);
    }

    #[test]
    #[should_panic(expected = "reserved for a guest register")]
    fn block_code_cannot_use_a_callee_saved_pinned_register_as_scratch() {
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.asm.mrs_nzcv(pinned_host(15));
    }

    #[test]
    #[should_panic(expected = "reserved for a guest register")]
    fn block_code_cannot_load_into_a_pinned_register() {
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.asm.ldp_off(0, pinned_host(7), SCRATCH_A, 0);
    }

    /// The pinned registers' slots in `Cpu` are stale while a block runs.
    #[test]
    #[should_panic(expected = "guest register held in a host register")]
    fn block_code_cannot_read_a_pinned_register_from_cpu() {
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.asm.ldr(0, CPU, GPR_OFFSET + GPR_SIZE * 2);
    }

    #[test]
    #[should_panic(expected = "guest register held in a host register")]
    fn block_code_cannot_store_a_pinned_register_to_cpu() {
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.asm.strb(0, CPU, GPR_OFFSET + GPR_SIZE * 7 + 1);
    }

    /// Every run of pinned registers is guarded, not only the last one reserved.
    #[test]
    #[should_panic(expected = "guest register held in a host register")]
    fn block_code_cannot_read_r12_from_cpu() {
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.asm.ldr(0, CPU, GPR_OFFSET + GPR_SIZE * 12);
    }

    #[test]
    #[should_panic(expected = "spilling prologue stub")]
    fn block_code_cannot_call_rust_directly() {
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.asm.mov_imm(CALL_TARGET, 0x1000);
        generator.asm.blr(CALL_TARGET);
    }

    #[test]
    #[should_panic(expected = "spilling prologue stub")]
    fn block_code_cannot_branch_and_link_to_an_arbitrary_address() {
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.asm.bl_abs(0x1000);
    }

    #[test]
    fn guest_register_accesses_stay_in_host_registers() {
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        // A pinned register: a move in and out, and a byte write in place.
        generator.load_gpr(0, 3);
        generator.store_gpr(3, 1);
        generator.write_reg(3, true, 1, 1);
        assert_eq!(generator.asm.code.len(), 3, "no memory access for rbx");
        for guest in 0..16 {
            assert_eq!(pinned_host(guest), PINNED_HOSTS[guest as usize]);
        }
        assert_eq!(pinned_host(0), 8);
        assert_eq!(pinned_host(7), 15);
        assert_eq!(PINNED_HOST_MASK, 0x1fc2_ff00);
    }

    fn and_constant_result(constant: u64, input: u64) -> (u64, usize) {
        let _guard = crate::jit::serialize_jit_tests();
        let memory = ExecMem::new(16384).unwrap();
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(memory.base(), &DUMMY_ADDRESSES, &insns);
        generator.and_constant(0, 1, constant);
        let words_for_mask = generator.asm.code.len();
        generator.asm.ret();
        generator.asm.finish();
        memory.write(0, &generator.asm.code);
        let function: extern "C" fn(u64, u64) -> u64 =
            unsafe { core::mem::transmute(memory.base() as usize) };
        (function(0, input), words_for_mask)
    }

    #[test]
    fn and_constant_uses_one_instruction_for_an_encodable_mask() {
        let (result, words) = and_constant_result(0x3ff, 0xffff_ffff_ffff_ffff);
        assert_eq!(result, 0x3ff);
        assert_eq!(words, 1);
        let (result, words) = and_constant_result(!0xfff, 0x1234_5678_9abc_def0);
        assert_eq!(result, 0x1234_5678_9abc_d000);
        assert_eq!(words, 1);
    }

    #[test]
    fn and_constant_falls_back_to_a_register_for_a_mask_that_is_not_a_bitmask_immediate() {
        // 0x1234 and 0xdead_beef are not rotated runs of ones, so `and_imm` would emit nothing.
        for mask in [0x1234u64, 0xdead_beef, 0x0123_4567_89ab_cdef, 0] {
            let (result, words) = and_constant_result(mask, 0xffff_ffff_0f0f_0f0f);
            assert_eq!(result, mask & 0xffff_ffff_0f0f_0f0f, "mask {mask:#x}");
            assert!(words > 1, "mask {mask:#x} needs the constant materialised");
        }
    }

    #[test]
    fn and_constant_does_not_disturb_the_value_register_when_destination_differs() {
        let _guard = crate::jit::serialize_jit_tests();
        let memory = ExecMem::new(16384).unwrap();
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(memory.base(), &DUMMY_ADDRESSES, &insns);
        generator.and_constant(2, 1, 0x1234);
        generator.asm.mov(0, 1);
        generator.asm.add(0, 0, 2, true);
        generator.asm.ret();
        generator.asm.finish();
        memory.write(0, &generator.asm.code);
        let function: extern "C" fn(u64, u64) -> u64 =
            unsafe { core::mem::transmute(memory.base() as usize) };
        assert_eq!(function(0, 0xffff), 0xffff + 0x1234);
    }

    /// Runs the code `rip_to` emits for `offset` with `PAGE_BASE` set to `page_base`. x21 is
    /// callee-saved, so the function saves it (and the link register) around the test.
    fn rip_to_result(page_base: u64, offset: u64) -> (u64, usize) {
        let _guard = crate::jit::serialize_jit_tests();
        let memory = ExecMem::new(16384).unwrap();
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(memory.base(), &DUMMY_ADDRESSES, &insns);
        generator.asm.stp_pre(PAGE_BASE, 30, SP, -16);
        generator.asm.mov(PAGE_BASE, 0);
        let before = generator.asm.code.len();
        generator.rip_to(0, offset);
        let words = generator.asm.code.len() - before;
        generator.asm.ldp_post(PAGE_BASE, 30, SP, 16);
        generator.asm.ret();
        generator.asm.finish();
        memory.write(0, &generator.asm.code);
        let function: extern "C" fn(u64) -> u64 =
            unsafe { core::mem::transmute(memory.base() as usize) };
        (function(page_base), words)
    }

    const PAGE_BASES: [u64; 4] = [
        0,
        0x0000_7f12_3456_7000,
        0xffff_ffff_8100_0000,
        0xffff_ffff_ffff_f000,
    ];

    #[test]
    fn rip_to_adds_every_kind_of_offset_to_the_page_base_with_wraparound() {
        let offsets: [i64; 20] = [
            0,
            1,
            4095,
            4096,
            4097,
            0x12_3456,
            0xff_ffff,
            0x100_0000,
            0x4000_0000,
            0x7fff_f000,
            i64::MAX,
            -1,
            -4095,
            -4096,
            -4097,
            -0x12_3456,
            -0x4000_0000,
            -0x7fff_f000,
            i64::MIN,
            i64::MIN + 1,
        ];
        for page_base in PAGE_BASES {
            for offset in offsets {
                let (result, _) = rip_to_result(page_base, offset as u64);
                assert_eq!(
                    result,
                    page_base.wrapping_add(offset as u64),
                    "base {page_base:#x} offset {offset:#x}"
                );
            }
        }
    }

    #[test]
    fn rip_to_is_one_instruction_for_an_offset_within_a_page_either_way() {
        for offset in [0i64, 1, 100, 4095, -1, -100, -4095] {
            assert_eq!(rip_to_result(0x1000, offset as u64).1, 1, "offset {offset}");
        }
    }

    #[test]
    fn rip_to_is_one_instruction_for_a_whole_number_of_pages() {
        for offset in [4096i64, -4096, 0x7f_f000, -0xff_f000] {
            assert_eq!(rip_to_result(0x1000, offset as u64).1, 1, "offset {offset}");
        }
    }

    #[test]
    fn rip_to_needs_more_than_one_instruction_beyond_a_page() {
        for offset in [4097i64, -4097, 0x12_3456, i64::MAX, i64::MIN] {
            assert!(rip_to_result(0, offset as u64).1 > 1, "offset {offset}");
        }
        for whole_pages in [4096i64, -4096, 0xff_f000, -0xff_f000] {
            assert_eq!(rip_to_result(0, whole_pages as u64).1, 1);
        }
    }

    #[test]
    fn rip_to_leaves_the_host_flags_alone() {
        let _guard = crate::jit::serialize_jit_tests();
        for offset in [0u64, 8, 4096, 0x12_3456, u64::MAX] {
            let memory = ExecMem::new(16384).unwrap();
            let insns: [Insn; 0] = [];
            let mut generator = Gen::new(memory.base(), &DUMMY_ADDRESSES, &insns);
            generator.asm.stp_pre(PAGE_BASE, 30, SP, -16);
            generator.asm.mov(PAGE_BASE, 1);
            // x0 - x0 sets Z and C; the materialisation must not clear them.
            generator.asm.cmp(0, 0, true);
            generator.rip_to(2, offset);
            generator.asm.cset(0, EQ);
            generator.asm.cset(3, CS);
            generator.asm.add(0, 0, 3, true);
            generator.asm.ldp_post(PAGE_BASE, 30, SP, 16);
            generator.asm.ret();
            generator.asm.finish();
            memory.write(0, &generator.asm.code);
            let function: extern "C" fn(u64) -> u64 =
                unsafe { core::mem::transmute(memory.base() as usize) };
            assert_eq!(function(5), 2, "Z and C survived rip_to({offset:#x})");
        }
    }

    #[test]
    fn rip_to_writes_only_its_destination() {
        let _guard = crate::jit::serialize_jit_tests();
        let memory = ExecMem::new(16384).unwrap();
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(memory.base(), &DUMMY_ADDRESSES, &insns);
        generator.asm.stp_pre(PAGE_BASE, 30, SP, -16);
        generator.asm.mov(PAGE_BASE, 0);
        // Sentinels in the scratch registers the address arithmetic uses.
        for register in [SCRATCH_A, SCRATCH_B, SCRATCH_C, VALUE, 1] {
            generator
                .asm
                .mov_imm(register, 0x1111_0000 + register as u64);
        }
        generator.rip_to(ADDRESS, 0x12_3456);
        generator.asm.mov(0, SCRATCH_A);
        generator.asm.add(0, 0, SCRATCH_B, true);
        generator.asm.add(0, 0, SCRATCH_C, true);
        generator.asm.add(0, 0, VALUE, true);
        generator.asm.add(0, 0, 1, true);
        generator.asm.ldp_post(PAGE_BASE, 30, SP, 16);
        generator.asm.ret();
        generator.asm.finish();
        memory.write(0, &generator.asm.code);
        let function: extern "C" fn(u64) -> u64 =
            unsafe { core::mem::transmute(memory.base() as usize) };
        let expected: u64 = [SCRATCH_A, SCRATCH_B, SCRATCH_C, VALUE, 1]
            .iter()
            .map(|&register| 0x1111_0000 + register as u64)
            .sum();
        assert_eq!(function(0x7000), expected);
    }

    /// What `Permute` says each host instruction does is what `Gen::shuffle_bytes` relies on, so
    /// a table it matches must be the table; the differential corpus runs the instructions.
    #[test]
    fn permutes_give_the_tables_they_are_found_for() {
        let mut state = 1u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 33
        };
        let mut found = [0; 2];
        for _ in 0..200_000 {
            // Whole elements of either source or zero, as the shuffles have.
            let size = next() % 4;
            let elements: [u8; 16] = core::array::from_fn(|_| (next() % (40 >> size)) as u8);
            let table: [u8; 16] = core::array::from_fn(|byte| {
                let within = byte & ((1 << size) - 1);
                (elements[byte >> size] << size | within as u8).min(SHUFFLED_ZERO)
            });
            if let Some(permute) = Permute::of(&table) {
                found[0] += 1;
                for (byte, &entry) in table.iter().enumerate() {
                    assert!(permute.gives(byte as u8, entry), "{table:?} {permute:?}");
                }
            } else if let Some((permute, size, element, from)) = Permute::with_insert(&table) {
                found[1] += 1;
                for (byte, &entry) in table.iter().enumerate() {
                    if byte as u32 >> size == element {
                        assert_eq!(entry as usize, from as usize + byte % (1 << size));
                    } else {
                        assert!(permute.gives(byte as u8, entry), "{table:?} {permute:?}");
                    }
                }
            }
        }
        assert!(found[0] > 100 && found[1] > 100, "{found:?}");
    }

    /// The other host's plans too: `eor3` and `bcax` are only planned where they exist.
    #[test]
    fn ternary_plans_compute_their_truth_tables() {
        const OPERANDS: [u8; 3] = [0xf0, 0xcc, 0xaa];
        let half = |table: u8, b: u8, c: u8| {
            (0..8).fold(0, |bits, k| {
                let index = (b >> k & 1) << 1 | c >> k & 1;
                bits | (table >> index & 1) << k
            })
        };
        let [a, b, c] = OPERANDS;
        let of = |operand: u8| OPERANDS[operand as usize];
        for sha3 in [false, true] {
            for table in 0..=u8::MAX {
                let plan = TernaryPlan::of(table, sha3);
                let value = match plan {
                    TernaryPlan::WithoutFirst(table) => half(table, b, c),
                    TernaryPlan::One(step) => step.op.table(of(step.x), of(step.y)),
                    TernaryPlan::Select { by, set, clear } => {
                        of(by) & of(set) | !of(by) & of(clear)
                    }
                    TernaryPlan::Xor3 => a ^ b ^ c,
                    TernaryPlan::XorAndNot {
                        flipped,
                        kept,
                        cleared,
                    } => of(flipped) ^ (of(kept) & !of(cleared)),
                    TernaryPlan::Two {
                        first,
                        second,
                        other,
                        other_first,
                    } => {
                        let between = first.op.table(of(first.x), of(first.y));
                        if other_first {
                            second.table(of(other), between)
                        } else {
                            second.table(between, of(other))
                        }
                    }
                    TernaryPlan::Split {
                        where_set,
                        where_clear,
                    } => a & half(where_set, b, c) | !a & half(where_clear, b, c),
                };
                assert_eq!(value, table, "{plan:?}");
                assert!(sha3 || !matches!(plan, TernaryPlan::Xor3 | TernaryPlan::XorAndNot { .. }));
            }
        }
    }
}
