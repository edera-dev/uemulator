//! WebAssembly block generator. Mirrors `emit_x64.rs` (read its module docs for the exit protocol
//! and the lazy flags), with the differences a wasm host makes:
//!
//! - A block is one function `(cpu: i32) -> i64` in a module of its own (`wasm_encode`). It reads
//!   and writes the `Cpu` and guest RAM directly, because both live in the emulator's linear
//!   memory, and calls the helpers as functions it imports, by their slots in the emulator's
//!   function table: a Rust function pointer on wasm32 is such a table index (`Addrs`). Where
//!   importing the table itself would leak (`wasm_encode::module_of_functions`), the one call
//!   through a slot read at run time, a linked exit's, goes through the dispatcher
//!   (`compile_dispatch`).
//! - There is no host flags register, so nothing mirrors guest flags except the lazy record in
//!   `Cpu` (`store_lazy`). To still make `cmp; jcc` cheap, the operands and result of the last
//!   flag-writing instruction stay in the locals `LHS`, `RHS` and `RES`, and a condition is
//!   computed from them (`Fused`) instead of calling `helper_cond`. The record of an add, sub,
//!   logic op, inc, dec or neg is stored only where something can read it (`Gen::pending_record`):
//!   before a helper call, on a slow-path access and on every way out of the block.
//! - A block leaves for its successor by a tail call to the chain stub (`compile_chain_stub`), the
//!   `lookup_and_goto_ptr` of the native backends: it checks the same things (the event budget,
//!   the exec TLB, the jump cache, the block's validity) and tail-calls the successor, or returns
//!   to the run loop. An exit to a fixed address in the block's own page goes through a link
//!   cell instead (`Gen::linked_exit`): once the stub has found the successor it is tail-called
//!   directly from there. An exit to anywhere else looks for it in the jump targets first
//!   (`Gen::chain_exit`). Every other way out stores `Cpu::rip` and returns
//!   `retired << 8 | status`, and so does every exit when chaining is off (`Addrs::chain == 0`,
//!   the lockstep verifier).
//! - The slow path of a memory access follows its fast one (`Gen::begin_access`), as wasm has no
//!   jump to a label in another place. A branch hint (`Code::hint`) has the engine move it out of
//!   line. A probe that misses asks `helper_tlb_entry` for the displaced entry before it gives up.
//!
//! Every guest instruction without an inline lowering runs through `helper_exec`, so coverage can
//! only matter for speed, never for correctness. A wrong helper type or an out-of-bounds access
//! traps and takes the whole emulator down, which is why the TLB probe mirrors `Cpu::mem_read`
//! exactly and the function types are pinned in `wasm_encode`.

#[cfg(freestanding)]
use crate::prelude::*;
use core::mem::{offset_of, size_of};

use super::blocks::{self, RegionPlan, SLOT_BLOCK_BITS, SLOT_BLOCK_MASK, STRADDLER_TAG};
use super::helpers::*;
use super::lower::{
    self, ALU_ADC, ALU_ADD, ALU_AND, ALU_CMP, ALU_OR, ALU_SBB, ALU_SUB, ALU_TEST, ALU_XOR, Alu,
    Dst, Lower, Lowering, NarrowMultiply, Product, Src, has_segment_base,
};
use super::probe_groups::{self, AddressKey, GuestAddress};
use super::recorder::Role;
use super::stack_run::{self, StackStep};
use super::transitions::{self, ExitSource, Transition};
use super::vector::{
    CompareRelation, DOUBLE_INFINITY_DOUBLED, DOUBLE_MIN_NORMAL_DOUBLED, ElementShift, FloatForm,
    FloatOp, MXCSR_HOST_EXACT, MXCSR_HOST_EXACT_BITS, SINGLE_INFINITY_DOUBLED,
    SINGLE_MIN_NORMAL_DOUBLED, Shuffle, ShuffleOperand, ShuffleSource, float_form, legacy_form,
};
use super::vector::{
    ConvertForm, ConvertOp, MXCSR_PRECISION_FLAG, MXCSR_PRECISION_MASK, ScalarFloatForm,
    ScalarFloatOp, convert_form, scalar_float_form,
};
use super::vector::{
    ExtendForm, FloatMoveMaskForm, InsertExtractForm, MaskCompareForm, MaskPredicate,
    TernaryLogicForm, VariableShiftForm, evex_broadcast_form, extend_form, float_broadcast_form,
    float_move_mask_form, insert_extract_form, lane_extract_form, mask_compare_form,
    ternary_logic_form, variable_shift_form,
};
use super::wasm_encode::{
    BLOCK_I32, BLOCK_I64, BLOCK_TYPE, BLOCK_VOID, BranchHint, Calls, Code, Function, LINK_TYPE,
    import, op, simd, table_module_of_type,
};
use crate::cpu::cet::Cet;
use crate::cpu::decode::{CodeMode, Insn, NO_REG, VEX_OP_FLAG};
use crate::cpu::flags::{
    AC, ARITH, CF, DF, IF, IOPL, LazyFlagsOp, OF, RESERVED_ONE, RF, TF, VM, ZF,
};
use crate::cpu::xsave::{XCR0_AVX, XCR0_AVX512, XCR0_SSE};
use crate::cpu::{
    CR0_EM, CR0_TS, CR4_OSFXSR, CR4_OSXSAVE, Cpu, EFLAGS_ALWAYS_LOADABLE, SEG_GS, SEG_PRESENT, Seg,
    TLB_ENTRIES_PER_MODE, TLB_EXEC_OFFSET, TLB_TAG_SHADOW_STACK, TlbEntry,
};

// Offsets into `Cpu` baked into generated code; see the same list in `emit_x64.rs`. They come from
// `offset_of!` on the wasm32 layout, so they match what the module is instantiated against.
const GPR: u32 = offset_of!(Cpu, gpr) as u32;
const GPR_SIZE: u32 = size_of::<u64>() as u32;
const RIP: u32 = offset_of!(Cpu, rip) as u32;
const ICOUNT: u32 = offset_of!(Cpu, icount) as u32;
const PREPAID_ICOUNT: u32 = offset_of!(Cpu, prepaid_icount) as u32;
const REGION_SKIPPED: u32 = offset_of!(Cpu, region_skipped) as u32;
/// `Cpu::pmu.unretired`: the iterations of a repeated string instruction count in `icount`
/// without retiring an instruction each.
const PMU_UNRETIRED: u32 =
    (offset_of!(Cpu, pmu) + offset_of!(crate::cpu::pmu::Pmu, unretired)) as u32;
const NEXT_EVENT: u32 = offset_of!(Cpu, next_event) as u32;
const RAM_BASE: u32 = offset_of!(Cpu, ram_base) as u32;
/// `ram_base` minus the vCPU's code tag (`Cpu::chain_phys_bias`): what the chain stub subtracts
/// from a host address to get a block key.
const CHAIN_PHYS_BIAS: u32 = offset_of!(Cpu, chain_phys_bias) as u32;
const BLOCK_EXIT_REQUESTED: u32 = offset_of!(Cpu, block_exit_requested) as u32;
const SLOW_ACCESS_INSN: u32 = offset_of!(Cpu, slow_access_insn) as u32;
const JUMP_STAMP: u32 = offset_of!(Cpu, jump_stamp) as u32;
/// `tlb_active_base` is a `u64` holding a 32-bit address here; the low word is the address.
const TLB_ACTIVE_BASE: u32 = offset_of!(Cpu, tlb_active_base) as u32;
const LAZY_OP: u32 = offset_of!(Cpu, lazy_op) as u32;
const EFLAGS: u32 = offset_of!(Cpu, eflags) as u32;
const LAZY_SIZE_SHIFT: u32 = 8;
const LAZY_DST: u32 = offset_of!(Cpu, lazy_dst) as u32;
const LAZY_SRC: u32 = offset_of!(Cpu, lazy_src) as u32;
/// The carry-in of an adc or sbb record.
const LAZY_SRC2: u32 = offset_of!(Cpu, lazy_src2) as u32;
const SEG_BASE: u32 = (offset_of!(Cpu, seg) + offset_of!(Seg, base)) as u32;
const CR0: u32 = offset_of!(Cpu, cr0) as u32;
const CR4: u32 = offset_of!(Cpu, cr4) as u32;
const CPL: u32 = offset_of!(Cpu, cpl) as u32;
/// `Cpu::tlb_holds_ac_translations`: inline `clac` and `popf` hand over to the interpreter while
/// it is set (`Cpu::forget_ac_translations`).
const TLB_HOLDS_AC: u32 = offset_of!(Cpu, tlb_holds_ac_translations) as u32;
const MULTI: u32 = offset_of!(Cpu, multi) as u32;
const PKRU: u32 = offset_of!(Cpu, pkru) as u32;
const TSC_AUX: u32 = offset_of!(Cpu, tsc_aux) as u32;
const KGSBASE: u32 = offset_of!(Cpu, kgsbase) as u32;
const SEG_SELECTOR: u32 = (offset_of!(Cpu, seg) + offset_of!(Seg, sel)) as u32;
/// `Svm::guest`, an `Option<Box<_>>`: a nullable pointer, so a 4-byte word on wasm32 that is
/// zero exactly when no SVM guest runs (whose host could intercept pause, rdtsc and pushf).
const SVM_GUEST: u32 = offset_of!(Cpu, svm.guest) as u32;
const _: () = assert!(size_of::<Option<Box<u8>>>() == size_of::<u32>());
/// CR4.TSD: rdtsc above CPL 0 raises #GP. CR4.PKE: rdpkru and wrpkru exist.
const CR4_TSD: i64 = 1 << 2;
const CR4_PKE: i64 = 1 << 22;
/// EFLAGS.IOPL, bits 13:12.
const IOPL_SHIFT: i64 = 12;
const IOPL_MASK: i64 = 3;
/// What pushf leaves out of the flags image.
const PUSHF_CLEARED: u64 = RF | VM;
const XMM: u32 = offset_of!(Cpu, xmm) as u32;
const ST: u32 = offset_of!(Cpu, st) as u32;
const FSW: u32 = offset_of!(Cpu, fsw) as u32;
const FTW: u32 = offset_of!(Cpu, ftw) as u32;
const XMM_SIZE: u32 = size_of::<u128>() as u32;
const XMM_HALF: u32 = XMM_SIZE / 2;
/// Legacy-SSE 128-bit memory operands must be aligned to this.
const VECTOR_ALIGNMENT: i64 = XMM_SIZE as i64;
const XCR0: u32 = offset_of!(Cpu, xcr0) as u32;
const MXCSR: u32 = offset_of!(Cpu, mxcsr) as u32;
/// What `Cpu::evex_gate` requires of XCR0: the SSE, AVX and AVX-512 state components.
const XCR0_EVEX_STATE: u64 = XCR0_SSE | XCR0_AVX | XCR0_AVX512;
/// What `Cpu::vex_gate` requires of XCR0.
const XCR0_VEX_STATE: u64 = XCR0_SSE | XCR0_AVX;
/// A vector register is four 128-bit lanes (`helpers::vector_lane_offset`), each two i64 halves.
const VECTOR_LANES: u32 = 4;
/// IEEE 754 exponent biases and stored mantissa widths, for bounds built as bit patterns.
const SINGLE_EXPONENT_BIAS: u64 = 127;
const SINGLE_MANTISSA_BITS: u64 = f32::MANTISSA_DIGITS as u64 - 1;
const DOUBLE_EXPONENT_BIAS: u64 = 1023;
const DOUBLE_MANTISSA_BITS: u64 = f64::MANTISSA_DIGITS as u64 - 1;
const LANE_BYTES: u32 = 16;
const HALF_LANE_BYTES: u32 = 8;
const OPMASK: u32 = offset_of!(Cpu, opmask) as u32;
const OPMASK_SIZE: u32 = size_of::<u64>() as u32;
/// k0-k7: the register fields of a kmov name one with their low three bits.
const OPMASK_REGISTER_MASK: u8 = 7;
/// `Insn::rep` of an F2 prefix.
const PREFIX_F2: u8 = 2;
/// `ELEMENT_BITS[log2]`: element `i` of a 128-bit lane of elements of `1 << log2` bytes holds
/// bit `i` (of the element count), for turning write-mask bits into a vector mask
/// (`Gen::push_write_mask`). Bytes and words count to 128 and repeat for the second half of the
/// byte form, whose mask bits arrive as two bytes swizzled across the halves.
const ELEMENT_BITS: [u128; 4] = [
    0x8040_2010_0804_0201_8040_2010_0804_0201,
    0x0080_0040_0020_0010_0008_0004_0002_0001,
    0x0000_0008_0000_0004_0000_0002_0000_0001,
    0x0000_0000_0000_0002_0000_0000_0000_0001,
];
/// i8x16.swizzle indices that spread the two mask bytes of a byte lane over its halves: byte 0
/// of the splat in bytes 0-7, byte 1 in bytes 8-15.
const MASK_BYTE_SPREAD: u128 = 0x0101_0101_0101_0101_0000_0000_0000_0000;
/// The vpcmp immediate's predicates (SDM table of VPCMP), in order: eq, lt, le, false, ne, nlt,
/// nle, true.
const VPCMP_FALSE: u8 = 3;
const VPCMP_TRUE: u8 = 7;
/// The bits of an i8x16.bitmask: one per byte of a 128-bit lane.
const LANE_MASK_BITS: i64 = 16;
/// i8x16.shuffle indices that take bytes 2-3 of every dword of both operands: the high words of
/// two i32x4 products (pmulhw).
const HIGH_WORDS_OF_DWORDS: [u8; 16] = [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31];
/// i8x16.shuffle indices that put dwords 0 and 2 of the first operand in dwords 0 and 1
/// (pmuludq multiplies those); the upper half is a don't-care.
const EVEN_DWORDS_DOWN: [u8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11];
/// A `vector::Shuffle` index past this picks a zero byte; i8x16.shuffle has no such index, so
/// those bytes are cleared with a v128.and after it.
const SHUFFLE_INDICES: u8 = 32;
/// `66 0f 6e` (movd/movq xmm, r/m) and `66 0f 7e` (movd/movq r/m, xmm).
const MOVD_TO_VECTOR: u16 = 0x16e;
const MOVD_FROM_VECTOR: u16 = 0x17e;
const SEG_SIZE: u32 = size_of::<Seg>() as u32;
const SEG_LIMIT: u32 = (offset_of!(Cpu, seg) + offset_of!(Seg, limit)) as u32;
const SEG_FLAGS: u32 = (offset_of!(Cpu, seg) + offset_of!(Seg, flags)) as u32;
const SHADOW_STACK_ON: u32 = offset_of!(Cpu, shadow_stack_on) as u32;
const SSP: u32 = (offset_of!(Cpu, cet) + offset_of!(Cet, ssp)) as u32;
/// Bytes a near call pushes on the shadow stack in 64-bit mode, the only mode compiled.
const SHADOW_STACK_ENTRY: i64 = 8;

const _: () = assert!(size_of::<LazyFlagsOp>() == 1);
/// adcx and adox test `lazy_op` for zero to skip materializing flags that already are.
const _: () = assert!(LazyFlagsOp::Eflags as u8 == 0);
const _: () = assert!(offset_of!(Cpu, lazy_size) == offset_of!(Cpu, lazy_op) + 1);
const _: () = assert!(offset_of!(Cpu, gpr) == 0 || offset_of!(Cpu, gpr) < 1 << 16);

const TLB_TAG: u32 = offset_of!(TlbEntry, tag) as u32;
const TLB_ADDEND: u32 = offset_of!(TlbEntry, addend) as u32;
/// A slot's exec entry is `TLB_EXEC_OFFSET` past its data entry.
const TLB_TAG_EXEC: u32 = (TLB_EXEC_OFFSET + offset_of!(TlbEntry, tag)) as u32;
const TLB_ADDEND_EXEC: u32 = (TLB_EXEC_OFFSET + offset_of!(TlbEntry, addend)) as u32;
const TLB_ENTRY_SHIFT: i32 = size_of::<TlbEntry>().trailing_zeros() as i32;
const _: () = assert!(size_of::<TlbEntry>().is_power_of_two());

const PAGE_SHIFT: i64 = 12;
/// `!0xfff` as an i64 constant (sign-extended).
const PAGE_MASK_NEG: i64 = !((1 << PAGE_SHIFT) - 1);

/// Locals. Parameter 0 is the `Cpu` pointer; the i32 locals follow, then the i64 ones.
const CPU: u32 = 0;
/// `Cpu::tlb_active_base`, loaded once at block entry (CPL only changes inside block-ending
/// instructions).
const TLB_BASE: u32 = 1;
/// The TLB entry a probe selected.
const SLOT: u32 = 2;
/// `TRANSLATION_HOSTS + slot`: the host address of a `Translation`, or 0.
const TRANSLATION_HOSTS: u32 = 3;
const TRANSLATION_SLOTS: usize = 2;
const I32_LOCALS: u32 = 2 + TRANSLATION_SLOTS as u32;
/// `rip & !0xfff` of the page the block runs in; every rip in the block is an offset from it
/// (`Gen::rip_to`), which is what makes blocks position independent.
const PAGE_BASE: u32 = 5;
/// Guest linear address of the memory operand being accessed.
const ADDR: u32 = 6;
/// The value a mov-style instruction moves, or an operand being built.
const VALUE: u32 = 7;
/// Operands and result of the last flag-writing instruction (`Fused`), zero-extended to the
/// operand size. Only flag writers touch them, so a fused condition stays valid across anything
/// else that does not change the flags.
const LHS: u32 = 8;
const RHS: u32 = 9;
const RES: u32 = 10;
/// Status returned by a helper.
const STATUS: u32 = 11;
const SCRATCH: u32 = 12;
const SCRATCH_B: u32 = 13;
/// Where an exit goes (`Gen::chain_exit`), when no helper's status can matter any more.
const EXIT_RIP: u32 = STATUS;
/// The carry-in of an inc/dec, which keep CF and record it in `lazy_src`.
const CARRY: u32 = 14;
const I64_LOCALS: u32 = 10;
/// v128 locals, which only a block that uses them declares (`Gen::vector_locals`): a module
/// with one does not validate on an engine without SIMD. They hold a lane-engine instruction's
/// operand lanes (`Gen::lane_alu`, `Gen::shuffle_lane`), a memory operand of at most one
/// lane, read once (`Gen::lane_rearrange`), and the floating-point forms' refused elements and
/// per-lane results (`Gen::float_vector`); nothing but the vector cache's slots
/// (`VectorCache`) lives in them across instructions.
const VECTOR_FIRST: u32 = 15;
const VECTOR_SECOND: u32 = 16;
const VECTOR_MEMORY: u32 = 17;
const VECTOR_REFUSED: u32 = 18;
/// `VECTOR_RESULTS + lane` for the four 128-bit lanes of a zmm register.
const VECTOR_RESULTS: u32 = 19;
/// `VECTOR_CACHE_FIRST + slot` for the slots of `VectorCache`.
const VECTOR_CACHE_FIRST: u32 = VECTOR_RESULTS + VECTOR_LANES;
const VECTOR_CACHE_SLOTS: usize = 10;
const V128_LOCALS: u32 = VECTOR_CACHE_FIRST + VECTOR_CACHE_SLOTS as u32 - VECTOR_FIRST;
const _: () = assert!(VECTOR_FIRST == 1 + I32_LOCALS + I64_LOCALS);

const GUEST_RAX: u8 = 0;
const GUEST_RCX: u8 = 1;
const GUEST_RDX: u8 = 2;
const GUEST_RSP: u8 = 4;
const GUEST_RSI: u8 = 6;
const GUEST_RDI: u8 = 7;
const GUEST_REX_B: u8 = 1;
const REX_B_REG_SHIFT: u8 = 3;
const OPCODE_REG_MASK: u8 = 7;
const MODRM_MOD_REGISTER: u8 = 3;
/// Byte offset of bits 15:8 inside a guest register slot (little-endian).
const HIGH_BYTE_OFFSET: u32 = 1;
const PUSH_POP_SIZE: i64 = 8;
/// A stack slot in 32-bit code (no 66 prefix).
const LEGACY_SLOT_SIZE: i64 = 4;
const LEA: u16 = 0x8d;

const CONDITION_BELOW: u8 = 2;
const PARITY_BYTE_MASK: i64 = 0xff;
/// The low 32 bits: the result of a 32-bit operation, which also clears the upper half of a
/// register.
const LOW_DWORD: i64 = 0xffff_ffff;
/// An arithmetic shift by this fills every bit with the sign (`cdq`, `cqo`).
const SIGN_FILL_SHIFT: i64 = 63;
/// The `SzpCfOf` word for CF = OF = 1.
const CF_AND_OF: i64 = 3;

const SHIFT_ROL: u8 = 0;
const SHIFT_ROR: u8 = 1;
const SHIFT_SHL: u8 = 4;
const SHIFT_SHR: u8 = 5;
const SHIFT_SAL_ALIAS: u8 = 6;
const SHIFT_SAR: u8 = 7;
/// `SzpCfOf` packs CF in bit 0 and OF in bit 1 of `lazy_src`.
const SHIFT_OF_BIT: i64 = 1;
/// Shift counts of 8-, 16- and 32-bit operands are masked to five bits, not to the width (SDM,
/// SHL), so a narrow shift can move every bit out.
const NARROW_SHIFT_COUNT_MASK: i64 = 0x1f;
/// Multiplying a zero-extended 16-bit value by this copies it into both halves of an i32.
const WORD_REPLICATE: i32 = 0x1_0001;
/// A byte times this is that byte in all four bytes of an i32.
const BYTE_REPLICATE: i32 = 0x0101_0101;
const WIDE_SHIFT_COUNT_MASK: i64 = 0x3f;

/// `Insn::op` of the VEX map-2 (0f38) BMI opcodes: bextr/shlx/sarx/shrx, bzhi/pdep/pext, andn,
/// and the blsr/blsmsk/blsi group (`cpu/bmi.rs`).
const VEX_BMI_SHIFT_OR_BEXTR: u16 = VEX_OP_FLAG | 0x2f7;
const VEX_BMI_BZHI_PEXT_PDEP: u16 = VEX_OP_FLAG | 0x2f5;
const VEX_BMI_ANDN: u16 = VEX_OP_FLAG | 0x2f2;
const VEX_BMI_GROUP17: u16 = VEX_OP_FLAG | 0x2f3;
/// mulx (with F2; the other prefixes are not instructions there).
const VEX_BMI_MULX: u16 = VEX_OP_FLAG | 0x2f6;
/// rorx (VEX F2 0f3a f0): the one BMI2 instruction in map 3, so it has an imm8. OpenSSL's AVX2
/// SHA-512 does every 64-bit rotate with it.
const VEX_BMI_RORX: u16 = VEX_OP_FLAG | 0x3f0;
/// The same opcode without VEX: adcx with 66, adox with F3.
const ADCX_ADOX: u16 = 0x2f6;
/// `Insn::rep` of an F3 prefix.
const PREFIX_F3: u8 = 1;
/// bt/bts/btr/btc r/m, r (0f a3, ab, b3, bb), in operation order, and group 8 (0f ba /4../7)
/// with an imm8 offset.
const BIT_TEST_REGISTER_OFFSET: [u16; 4] = [0x1a3, 0x1ab, 0x1b3, 0x1bb];
const BIT_TEST_IMMEDIATE: u16 = 0x1ba;
/// Group 8's /4 is bt; /5, /6 and /7 are bts, btr and btc (/0../3 are #UD).
const GROUP8_FIRST_BIT_OP: u8 = 4;
const BIT_SET: u8 = 1;
const BIT_RESET: u8 = 2;
/// Group 3 /6 and /7: div and idiv.
const GROUP3_DIV: u8 = 6;
const GROUP3_IDIV: u8 = 7;
/// VEX 0f 98 kortest and 0f 99 ktest (the opmask register tests).
const KORTEST: u16 = VEX_OP_FLAG | 0x198;
const KTEST: u16 = VEX_OP_FLAG | 0x199;
/// VEX 0f 77: vzeroupper (VEX.L 0) and vzeroall (VEX.L 1).
const VZERO: u16 = VEX_OP_FLAG | 0x177;
/// The vector registers vzeroupper and vzeroall clear (zmm16-31 keep their contents).
const VZERO_REGISTERS: u8 = 16;
const GUEST_RBX: u8 = 3;
const GUEST_RBP: u8 = 5;
/// cmpxchg16b's operand, which must be aligned to its size.
const DOUBLE_QUADWORD_BYTES: u8 = 16;
const BMI_GROUP_BLSR: u8 = 1;
const BMI_GROUP_BLSMSK: u8 = 2;
const BMI_GROUP_BLSI: u8 = 3;
/// bzhi reads its index from bits 7:0 of vvvv.
const BZHI_INDEX_MASK: i64 = 0xff;

/// A 64-bit operand as two 32-bit limbs, for the high half of a product (`Gen::mul_high`).
const LIMB_BITS: i64 = 32;

/// Byte-swap masks: every other byte, every other 16-bit word.
const ALTERNATE_BYTES_64: i64 = 0x00ff_00ff_00ff_00ff;
const ALTERNATE_WORDS_64: i64 = 0x0000_ffff_0000_ffff;
const ALTERNATE_BYTES_32: i64 = 0x00ff_00ff;

/// Addresses the generated code bakes in: how it reaches the Rust helpers and the chain stubs
/// (`calls`: a function pointer on wasm32 is its index in the function table), and the address of
/// the 8-byte slot slow-path loads write their value to. Built once per `Jit` by `wasm::addrs`.
pub(crate) struct Addrs {
    pub calls: Calls,
    pub out: u32,
    /// Table slot of the chain stub, or 0 when blocks return to the run loop between each other.
    pub chain: u32,
    /// Table slot of the chain stub that also fills a link cell (`compile_chain_stub`), or 0
    /// when exits are not linked.
    pub chain_link: u32,
    /// Address of the jump targets (`wasm::JumpTargets`), or 0 when exits do not look there.
    pub jump_targets: u32,
    /// The host compiles fixed-width SIMD, which the vector lowerings other than moves need.
    pub simd: bool,
    /// Address of the CRC-32C slicing-by-4 tables (`cpu::crc32c_tables`, 1 KiB each, the byte
    /// table first) that crc32 looks bytes up in.
    pub crc32c_tables: u32,
}

/// The jump targets: a direct-mapped table from guest rip to the block last entered there, which
/// the exits that cannot be linked (indirect ones, and those to other pages) look in themselves
/// before they ask the chain stub (`Gen::chain_exit`). An entry is the rip, then a word that is
/// the block's table slot with the stamp (`Cpu::jump_stamp`) it was made under above it: exact
/// for as long as that stamp stands, without a look at the exec TLB or the block's validity.
/// Only the chain stub makes entries, after its full hit path.
const JUMP_TARGET_RIP: u32 = 0;
const JUMP_TARGET_WORD: u32 = 8;
pub(crate) const JUMP_TARGET_SHIFT: u32 = 4;
pub(crate) const JUMP_TARGET_BITS: u32 = 12;
/// The bits of an entry's word below the stamp.
pub(crate) const JUMP_TARGET_SLOT_BITS: u32 = 24;

/// Leaves the address of the jump target entry for the guest address in `rip` in `entry`.
fn jump_target_entry(c: &mut Code, jump_targets: u32, rip: u32, entry: u32) {
    // The page's low bits over the offset in it.
    c.local_get(rip)
        .op(op::I32_WRAP_I64)
        .local_tee(entry)
        .local_get(entry)
        .i32_const(JUMP_TARGET_BITS as i32)
        .op(op::I32_SHR_U)
        .op(op::I32_XOR)
        .i32_const((1 << JUMP_TARGET_BITS) - 1)
        .op(op::I32_AND)
        .i32_const(JUMP_TARGET_SHIFT as i32)
        .op(op::I32_SHL)
        .i32_const(jump_targets as i32)
        .op(op::I32_ADD)
        .local_set(entry);
}

/// A link cell: where a block's exit to a fixed address in its own page remembers the block it
/// leads to, so the next time it can tail-call it directly instead of going through the chain
/// stub. The block index sits at offset 0 and the table slot at offset 4 (one little-endian
/// `u64` on the Rust side, `wasm::Block::_links`); slot 0, the null function, is an empty cell.
/// Only the linking stub writes a cell, and only after its full hit path. A cell is trusted for as
/// long as its own block is valid: the block it names decoded from the same page, and a page's
/// blocks are dropped together.
pub(crate) const LINK_CELL_BLOCK: u32 = 0;
pub(crate) const LINK_CELL_SLOT: u32 = 4;
pub(crate) const LINK_CELL_SIZE: u32 = 8;
/// Exits to fixed addresses a block can link: one per conditional branch before its last
/// instruction (blocks run on past them, `blocks::decode_block`), plus two at its end (a jcc's
/// two outcomes, or a jmp, a call or the fall-through). Past `MAX_LINKS_PER_BLOCK` the rest go
/// through the chain stub unlinked.
pub(crate) fn link_cells_for(insns: &[Insn]) -> u32 {
    const END_EXITS: u32 = 2;
    let side_exits = insns[..insns.len() - 1]
        .iter()
        .filter(|insn| is_conditional_branch(insn))
        .count() as u32;
    (side_exits + END_EXITS).min(MAX_LINKS_PER_BLOCK)
}
const MAX_LINKS_PER_BLOCK: u32 = 8;
/// Page offsets below this are in the block's own page (`Gen::rip_to`).
const PAGE_SIZE: u64 = 1 << PAGE_SHIFT;

/// What `compile_block` produces.
pub(crate) struct CompiledBlock {
    /// The block's function body, a `BLOCK_TYPE` function with `I32_LOCALS` and `I64_LOCALS`
    /// (`function`); `wasm_encode::module_of_functions` wraps one or several in a module.
    pub code: Vec<u8>,
    pub hints: Vec<BranchHint>,
    /// Guest instructions lowered inline.
    pub inlined: u32,
    /// Flag records the block leaves out because a later instruction overwrites them.
    pub flag_records_skipped: u32,
    /// `V128_LOCALS` when the body uses them, else 0 (see `VECTOR_FIRST`).
    pub v128_locals: u32,
    #[cfg(jit_profile)]
    pub profile: Option<super::profile::BlockProfile>,
}

/// What an instruction still has to do when its store is done, as `Gen::mem_store` wants it.
#[derive(Clone, Copy)]
struct Completion<'a, 'f> {
    next: u64,
    /// Everything but `Cpu::rip`; it runs on a path that leaves the block, so it must not change
    /// the generator's state.
    finish: &'f dyn Fn(&mut Gen<'a>),
}

/// The blocks `Gen::begin_access` opens.
const ACCESS_BLOCKS: u32 = 2;

/// What `Gen::begin_vector_access` opened.
#[derive(Clone, Copy, PartialEq)]
enum VectorAccess {
    /// Nothing: a register operand, and the block checked the gate before.
    Unconditional,
    /// An `if` on the gate.
    Gated,
    /// `Gen::begin_access`, for a memory operand.
    Memory,
}

/// The read-modify-write of a memory operand that `Gen::memory_rmw` lowers.
#[derive(Clone, Copy)]
enum RmwOp {
    /// add, or, and, sub or xor (`ALU_*`) with a register or immediate operand
    Alu(u8, Src),
    Inc,
    Dec,
    Xadd,
    Xchg,
    Cmpxchg,
    /// bts, btr or btc (`BIT_SET`, `BIT_RESET`, 3) with an immediate bit offset, masked to the
    /// width
    BitTest(u8, u32),
}

#[derive(Clone, Copy, PartialEq)]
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

#[derive(Clone, Copy, PartialEq)]
enum FusedOp {
    Add,
    Sub,
    Logic,
}

/// What the locals `LHS`, `RHS` and `RES` hold: the operands and (masked) result of the last
/// flag-writing instruction, so conditions need no call.
#[derive(Clone, Copy, PartialEq)]
struct Fused {
    op: FusedOp,
    size: u8,
    /// False after inc/dec: CF is the carry-in, which only the lazy record knows.
    carry_known: bool,
}

fn opcode_register(insn: &Insn) -> u8 {
    (insn.op as u8 & OPCODE_REG_MASK) | ((insn.rex & GUEST_REX_B) << REX_B_REG_SHIFT)
}

fn register_offset(reg: u8, high: bool) -> u32 {
    GPR + GPR_SIZE * reg as u32 + if high { HIGH_BYTE_OFFSET } else { 0 }
}

fn width_mask(size: u8) -> i64 {
    match size {
        1 => 0xff,
        2 => 0xffff,
        4 => LOW_DWORD,
        _ => -1,
    }
}

fn sign_bit(size: u8) -> i64 {
    (1u64 << (8 * size as u32 - 1)) as i64
}

fn load_opcode(size: u8, signed: bool) -> u8 {
    match (size, signed) {
        (1, false) => op::I64_LOAD8_U,
        (1, true) => op::I64_LOAD8_S,
        (2, false) => op::I64_LOAD16_U,
        (2, true) => op::I64_LOAD16_S,
        (4, false) => op::I64_LOAD32_U,
        (4, true) => op::I64_LOAD32_S,
        _ => op::I64_LOAD,
    }
}

/// A register write: byte and word operands are merged by a narrow store, wider ones replace all
/// 64 bits, so a 4-byte value must already be zero-extended.
fn register_store_opcode(size: u8) -> u8 {
    match size {
        1 => op::I64_STORE8,
        2 => op::I64_STORE16,
        _ => op::I64_STORE,
    }
}

fn memory_store_opcode(size: u8) -> u8 {
    match size {
        1 => op::I64_STORE8,
        2 => op::I64_STORE16,
        4 => op::I64_STORE32,
        _ => op::I64_STORE,
    }
}

fn sign_extend_opcode(size: u8) -> Option<u8> {
    match size {
        1 => Some(op::I64_EXTEND8_S),
        2 => Some(op::I64_EXTEND16_S),
        4 => Some(op::I64_EXTEND32_S),
        _ => None,
    }
}

pub(crate) struct Gen<'a> {
    c: Code,
    addrs: &'a Addrs,
    /// Generated code embeds addresses into this slice (for `helper_exec`), so the caller must
    /// keep it alive as long as the block.
    insns: &'a [Insn],
    flags: Option<Fused>,
    /// Block index of the last instruction whose clock read was paid for in advance; see
    /// `Gen::helper`.
    prepaid_insns: u32,
    pub inlined: u32,
    /// Offset of the block's first instruction in its page.
    entry_rip: u64,
    /// The lazy record of the last flag writer, not stored yet: its operation and size, with
    /// `RES` and this local (`RHS`, or `CARRY` for inc/dec) holding its values. Stored where
    /// something can read the record (`Gen::flush_flags`, `Gen::materialize_flags`), and dropped
    /// when the next flag writer replaces it, which is most of the time.
    pending_record: Option<(LazyFlagsOp, u8, u32)>,
    pub flag_records_skipped: u32,
    /// Address of the block's `link_count` link cells (`link_cells_for`), or 0 when its exits
    /// are not linked.
    link_cells: u32,
    link_count: u32,
    links_used: u32,
    /// Whether the instruction being lowered is the block's last: a conditional branch anywhere
    /// else is a side exit, and the block goes on after it.
    last: bool,
    /// The block jumps back to its own first instruction, and its body is a wasm `loop` opened
    /// at this `Code::depth` (`Gen::back_edge`).
    self_loop: Option<u32>,
    /// The block's internal branches and joins (`blocks::RegionPlan`), set by `compile`.
    plan: RegionPlan,
    /// For each internal branch (by its instruction's index), the `Code::depth` of the wasm
    /// `block` whose end is its landing in front of its target (`open_region_blocks`), and the
    /// `prepaid_insns` and `JoinState` it left with.
    branch_landings: Vec<Option<(u32, u32, JoinState)>>,
    /// For each join, the `Code::depth` of the `block` that ends right at it.
    join_blocks: Vec<Option<u32>>,
    /// An inline SSE (or AVX-512) instruction already checked `Cpu::sse`'s (`Cpu::evex_gate`'s)
    /// conditions on the way here: the block's later ones skip the check. What changes CR0, CR4
    /// or XCR0 ends a block, and an earlier check that failed left it through the interpreter.
    sse_gated: bool,
    mmx_gated: bool,
    evex_gated: bool,
    /// The same for `Cpu::vex_gate`, which the AVX-512 gate implies and the SSE one does not.
    vex_gated: bool,
    /// The block uses the v128 locals (`VECTOR_FIRST`...), so its function declares them.
    vector_locals: bool,
    vector_cache: VectorCache,
    /// Set by an instruction whose lowering keeps the vector cache right itself: it writes
    /// guest vector lanes only through `commit_lane`, `store_lane` or `forget_lane`.
    uses_vector_cache: bool,
    /// Calls emitted on a path that goes on in the block to something that may write guest
    /// vector registers behind the cache (the interpreter, `helper_whole_vector`, pause), which
    /// empty it (`after_instruction`). `helper_in_branch` reloads the cache instead.
    vector_clobbering_calls: u32,
    /// The block is 32-bit code (`JitMode::Flat32`, `docs/plans/42-legacy-jit.md`): effective
    /// addresses, ESP and EIP wrap at 4 GiB, stack slots are 4 bytes, and FS and GS operands
    /// get the inline segment check (`legacy_segment`).
    legacy32: bool,
    /// The instruction being lowered and its rip, for `legacy_segment`'s fallback.
    current: (usize, u64),
    /// The `Code::depth` where its lowering starts, for `reach`.
    instruction_depth: u32,
    /// The `Code::depth` of the wasm `block` around an instruction with an FS or GS override in
    /// 32-bit code: `legacy_segment`'s interpreter fallback branches out of it, past the inline
    /// code. `None` outside such an instruction.
    segment_exit: Option<u32>,
    /// `legacy_segment` emitted its check for the current instruction.
    segment_checked: bool,
    /// The guest `rip` of every instruction, as `compile` got them.
    rips: Vec<u64>,
    /// The memory operand that `mem_load` and `mem_store` access; `None` when it is in `ADDR`.
    operand: Option<GuestAddress>,
    translations: [Option<Translation>; TRANSLATION_SLOTS],
    /// Slots that ever held one, a bit each.
    translations_used: u32,
    /// Guest registers written since `sync_translations`, a bit each.
    written: u16,
}

/// A page translation that `TRANSLATION_HOSTS + slot` holds, checked by one probe for a range of
/// guest addresses so that the accesses inside it need none (`Gen::reach`, the aarch64
/// `emit::Translation`). At run time the local is right for that whole range or 0, which every use
/// tests: a miss of the shared probe leaves 0, and so does every slow path that comes back into the
/// block (`Gen::zero_translations`), as what it calls may fault pages in, flush the TLB or make a
/// code page read-only. A call on the way everything takes has the generator forget it instead
/// (`Gen::helper`). Nothing else changes this vCPU's TLB inside a block.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Translation {
    key: AddressKey,
    /// Displacements from `key` of the first and last byte checked. The local holds the address of
    /// the first, so every access is at an offset that a memarg can hold.
    low: i64,
    high: i64,
    /// The probe was a store's. A load's does not see read-only pages, code pages and pages the
    /// dirty log watches, all of which a store must miss.
    writable: bool,
    /// What is left of `probe_groups::Group::reuse`, to pick which one to give up.
    expected_uses: u32,
}

impl Translation {
    fn covers(&self, address: GuestAddress, bytes: u32, stores: bool) -> bool {
        self.key == address.key
            && address.displacement >= self.low
            && address
                .displacement
                .checked_add(bytes as i64 - 1)
                .is_some_and(|last| last <= self.high)
            && (self.writable || !stores)
    }
}

/// What the generator knows at a join that it may keep when every way in knows the same
/// (`Gen::enter_join`).
#[derive(Clone, Copy, Default)]
struct JoinState {
    flags: Option<Fused>,
    pending_record: Option<(LazyFlagsOp, u8, u32)>,
    sse_gated: bool,
    /// The block already checked `VectorGate::Mmx`, alone or in the SSE gate.
    mmx_gated: bool,
    evex_gated: bool,
    vex_gated: bool,
    vector_cache: VectorCache,
    translations: [Option<Translation>; TRANSLATION_SLOTS],
}

impl JoinState {
    fn meet(self, other: JoinState) -> JoinState {
        JoinState {
            flags: self.flags.filter(|_| self.flags == other.flags),
            vector_cache: self.vector_cache.meet(other.vector_cache),
            // How much use is left is a guess, which does not have to agree.
            translations: core::array::from_fn(|slot| {
                let (held, others) = (self.translations[slot]?, other.translations[slot]?);
                let expected_uses = held.expected_uses.min(others.expected_uses);
                let held = Translation {
                    expected_uses,
                    ..held
                };
                (held
                    == Translation {
                        expected_uses,
                        ..others
                    })
                .then_some(held)
            }),
            pending_record: self
                .pending_record
                .filter(|_| self.pending_record == other.pending_record),
            sse_gated: self.sse_gated && other.sse_gated,
            mmx_gated: self.mmx_gated && other.mmx_gated,
            evex_gated: self.evex_gated && other.evex_gated,
            vex_gated: self.vex_gated && other.vex_gated,
        }
    }
}

/// Guest vector lanes kept in v128 locals across the instructions of a block, the wasm
/// counterpart of the aarch64 `emit::VectorCache` (`docs/plans/39-vector-jit.md`): slot `i`
/// is local `VECTOR_CACHE_FIRST + i` and holds the 128-bit lane of `Cpu` at `offsets[i]`
/// (`vector_lane_offset`). Write-through: every lane stored goes to `Cpu` too, so block exits,
/// faults and the interpreter need nothing, and engines that forward a store to the next load
/// lose nothing either. Locals survive calls, but what a call runs may write `Cpu`'s vector
/// registers behind the slots, so the one thing to get right is never reading a stale slot:
/// - a lane written to `Cpu` other than through `commit_lane`/`store_lane` is forgotten
///   (`forget_lane`, as `zero_vector_lanes` does);
/// - after an instruction that did not keep the cache itself (`Gen::uses_vector_cache`) and
///   is not one of `leaves_vector_registers_alone`, or that called something that may write
///   vector registers (`Gen::vector_clobbering_calls`), the cache is emptied
///   (`Gen::after_instruction`);
/// - `helper_in_branch`, the slow side of every inline lowering, reloads every slot from `Cpu`
///   after its call, so both sides agree where they join. It is always the branch emitted
///   after the fast one, so the slots it reloads are the ones the fast side leaves.
///
/// The state is a translation-time fact about each path: at a region's join (`Gen::enter_join`)
/// it is what every way in agrees on (`VectorCache::meet`), and at the self-loop's head (the
/// block's start) it is empty.
#[derive(Clone, Copy, Default)]
struct VectorCache {
    offsets: [Option<u32>; VECTOR_CACHE_SLOTS],
    last_used: [u32; VECTOR_CACHE_SLOTS],
    clock: u32,
}

impl VectorCache {
    /// The slots both caches hold for the same lane. The cache is write-through, so a slot that
    /// both ways into a join hold is right on each: it holds that way's value of the lane.
    fn meet(self, other: VectorCache) -> VectorCache {
        let mut met = self;
        for (slot, held) in met.offsets.iter_mut().enumerate() {
            if *held != other.offsets[slot] {
                *held = None;
            }
        }
        met
    }

    fn slot_of(&self, offset: u32) -> Option<usize> {
        self.offsets.iter().position(|&held| held == Some(offset))
    }

    fn touch(&mut self, slot: usize) {
        self.clock += 1;
        self.last_used[slot] = self.clock;
    }

    /// The slot for `offset`: the one holding it, else an empty one, else the least recently
    /// used (nothing to write back: memory is current).
    fn claim(&mut self, offset: u32) -> usize {
        let slot = self.slot_of(offset).unwrap_or_else(|| {
            self.offsets
                .iter()
                .position(Option::is_none)
                .unwrap_or_else(|| {
                    (0..VECTOR_CACHE_SLOTS)
                        .min_by_key(|&slot| self.last_used[slot])
                        .unwrap_or(0)
                })
        });
        self.offsets[slot] = Some(offset);
        self.touch(slot);
        slot
    }

    fn forget(&mut self, offset: u32) {
        if let Some(slot) = self.slot_of(offset) {
            self.offsets[slot] = None;
        }
    }

    fn clear(&mut self) {
        self.offsets = [None; VECTOR_CACHE_SLOTS];
    }
}

impl<'a> Gen<'a> {
    pub fn new(addrs: &'a Addrs, insns: &'a [Insn], link_cells: u32, link_count: u32) -> Self {
        Gen {
            c: Code::default(),
            addrs,
            insns,
            flags: None,
            prepaid_insns: 0,
            inlined: 0,
            entry_rip: 0,
            pending_record: None,
            flag_records_skipped: 0,
            link_cells,
            link_count,
            links_used: 0,
            last: false,
            self_loop: None,
            plan: RegionPlan::default(),
            branch_landings: Vec::new(),
            join_blocks: Vec::new(),
            sse_gated: false,
            mmx_gated: false,
            evex_gated: false,
            vex_gated: false,
            vector_locals: false,
            vector_cache: VectorCache::default(),
            uses_vector_cache: false,
            vector_clobbering_calls: 0,
            legacy32: insns
                .first()
                .is_some_and(|insn| insn.mode != CodeMode::Long64),
            current: (0, 0),
            instruction_depth: 0,
            segment_exit: None,
            segment_checked: false,
            rips: Vec::new(),
            operand: None,
            translations: [None; TRANSLATION_SLOTS],
            translations_used: 0,
            written: 0,
        }
    }

    /// Keeps the vector cache right after instruction `index`, before which
    /// `vector_clobbering_calls` was `clobbering_before` (see `VectorCache`).
    fn after_instruction(&mut self, index: usize, clobbering_before: u32) {
        let uses_cache = core::mem::take(&mut self.uses_vector_cache);
        if self.vector_clobbering_calls != clobbering_before
            || !(uses_cache || super::vector::leaves_vector_registers_alone(&self.insns[index]))
        {
            self.vector_cache.clear();
        }
        self.sync_translations(Some(index));
        self.operand = None;
    }

    /// Loads every slot of the vector cache from `Cpu`, after a call that may have written the
    /// lanes they hold.
    fn reload_vector_cache(&mut self) {
        let outer = self.c.enter_role(Role::VectorMove);
        for (slot, offset) in self.vector_cache.offsets.into_iter().enumerate() {
            if let Some(offset) = offset {
                self.c
                    .local_get(CPU)
                    .simd_mem(simd::V128_LOAD, offset)
                    .local_set(VECTOR_CACHE_FIRST + slot as u32);
            }
        }
        self.c.leave_role(outer);
    }

    /// Pushes the guest lane at `Cpu` offset `offset`, from its slot, or from memory into one.
    fn load_lane(&mut self, offset: u32) {
        let outer = self.c.enter_role(Role::VectorMove);
        self.vector_locals = true;
        if let Some(slot) = self.vector_cache.slot_of(offset) {
            self.vector_cache.touch(slot);
            self.c.local_get(VECTOR_CACHE_FIRST + slot as u32);
            self.c.leave_role(outer);
            return;
        }
        let slot = self.vector_cache.claim(offset);
        self.c
            .local_get(CPU)
            .simd_mem(simd::V128_LOAD, offset)
            .local_tee(VECTOR_CACHE_FIRST + slot as u32);
        self.c.leave_role(outer);
    }

    /// Stores the v128 on the stack (above a `CPU` pushed before it) to the guest lane at `Cpu`
    /// offset `offset`, and keeps it in a slot.
    fn store_lane(&mut self, offset: u32) {
        let outer = self.c.enter_role(Role::VectorMove);
        self.vector_locals = true;
        let slot = self.vector_cache.claim(offset);
        self.c
            .local_tee(VECTOR_CACHE_FIRST + slot as u32)
            .simd_mem(simd::V128_STORE, offset);
        self.c.leave_role(outer);
    }

    /// For a lane written to `Cpu` other than through `store_lane`.
    fn forget_lane(&mut self, offset: u32) {
        self.vector_cache.forget(offset);
    }

    /// Pushes, as an i64, the `bytes` (4 or 8) at byte `offset` of 128-bit lane 0 of vector
    /// register `register`, zero-extended: from the cache with SIMD, else from `Cpu`.
    fn push_register_part(&mut self, register: u8, offset: u32, bytes: u8) {
        let lane_offset = vector_lane_offset(register, 0) as u32;
        if !self.addrs.simd || !offset.is_multiple_of(bytes as u32) {
            self.c
                .local_get(CPU)
                .mem(load_opcode(bytes, false), lane_offset + offset);
            return;
        }
        self.load_lane(lane_offset);
        if bytes == 8 {
            self.c
                .extract_lane(simd::I64X2_EXTRACT_LANE, (offset / 8) as u8);
        } else {
            self.c
                .extract_lane(simd::I32X4_EXTRACT_LANE, (offset / 4) as u8)
                .op(op::I64_EXTEND_I32_U);
        }
    }

    /// Turns the i64 on the stack into a v128 with it as the low quadword and zero above, the
    /// lane a zero-extending move (movd, movq, movss and movsd from memory) leaves.
    fn low_quadword_lane(&mut self) {
        const LOW_QUADWORD: u128 = u64::MAX as u128;
        self.c
            .simd(simd::I64X2_SPLAT)
            .v128_const(LOW_QUADWORD)
            .simd(simd::V128_AND);
    }

    fn end(&mut self) {
        self.c.op(op::END);
    }

    /// Closes the function body, and the self-loop around it if there is one.
    fn finish(&mut self) {
        if self.self_loop.is_some() {
            self.end();
        }
        self.end();
    }

    /// `PAGE_BASE + rip`, where `rip` is the offset in the block's page that blocks carry around
    /// instead of guest addresses (wrapping: a jump to a lower page is negative).
    fn rip_to(&mut self, rip: u64) {
        self.c.local_get(PAGE_BASE);
        if rip != 0 {
            self.c.i64_const(rip as i64).op(op::I64_ADD);
        }
        // EIP wraps at 4 GiB (`Cpu::branch_near`).
        self.wrap_to_32_bits();
    }

    /// Truncates the i64 on top of the stack, an offset or stack address just computed, to 32
    /// bits in 32-bit code.
    fn wrap_to_32_bits(&mut self) {
        if self.legacy32 {
            self.c.i64_const(LOW_DWORD).op(op::I64_AND);
        }
    }

    fn store_rip(&mut self, rip: u64) {
        self.c.local_get(CPU);
        self.rip_to(rip);
        self.c.mem(op::I64_STORE, RIP);
    }

    fn store_cpu_u64(&mut self, offset: u32, value: u64) {
        self.c
            .local_get(CPU)
            .i64_const(value as i64)
            .mem(op::I64_STORE, offset);
    }

    /// Leave the block normally having retired `retired` instructions.
    fn exit_ok(&mut self, retired: u32) {
        self.c
            .i64_const((retired as i64) << EXIT_COUNT_SHIFT)
            .op(op::RETURN);
    }

    /// Opens the wasm `block`s of the region's internal branches (`RegionPlan`): one per branch,
    /// ending at that branch's landing just in front of its target, and one per join, ending at
    /// the join. They all open here and close in address order (`enter_join`), so they nest:
    /// the one that closes first is the innermost.
    fn open_region_blocks(&mut self) {
        let count = self.insns.len();
        self.branch_landings = vec![None; count];
        self.join_blocks = vec![None; count];
        // (closing join, branch index or `count` for the join's own block), opened in the
        // reverse of their closing order.
        let mut closing: Vec<(usize, usize)> = Vec::new();
        for join in (0..count).filter(|&index| self.plan.joins[index]) {
            for branch in 0..join {
                if self.plan.targets[branch] == Some(join) && branch + 1 != join {
                    closing.push((join, branch));
                }
            }
            closing.push((join, count));
        }
        for &(join, branch) in closing.iter().rev() {
            self.c.begin_block();
            if branch == count {
                self.join_blocks[join] = Some(self.c.depth());
            } else {
                self.branch_landings[branch] = Some((self.c.depth(), 0, JoinState::default()));
            }
        }
    }

    /// Takes the internal branch of instruction `index` (`RegionPlan::targets`): out to its
    /// landing (`enter_join`), which stores the deferred flag record unless the join keeps it. A
    /// branch to the very next instruction emits nothing.
    fn internal_branch(&mut self, index: usize) {
        let Some((depth, _, _)) = self.branch_landings[index] else {
            return;
        };
        self.branch_landings[index] = Some((depth, self.prepaid_insns, self.join_state()));
        let label = self.c.depth() - depth;
        self.c.br(label);
    }

    /// What a join keeps when every way in agrees on it (`enter_join`).
    fn join_state(&mut self) -> JoinState {
        self.sync_translations(None);
        JoinState {
            flags: self.flags,
            pending_record: self.pending_record,
            sse_gated: self.sse_gated,
            mmx_gated: self.mmx_gated,
            evex_gated: self.evex_gated,
            vex_gated: self.vex_gated,
            vector_cache: self.vector_cache,
            translations: self.translations,
        }
    }

    /// Starts instruction `index`, a join of the region: closes the landings of the branches to
    /// it, each with the code that makes its accounting what the join expects, and the join's
    /// own block. The join keeps what every way in agrees on (`JoinState`): the fused flag locals
    /// and the deferred record, which name locals that hold on each way in the values they were
    /// made from, the gates checked and the vector cache's common slots. Otherwise each way in
    /// stores its record. Every way in pays up to the same `prepaid_insns`.
    ///
    /// `icount` accounting in a region counts list positions, which is what every exit and
    /// prepayment already does with the instruction index. A branch that jumps over `s`
    /// instructions takes them back off `icount`, so the count stays right on every path, and
    /// is short of them only until the next payment (`Cpu::now_ns` allows for that). The join's
    /// `prepaid_insns` is the largest any way in brings; each way in pays up to it.
    fn enter_join(&mut self, index: usize) {
        let falls_into = self.plan.falls_into[index];
        let branches: Vec<(usize, u32, JoinState)> = (0..index)
            .filter_map(|branch| match self.branch_landings[branch] {
                Some((_, prepaid, state)) if self.plan.targets[branch] == Some(index) => {
                    Some((branch, prepaid, state))
                }
                _ => None,
            })
            .collect();
        let mut prepaid = if falls_into { self.prepaid_insns } else { 0 };
        let mut state = falls_into.then(|| self.join_state());
        for &(_, branch_prepaid, branch_state) in &branches {
            prepaid = prepaid.max(branch_prepaid);
            state = Some(state.map_or(branch_state, |state| state.meet(branch_state)));
        }
        let state = state.unwrap_or_default();
        let join_depth = self.join_blocks[index].expect("every join has a block");
        if falls_into {
            if state.pending_record.is_none() {
                self.flush_flags();
            }
            if prepaid > self.prepaid_insns {
                self.prepay(prepaid as usize);
            }
            if !branches.is_empty() {
                let label = self.c.depth() - join_depth;
                self.c.br(label);
            }
        }
        for (position, &(branch, branch_prepaid, branch_state)) in branches.iter().enumerate() {
            self.end();
            self.c.count_from(None, "internal branch");
            if state.pending_record.is_none()
                && let Some((lazy, size, src)) = branch_state.pending_record
            {
                self.store_lazy(lazy, size, src);
            }
            let skipped = (index - branch - 1) as i64;
            let adjustment = prepaid as i64 - branch_prepaid as i64 - skipped;
            if adjustment != 0 {
                self.c
                    .local_get(CPU)
                    .local_get(CPU)
                    .mem(op::I64_LOAD, ICOUNT)
                    .i64_const(adjustment)
                    .op(op::I64_ADD)
                    .mem(op::I64_STORE, ICOUNT);
            }
            if prepaid != branch_prepaid {
                self.store_cpu_u64(PREPAID_ICOUNT, prepaid as u64);
            }
            if self.addrs.chain == 0 && skipped > 0 {
                self.c
                    .local_get(CPU)
                    .local_get(CPU)
                    .mem(op::I64_LOAD, REGION_SKIPPED)
                    .i64_const(skipped)
                    .op(op::I64_ADD)
                    .mem(op::I64_STORE, REGION_SKIPPED);
            }
            if position + 1 < branches.len() {
                let label = self.c.depth() - join_depth;
                self.c.br(label);
            }
        }
        self.end();
        self.pending_record = state.pending_record;
        self.flags = state.flags;
        self.prepaid_insns = prepaid;
        self.sse_gated = state.sse_gated;
        self.mmx_gated = state.mmx_gated;
        self.evex_gated = state.evex_gated;
        self.vex_gated = state.vex_gated;
        self.vector_cache = state.vector_cache;
        self.translations = state.translations;
    }

    /// Ends the block at a fixed guest address.
    fn chain_to(&mut self, rip: u64, retired: u32) {
        let outer = self.c.enter_role(Role::Exit);
        self.materialize_flags();
        if let Some(loop_depth) = self.self_loop
            && rip == self.entry_rip
        {
            self.back_edge(loop_depth, retired);
            self.c.leave_role(outer);
            return;
        }
        self.c.local_get(CPU);
        self.rip_to(rip);
        self.c.local_tee(EXIT_RIP).mem(op::I64_STORE, RIP);
        match self.next_link_cell(rip) {
            Some(cell) => self.linked_exit(cell, retired),
            None => {
                let kind = if rip >> PAGE_SHIFT == self.entry_rip >> PAGE_SHIFT {
                    Transition::StubSamePage
                } else {
                    Transition::StubCrossPage
                };
                self.chain_exit(kind, retired);
            }
        }
        self.c.leave_role(outer);
    }

    /// One more of `kind` (`jit::transitions`), with the `jit-stats` feature; nothing without.
    fn count_transition(&mut self, kind: Transition) {
        count_transition(&mut self.c, kind);
    }

    /// `count_transition` for an exit to the fixed page offset `target` by the instruction
    /// that ends at `next`.
    fn count_exit(&mut self, source: ExitSource, next: u64, target: u64) {
        self.count_transition(transitions::fixed_exit_kind(
            source,
            self.entry_rip,
            next,
            target,
        ));
    }

    /// A link cell for an exit to page offset `rip`, if it may be linked: a fixed address in
    /// the block's own page. Same page is what lets a linked exit skip the stub's exec TLB probe
    /// and jump-cache key check: the block was entered through a validated mapping of this
    /// physical page, so the target's physical address is this page plus the offset, and the
    /// block the cell names was found for exactly that address.
    fn next_link_cell(&mut self, rip: u64) -> Option<u32> {
        if self.addrs.chain_link == 0
            || self.link_cells == 0
            || rip >= PAGE_SIZE
            || self.links_used == self.link_count
        {
            return None;
        }
        let cell = self.link_cells + self.links_used * LINK_CELL_SIZE;
        self.links_used += 1;
        Some(cell)
    }

    /// Pays `icount` for an exit after `retired` instructions, the successor's first included, and
    /// opens a wasm `block` around the way straight to the successor, which the caller ends in
    /// front of its stub call: the event budget and `block_exit_requested` checks the stub would
    /// make leave it (in that order: a store of this very block may have invalidated the target).
    fn pay_and_check(&mut self, retired: u32) {
        let owed = retired - self.prepaid_insns;
        self.c
            .local_get(CPU)
            .local_get(CPU)
            .mem(op::I64_LOAD, ICOUNT)
            .i64_const(owed as i64)
            .op(op::I64_ADD)
            .local_tee(SCRATCH)
            .mem(op::I64_STORE, ICOUNT);
        if self.prepaid_insns > 0 {
            // The next block's own accounting must not subtract this block's prepayment.
            self.store_cpu_u64(PREPAID_ICOUNT, 0);
        }
        self.c.begin_block();
        self.c
            .local_get(SCRATCH)
            .local_get(CPU)
            .mem(op::I64_LOAD, NEXT_EVENT)
            .op(op::I64_GE_U)
            .br_if(0);
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, BLOCK_EXIT_REQUESTED)
            .br_if(0);
    }

    /// Tail-calls the block in the table slot on the stack, with the `Cpu` below it.
    fn call_slot(&mut self) {
        match self.addrs.calls {
            Calls::Table(_) => self.c.return_call_indirect(BLOCK_TYPE),
            Calls::Imported(_) => self.c.return_call(import::DISPATCH),
        };
    }

    /// The exit through link cell `cell`, with `Cpu::rip` stored: a tail call of the block in it,
    /// or else of the linking stub, which runs the full lookup and, on a hit, fills the cell for
    /// next time.
    ///
    /// The block in the cell needs no validity check: it decoded from the page this one did, and
    /// a page's blocks are dropped together (`wasm::State::invalidate_blocks_of`). A write that
    /// drops them while this block runs sets `block_exit_requested`.
    fn linked_exit(&mut self, cell: u32, retired: u32) {
        let outer = self.c.enter_role(Role::Exit);
        self.pay_and_check(retired);
        self.c
            .i32_const(cell as i32)
            .mem(op::I32_LOAD, LINK_CELL_SLOT)
            .local_tee(SLOT)
            .op(op::I32_EQZ)
            .br_if(0);
        self.c.local_get(CPU).local_get(SLOT);
        self.call_slot();
        self.end();
        self.c
            .local_get(CPU)
            .i32_const(cell as i32)
            .return_call_import(import::CHAIN_LINK, &self.addrs.calls);
        self.c.leave_role(outer);
    }

    /// Goes round a block that jumps back to its own start again without leaving it: the exit
    /// a linked exit to itself would be, minus the tail call. It pays `icount` the same way and
    /// makes the same budget and `block_exit_requested` checks, leaving through the chain stub
    /// (which then returns to the run loop) when one fails, with `Cpu::rip` stored only then.
    /// The validity check is not needed: only a write to the block's page invalidates it, and
    /// that sets `block_exit_requested`, which `smc_check` after a store, a helper's status and
    /// this check all see. The loop's head starts from the state a block starts from: no fused
    /// flags (the lazy record is always stored before an exit) and nothing prepaid (paid here).
    fn back_edge(&mut self, loop_depth: u32, retired: u32) {
        let outer = self.c.enter_role(Role::Exit);
        let owed = retired - self.prepaid_insns;
        self.c
            .local_get(CPU)
            .local_get(CPU)
            .mem(op::I64_LOAD, ICOUNT)
            .i64_const(owed as i64)
            .op(op::I64_ADD)
            .local_tee(SCRATCH)
            .mem(op::I64_STORE, ICOUNT);
        if self.prepaid_insns > 0 {
            self.store_cpu_u64(PREPAID_ICOUNT, 0);
        }
        self.c.begin_block();
        self.c
            .local_get(SCRATCH)
            .local_get(CPU)
            .mem(op::I64_LOAD, NEXT_EVENT)
            .op(op::I64_GE_U)
            .br_if(0);
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, BLOCK_EXIT_REQUESTED)
            .br_if(0);
        let label = self.c.depth() - loop_depth;
        self.c.br(label);
        self.end();
        self.store_rip(self.entry_rip);
        self.c
            .local_get(CPU)
            .return_call_import(import::CHAIN, &self.addrs.calls);
        self.c.leave_role(outer);
    }

    /// Ends the block at the guest address in local `target`.
    fn chain_to_local(&mut self, target: u32, retired: u32) {
        let outer = self.c.enter_role(Role::Exit);
        self.count_transition(Transition::Indirect);
        self.materialize_flags();
        self.c
            .local_get(CPU)
            .local_get(target)
            .local_tee(EXIT_RIP)
            .mem(op::I64_STORE, RIP);
        self.chain_exit(Transition::StubIndirect, retired);
        self.c.leave_role(outer);
    }

    /// Leaves for the block at `Cpu::rip`, which is in `EXIT_RIP` too, with `retired` instructions
    /// done. With chaining that is a tail call of the block the jump targets have for that rip,
    /// else (counted as `stub_kind`) of the stub, which wants `icount` as just stored and already
    /// including the successor's first instruction (see `compile_chain_stub`): the block pays for
    /// its own instructions except those paid ahead of a helper, plus that one (the run loop's
    /// charge for this block's first instruction stands in for the successor's). Without chaining
    /// it returns to the run loop.
    fn chain_exit(&mut self, stub_kind: Transition, retired: u32) {
        let outer = self.c.enter_role(Role::Exit);
        if self.addrs.chain == 0 {
            self.exit_ok(retired);
            self.c.leave_role(outer);
            return;
        }
        self.pay_and_check(retired);
        if self.addrs.jump_targets != 0 {
            jump_target_entry(&mut self.c, self.addrs.jump_targets, EXIT_RIP, SLOT);
            self.c
                .local_get(SLOT)
                .mem(op::I64_LOAD, JUMP_TARGET_RIP)
                .local_get(EXIT_RIP)
                .op(op::I64_NE)
                .br_if(0);
            // Under the same stamp this leaves the slot; any other leaves bits above it.
            self.c
                .local_get(SLOT)
                .mem(op::I64_LOAD, JUMP_TARGET_WORD)
                .local_get(CPU)
                .mem(op::I64_LOAD, JUMP_STAMP)
                .op(op::I64_XOR)
                .local_tee(SCRATCH)
                .i64_const(1 << JUMP_TARGET_SLOT_BITS)
                .op(op::I64_GE_U)
                .br_if(0);
            self.c
                .local_get(CPU)
                .local_get(SCRATCH)
                .op(op::I32_WRAP_I64);
            self.call_slot();
        }
        self.end();
        self.count_transition(stub_kind);
        self.c
            .local_get(CPU)
            .return_call_import(import::CHAIN, &self.addrs.calls);
        self.c.leave_role(outer);
    }

    /// With the helper status in `STATUS` non-zero, leaves the block reporting `insn_index`
    /// instructions retired (one more for `STATUS_EXIT_REQUESTED`, which retires the instruction).
    fn fail_exit(&mut self, insn_index: u32, status_can_request_exit: bool) {
        let outer = self.c.enter_role(Role::Exit);
        if status_can_request_exit {
            self.c
                .local_get(STATUS)
                .i64_const(STATUS_EXIT_REQUESTED as i64)
                .op(op::I64_EQ)
                .op(op::I64_EXTEND_I32_U)
                .i64_const(insn_index as i64)
                .op(op::I64_ADD)
                .i64_const(EXIT_COUNT_SHIFT as i64)
                .op(op::I64_SHL);
        } else {
            self.c.i64_const((insn_index as i64) << EXIT_COUNT_SHIFT);
        }
        self.c.local_get(STATUS).op(op::I64_OR).op(op::RETURN);
        self.c.leave_role(outer);
    }

    /// With a helper's status on the stack, leaves the block when it is not zero.
    fn check_status(&mut self, insn_index: u32, status_can_request_exit: bool) {
        self.c
            .local_tee(STATUS)
            .op(op::I64_EQZ)
            .op(op::I32_EQZ)
            .hint(false)
            .begin_if(BLOCK_VOID);
        let arm = self.c.count_arm("failed helper");
        self.fail_exit(insn_index, status_can_request_exit);
        self.c.resume_count(arm);
        self.end();
    }

    /// Run instruction `insn_index` through the interpreter. `terminal` ends the block after it.
    fn helper(&mut self, insn_index: usize, rip: u64, terminal: bool) {
        self.translations = [None; TRANSLATION_SLOTS];
        self.flush_flags();
        let insn = &self.insns[insn_index] as *const Insn as usize as i32;
        self.prepay(insn_index);
        let outer = self.c.enter_role(Role::Interpreter);
        self.c.local_get(CPU).i32_const(insn);
        self.rip_to(rip);
        self.c.call_import(import::EXEC, &self.addrs.calls);
        self.vector_clobbering_calls += 1;
        self.check_status(insn_index as u32, true);
        self.c.leave_role(outer);
        if terminal && chains_after(&self.insns[insn_index]) {
            // `exec` left the target in `Cpu::rip`; the next block loads its own TLB base.
            self.count_transition(Transition::Indirect);
            self.c
                .local_get(CPU)
                .mem(op::I64_LOAD, RIP)
                .local_set(EXIT_RIP);
            self.chain_exit(Transition::StubIndirect, insn_index as u32 + 1);
        } else if terminal {
            self.exit_ok(insn_index as u32 + 1);
        }
        self.flags = None;
    }

    /// The run loop already counted one instruction for the block. The interpreter (or inline
    /// rdtsc) may read guest time (rdtsc, port I/O, a device load), which derives from `icount`,
    /// so this adds the ones before `insn_index` now and tells `step_block` through
    /// `prepaid_icount` not to count them again. Only on a path every later instruction of the
    /// block runs on: the prepayment is a translation-time fact from here on.
    fn prepay(&mut self, insn_index: usize) {
        let outer = self.c.enter_role(Role::Exit);
        if insn_index as u32 > self.prepaid_insns {
            let owed = insn_index as u32 - self.prepaid_insns;
            self.c
                .local_get(CPU)
                .local_get(CPU)
                .mem(op::I64_LOAD, ICOUNT)
                .i64_const(owed as i64)
                .op(op::I64_ADD)
                .mem(op::I64_STORE, ICOUNT);
            self.store_cpu_u64(PREPAID_ICOUNT, insn_index as u64);
            self.prepaid_insns = insn_index as u32;
        }
        self.c.leave_role(outer);
    }

    /// Runs instruction `insn_index` through the interpreter from inside a branch, as the slow
    /// path of an inline lowering, leaving the generator's state as the fast path leaves it: the
    /// flags (the instruction must leave them alone), the fused locals, and the prepaid clock,
    /// which `helper` would advance for good. Here the clock is prepaid only for the call and
    /// handed back after it, so the code after the merge sees the same `icount` on both paths.
    fn helper_in_branch(&mut self, insn_index: usize, rip: u64) {
        let arm = self.c.count_arm("slow path");
        self.materialize_flags();
        let insn = &self.insns[insn_index] as *const Insn as usize as i32;
        let owed = insn_index as u32 - self.prepaid_insns;
        if owed > 0 {
            self.add_to_icount(owed as i64);
            self.store_cpu_u64(PREPAID_ICOUNT, insn_index as u64);
        }
        self.c.local_get(CPU).i32_const(insn);
        self.rip_to(rip);
        self.c.call_import(import::EXEC, &self.addrs.calls);
        self.check_status(insn_index as u32, true);
        self.zero_translations();
        self.reload_vector_cache();
        if owed > 0 {
            self.add_to_icount(-(owed as i64));
            self.store_cpu_u64(PREPAID_ICOUNT, self.prepaid_insns as u64);
        }
        self.c.resume_count(arm);
    }

    fn add_to_icount(&mut self, count: i64) {
        self.c
            .local_get(CPU)
            .local_get(CPU)
            .mem(op::I64_LOAD, ICOUNT)
            .i64_const(count)
            .op(op::I64_ADD)
            .mem(op::I64_STORE, ICOUNT);
    }

    /// Pushes an i32 that is 1 when `Cpu::sse` (`None` or `VectorGate::Sse`; with `Avx`,
    /// `Cpu::vex_gate`, with `Avx512`, `Cpu::evex_gate`) would let a vector instruction run, and
    /// returns true; returns false, pushing nothing, when an earlier instruction of the block
    /// checked it already.
    fn vector_gate(&mut self, gate: Option<VectorGate>) -> bool {
        if gate == Some(VectorGate::Mmx) {
            if self.mmx_gated {
                return false;
            }
            self.mmx_gated = true;
            self.c
                .local_get(CPU)
                .mem(op::I64_LOAD, CR0)
                .i64_const((CR0_EM | CR0_TS) as i64)
                .op(op::I64_AND)
                .op(op::I64_EQZ);
            return true;
        }
        if let Some(gate) = gate.filter(|&gate| gate != VectorGate::Sse) {
            let (gated, state) = match gate {
                VectorGate::Avx512 => (self.evex_gated, XCR0_EVEX_STATE),
                _ => (self.vex_gated || self.evex_gated, XCR0_VEX_STATE),
            };
            if gated {
                return false;
            }
            self.vex_gated = true;
            self.evex_gated |= gate == VectorGate::Avx512;
            // CR4.OSXSAVE, the state in XCR0, and no CR0.TS
            self.c
                .local_get(CPU)
                .mem(op::I64_LOAD, CR4)
                .i64_const(CR4_OSXSAVE as i64)
                .op(op::I64_AND)
                .op(op::I64_EQZ)
                .op(op::I32_EQZ)
                .local_get(CPU)
                .mem(op::I64_LOAD, XCR0)
                .i64_const(state as i64)
                .op(op::I64_AND)
                .i64_const(state as i64)
                .op(op::I64_EQ)
                .op(op::I32_AND)
                .local_get(CPU)
                .mem(op::I64_LOAD, CR0)
                .i64_const(CR0_TS as i64)
                .op(op::I64_AND)
                .op(op::I64_EQZ)
                .op(op::I32_AND);
        } else {
            if self.sse_gated {
                return false;
            }
            self.sse_gated = true;
            self.mmx_gated = true;
            // neither CR0.EM nor CR0.TS, and CR4.OSFXSR
            self.c
                .local_get(CPU)
                .mem(op::I64_LOAD, CR0)
                .i64_const((CR0_EM | CR0_TS) as i64)
                .op(op::I64_AND)
                .op(op::I64_EQZ)
                .local_get(CPU)
                .mem(op::I64_LOAD, CR4)
                .i64_const(CR4_OSFXSR as i64)
                .op(op::I64_AND)
                .op(op::I64_EQZ)
                .op(op::I32_EQZ)
                .op(op::I32_AND);
        }
        true
    }

    /// A whole-vector move of `bytes` (16, 32 or 64) between vector registers or a vector
    /// register and memory: the legacy movups/movaps/movdqu/movdqa (`gate` `None`: only the low
    /// lane is written) and the unmasked VEX and EVEX vmovdqu*/vmovdqa*/vmovup*/vmovap* (which
    /// zero the register's lanes above `bytes`). The inline path needs the gate to hold, an aligned form's
    /// operand to be aligned to `bytes`, and the operand to be inside one page with a TLB hit;
    /// otherwise the interpreter runs the instruction (`helper_in_branch`), which also raises
    /// every fault.
    #[allow(clippy::too_many_arguments)]
    fn vector_move(
        &mut self,
        insn: &Insn,
        load: bool,
        aligned: bool,
        bytes: u32,
        gate: Option<VectorGate>,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        let lanes = bytes / LANE_BYTES;
        let lane = |register: u8, lane: u32| vector_lane_offset(register, lane) as u32;
        // without SIMD the lanes move as i64 pairs and the written ones are forgotten (the cache
        // is empty then anyway: only SIMD code fills it)
        let simd = self.addrs.simd;
        self.uses_vector_cache = true;
        let zero_upper = |generator: &mut Self, register: u8| {
            if matches!(gate, None | Some(VectorGate::Sse)) {
                return;
            }
            for upper in lanes..VECTOR_LANES {
                generator.forget_lane(lane(register, upper));
                for half in [0, HALF_LANE_BYTES] {
                    generator
                        .c
                        .local_get(CPU)
                        .i64_const(0)
                        .mem(op::I64_STORE, lane(register, upper) + half);
                }
            }
        };
        if insn.md == MODRM_MOD_REGISTER {
            let (from, to) = if load {
                (insn.rm, insn.reg)
            } else {
                (insn.reg, insn.rm)
            };
            let gated = self.vector_gate(gate);
            if gated {
                self.c.begin_if(BLOCK_VOID);
            }
            for source_lane in 0..lanes {
                if simd {
                    self.c.local_get(CPU);
                    self.push_register_lane(from, source_lane);
                    self.store_lane(lane(to, source_lane));
                    continue;
                }
                self.forget_lane(lane(to, source_lane));
                for half in [0, HALF_LANE_BYTES] {
                    self.c
                        .local_get(CPU)
                        .local_get(CPU)
                        .mem(op::I64_LOAD, lane(from, source_lane) + half)
                        .mem(op::I64_STORE, lane(to, source_lane) + half);
                }
            }
            zero_upper(self, to);
            if gated {
                self.c.op(op::ELSE);
                self.helper_in_branch(index, rip);
                self.end();
            }
            return;
        }
        // EVEX compresses an 8-bit displacement: it counts in units of the operand size.
        let mut scaled = *insn;
        if insn.evex_disp8 {
            scaled.disp *= bytes as i64;
        }
        self.operand(&scaled, next);
        self.begin_access(BLOCK_VOID);
        self.require_gate(gate);
        self.host_operand(bytes, aligned, !load);
        for memory_lane in 0..lanes {
            let at = memory_lane * LANE_BYTES;
            if simd {
                if load {
                    self.c
                        .local_get(CPU)
                        .local_get(SLOT)
                        .simd_mem(simd::V128_LOAD, at);
                    self.store_lane(lane(insn.reg, memory_lane));
                } else {
                    self.c.local_get(SLOT);
                    self.push_register_lane(insn.reg, memory_lane);
                    self.c.simd_mem(simd::V128_STORE, at);
                }
                continue;
            }
            if load {
                self.forget_lane(lane(insn.reg, memory_lane));
            }
            for half in [0, HALF_LANE_BYTES] {
                let at = at + half;
                let register = lane(insn.reg, memory_lane) + half;
                if load {
                    self.c
                        .local_get(CPU)
                        .local_get(SLOT)
                        .mem(op::I64_LOAD, at)
                        .mem(op::I64_STORE, register);
                } else {
                    self.c
                        .local_get(SLOT)
                        .local_get(CPU)
                        .mem(op::I64_LOAD, register)
                        .mem(op::I64_STORE, at);
                }
            }
        }
        if load {
            zero_upper(self, insn.reg);
        }
        self.slow_side();
        self.helper_in_branch(index, rip);
        self.end();
    }

    /// kmov between an opmask register and a general register (`MaskToGeneral`: `reg` gets
    /// opmask `rm`; `GeneralToMask`: opmask `reg` gets general `rm`), `bits` wide, zero-extended,
    /// as `Cpu::exec_kmov` does. Behind the AVX-512 gate like the other opmask instructions.
    fn kmov(&mut self, insn: &Insn, kind: EvexKind, index: usize, rip: u64) {
        let gated = self.vector_gate(Some(VectorGate::Avx512));
        if gated {
            self.c.begin_if(BLOCK_VOID);
        }
        match kind {
            EvexKind::MaskToGeneral { bits } => {
                self.c.local_get(CPU).mem(
                    load_opcode((bits / u8::BITS) as u8, false),
                    OPMASK + OPMASK_SIZE * (insn.rm & OPMASK_REGISTER_MASK) as u32,
                );
                self.c.local_set(VALUE);
                self.write_reg(insn.reg, false, 8, VALUE);
            }
            EvexKind::GeneralToMask { bits } => {
                self.c.local_get(CPU);
                self.read_reg(
                    insn.rm & GENERAL_REGISTER_MASK,
                    false,
                    (bits / u8::BITS) as u8,
                );
                self.c.mem(
                    op::I64_STORE,
                    OPMASK + OPMASK_SIZE * (insn.reg & OPMASK_REGISTER_MASK) as u32,
                );
            }
            _ => unreachable!("not a kmov: {kind:?}"),
        }
        if gated {
            self.c.op(op::ELSE);
            self.helper_in_branch(index, rip);
            self.end();
        }
    }

    /// Opens the fast path of an inline vector instruction: pushes the gate's condition when
    /// the block has not checked it yet (`vector_gate`), and for a memory operand of `bytes`
    /// computes its address (an EVEX disp8 scaled by `bytes`), requires it aligned to `bytes`
    /// when `aligned`, and requires a TLB hit for all of it, leaving the host address in `SLOT`
    /// inside the branch. Returns what was opened; `end_vector_access` closes it with the
    /// interpreter as the other side.
    #[allow(clippy::too_many_arguments)]
    fn begin_vector_access(
        &mut self,
        insn: &Insn,
        bytes: u32,
        aligned: bool,
        write: bool,
        gate: Option<VectorGate>,
        next: u64,
    ) -> VectorAccess {
        if insn.md == MODRM_MOD_REGISTER {
            if self.vector_gate(gate) {
                self.c.hint(true).begin_if(BLOCK_VOID);
                return VectorAccess::Gated;
            }
            return VectorAccess::Unconditional;
        }
        let mut scaled = *insn;
        if insn.evex && insn.evex_disp8 {
            scaled.disp *= bytes as i64;
        }
        self.operand(&scaled, next);
        self.begin_access(BLOCK_VOID);
        self.require_gate(gate);
        self.host_operand(bytes, aligned, write);
        VectorAccess::Memory
    }

    fn end_vector_access(&mut self, opened: VectorAccess, index: usize, rip: u64) {
        match opened {
            VectorAccess::Unconditional => return,
            VectorAccess::Gated => {
                self.c.op(op::ELSE);
            }
            VectorAccess::Memory => self.slow_side(),
        }
        self.helper_in_branch(index, rip);
        self.end();
    }

    /// `vector_gate` as a condition of the access just begun.
    fn require_gate(&mut self, gate: Option<VectorGate>) {
        if self.vector_gate(gate) {
            self.require();
        }
    }

    /// Points `SLOT` at the host address of the operand's `bytes`, which must be aligned to
    /// `bytes` when `aligned`, or leaves the access just begun for its slow side.
    fn host_operand(&mut self, bytes: u32, aligned: bool, stores: bool) {
        let offset = self.reach(bytes, stores);
        if offset != 0 {
            self.c
                .local_get(SLOT)
                .i32_const(offset as i32)
                .op(op::I32_ADD)
                .local_set(SLOT);
        }
        if aligned {
            self.require_alignment(bytes);
        }
    }

    /// Leaves the access just begun for its slow side unless the operand's guest address is a
    /// multiple of `bytes`. The host address does not tell: the allocator aligns guest RAM to a few
    /// bytes only (`Vec<u8>`), so there half the aligned operands can look misaligned, and the
    /// misaligned ones that must raise #GP aligned.
    fn require_alignment(&mut self, bytes: u32) {
        let low_bits = bytes as i64 - 1;
        match self.operand {
            // Decided here: the block's page is aligned to more than any operand.
            Some(GuestAddress {
                key: AddressKey::Page,
                displacement,
            }) if displacement & low_bits == 0 => return,
            Some(address) => self.push_address(match address.key {
                AddressKey::Page => address,
                AddressKey::Registers { .. } => GuestAddress {
                    displacement: address.displacement & low_bits,
                    ..address
                },
            }),
            None => {
                self.c.local_get(ADDR);
            }
        }
        self.c
            .op(op::I32_WRAP_I64)
            .i32_const(low_bits as i32)
            .op(op::I32_AND)
            .op(op::I32_EQZ);
        self.require();
    }

    /// Pushes 128-bit lane `lane` of the r/m operand: vector register `rm`, or the memory
    /// `begin_vector_access` found (`SLOT`).
    fn push_rm_lane(&mut self, insn: &Insn, lane: u32) {
        if insn.md == MODRM_MOD_REGISTER {
            self.push_register_lane(insn.rm, lane);
        } else {
            self.c
                .local_get(SLOT)
                .simd_mem(simd::V128_LOAD, lane * LANE_BYTES);
        }
    }

    fn push_register_lane(&mut self, register: u8, lane: u32) {
        self.load_lane(vector_lane_offset(register, lane) as u32);
    }

    /// Pushes `VECTOR_FIRST op VECTOR_SECOND` (`VectorOp`, lanes of `1 << lane_log2` bytes),
    /// for one of the forms `lane_form_inline` accepts.
    fn lane_alu(&mut self, operation: VectorOp, lane_log2: u32) {
        if let Some(opcode) = single_lane_op(operation, lane_log2) {
            self.c
                .local_get(VECTOR_FIRST)
                .local_get(VECTOR_SECOND)
                .simd(opcode);
            return;
        }
        match operation {
            // v128.andnot is first & !second and the x86 forms want !first & second
            VectorOp::AndNot => {
                self.c
                    .local_get(VECTOR_SECOND)
                    .local_get(VECTOR_FIRST)
                    .simd(simd::V128_ANDNOT);
            }
            VectorOp::MultiplyHighSigned | VectorOp::MultiplyHighUnsigned => {
                // The 32-bit products of the low and of the high four words, then the high word
                // of each
                let (low, high) = if operation == VectorOp::MultiplyHighSigned {
                    (
                        simd::I32X4_EXTMUL_LOW_I16X8_S,
                        simd::I32X4_EXTMUL_HIGH_I16X8_S,
                    )
                } else {
                    (
                        simd::I32X4_EXTMUL_LOW_I16X8_U,
                        simd::I32X4_EXTMUL_HIGH_I16X8_U,
                    )
                };
                for half in [low, high] {
                    self.c
                        .local_get(VECTOR_FIRST)
                        .local_get(VECTOR_SECOND)
                        .simd(half);
                }
                self.c.shuffle(HIGH_WORDS_OF_DWORDS);
            }
            VectorOp::MultiplyEvenUnsigned | VectorOp::MultiplyEvenSigned => {
                // The even dwords (the low one of each quadword) of each operand moved down to
                // the low two, multiplied into quadwords
                for operand in [VECTOR_FIRST, VECTOR_SECOND] {
                    self.c
                        .local_get(operand)
                        .local_get(operand)
                        .shuffle(EVEN_DWORDS_DOWN);
                }
                self.c.simd(if operation == VectorOp::MultiplyEvenSigned {
                    simd::I64X2_EXTMUL_LOW_I32X4_S
                } else {
                    simd::I64X2_EXTMUL_LOW_I32X4_U
                });
            }
            VectorOp::ShuffleBytes => {
                // i8x16.swizzle zeroes any index of 16 or more, x86 only one with bit 7 set
                // (using bits 3:0 otherwise): masking with 0x8f makes the two agree.
                const SHUFFLE_INDEX_BITS: i32 = 0x8f;
                self.c
                    .local_get(VECTOR_FIRST)
                    .local_get(VECTOR_SECOND)
                    .i32_const(SHUFFLE_INDEX_BITS)
                    .simd(simd::I8X16_SPLAT)
                    .simd(simd::V128_AND)
                    .simd(simd::I8X16_SWIZZLE);
            }
            _ => unreachable!("{operation:?} at {lane_log2} is not lowered (`lane_form_inline`)"),
        }
    }

    /// Pushes the vector mask of write-mask bits for 128-bit lane `lane` of an instruction with
    /// a write mask: elements of `1 << element_log2` bytes all ones where their bit of opmask
    /// `insn.evex_mask` is set. The lane's bits are shifted down and splatted, each element ANDed
    /// with its own bit (`ELEMENT_BITS`) and compared with it; the byte form first spreads its two
    /// mask bytes over the halves of the vector (`MASK_BYTE_SPREAD`). Bits above the elements of
    /// the lane never reach an element.
    fn push_write_mask(&mut self, insn: &Insn, element_log2: u32, lane: u32) {
        let elements_per_lane = LANE_BYTES >> element_log2;
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, OPMASK + OPMASK_SIZE * insn.evex_mask as u32);
        if lane != 0 {
            self.c
                .i64_const((lane * elements_per_lane) as i64)
                .op(op::I64_SHR_U);
        }
        let (splat, equal) = match element_log2 {
            0 => (simd::I16X8_SPLAT, simd::I8X16_EQ),
            1 => (simd::I16X8_SPLAT, simd::I16X8_EQ),
            2 => (simd::I32X4_SPLAT, simd::I32X4_EQ),
            _ => (simd::I64X2_SPLAT, simd::I64X2_EQ),
        };
        if splat != simd::I64X2_SPLAT {
            self.c.op(op::I32_WRAP_I64);
        }
        self.c.simd(splat);
        if element_log2 == 0 {
            self.c
                .v128_const(MASK_BYTE_SPREAD)
                .simd(simd::I8X16_SWIZZLE);
        }
        let bits = ELEMENT_BITS[element_log2 as usize];
        self.c
            .v128_const(bits)
            .simd(simd::V128_AND)
            .v128_const(bits)
            .simd(equal);
    }

    /// Stores the v128 on the stack (above a `CPU` pushed before it) to lane `lane` of vector
    /// register `register`, under the write mask when the instruction has one: elements whose bit
    /// is clear keep the old value, or become zero with EVEX.z.
    fn commit_lane(&mut self, insn: &Insn, element_log2: u32, register: u8, lane: u32) {
        let offset = vector_lane_offset(register, lane) as u32;
        if insn.evex_mask != 0 {
            if insn.evex_zeroing {
                self.push_write_mask(insn, element_log2, lane);
                self.c.simd(simd::V128_AND);
            } else {
                self.push_register_lane(register, lane);
                self.push_write_mask(insn, element_log2, lane);
                self.c.simd(simd::V128_BITSELECT);
            }
        }
        self.store_lane(offset);
    }

    /// Zeroes the 128-bit lanes `from..4` of vector register `register`: every VEX or EVEX write
    /// of a vector shorter than 512 bits clears the rest of the register.
    fn zero_vector_lanes(&mut self, register: u8, from: u32) {
        for upper in from..VECTOR_LANES {
            self.forget_lane(vector_lane_offset(register, upper) as u32);
            for half in [0, HALF_LANE_BYTES] {
                self.c.local_get(CPU).i64_const(0).mem(
                    op::I64_STORE,
                    vector_lane_offset(register, upper) as u32 + half,
                );
            }
        }
    }

    /// Pushes 128-bit lane `source.lane` of an operand of a lane-engine instruction: a register
    /// (`EvexForm::first`, or ModRM.rm) or the memory operand at `SLOT`. A memory operand of at
    /// most one lane was read into `VECTOR_MEMORY` (`lane_rearrange`) and is always lane 0.
    fn push_operand_lane(&mut self, insn: &Insn, form: &EvexForm, source: ShuffleSource) {
        let lane = source.lane as u32;
        match source.operand {
            ShuffleOperand::First => self.push_register_lane(form.first(insn), lane),
            ShuffleOperand::Second if insn.md == MODRM_MOD_REGISTER => {
                self.push_register_lane(insn.rm, lane);
            }
            ShuffleOperand::Second if form.memory_bytes <= LANE_BYTES => {
                self.c.local_get(VECTOR_MEMORY);
            }
            ShuffleOperand::Second => {
                self.c
                    .local_get(SLOT)
                    .simd_mem(simd::V128_LOAD, lane * LANE_BYTES);
            }
        }
    }

    /// Pushes destination lane `lane` of `shuffle`: i8x16.shuffle of its two source lanes, with
    /// the table's zero entries pointed at byte 0 and cleared by a v128.and. A table that reads
    /// one source (or two the same) loads it once and shuffles it with itself.
    fn shuffle_lane(&mut self, insn: &Insn, form: &EvexForm, shuffle: &Shuffle, lane: usize) {
        let table = shuffle.tables[lane];
        let kept: [bool; LANE_BYTES as usize] = table.map(|index| index < SHUFFLE_INDICES);
        if !kept.contains(&true) {
            self.c.v128_const(0);
            return;
        }
        let [first, other] = shuffle.sources[lane];
        if first == other || shuffle.first_only(lane) || shuffle.second_only(lane) {
            let only = if shuffle.second_only(lane) {
                other
            } else {
                first
            };
            self.push_operand_lane(insn, form, only);
            self.c.local_tee(VECTOR_FIRST).local_get(VECTOR_FIRST);
        } else {
            self.push_operand_lane(insn, form, first);
            self.push_operand_lane(insn, form, other);
        }
        self.c
            .shuffle(table.map(|index| if index < SHUFFLE_INDICES { index } else { 0 }));
        if shuffle.zeroes(lane) {
            let mask = kept
                .iter()
                .enumerate()
                .filter(|&(_, &kept)| kept)
                .fold(0u128, |mask, (byte, _)| {
                    mask | (u8::MAX as u128) << (u8::BITS * byte as u32)
                });
            self.c.v128_const(mask).simd(simd::V128_AND);
        }
    }

    /// The shuffles, shifts by an immediate and absolute values (`EvexKind::Shuffle`, `Shift`,
    /// `Absolute`), inside the branch `begin_vector_access` opened. Every destination lane is
    /// computed onto the stack (each above a `CPU` for its store) before any is written, because
    /// the cross-lane shuffles (vpermq, vperm2i128, vinserti128) may read a lane of the
    /// destination after another lane of it would have been written; the stores then go from the
    /// top lane down, so a masked commit still reads its own lane's old value. A memory operand of
    /// at most one lane (the broadcasts, vinserti128) is read once into `VECTOR_MEMORY`,
    /// exactly `memory_bytes` of it, zero-extended.
    fn lane_rearrange(&mut self, insn: &Insn, form: &EvexForm, lanes: u32, broadcast: bool) {
        /// The byte and word broadcasts read one element by splatting it, then keep the low one.
        const LOW_BYTE: u128 = u8::MAX as u128;
        const LOW_WORD: u128 = u16::MAX as u128;
        // a broadcast's element is already in every element of `VECTOR_MEMORY` (`load_broadcast`)
        if insn.md != MODRM_MOD_REGISTER && form.memory_bytes <= LANE_BYTES && !broadcast {
            self.c.local_get(SLOT);
            match form.memory_bytes {
                1 => {
                    self.c
                        .simd_mem(simd::V128_LOAD8_SPLAT, 0)
                        .v128_const(LOW_BYTE)
                        .simd(simd::V128_AND);
                }
                2 => {
                    self.c
                        .simd_mem(simd::V128_LOAD16_SPLAT, 0)
                        .v128_const(LOW_WORD)
                        .simd(simd::V128_AND);
                }
                4 => {
                    self.c.simd_mem(simd::V128_LOAD32_ZERO, 0);
                }
                8 => {
                    self.c.simd_mem(simd::V128_LOAD64_ZERO, 0);
                }
                _ => {
                    self.c.simd_mem(simd::V128_LOAD, 0);
                }
            }
            self.c.local_set(VECTOR_MEMORY);
        }
        for lane in 0..lanes {
            let second = ShuffleSource {
                operand: ShuffleOperand::Second,
                lane: lane as u8,
            };
            self.c.local_get(CPU);
            match form.kind {
                EvexKind::Shuffle(shuffle) => {
                    self.shuffle_lane(insn, form, &shuffle, lane as usize);
                }
                EvexKind::Shift {
                    shift,
                    element_log2,
                    count,
                } => {
                    // The classifier keeps `count` inside the element, where wasm's shift
                    // (which takes it modulo the width) agrees with x86's.
                    let opcode = shift_opcode(shift, element_log2)
                        .expect("`lane_form_inline` accepted the width");
                    self.push_operand_lane(insn, form, second);
                    self.c.i32_const(count as i32).simd(opcode);
                }
                EvexKind::Absolute { lane_log2 } => {
                    let opcode =
                        absolute_opcode(lane_log2).expect("`lane_form_inline` accepted the width");
                    self.push_operand_lane(insn, form, second);
                    self.c.simd(opcode);
                }
                _ => unreachable!("not a rearranging lane form: {:?}", form.kind),
            }
        }
        let destination = form.destination(insn);
        for lane in (0..lanes).rev() {
            self.commit_lane(insn, form.element_log2, destination, lane);
        }
        if !form.keeps_upper_lanes() {
            self.zero_vector_lanes(destination, lanes);
        }
    }

    /// Pushes a mask of the elements of the v128 on the stack (i32x4 for singles, i64x2 for
    /// doubles) where `element - bias`, wrapping, is unsigned above `bound` (or below it, with
    /// `below`). i64x2 compares only signed, so for doubles both sides have their sign bit
    /// flipped first, which turns the signed order into the unsigned one.
    fn unsigned_compare(&mut self, double: bool, bias: u64, bound: u64, below: bool) {
        const DOUBLE_SIGN: u64 = 1 << 63;
        let splat = |value: u64| {
            if double {
                value as u128 * (1 | 1 << u64::BITS)
            } else {
                (value as u32) as u128 * 0x0000_0001_0000_0001_0000_0001_0000_0001
            }
        };
        if bias != 0 {
            self.c.v128_const(splat(bias)).simd(if double {
                simd::I64X2_SUB
            } else {
                simd::I32X4_SUB
            });
        }
        if double {
            self.c
                .v128_const(splat(DOUBLE_SIGN))
                .simd(simd::V128_XOR)
                .v128_const(splat(bound ^ DOUBLE_SIGN))
                .simd(if below {
                    simd::I64X2_LT_S
                } else {
                    simd::I64X2_GT_S
                });
        } else {
            self.c.v128_const(splat(bound)).simd(if below {
                simd::I32X4_LT_U
            } else {
                simd::I32X4_GT_U
            });
        }
    }

    /// The result check of `refuse_outside_domain` for a rounding operation, less the zeros that
    /// are exact by construction, as in `emit.rs`'s `accept_exact_zeros` (which says why): a
    /// zero sum, difference or square root (`result` itself in `zero_sources`), a product with
    /// a zero factor, a quotient with a zero dividend. With no `zero_sources` every zero stays
    /// refused.
    fn refuse_result_outside_domain(&mut self, result: u32, double: bool, zero_sources: &[u32]) {
        let (min_normal, infinity) = if double {
            (DOUBLE_MIN_NORMAL_DOUBLED, DOUBLE_INFINITY_DOUBLED)
        } else {
            (
                SINGLE_MIN_NORMAL_DOUBLED as u64,
                SINGLE_INFINITY_DOUBLED as u64,
            )
        };
        let (shift_left, equal) = if double {
            (simd::I64X2_SHL, simd::I64X2_EQ)
        } else {
            (simd::I32X4_SHL, simd::I32X4_EQ)
        };
        self.c
            .local_get(VECTOR_REFUSED)
            .local_get(result)
            .i32_const(1)
            .simd(shift_left);
        // inside: min_normal < d < infinity, i.e. d - (min_normal + 1) <= infinity -
        // min_normal - 2, which wraps for anything at or below min_normal
        self.unsigned_compare(double, min_normal + 1, infinity - min_normal - 2, false);
        for (index, &source) in zero_sources.iter().enumerate() {
            // all ones where the element without its sign is zero
            self.c
                .local_get(source)
                .i32_const(1)
                .simd(shift_left)
                .v128_const(0)
                .simd(equal);
            if index > 0 {
                self.c.simd(simd::V128_OR);
            }
        }
        if !zero_sources.is_empty() {
            // ... and only where the result is a zero too: 0/0 and 0 * infinity are NaN
            self.c
                .local_get(result)
                .i32_const(1)
                .simd(shift_left)
                .v128_const(0)
                .simd(equal)
                .simd(simd::V128_AND);
            // outside & !exact zero
            self.c.simd(simd::V128_ANDNOT);
        }
        self.c.simd(simd::V128_OR).local_set(VECTOR_REFUSED);
    }

    /// ORs into `VECTOR_REFUSED` the elements of operand local `local` outside the host-exact
    /// domain (see `float_vector`), on its bits shifted left by one, which drops the sign: a
    /// denormal, or for min and max (`rounds` false) a NaN. Results are
    /// `refuse_result_outside_domain`'s.
    fn refuse_outside_domain(&mut self, local: u32, double: bool, rounds: bool) {
        let (min_normal, infinity) = if double {
            (DOUBLE_MIN_NORMAL_DOUBLED, DOUBLE_INFINITY_DOUBLED)
        } else {
            (
                SINGLE_MIN_NORMAL_DOUBLED as u64,
                SINGLE_INFINITY_DOUBLED as u64,
            )
        };
        let shift_left = if double {
            simd::I64X2_SHL
        } else {
            simd::I32X4_SHL
        };
        let doubled = |generator: &mut Self| {
            generator
                .c
                .local_get(VECTOR_REFUSED)
                .local_get(local)
                .i32_const(1)
                .simd(shift_left);
        };
        // denormal: 0 < d < min_normal, i.e. d - 1 < min_normal - 1, where zero wraps
        doubled(self);
        self.unsigned_compare(double, 1, min_normal - 1, true);
        self.c.simd(simd::V128_OR).local_set(VECTOR_REFUSED);
        if !rounds {
            doubled(self);
            self.unsigned_compare(double, 0, infinity, false);
            self.c.simd(simd::V128_OR).local_set(VECTOR_REFUSED);
        }
    }

    /// sqrt/add/mul/sub/min/div/max ps/pd/ss/sd (`FloatForm`) on wasm's own floating point,
    /// inside the host-exact domain of `docs/plans/31-host-fpu.md`, where every host computes the
    /// soft engine's bits (the aarch64 `Gen::float_vector` says why): zero or normal operands
    /// (for min and max, not NaN either), and for the rounding operations, under the MXCSR of
    /// `MXCSR_HOST_EXACT`, results that are normal and above the smallest normal. Outside it
    /// the interpreter runs the whole instruction: every lane is computed into `VECTOR_RESULTS`
    /// and checked before any is written. min and max are an ordered compare and a bitselect,
    /// x86's "first < second ? first : second" (a NaN or two zeros give the second), never
    /// wasm's min/max, whose NaN and signed-zero rules differ. A scalar form checks element 0
    /// alone; the rest of its lane is the first operand's.
    fn float_vector(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        broadcast: bool,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        let double = form.double;
        let rounds = form.op.rounds();
        let unary = form.op == FloatOp::SquareRoot;
        let lanes = form.bytes / LANE_BYTES;
        let memory = insn.md != MODRM_MOD_REGISTER;
        self.vector_locals = true;
        self.uses_vector_cache = true;
        // a broadcast reads one element, which EVEX never needs aligned
        let opened = self.begin_vector_access(
            insn,
            if broadcast {
                1 << form.element_log2()
            } else {
                form.memory_bytes()
            },
            form.aligned_memory() && !broadcast,
            false,
            Some(form.gate),
            next,
        );
        self.load_broadcast(insn, broadcast, form.element_log2());
        self.c.v128_const(0).local_set(VECTOR_REFUSED);
        let first = form.first(insn);
        for lane in 0..lanes {
            if !unary || form.scalar {
                self.push_register_lane(first, lane);
                self.c.local_set(VECTOR_FIRST);
            }
            if !memory || broadcast {
                self.push_second_lane(insn, broadcast, lane);
            } else if form.scalar {
                self.c.local_get(SLOT).simd_mem(
                    if double {
                        simd::V128_LOAD64_ZERO
                    } else {
                        simd::V128_LOAD32_ZERO
                    },
                    0,
                );
            } else {
                self.c
                    .local_get(SLOT)
                    .simd_mem(simd::V128_LOAD, lane * LANE_BYTES);
            }
            self.c.local_set(VECTOR_SECOND);
            if !unary {
                self.refuse_outside_domain(VECTOR_FIRST, double, rounds);
            }
            self.refuse_outside_domain(VECTOR_SECOND, double, rounds);
            let arithmetic = |single, double_op| if double { double_op } else { single };
            match form.op {
                FloatOp::SquareRoot => {
                    self.c
                        .local_get(VECTOR_SECOND)
                        .simd(arithmetic(simd::F32X4_SQRT, simd::F64X2_SQRT));
                }
                FloatOp::Minimum | FloatOp::Maximum => {
                    let compare = match (form.op, double) {
                        (FloatOp::Minimum, false) => simd::F32X4_LT,
                        (FloatOp::Minimum, true) => simd::F64X2_LT,
                        (_, false) => simd::F32X4_GT,
                        (_, true) => simd::F64X2_GT,
                    };
                    self.c
                        .local_get(VECTOR_FIRST)
                        .local_get(VECTOR_SECOND)
                        .local_get(VECTOR_FIRST)
                        .local_get(VECTOR_SECOND)
                        .simd(compare)
                        .simd(simd::V128_BITSELECT);
                }
                // NaN operands were refused, so the ordered compares are x86's predicates
                FloatOp::Compare(relation) => self.float_compare(relation, double),
                _ => {
                    let opcode = match form.op {
                        FloatOp::Add => arithmetic(simd::F32X4_ADD, simd::F64X2_ADD),
                        FloatOp::Subtract => arithmetic(simd::F32X4_SUB, simd::F64X2_SUB),
                        FloatOp::Multiply => arithmetic(simd::F32X4_MUL, simd::F64X2_MUL),
                        FloatOp::Divide => arithmetic(simd::F32X4_DIV, simd::F64X2_DIV),
                        _ => unreachable!("{:?} is not lowered (`float_form_inline`)", form.op),
                    };
                    self.c
                        .local_get(VECTOR_FIRST)
                        .local_get(VECTOR_SECOND)
                        .simd(opcode);
                }
            }
            let result = VECTOR_RESULTS + lane;
            self.c.local_set(result);
            if rounds {
                let result_only = [result];
                let zero_sources: &[u32] = match form.op {
                    FloatOp::Add | FloatOp::Subtract | FloatOp::SquareRoot => &result_only,
                    FloatOp::Multiply => &[VECTOR_FIRST, VECTOR_SECOND],
                    FloatOp::Divide => &[VECTOR_FIRST],
                    _ => &[],
                };
                self.refuse_result_outside_domain(result, double, zero_sources);
            }
            if form.scalar {
                // element 0 of the result, the rest of the first operand
                let element = 1u8 << form.element_log2();
                self.c
                    .local_get(result)
                    .local_get(VECTOR_FIRST)
                    .shuffle(core::array::from_fn(|byte| {
                        let byte = byte as u8;
                        if byte < element {
                            byte
                        } else {
                            LANE_BYTES as u8 + byte
                        }
                    }))
                    .local_set(result);
            }
        }
        // the inline result stands when nothing was refused (in element 0 alone for a scalar
        // form) and, for the rounding operations, MXCSR is the host-exact one
        self.c.local_get(VECTOR_REFUSED);
        if form.scalar {
            let element_bits = 8u32 << form.element_log2();
            self.c
                .v128_const(u128::MAX >> (u128::BITS - element_bits))
                .simd(simd::V128_AND);
        }
        self.c.simd(simd::V128_ANY_TRUE).op(op::I32_EQZ);
        if rounds {
            self.c
                .local_get(CPU)
                .mem(op::I32_LOAD, MXCSR)
                .i32_const(MXCSR_HOST_EXACT_BITS as i32)
                .op(op::I32_AND)
                .i32_const(MXCSR_HOST_EXACT as i32)
                .op(op::I32_XOR)
                .op(op::I32_EQZ)
                .op(op::I32_AND);
        }
        self.c.begin_if(BLOCK_VOID);
        for lane in 0..lanes {
            self.c.local_get(CPU).local_get(VECTOR_RESULTS + lane);
            self.commit_lane(insn, form.element_log2(), insn.reg, lane);
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, lanes);
        }
        self.c.op(op::ELSE);
        self.helper_in_branch(index, rip);
        self.end();
        self.end_vector_access(opened, index, rip);
    }

    /// Pushes 128-bit lane `lane` of the second source of an instruction that may broadcast:
    /// for an EVEX.b memory operand the element `load_broadcast` put in every element of
    /// `VECTOR_MEMORY`, else ModRM.rm's lane or the memory's (`push_rm_lane`).
    fn push_second_lane(&mut self, insn: &Insn, broadcast: bool, lane: u32) {
        if broadcast && insn.md != MODRM_MOD_REGISTER {
            self.c.local_get(VECTOR_MEMORY);
        } else {
            self.push_rm_lane(insn, lane);
        }
    }

    /// For an EVEX.b broadcast memory operand at `SLOT` (`begin_vector_access` checked just the
    /// element), its one element of `1 << element_log2` bytes, a dword or a quadword (the
    /// classifiers broadcast nothing narrower), splatted into `VECTOR_MEMORY`. Nothing for a
    /// register operand or without `broadcast`.
    fn load_broadcast(&mut self, insn: &Insn, broadcast: bool, element_log2: u32) {
        const DWORDS: u32 = 2;
        if !broadcast || insn.md == MODRM_MOD_REGISTER {
            return;
        }
        let splat = if element_log2 == DWORDS {
            simd::V128_LOAD32_SPLAT
        } else {
            simd::V128_LOAD64_SPLAT
        };
        self.c
            .local_get(SLOT)
            .simd_mem(splat, 0)
            .local_set(VECTOR_MEMORY);
    }

    /// Writes `VECTOR_RESULTS` lanes `0..lanes` to vector register ModRM.reg under the write
    /// mask (elements of `1 << element_log2` bytes), then clears the rest of the register
    /// unless `keeps_upper_lanes` (legacy SSE). For the forms that compute every lane before
    /// writing any, because a source may be the destination.
    fn commit_results(
        &mut self,
        insn: &Insn,
        element_log2: u32,
        lanes: u32,
        keeps_upper_lanes: bool,
    ) {
        for lane in 0..lanes {
            self.c.local_get(CPU).local_get(VECTOR_RESULTS + lane);
            self.commit_lane(insn, element_log2, insn.reg, lane);
        }
        if !keeps_upper_lanes {
            self.zero_vector_lanes(insn.reg, lanes);
        }
    }

    /// movmskps/movmskpd (`FloatMoveMaskForm`): the sign bits of ModRM.rm's singles or doubles,
    /// a 128-bit lane at a time through i32x4/i64x2.bitmask, into general register ModRM.reg,
    /// zero-extended.
    fn float_move_mask(
        &mut self,
        insn: &Insn,
        form: FloatMoveMaskForm,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        let (bitmask, per_lane) = if form.double {
            (simd::I64X2_BITMASK, 2)
        } else {
            (simd::I32X4_BITMASK, 4)
        };
        self.vector_locals = true;
        self.uses_vector_cache = true;
        let opened = self.begin_vector_access(insn, 0, false, false, Some(form.gate), next);
        for lane in 0..form.bytes / LANE_BYTES {
            self.push_register_lane(insn.rm, lane);
            self.c.simd(bitmask).op(op::I64_EXTEND_I32_U);
            if lane > 0 {
                self.c
                    .i64_const((per_lane * lane) as i64)
                    .op(op::I64_SHL)
                    .op(op::I64_OR);
            }
        }
        self.c.local_set(VALUE);
        self.write_reg(insn.reg, false, 8, VALUE);
        self.end_vector_access(opened, index, rip);
    }

    /// pinsrb/w/d/q, pextrb/w/d/q, insertps and extractps (`InsertExtractForm`): one element
    /// of the low 128 bits through replace_lane and extract_lane (insertps's zero mask as
    /// replace_lane with 0). An insert keeps the rest of its vector source's
    /// lane (legacy SSE: the destination's, whose upper lanes it leaves; VEX: vvvv's, the upper
    /// lanes cleared). An extract to a general register writes it whole, zero-extended (the
    /// 32-bit write of pextrb/w/d does too); one to memory stores just the element.
    fn insert_extract(
        &mut self,
        insn: &Insn,
        form: InsertExtractForm,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        const QUADWORDS: u32 = 3;
        let element_bytes = 1u8 << form.element_log2;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let element = form.index as u8;
        self.vector_locals = true;
        self.uses_vector_cache = true;
        let opened = self.begin_vector_access(
            insn,
            element_bytes as u32,
            false,
            !form.insert,
            Some(form.gate),
            next,
        );
        if form.insert {
            self.c.local_get(CPU);
            if form.zero_rest {
                self.c.v128_const(0);
            } else {
                self.push_register_lane(form.vector_source(insn), 0);
            }
            if let (false, Some(source)) = (memory, form.vector_element) {
                // insertps from a register: already an i32
                self.push_register_lane(insn.rm, 0);
                self.c.extract_lane(simd::I32X4_EXTRACT_LANE, source as u8);
            } else {
                if memory {
                    self.c
                        .local_get(SLOT)
                        .mem(load_opcode(element_bytes, false), 0);
                } else {
                    self.read_reg(insn.rm & GENERAL_REGISTER_MASK, false, 8);
                }
                if form.element_log2 != QUADWORDS {
                    self.c.op(op::I32_WRAP_I64);
                }
            }
            let replace = [
                simd::I8X16_REPLACE_LANE,
                simd::I16X8_REPLACE_LANE,
                simd::I32X4_REPLACE_LANE,
                simd::I64X2_REPLACE_LANE,
            ][form.element_log2 as usize];
            self.c.extract_lane(replace, element);
            for zeroed in (0..4).filter(|dword| form.zero_mask >> dword & 1 != 0) {
                self.c
                    .i32_const(0)
                    .extract_lane(simd::I32X4_REPLACE_LANE, zeroed);
            }
            self.commit_lane(insn, form.element_log2, insn.reg, 0);
            if !form.legacy() {
                self.zero_vector_lanes(insn.reg, 1);
            }
        } else {
            if memory {
                self.c.local_get(SLOT);
            }
            self.push_register_lane(form.vector_source(insn), 0);
            let extract = [
                simd::I8X16_EXTRACT_LANE_U,
                simd::I16X8_EXTRACT_LANE_U,
                simd::I32X4_EXTRACT_LANE,
                simd::I64X2_EXTRACT_LANE,
            ][form.element_log2 as usize];
            self.c.extract_lane(extract, element);
            if form.element_log2 != QUADWORDS {
                self.c.op(op::I64_EXTEND_I32_U);
            }
            if memory {
                self.c.mem(memory_store_opcode(element_bytes), 0);
            } else {
                let general = if form.general_in_reg {
                    insn.reg
                } else {
                    insn.rm
                };
                self.c.local_set(VALUE);
                self.write_reg(general & GENERAL_REGISTER_MASK, false, 8, VALUE);
            }
        }
        self.end_vector_access(opened, index, rip);
    }

    /// pmovzx/pmovsx (`ExtendForm`): result lane `n` widens the source bytes from
    /// `n * 16 / ratio`, moved to the bottom by a shuffle and widened by extend_low once per
    /// doubling. The source is ModRM.rm's low lanes or `ExtendForm::source_bytes` of memory
    /// (32 bytes, two pieces, for a 512-bit doubling), and every result lane is computed before
    /// any is written, since the source may be the destination.
    fn extend(&mut self, insn: &Insn, form: ExtendForm, next: u64, index: usize, rip: u64) {
        const MEMORY_PIECES: [u32; 2] = [VECTOR_MEMORY, VECTOR_SECOND];
        let lanes = form.bytes / LANE_BYTES;
        let source_bytes = form.source_bytes();
        let per_lane = LANE_BYTES >> form.ratio_log2();
        let memory = insn.md != MODRM_MOD_REGISTER;
        self.vector_locals = true;
        self.uses_vector_cache = true;
        let opened =
            self.begin_vector_access(insn, source_bytes, false, false, Some(form.gate), next);
        if memory {
            for piece in 0..source_bytes.div_ceil(LANE_BYTES) {
                // the narrow loads read exactly the source; the bytes above it are never used
                let load = match source_bytes {
                    2 => simd::V128_LOAD16_SPLAT,
                    4 => simd::V128_LOAD32_ZERO,
                    8 => simd::V128_LOAD64_ZERO,
                    _ => simd::V128_LOAD,
                };
                self.c
                    .local_get(SLOT)
                    .simd_mem(load, piece * LANE_BYTES)
                    .local_set(MEMORY_PIECES[piece as usize]);
            }
        }
        for lane in 0..lanes {
            let start = lane * per_lane;
            let (piece, offset) = (start / LANE_BYTES, start % LANE_BYTES);
            if memory {
                self.c.local_get(MEMORY_PIECES[piece as usize]);
            } else {
                self.push_register_lane(insn.rm, piece);
            }
            if offset != 0 {
                self.c
                    .v128_const(0)
                    .shuffle(core::array::from_fn(|byte| (offset as usize + byte) as u8));
            }
            for step in 0..form.ratio_log2() {
                self.c.simd(match (form.from_log2 + step, form.signed) {
                    (0, true) => simd::I16X8_EXTEND_LOW_I8X16_S,
                    (0, false) => simd::I16X8_EXTEND_LOW_I8X16_U,
                    (1, true) => simd::I32X4_EXTEND_LOW_I16X8_S,
                    (1, false) => simd::I32X4_EXTEND_LOW_I16X8_U,
                    (_, true) => simd::I64X2_EXTEND_LOW_I32X4_S,
                    (_, false) => simd::I64X2_EXTEND_LOW_I32X4_U,
                });
            }
            self.c.local_set(VECTOR_RESULTS + lane);
        }
        self.commit_results(insn, form.to_log2, lanes, form.legacy());
        self.end_vector_access(opened, index, rip);
    }

    /// vpsllv/vpsrlv/vpsrav (`VariableShiftForm`): every element of vvvv shifted by the same
    /// element of ModRM.rm (memory, a broadcast element), the whole element the count. Wasm's
    /// vector shifts take one count for all lanes, so each element goes through i64: extracted
    /// (sign-extended for the arithmetic shift), shifted, and replaced. A logical shift by at
    /// least the width gives zero and an arithmetic one shifts by `width - 1`, the sign; i64's
    /// shift takes its count modulo 64, which the `select` throws away.
    fn variable_shift(
        &mut self,
        insn: &Insn,
        form: VariableShiftForm,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        const QUADWORDS: u32 = 3;
        let size = form.element_log2;
        let lanes = form.bytes / LANE_BYTES;
        let width = (u8::BITS << size) as i64;
        let arithmetic = form.shift == ElementShift::RightArithmetic;
        let quadwords = size == QUADWORDS;
        let (extract_value, extract_count, replace) = match size {
            1 => (
                if arithmetic {
                    simd::I16X8_EXTRACT_LANE_S
                } else {
                    simd::I16X8_EXTRACT_LANE_U
                },
                simd::I16X8_EXTRACT_LANE_U,
                simd::I16X8_REPLACE_LANE,
            ),
            2 => (
                simd::I32X4_EXTRACT_LANE,
                simd::I32X4_EXTRACT_LANE,
                simd::I32X4_REPLACE_LANE,
            ),
            _ => (
                simd::I64X2_EXTRACT_LANE,
                simd::I64X2_EXTRACT_LANE,
                simd::I64X2_REPLACE_LANE,
            ),
        };
        self.vector_locals = true;
        self.uses_vector_cache = true;
        let memory_bytes = if form.broadcast {
            1 << size
        } else {
            form.bytes
        };
        let opened =
            self.begin_vector_access(insn, memory_bytes, false, false, Some(form.gate), next);
        self.load_broadcast(insn, form.broadcast, size);
        for lane in 0..lanes {
            let result = VECTOR_RESULTS + lane;
            self.push_register_lane(insn.vex_v, lane);
            self.c.local_tee(VECTOR_FIRST).local_set(result);
            self.push_second_lane(insn, form.broadcast, lane);
            self.c.local_set(VECTOR_SECOND);
            for element in 0..(LANE_BYTES >> size) as u8 {
                self.c.local_get(result);
                self.c
                    .local_get(VECTOR_FIRST)
                    .extract_lane(extract_value, element);
                if !quadwords {
                    self.c.op(if arithmetic {
                        op::I64_EXTEND_I32_S
                    } else {
                        op::I64_EXTEND_I32_U
                    });
                }
                self.c
                    .local_get(VECTOR_SECOND)
                    .extract_lane(extract_count, element);
                if !quadwords {
                    self.c.op(op::I64_EXTEND_I32_U);
                }
                self.c.local_set(SCRATCH_B);
                if arithmetic {
                    // by min(count, width - 1)
                    self.c
                        .local_get(SCRATCH_B)
                        .i64_const(width - 1)
                        .local_get(SCRATCH_B)
                        .i64_const(width - 1)
                        .op(op::I64_LT_U)
                        .op(op::SELECT)
                        .op(op::I64_SHR_S);
                } else {
                    self.c
                        .local_get(SCRATCH_B)
                        .op(if form.shift == ElementShift::Left {
                            op::I64_SHL
                        } else {
                            op::I64_SHR_U
                        })
                        .i64_const(0)
                        .local_get(SCRATCH_B)
                        .i64_const(width)
                        .op(op::I64_LT_U)
                        .op(op::SELECT);
                }
                if !quadwords {
                    self.c.op(op::I32_WRAP_I64);
                }
                self.c.extract_lane(replace, element).local_set(result);
            }
        }
        self.commit_results(insn, size, lanes, false);
        self.end_vector_access(opened, index, rip);
    }

    /// Pushes the vpcmp relation `predicate` (`MaskPredicate::Integer`) of `VECTOR_FIRST` to
    /// `VECTOR_SECOND`, elements of `1 << element_log2` bytes, as a vector of all-ones elements
    /// where it holds. i64x2 has no unsigned orderings, so unsigned quadwords have their sign
    /// bits flipped first, which turns the unsigned order into the signed one.
    fn compare_elements(&mut self, element_log2: u32, signed: bool, predicate: u8) {
        const QUADWORD_SIGNS: u128 = (1 << 63) | (1 << 127);
        use simd::*;
        // eq, lt, le, ne, ge (vpcmp's nlt), gt (nle)
        let opcodes = match (element_log2, signed) {
            (0, true) => [
                I8X16_EQ, I8X16_LT_S, I8X16_LE_S, I8X16_NE, I8X16_GE_S, I8X16_GT_S,
            ],
            (0, false) => [
                I8X16_EQ, I8X16_LT_U, I8X16_LE_U, I8X16_NE, I8X16_GE_U, I8X16_GT_U,
            ],
            (1, true) => [
                I16X8_EQ, I16X8_LT_S, I16X8_LE_S, I16X8_NE, I16X8_GE_S, I16X8_GT_S,
            ],
            (1, false) => [
                I16X8_EQ, I16X8_LT_U, I16X8_LE_U, I16X8_NE, I16X8_GE_U, I16X8_GT_U,
            ],
            (2, true) => [
                I32X4_EQ, I32X4_LT_S, I32X4_LE_S, I32X4_NE, I32X4_GE_S, I32X4_GT_S,
            ],
            (2, false) => [
                I32X4_EQ, I32X4_LT_U, I32X4_LE_U, I32X4_NE, I32X4_GE_U, I32X4_GT_U,
            ],
            _ => [
                I64X2_EQ, I64X2_LT_S, I64X2_LE_S, I64X2_NE, I64X2_GE_S, I64X2_GT_S,
            ],
        };
        let opcode = match predicate {
            VPCMP_FALSE => {
                self.c.v128_const(0);
                return;
            }
            VPCMP_TRUE => {
                self.c.v128_const(u128::MAX);
                return;
            }
            0 => opcodes[0],
            1 => opcodes[1],
            2 => opcodes[2],
            4 => opcodes[3],
            5 => opcodes[4],
            _ => opcodes[5],
        };
        let flip = element_log2 == 3 && !signed;
        for operand in [VECTOR_FIRST, VECTOR_SECOND] {
            self.c.local_get(operand);
            if flip {
                self.c.v128_const(QUADWORD_SIGNS).simd(V128_XOR);
            }
        }
        self.c.simd(opcode);
    }

    /// Pushes `VECTOR_FIRST relation VECTOR_SECOND` on singles or doubles, all ones where it
    /// holds. The compares are wasm's ordered ones, x86's predicates only once NaN operands are
    /// refused, which the callers do.
    fn float_compare(&mut self, relation: CompareRelation, double: bool) {
        let opcode = match relation {
            CompareRelation::Never => {
                self.c.v128_const(0);
                return;
            }
            CompareRelation::Always => {
                self.c.v128_const(u128::MAX);
                return;
            }
            CompareRelation::Equal => (simd::F32X4_EQ, simd::F64X2_EQ),
            CompareRelation::NotEqual => (simd::F32X4_NE, simd::F64X2_NE),
            CompareRelation::Less => (simd::F32X4_LT, simd::F64X2_LT),
            CompareRelation::LessOrEqual => (simd::F32X4_LE, simd::F64X2_LE),
            CompareRelation::Greater => (simd::F32X4_GT, simd::F64X2_GT),
            CompareRelation::GreaterOrEqual => (simd::F32X4_GE, simd::F64X2_GE),
        };
        self.c
            .local_get(VECTOR_FIRST)
            .local_get(VECTOR_SECOND)
            .simd(if double { opcode.1 } else { opcode.0 });
    }

    /// EVEX compares into an opmask (`MaskCompareForm`): every element of vvvv against ModRM.rm,
    /// memory or a broadcast element, one bit per element gathered a 128-bit lane at a time by
    /// the bitmask of its element width, ANDed with the write mask (masked-off elements give 0,
    /// not the old bit) and stored to opmask ModRM.reg; bits past the vector length are zero.
    /// The floating-point compares refuse NaN and denormal operands in every element, masked
    /// or not, as `float_vector` does, so the relation is ordered and raises nothing under any
    /// MXCSR; the interpreter runs the instruction before the opmask is written if any is.
    fn mask_compare(
        &mut self,
        insn: &Insn,
        form: MaskCompareForm,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        let size = form.element_log2;
        let lanes = form.bytes / LANE_BYTES;
        let per_lane = (LANE_BYTES >> size) as i64;
        let float = matches!(form.predicate, MaskPredicate::Float(_));
        let double = size == 3;
        self.vector_locals = true;
        self.uses_vector_cache = true;
        let memory_bytes = if form.broadcast {
            1 << size
        } else {
            form.bytes
        };
        let opened = self.begin_vector_access(
            insn,
            memory_bytes,
            false,
            false,
            Some(VectorGate::Avx512),
            next,
        );
        self.load_broadcast(insn, form.broadcast, size);
        if float {
            self.c.v128_const(0).local_set(VECTOR_REFUSED);
        }
        for lane in 0..lanes {
            self.push_register_lane(insn.vex_v, lane);
            self.c.local_set(VECTOR_FIRST);
            self.push_second_lane(insn, form.broadcast, lane);
            self.c.local_set(VECTOR_SECOND);
            match form.predicate {
                MaskPredicate::Integer { signed, predicate } => {
                    self.compare_elements(size, signed, predicate);
                }
                MaskPredicate::Test { negate } => {
                    let (equal, not_equal) = [
                        (simd::I8X16_EQ, simd::I8X16_NE),
                        (simd::I16X8_EQ, simd::I16X8_NE),
                        (simd::I32X4_EQ, simd::I32X4_NE),
                        (simd::I64X2_EQ, simd::I64X2_NE),
                    ][size as usize];
                    self.c
                        .local_get(VECTOR_FIRST)
                        .local_get(VECTOR_SECOND)
                        .simd(simd::V128_AND)
                        .v128_const(0)
                        .simd(if negate { equal } else { not_equal });
                }
                MaskPredicate::Float(relation) => {
                    self.refuse_outside_domain(VECTOR_FIRST, double, false);
                    self.refuse_outside_domain(VECTOR_SECOND, double, false);
                    self.float_compare(relation, double);
                }
            }
            let bitmask = [
                simd::I8X16_BITMASK,
                simd::I16X8_BITMASK,
                simd::I32X4_BITMASK,
                simd::I64X2_BITMASK,
            ][size as usize];
            self.c.simd(bitmask).op(op::I64_EXTEND_I32_U);
            if lane > 0 {
                self.c
                    .i64_const(per_lane * lane as i64)
                    .op(op::I64_SHL)
                    .op(op::I64_OR);
            }
        }
        self.c.local_set(VALUE);
        if float {
            self.c
                .local_get(VECTOR_REFUSED)
                .simd(simd::V128_ANY_TRUE)
                .op(op::I32_EQZ)
                .begin_if(BLOCK_VOID);
        }
        self.c.local_get(CPU).local_get(VALUE);
        if insn.evex_mask != 0 {
            self.c
                .local_get(CPU)
                .mem(op::I64_LOAD, OPMASK + OPMASK_SIZE * insn.evex_mask as u32)
                .op(op::I64_AND);
        }
        self.c.mem(
            op::I64_STORE,
            OPMASK + OPMASK_SIZE * (insn.reg & OPMASK_REGISTER_MASK) as u32,
        );
        if float {
            self.c.op(op::ELSE);
            self.helper_in_branch(index, rip);
            self.end();
        }
        self.end_vector_access(opened, index, rip);
    }

    /// Pushes the bitwise function of `VECTOR_FIRST` (b) and `VECTOR_SECOND` (c) whose truth
    /// table is the low four bits of `table`, bit `(b << 1) | c` (a quarter of a vpternlog
    /// immediate), in one or two instructions.
    fn two_input_logic(&mut self, table: u8) {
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
        let (b, c) = (VECTOR_FIRST, VECTOR_SECOND);
        let code = &mut self.c;
        match table & TABLE_MASK {
            NONE => code.v128_const(0),
            NOR => code
                .local_get(b)
                .local_get(c)
                .simd(simd::V128_OR)
                .simd(simd::V128_NOT),
            // v128.andnot is first & !second
            C_AND_NOT_B => code.local_get(c).local_get(b).simd(simd::V128_ANDNOT),
            NOT_B => code.local_get(b).simd(simd::V128_NOT),
            B_AND_NOT_C => code.local_get(b).local_get(c).simd(simd::V128_ANDNOT),
            NOT_C => code.local_get(c).simd(simd::V128_NOT),
            XOR => code.local_get(b).local_get(c).simd(simd::V128_XOR),
            NAND => code
                .local_get(b)
                .local_get(c)
                .simd(simd::V128_AND)
                .simd(simd::V128_NOT),
            AND => code.local_get(b).local_get(c).simd(simd::V128_AND),
            XNOR => code
                .local_get(b)
                .local_get(c)
                .simd(simd::V128_XOR)
                .simd(simd::V128_NOT),
            C => code.local_get(c),
            C_OR_NOT_B => code
                .local_get(c)
                .local_get(b)
                .simd(simd::V128_NOT)
                .simd(simd::V128_OR),
            B => code.local_get(b),
            B_OR_NOT_C => code
                .local_get(b)
                .local_get(c)
                .simd(simd::V128_NOT)
                .simd(simd::V128_OR),
            OR => code.local_get(b).local_get(c).simd(simd::V128_OR),
            _ => code.v128_const(u128::MAX),
        };
    }

    /// vpternlogd/q (`TernaryLogicForm`): the immediate is a truth table indexed by
    /// `(A << 2) | (B << 1) | C`, A the destination's old bit, B vvvv's, C ModRM.rm's (or
    /// memory's, or the broadcast element's). Split on A: the high nibble is a function of B and
    /// C where A is set, the low nibble where it is clear (`two_input_logic`), and a bitselect
    /// by A picks between them. Every lane is computed before the first is written, since the
    /// destination is an operand.
    fn ternary_logic(
        &mut self,
        insn: &Insn,
        form: TernaryLogicForm,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        const NIBBLE_BITS: u8 = 4;
        const LOW_NIBBLE: u8 = (1 << NIBBLE_BITS) - 1;
        let lanes = form.bytes / LANE_BYTES;
        let where_set = form.table >> NIBBLE_BITS;
        let where_clear = form.table & LOW_NIBBLE;
        self.vector_locals = true;
        self.uses_vector_cache = true;
        let memory_bytes = if form.broadcast {
            1 << form.element_log2
        } else {
            form.bytes
        };
        let opened = self.begin_vector_access(
            insn,
            memory_bytes,
            false,
            false,
            Some(VectorGate::Avx512),
            next,
        );
        self.load_broadcast(insn, form.broadcast, form.element_log2);
        for lane in 0..lanes {
            self.push_register_lane(insn.vex_v, lane);
            self.c.local_set(VECTOR_FIRST);
            self.push_second_lane(insn, form.broadcast, lane);
            self.c.local_set(VECTOR_SECOND);
            self.two_input_logic(where_set);
            if where_set != where_clear {
                self.two_input_logic(where_clear);
                self.push_register_lane(insn.reg, lane);
                self.c.simd(simd::V128_BITSELECT);
            }
            self.c.local_set(VECTOR_RESULTS + lane);
        }
        self.commit_results(insn, form.element_log2, lanes, false);
        self.end_vector_access(opened, index, rip);
    }

    /// Pushes an i32 that is 1 when MXCSR has every bit of `bits` as in `MXCSR_HOST_EXACT`.
    fn push_mxcsr_is(&mut self, bits: u32) {
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD, MXCSR)
            .i32_const(bits as i32)
            .op(op::I32_AND)
            .i32_const((MXCSR_HOST_EXACT & bits) as i32)
            .op(op::I32_XOR)
            .op(op::I32_EQZ);
    }

    /// Pushes an i32 that is 1 when the single (`double` false, zero-extended) or double in i64
    /// local `local` is zero or normal, or also infinite with `infinity`. Shifted so its sign
    /// falls off the top, the value orders the classes as unsigned integers: zero, denormals,
    /// normals, infinity, NaNs (a single goes up 33 bits and the constants 32 with it). Clobbers
    /// `SCRATCH`.
    fn push_ordinary(&mut self, local: u32, double: bool, infinity: bool) {
        let (shift, min_normal, infinite) = if double {
            (1, DOUBLE_MIN_NORMAL_DOUBLED, DOUBLE_INFINITY_DOUBLED)
        } else {
            (
                u32::BITS + 1,
                (SINGLE_MIN_NORMAL_DOUBLED as u64) << u32::BITS,
                (SINGLE_INFINITY_DOUBLED as u64) << u32::BITS,
            )
        };
        self.c
            .local_get(local)
            .i64_const(shift as i64)
            .op(op::I64_SHL)
            .local_tee(SCRATCH)
            .i64_const(infinite as i64)
            .op(if infinity { op::I64_LE_U } else { op::I64_LT_U });
        // a denormal is 1 ..= min_normal - 1; minus one wraps zero to the top
        self.c
            .local_get(SCRATCH)
            .i64_const(1)
            .op(op::I64_SUB)
            .i64_const((min_normal - 1) as i64)
            .op(op::I64_GE_U)
            .op(op::I32_AND);
    }

    /// Pushes the float in the low bits of i64 local `local` as an f32 or f64.
    fn push_float(&mut self, local: u32, double: bool) {
        self.c.local_get(local);
        if double {
            self.c.op(op::F64_REINTERPRET_I64);
        } else {
            self.c.op(op::I32_WRAP_I64).op(op::F32_REINTERPRET_I32);
        }
    }

    /// ucomis/comis, cvtsi2ss/sd, cvt(t)ss2si/sd2si, cvtss2sd and cvtsd2ss (`ScalarFloatForm`)
    /// on wasm's scalar floating point, inside the domain the aarch64 `Gen::scalar_float` lists,
    /// where no MXCSR flag the guest could see is raised and every host gives the soft engine's
    /// bits; outside it the interpreter runs the instruction before anything is written. Needs no
    /// SIMD. The wasm truncations trap out of range, so they run only inside the checked branch.
    fn scalar_float(
        &mut self,
        insn: &Insn,
        form: ScalarFloatForm,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        // Not `RES`: these leave the flags alone, and a condition after one may still read the
        // flags from `RES` (`Fused`).
        const RESULT: u32 = SCRATCH_B;
        let double = form.double;
        let wide = form.integer_bytes == 8;
        let source_bytes = form.memory_bytes();
        // it reads the vector registers from `Cpu`, which is current, and forgets the lane it
        // writes
        self.uses_vector_cache = true;
        let opened =
            self.begin_vector_access(insn, source_bytes, false, false, Some(form.gate), next);
        // the source's bits into VALUE: an integer sign-extended, a single zero-extended
        let integer = form.op == ScalarFloatOp::FromInteger;
        let narrow_load = if integer {
            op::I64_LOAD32_S
        } else {
            op::I64_LOAD32_U
        };
        let load = if source_bytes == 8 {
            op::I64_LOAD
        } else {
            narrow_load
        };
        if insn.md != MODRM_MOD_REGISTER {
            self.c.local_get(SLOT).mem(load, 0);
        } else if integer {
            self.read_reg(insn.rm & GENERAL_REGISTER_MASK, false, source_bytes as u8);
            if !wide {
                self.c.op(op::I64_EXTEND32_S);
            }
        } else {
            self.c
                .local_get(CPU)
                .mem(load, vector_lane_offset(insn.rm, 0) as u32);
        }
        self.c.local_set(VALUE);
        // the condition for the inline path
        match form.op {
            ScalarFloatOp::Compare { .. } => {
                self.c
                    .local_get(CPU)
                    .mem(
                        if double {
                            op::I64_LOAD
                        } else {
                            op::I64_LOAD32_U
                        },
                        vector_lane_offset(insn.reg, 0) as u32,
                    )
                    .local_set(LHS);
                self.push_ordinary(VALUE, double, false);
                self.push_ordinary(LHS, double, false);
                self.c.op(op::I32_AND);
            }
            ScalarFloatOp::ToInteger { truncate } => {
                // inexact results raise only the precision flag, which must be sticky and
                // masked; rounding must also be nearest-even
                self.push_mxcsr_is(if truncate {
                    MXCSR_PRECISION_MASK | MXCSR_PRECISION_FLAG
                } else {
                    MXCSR_HOST_EXACT_BITS
                });
                self.push_ordinary(VALUE, double, false);
                self.c.op(op::I32_AND);
                // |x| below 2^(bits - 1), or 2^(bits - 2) when rounding can carry it up a unit
                let limit_exponent = 8 * form.integer_bytes as u64 - if truncate { 1 } else { 2 };
                let (shift, limit) = if double {
                    (
                        1,
                        (DOUBLE_EXPONENT_BIAS + limit_exponent) << DOUBLE_MANTISSA_BITS << 1,
                    )
                } else {
                    (
                        u32::BITS + 1,
                        (SINGLE_EXPONENT_BIAS + limit_exponent)
                            << SINGLE_MANTISSA_BITS
                            << (u32::BITS + 1),
                    )
                };
                self.c
                    .local_get(VALUE)
                    .i64_const(shift as i64)
                    .op(op::I64_SHL)
                    .i64_const(limit as i64)
                    .op(op::I64_LT_U)
                    .op(op::I32_AND);
            }
            ScalarFloatOp::FromInteger => {
                // exact: |x| <= 2^24 (single) or 2^53 (double); a dword always fits a double
                if wide || !double {
                    let exact = 1i64
                        << if double {
                            f64::MANTISSA_DIGITS
                        } else {
                            f32::MANTISSA_DIGITS
                        };
                    self.c
                        .local_get(VALUE)
                        .i64_const(exact)
                        .op(op::I64_ADD)
                        .i64_const(exact << 1)
                        .op(op::I64_LE_U);
                } else {
                    self.c.i32_const(1);
                }
            }
            ScalarFloatOp::Widen => self.push_ordinary(VALUE, false, true),
            ScalarFloatOp::Narrow => {
                // the single into RESULT first: it must be normal, above the smallest normal and
                // finite (no underflow or overflow)
                self.push_float(VALUE, true);
                self.c
                    .op(op::F32_DEMOTE_F64)
                    .op(op::I32_REINTERPRET_F32)
                    .op(op::I64_EXTEND_I32_U)
                    .local_set(RESULT);
                self.push_mxcsr_is(MXCSR_HOST_EXACT_BITS);
                self.push_ordinary(VALUE, true, false);
                self.c
                    .op(op::I32_AND)
                    .i64_const(((SINGLE_MIN_NORMAL_DOUBLED as u64) << u32::BITS) as i64)
                    .local_get(RESULT)
                    .i64_const(u32::BITS as i64 + 1)
                    .op(op::I64_SHL)
                    .local_tee(SCRATCH)
                    .op(op::I64_LT_U)
                    .op(op::I32_AND)
                    .local_get(SCRATCH)
                    .i64_const(((SINGLE_INFINITY_DOUBLED as u64) << u32::BITS) as i64)
                    .op(op::I64_LT_U)
                    .op(op::I32_AND);
            }
        }
        self.c.begin_if(BLOCK_VOID);
        match form.op {
            ScalarFloatOp::Compare { .. } => {
                // both ordinary, so ordered: only ZF (equal) and CF (less) can be set, and comis
                // and ucomis differ only on NaNs
                let (equal, less) = if double {
                    (op::F64_EQ, op::F64_LT)
                } else {
                    (op::F32_EQ, op::F32_LT)
                };
                self.c
                    .local_get(CPU)
                    .local_get(CPU)
                    .mem(op::I64_LOAD, EFLAGS)
                    .i64_const(!ARITH as i64)
                    .op(op::I64_AND);
                self.push_float(LHS, double);
                self.push_float(VALUE, double);
                self.c
                    .op(equal)
                    .op(op::I64_EXTEND_I32_U)
                    .i64_const(ZF.trailing_zeros() as i64)
                    .op(op::I64_SHL)
                    .op(op::I64_OR);
                self.push_float(LHS, double);
                self.push_float(VALUE, double);
                self.c
                    .op(less)
                    .op(op::I64_EXTEND_I32_U)
                    .i64_const(CF.trailing_zeros() as i64)
                    .op(op::I64_SHL)
                    .op(op::I64_OR)
                    .mem(op::I64_STORE, EFLAGS);
                // The flags are the ones in eflags. The size byte above the op stays, as
                // `flags::compute` wants a real one for any record.
                self.c
                    .local_get(CPU)
                    .i64_const(LazyFlagsOp::Eflags as i64)
                    .mem(op::I64_STORE8, LAZY_OP);
            }
            ScalarFloatOp::ToInteger { truncate } => {
                self.push_float(VALUE, double);
                if !truncate {
                    self.c.op(if double {
                        op::F64_NEAREST
                    } else {
                        op::F32_NEAREST
                    });
                }
                self.c.op(match (double, wide) {
                    (false, false) => op::I32_TRUNC_F32_S,
                    (false, true) => op::I64_TRUNC_F32_S,
                    (true, false) => op::I32_TRUNC_F64_S,
                    (true, true) => op::I64_TRUNC_F64_S,
                });
                // a dword destination is zero-extended into the whole register
                if !wide {
                    self.c.op(op::I64_EXTEND_I32_U);
                }
                self.c.local_set(RESULT);
                self.write_reg(
                    insn.reg & GENERAL_REGISTER_MASK,
                    false,
                    form.integer_bytes as u8,
                    RESULT,
                );
            }
            ScalarFloatOp::FromInteger | ScalarFloatOp::Widen | ScalarFloatOp::Narrow => {
                // element 0 is the result, the rest of the lane vvvv's (legacy: the
                // destination's own)
                let first = if form.legacy() { insn.reg } else { insn.vex_v };
                let destination = vector_lane_offset(insn.reg, 0) as u32;
                self.forget_lane(destination);
                if first != insn.reg {
                    let source = vector_lane_offset(first, 0) as u32;
                    for half in [0, HALF_LANE_BYTES] {
                        self.c
                            .local_get(CPU)
                            .local_get(CPU)
                            .mem(op::I64_LOAD, source + half)
                            .mem(op::I64_STORE, destination + half);
                    }
                }
                self.c.local_get(CPU);
                let written_double = match form.op {
                    ScalarFloatOp::FromInteger => {
                        self.c.local_get(VALUE);
                        if double {
                            self.c.op(op::F64_CONVERT_I64_S).op(op::I64_REINTERPRET_F64);
                        } else {
                            self.c
                                .op(op::F32_CONVERT_I64_S)
                                .op(op::I32_REINTERPRET_F32)
                                .op(op::I64_EXTEND_I32_U);
                        }
                        double
                    }
                    ScalarFloatOp::Widen => {
                        self.push_float(VALUE, false);
                        self.c.op(op::F64_PROMOTE_F32).op(op::I64_REINTERPRET_F64);
                        true
                    }
                    _ => {
                        self.c.local_get(RESULT);
                        false
                    }
                };
                self.c.mem(
                    if written_double {
                        op::I64_STORE
                    } else {
                        op::I64_STORE32
                    },
                    destination,
                );
                if !form.legacy() {
                    self.zero_vector_lanes(insn.reg, 1);
                }
            }
        }
        self.c.op(op::ELSE);
        self.helper_in_branch(index, rip);
        self.end();
        self.end_vector_access(opened, index, rip);
        if matches!(form.op, ScalarFloatOp::Compare { .. }) {
            self.flags = None;
        }
    }

    /// cvtdq2ps, cvt(t)ps2dq, cvtdq2pd, cvtps2pd, cvtpd2ps and cvt(t)pd2dq (`ConvertForm`) on
    /// wasm SIMD, inside the domain the aarch64 `Gen::float_convert` lists (per operation there).
    /// Every result lane is built in `VECTOR_RESULTS` and every check made before the first is
    /// written; anything refused runs the whole instruction in the interpreter. The trunc_sat
    /// conversions saturate rather than trap, but the bounds keep them in range anyway, and
    /// nearest before them is MXCSR's round-to-nearest-even, which the rounding forms require.
    fn float_convert(&mut self, insn: &Insn, form: ConvertForm, next: u64, index: usize, rip: u64) {
        // doubled (sign dropped) bit patterns of the bounds
        const SINGLE_TWO_POW_31_DOUBLED: u64 = (SINGLE_EXPONENT_BIAS + 31) << 24;
        const DOUBLE_TWO_POW_31_DOUBLED: u64 = (DOUBLE_EXPONENT_BIAS + 31) << 53;
        const DOUBLE_TWO_POW_30_DOUBLED: u64 = (DOUBLE_EXPONENT_BIAS + 30) << 53;
        const DOUBLE_TWO_POW_MINUS_125_DOUBLED: u64 = (DOUBLE_EXPONENT_BIAS - 125) << 53;
        const DOUBLE_TWO_POW_127_DOUBLED: u64 = (DOUBLE_EXPONENT_BIAS + 127) << 53;
        /// cvtdq2ps converts dwords up to this magnitude exactly.
        const SINGLE_EXACT_INTEGER: u32 = 1 << f32::MANTISSA_DIGITS;
        const DWORD_ELEMENTS: u32 = 2;
        /// The low 8 bytes of the first operand, then the low 8 of the second.
        const LOW_HALVES: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
        let memory = insn.md != MODRM_MOD_REGISTER;
        self.vector_locals = true;
        self.uses_vector_cache = true;
        let aligned = form.legacy() && form.source_bytes == LANE_BYTES;
        let opened = self.begin_vector_access(
            insn,
            form.source_bytes,
            aligned,
            false,
            Some(form.gate),
            next,
        );
        self.c.v128_const(0).local_set(VECTOR_REFUSED);
        let source_is_double = matches!(
            form.op,
            ConvertOp::DoubleToSingle | ConvertOp::DoubleToInt { .. }
        );
        // operands outside [low, high) other than zero are refused, on doubled bit patterns
        let bounds = match form.op {
            ConvertOp::IntToDouble | ConvertOp::IntToSingle => None,
            // infinity converts exactly: only NaNs are above it
            ConvertOp::SingleToDouble => Some((
                SINGLE_MIN_NORMAL_DOUBLED as u64,
                SINGLE_INFINITY_DOUBLED as u64 + 1,
            )),
            ConvertOp::SingleToInt { .. } => {
                Some((SINGLE_MIN_NORMAL_DOUBLED as u64, SINGLE_TWO_POW_31_DOUBLED))
            }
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
        // the `index`th `bytes`-long piece of the source into VECTOR_SECOND (a piece of 8 bytes
        // into its low half, the rest zeroed), checked into VECTOR_REFUSED
        let load = |this: &mut Self, index: u32, bytes: u32| {
            let opcode = if bytes == LANE_BYTES {
                simd::V128_LOAD
            } else {
                simd::V128_LOAD64_ZERO
            };
            if memory {
                this.c.local_get(SLOT).simd_mem(opcode, index * bytes);
            } else {
                let lane = index * bytes / LANE_BYTES;
                let offset = vector_lane_offset(insn.rm, lane) as u32 + index * bytes % LANE_BYTES;
                this.c.local_get(CPU).simd_mem(opcode, offset);
            }
            this.c.local_set(VECTOR_SECOND);
            if form.op == ConvertOp::IntToSingle {
                // beyond ±2^24 the single rounds; collected apart, see below
                let splat = |value: u32| value as u128 * 0x0000_0001_0000_0001_0000_0001_0000_0001;
                this.c
                    .local_get(VECTOR_REFUSED)
                    .local_get(VECTOR_SECOND)
                    .v128_const(splat(SINGLE_EXACT_INTEGER))
                    .simd(simd::I32X4_GT_S)
                    .simd(simd::V128_OR)
                    .local_get(VECTOR_SECOND)
                    .v128_const(splat(SINGLE_EXACT_INTEGER.wrapping_neg()))
                    .simd(simd::I32X4_LT_S)
                    .simd(simd::V128_OR)
                    .local_set(VECTOR_REFUSED);
            }
            if let Some((low, high)) = bounds {
                let shift_left = if source_is_double {
                    simd::I64X2_SHL
                } else {
                    simd::I32X4_SHL
                };
                for (bias, bound, below) in [(1, low - 1, true), (0, high - 1, false)] {
                    this.c
                        .local_get(VECTOR_REFUSED)
                        .local_get(VECTOR_SECOND)
                        .i32_const(1)
                        .simd(shift_left);
                    this.unsigned_compare(source_is_double, bias, bound, below);
                    this.c.simd(simd::V128_OR).local_set(VECTOR_REFUSED);
                }
            }
        };
        let result_lanes = form.destination_bytes.div_ceil(LANE_BYTES);
        for lane in 0..result_lanes {
            match form.op {
                ConvertOp::IntToSingle => {
                    load(self, lane, LANE_BYTES);
                    self.c
                        .local_get(VECTOR_SECOND)
                        .simd(simd::F32X4_CONVERT_I32X4_S);
                }
                ConvertOp::SingleToInt { truncate } => {
                    load(self, lane, LANE_BYTES);
                    self.c.local_get(VECTOR_SECOND);
                    if !truncate {
                        self.c.simd(simd::F32X4_NEAREST);
                    }
                    self.c.simd(simd::I32X4_TRUNC_SAT_F32X4_S);
                }
                ConvertOp::IntToDouble => {
                    load(self, lane, HALF_LANE_BYTES);
                    self.c
                        .local_get(VECTOR_SECOND)
                        .simd(simd::F64X2_CONVERT_LOW_I32X4_S);
                }
                ConvertOp::SingleToDouble => {
                    load(self, lane, HALF_LANE_BYTES);
                    self.c
                        .local_get(VECTOR_SECOND)
                        .simd(simd::F64X2_PROMOTE_LOW_F32X4);
                }
                ConvertOp::DoubleToSingle | ConvertOp::DoubleToInt { .. } => {
                    // two source lanes make one result lane: the first its low half, the second,
                    // if the source has one, its high half (else zero)
                    let mut halves = 0;
                    for half in 0..2 {
                        let source_lane = lane * 2 + half;
                        if source_lane * LANE_BYTES >= form.source_bytes {
                            break;
                        }
                        load(self, source_lane, LANE_BYTES);
                        self.c.local_get(VECTOR_SECOND);
                        match form.op {
                            ConvertOp::DoubleToInt { truncate } => {
                                if !truncate {
                                    self.c.simd(simd::F64X2_NEAREST);
                                }
                                self.c.simd(simd::I32X4_TRUNC_SAT_F64X2_S_ZERO);
                            }
                            _ => {
                                self.c.simd(simd::F32X4_DEMOTE_F64X2_ZERO);
                            }
                        }
                        if half == 0 {
                            self.c.local_set(VECTOR_FIRST);
                        }
                        halves += 1;
                    }
                    if halves == 2 {
                        self.c
                            .local_set(VECTOR_MEMORY)
                            .local_get(VECTOR_FIRST)
                            .local_get(VECTOR_MEMORY)
                            .shuffle(LOW_HALVES);
                    } else {
                        self.c.local_get(VECTOR_FIRST);
                    }
                }
            }
            self.c.local_set(VECTOR_RESULTS + lane);
        }
        self.c
            .local_get(VECTOR_REFUSED)
            .simd(simd::V128_ANY_TRUE)
            .op(op::I32_EQZ);
        match form.op {
            // large integers round: allowed under `MXCSR_HOST_EXACT` only
            ConvertOp::IntToSingle => {
                self.push_mxcsr_is(MXCSR_HOST_EXACT_BITS);
                self.c.op(op::I32_OR);
            }
            ConvertOp::SingleToInt { truncate } | ConvertOp::DoubleToInt { truncate } => {
                self.push_mxcsr_is(if truncate {
                    MXCSR_PRECISION_MASK | MXCSR_PRECISION_FLAG
                } else {
                    MXCSR_HOST_EXACT_BITS
                });
                self.c.op(op::I32_AND);
            }
            ConvertOp::DoubleToSingle => {
                self.push_mxcsr_is(MXCSR_HOST_EXACT_BITS);
                self.c.op(op::I32_AND);
            }
            ConvertOp::IntToDouble | ConvertOp::SingleToDouble => {}
        }
        self.c.begin_if(BLOCK_VOID);
        for lane in 0..result_lanes {
            self.c.local_get(CPU).local_get(VECTOR_RESULTS + lane);
            self.commit_lane(insn, DWORD_ELEMENTS, insn.reg, lane);
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, result_lanes);
        }
        self.c.op(op::ELSE);
        self.helper_in_branch(index, rip);
        self.end();
        self.end_vector_access(opened, index, rip);
    }

    /// The instructions of `evex_form` and `vector::legacy_form` that need wasm SIMD: masked moves
    /// into a register, lane-wise logic, arithmetic, multiplies, packs and compares into a vector
    /// (`destination = first op rm`), shuffles, shifts by an immediate and absolute values
    /// (`lane_rearrange`), with or without a write mask, the byte compares and tests into an
    /// opmask register (ANDed with the write mask), broadcasts from a general register and
    /// vpmovmskb, from a register or a memory operand inside one page. Each 128-bit lane's byte
    /// comparison becomes 16 mask bits through i8x16.bitmask. A masked load reads the whole vector
    /// inside the page the TLB vouches for, which cannot fault, so the elements the mask drops are
    /// read and discarded; anything else (a page crossing, a TLB miss, a misaligned aligned move
    /// or legacy SSE operand, a failing gate) runs in the interpreter. Every source lane is read
    /// before its destination lane is written, so a destination that is also a source is fine.
    fn evex_vector(
        &mut self,
        insn: &Insn,
        form: EvexForm,
        broadcast: bool,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        let lanes = form.bytes / LANE_BYTES;
        let (access_bytes, aligned, write) = match form.kind {
            EvexKind::Move { load, aligned } => (form.bytes, aligned, !load),
            _ => (form.memory_bytes, form.aligned_memory(), false),
        };
        self.vector_locals = true;
        self.uses_vector_cache = true;
        let opened =
            self.begin_vector_access(insn, access_bytes, aligned, write, Some(form.gate), next);
        let memory = insn.md != MODRM_MOD_REGISTER;
        // `evex_broadcast_form` made `memory_bytes` the element
        self.load_broadcast(insn, broadcast, form.memory_bytes.trailing_zeros());
        match form.kind {
            EvexKind::Shuffle(_) | EvexKind::Shift { .. } | EvexKind::Absolute { .. } => {
                self.lane_rearrange(insn, &form, lanes, broadcast);
            }
            EvexKind::Move { load, .. } => {
                // A masked store to memory is not classified (see `evex_form`): with memory this
                // is a load, else a move between registers whose destination is `reg` for the
                // load opcodes and `rm` for the store ones.
                let (from, to) = if load {
                    (insn.rm, insn.reg)
                } else {
                    (insn.reg, insn.rm)
                };
                for lane in 0..lanes {
                    self.c.local_get(CPU);
                    if memory {
                        self.push_rm_lane(insn, lane);
                    } else {
                        self.push_register_lane(from, lane);
                    }
                    self.commit_lane(insn, form.element_log2, to, lane);
                }
                self.zero_vector_lanes(to, lanes);
            }
            EvexKind::Alu {
                op: operation,
                lane_log2,
            } => {
                // Every operation works within 128-bit lanes (the packs too), so lane `i` of the
                // destination reads only lane `i` of the sources and may be written before the
                // next is read.
                let destination = form.destination(insn);
                for lane in 0..lanes {
                    self.c.local_get(CPU);
                    self.push_register_lane(form.first(insn), lane);
                    self.c.local_set(VECTOR_FIRST);
                    self.push_second_lane(insn, broadcast, lane);
                    self.c.local_set(VECTOR_SECOND);
                    self.lane_alu(operation, lane_log2);
                    self.commit_lane(insn, form.element_log2, destination, lane);
                }
                if !form.keeps_upper_lanes() {
                    self.zero_vector_lanes(destination, lanes);
                }
            }
            EvexKind::BroadcastGeneral => {
                let (size, splat) = match form.element_log2 {
                    0 => (1, simd::I8X16_SPLAT),
                    1 => (2, simd::I16X8_SPLAT),
                    2 => (4, simd::I32X4_SPLAT),
                    _ => (8, simd::I64X2_SPLAT),
                };
                for lane in 0..lanes {
                    self.c.local_get(CPU);
                    self.read_reg(insn.rm & GENERAL_REGISTER_MASK, false, size);
                    if size != 8 {
                        self.c.op(op::I32_WRAP_I64);
                    }
                    self.c.simd(splat);
                    self.commit_lane(insn, form.element_log2, insn.reg, lane);
                }
                self.zero_vector_lanes(insn.reg, lanes);
            }
            EvexKind::MoveMaskBytes => {
                for lane in 0..lanes {
                    self.push_register_lane(insn.rm, lane);
                    self.c.simd(simd::I8X16_BITMASK).op(op::I64_EXTEND_I32_U);
                    if lane > 0 {
                        self.c
                            .i64_const(LANE_MASK_BITS * lane as i64)
                            .op(op::I64_SHL)
                            .op(op::I64_OR);
                    }
                }
                self.c.local_set(VALUE);
                self.write_reg(insn.reg, false, 8, VALUE);
            }
            EvexKind::MaskToGeneral { .. } | EvexKind::GeneralToMask { .. } => {
                unreachable!("kmov goes through `kmov`")
            }
            EvexKind::CompareEqualBytes
            | EvexKind::TestBytes
            | EvexKind::TestNotBytes
            | EvexKind::CompareBytes { .. } => {
                self.c.local_get(CPU);
                match form.kind {
                    EvexKind::CompareBytes {
                        predicate: VPCMP_FALSE,
                        ..
                    } => {
                        self.c.i64_const(0);
                    }
                    EvexKind::CompareBytes {
                        predicate: VPCMP_TRUE,
                        ..
                    } => {
                        self.c.i64_const(width_mask(form.bytes as u8 / 8));
                    }
                    _ => {
                        for lane in 0..lanes {
                            self.push_register_lane(insn.vex_v, lane);
                            self.push_rm_lane(insn, lane);
                            match form.kind {
                                EvexKind::CompareEqualBytes => {
                                    self.c.simd(simd::I8X16_EQ);
                                }
                                EvexKind::CompareBytes { signed, predicate } => {
                                    self.c.simd(match (predicate, signed) {
                                        (0, _) => simd::I8X16_EQ,
                                        (1, true) => simd::I8X16_LT_S,
                                        (1, false) => simd::I8X16_LT_U,
                                        (2, true) => simd::I8X16_LE_S,
                                        (2, false) => simd::I8X16_LE_U,
                                        (4, _) => simd::I8X16_NE,
                                        (5, true) => simd::I8X16_GE_S,
                                        (5, false) => simd::I8X16_GE_U,
                                        (_, true) => simd::I8X16_GT_S,
                                        (_, false) => simd::I8X16_GT_U,
                                    });
                                }
                                // (vvvv & rm) != 0, or == 0 for vptestnmb
                                _ => {
                                    self.c
                                        .simd(simd::V128_AND)
                                        .i32_const(0)
                                        .simd(simd::I8X16_SPLAT)
                                        .simd(if form.kind == EvexKind::TestBytes {
                                            simd::I8X16_NE
                                        } else {
                                            simd::I8X16_EQ
                                        });
                                }
                            }
                            self.c.simd(simd::I8X16_BITMASK).op(op::I64_EXTEND_I32_U);
                            if lane > 0 {
                                self.c
                                    .i64_const(LANE_MASK_BITS * lane as i64)
                                    .op(op::I64_SHL)
                                    .op(op::I64_OR);
                            }
                        }
                    }
                }
                if insn.evex_mask != 0 {
                    self.c
                        .local_get(CPU)
                        .mem(op::I64_LOAD, OPMASK + OPMASK_SIZE * insn.evex_mask as u32)
                        .op(op::I64_AND);
                }
                self.c.mem(
                    op::I64_STORE,
                    OPMASK + OPMASK_SIZE * (insn.reg & OPMASK_REGISTER_MASK) as u32,
                );
            }
        }
        self.end_vector_access(opened, index, rip);
    }

    /// A legacy `66 0f xx` integer instruction on a whole xmm register (`VectorAlu`):
    /// `xmm[reg] = xmm[reg] op src` from a register or a 16-byte aligned memory operand, or
    /// pmovmskb's byte signs into a general register. Only the low lane is written: legacy SSE
    /// leaves the upper parts of the ymm/zmm register alone.
    fn legacy_vector_alu(
        &mut self,
        insn: &Insn,
        form: VectorAlu,
        next: u64,
        index: usize,
        rip: u64,
    ) {
        let opened = self.begin_vector_access(insn, LANE_BYTES, true, false, None, next);
        if form.op == VectorOp::MoveMask {
            self.push_rm_lane(insn, 0);
            self.c
                .simd(simd::I8X16_BITMASK)
                .op(op::I64_EXTEND_I32_U)
                .local_set(VALUE);
            self.write_reg(insn.reg, false, 8, VALUE);
        } else {
            self.c.local_get(CPU);
            if form.op == VectorOp::AndNot {
                // !dst & src = v128.andnot(src, dst)
                self.push_rm_lane(insn, 0);
                self.push_register_lane(insn.reg, 0);
                self.c.simd(simd::V128_ANDNOT);
            } else {
                self.push_register_lane(insn.reg, 0);
                self.push_rm_lane(insn, 0);
                let opcode = single_lane_op(form.op, form.lane_log2)
                    .expect("`vector_alu`'s operations are single wasm instructions");
                self.c.simd(opcode);
            }
            self.store_lane(vector_lane_offset(insn.reg, 0) as u32);
        }
        self.uses_vector_cache = true;
        self.end_vector_access(opened, index, rip);
    }

    /// psrlq/psllq (i64x2 shifts) and psrldq/pslldq (a byte shuffle against zero) of xmm `rm`
    /// by an immediate. wasm takes shift counts modulo the lane width, so a count past the width
    /// (which clears the register) and a zero count are decided here.
    fn vector_shift(&mut self, insn: &Insn, shift: VectorShift, count: u8, index: usize, rip: u64) {
        const BYTES: u8 = LANE_BYTES as u8;
        let gated = self.vector_gate(None);
        if gated {
            self.c.begin_if(BLOCK_VOID);
        }
        let xmm = vector_lane_offset(insn.rm, 0) as u32;
        self.uses_vector_cache = true;
        if shift.clears(count) {
            self.forget_lane(xmm);
            for half in [0, HALF_LANE_BYTES] {
                self.c
                    .local_get(CPU)
                    .i64_const(0)
                    .mem(op::I64_STORE, xmm + half);
            }
        } else if count != 0 {
            self.c.local_get(CPU);
            self.push_register_lane(insn.rm, 0);
            match shift {
                VectorShift::RightQuadwords => {
                    self.c.i32_const(count as i32).simd(simd::I64X2_SHR_U);
                }
                VectorShift::LeftQuadwords => {
                    self.c.i32_const(count as i32).simd(simd::I64X2_SHL);
                }
                // byte i is byte i + count, from the zero operand past 15
                VectorShift::RightBytes => {
                    self.c
                        .v128_const(0)
                        .shuffle(core::array::from_fn(|i| i as u8 + count));
                }
                // byte i is byte i - count, from the zero operand (byte 16) below count
                VectorShift::LeftBytes => {
                    self.c.v128_const(0).shuffle(core::array::from_fn(|i| {
                        let i = i as u8;
                        if i < count { BYTES } else { i - count }
                    }));
                }
            }
            self.store_lane(xmm);
        }
        if gated {
            self.c.op(op::ELSE);
            self.helper_in_branch(index, rip);
            self.end();
        }
    }

    /// movq xmm/m64, xmm (`is_movq_store`): the low quadword of xmm `reg` to memory inside one
    /// page (no alignment rule; otherwise the interpreter), or to xmm `rm` with its high quadword
    /// cleared.
    fn movq_store(&mut self, insn: &Insn, next: u64, index: usize, rip: u64) {
        const QUADWORD_BYTES: u32 = 8;
        let source = vector_lane_offset(insn.reg, 0) as u32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let opened = self.begin_vector_access(insn, QUADWORD_BYTES, false, true, None, next);
        self.uses_vector_cache = true;
        if memory {
            self.c.local_get(SLOT);
            self.push_register_part(insn.reg, 0, QUADWORD_BYTES as u8);
            self.c.mem(op::I64_STORE, 0);
        } else if self.addrs.simd {
            self.c.local_get(CPU);
            self.push_register_part(insn.reg, 0, QUADWORD_BYTES as u8);
            self.low_quadword_lane();
            self.store_lane(vector_lane_offset(insn.rm, 0) as u32);
        } else {
            let destination = vector_lane_offset(insn.rm, 0) as u32;
            self.forget_lane(destination);
            self.c
                .local_get(CPU)
                .local_get(CPU)
                .mem(op::I64_LOAD, source)
                .mem(op::I64_STORE, destination)
                .local_get(CPU)
                .i64_const(0)
                .mem(op::I64_STORE, destination + HALF_LANE_BYTES);
        }
        self.end_vector_access(opened, index, rip);
    }

    /// `66 [REX.W] 0f 6e` movd/movq xmm, r/m32/64 (the value zero-extended into all 128 bits of
    /// the xmm part; the ymm/zmm upper part stays, as for every legacy SSE write) and `0f 7e`
    /// movd/movq r/m32/64, xmm (the low 32 or 64 bits).
    fn movd(&mut self, insn: &Insn, to_vector: bool, next: u64, index: usize, rip: u64) {
        let size = if insn.opsize == 8 { 8 } else { 4 };
        let xmm = vector_lane_offset(insn.reg, 0) as u32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let opened = self.begin_vector_access(insn, size as u32, false, !to_vector, None, next);
        self.uses_vector_cache = true;
        if to_vector {
            self.c.local_get(CPU);
            if memory {
                self.c.local_get(SLOT).mem(load_opcode(size, false), 0);
            } else {
                self.read_reg(insn.rm, false, size);
            }
            if self.addrs.simd {
                self.low_quadword_lane();
                self.store_lane(xmm);
            } else {
                self.forget_lane(xmm);
                self.c.mem(op::I64_STORE, xmm);
                self.c
                    .local_get(CPU)
                    .i64_const(0)
                    .mem(op::I64_STORE, xmm + HALF_LANE_BYTES);
            }
        } else {
            self.push_register_part(insn.reg, 0, size);
            self.c.local_set(VALUE);
            if memory {
                self.c
                    .local_get(SLOT)
                    .local_get(VALUE)
                    .mem(memory_store_opcode(size), 0);
            } else {
                self.write_reg(insn.rm, false, 8, VALUE);
            }
        }
        self.end_vector_access(opened, index, rip);
    }

    /// Makes `insn`'s memory operand the one that `mem_load`, `mem_store` and `host_operand`
    /// access, which may use a translation for it. `ADDR` is not set.
    fn operand(&mut self, insn: &Insn, next: u64) {
        let address = GuestAddress::of_operand(insn, next);
        if address.is_none() {
            self.ea(insn, next);
        }
        self.operand = address;
    }

    /// Pushes the 64-bit sum `address` stands for.
    fn push_address(&mut self, address: GuestAddress) {
        let outer = self.c.enter_role(Role::Address);
        let displacement = address.displacement;
        let AddressKey::Registers { base, index } = address.key else {
            self.rip_to(displacement as u64);
            self.c.leave_role(outer);
            return;
        };
        if let Some(base) = base {
            self.read_reg(base, false, 8);
        }
        if let Some((index, scale)) = index {
            self.read_reg(index, false, 8);
            if scale != 0 {
                self.c.i64_const(scale as i64).op(op::I64_SHL);
            }
            if base.is_some() {
                self.c.op(op::I64_ADD);
            }
        }
        if base.is_none() && index.is_none() {
            self.c.i64_const(displacement);
        } else if displacement != 0 {
            self.c.i64_const(displacement).op(op::I64_ADD);
        }
        self.c.leave_role(outer);
    }

    /// Guest linear address of `insn`'s memory operand into `ADDR`.
    fn ea(&mut self, insn: &Insn, next: u64) {
        let outer = self.c.enter_role(Role::Address);
        self.operand = None;
        let disp = insn.disp as i32 as i64;
        if insn.rip_rel {
            self.rip_to(next.wrapping_add(insn.disp as u64));
        } else if insn.index != NO_REG {
            if insn.base != NO_REG {
                self.read_reg(insn.base, false, 8);
            } else {
                self.c.i64_const(0);
            }
            self.read_reg(insn.index, false, 8);
            self.c
                .i64_const(insn.scale as i64)
                .op(op::I64_SHL)
                .op(op::I64_ADD);
            if disp != 0 {
                self.c.i64_const(disp).op(op::I64_ADD);
            }
        } else if insn.base != NO_REG {
            self.read_reg(insn.base, false, 8);
            if disp != 0 {
                self.c.i64_const(disp).op(op::I64_ADD);
            }
        } else {
            self.c.i64_const(insn.disp);
        }
        if insn.mode != CodeMode::Long64 {
            // A 32-bit effective address wraps at 4 GiB, and in flat code it is the linear
            // address of everything but an FS or GS operand. lea never goes through a segment.
            self.c.i64_const(LOW_DWORD).op(op::I64_AND).local_set(ADDR);
            if insn.op != LEA {
                self.legacy_segment(insn);
            }
            self.c.leave_role(outer);
            return;
        }
        // In 64-bit mode only the FS and GS bases apply; other overrides are ignored.
        if has_segment_base(insn) {
            self.c
                .local_get(CPU)
                .mem(op::I64_LOAD, SEG_BASE + SEG_SIZE * insn.seg as u32)
                .op(op::I64_ADD);
        }
        self.c.local_set(ADDR);
        self.c.leave_role(outer);
    }

    /// Turns the 32-bit offset in `ADDR` into the linear address of an FS or GS operand in
    /// `Flat32` code (nothing for the flat segments), as `emit::Gen::legacy_segment` does: the
    /// segment cache is read at run time, and a present, writable, expand-up data segment whose
    /// limit covers `LEGACY_MAX_OPERAND` bytes at the offset gets its base added. Anything else
    /// runs the whole instruction in the interpreter and branches out of the `block`
    /// `compile` opened around it (`segment_exit`), so it must come before anything of the
    /// instruction is committed.
    fn legacy_segment(&mut self, insn: &Insn) {
        if !has_segment_base(insn) {
            return;
        }
        let exit = self
            .segment_exit
            .expect("an FS or GS operand outside its instruction's block");
        assert!(!self.segment_checked, "two segment operands");
        self.segment_checked = true;
        let (index, rip) = self.current;
        let segment = SEG_SIZE * insn.seg as u32;
        // the type field is not a writable, expand-up data segment's
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD, SEG_FLAGS + segment)
            .i32_const(SEG_TYPE_FIRST_BIT as i32)
            .op(op::I32_SHR_U)
            .i32_const((1 << SEG_TYPE_BITS) - 1)
            .op(op::I32_AND)
            .i32_const(SEG_TYPE_FAST_DATA as i32)
            .op(op::I32_NE);
        // or the segment is not present
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD, SEG_FLAGS + segment)
            .i32_const(SEG_PRESENT as i32)
            .op(op::I32_AND)
            .op(op::I32_EQZ)
            .op(op::I32_OR);
        // or the operand's last byte lies past the limit: limit - offset < MAX - 1, in 64 bits
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD32_U, SEG_LIMIT + segment)
            .local_get(ADDR)
            .op(op::I64_SUB)
            .i64_const(LEGACY_MAX_OPERAND as i64 - 1)
            .op(op::I64_LT_S)
            .op(op::I32_OR);
        self.c.begin_if(BLOCK_VOID);
        self.helper_in_branch(index, rip);
        let label = self.c.depth() - exit;
        self.c.br(label);
        self.end();
        self.c
            .local_get(ADDR)
            .local_get(CPU)
            .mem(op::I64_LOAD, SEG_BASE + segment)
            .op(op::I64_ADD)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .local_set(ADDR);
    }

    /// One iteration of a string instruction without a rep prefix, in `Flat32` code with 32-bit
    /// addressing or in 64-bit code (`helpers::inline_long_string`: RSI and RDI as they are, no
    /// segment, no wrap), as `emit::Gen::legacy_string` does. In 32-bit code: the source DS:ESI (FS and GS through
    /// `legacy_segment`), the destination ES:EDI, both accessed before ESI and EDI move by the
    /// element size, backwards under EFLAGS.DF (read at run time), wrapping at 4 GiB. cmps and
    /// scas record `Sub` flags of the source (or accumulator) minus the destination. Returns
    /// whether it stored.
    fn legacy_string(&mut self, insn: &Insn, index: u32, rip: u64) -> bool {
        let op = insn.op;
        let size = if op & 1 == 0 { 1 } else { insn.opsize };
        let (moves, compares, stores, loads) = (0xa4..=0xa5, 0xa6..=0xa7, 0xaa..=0xab, 0xac..=0xad);
        let reads_source = moves.contains(&op) || compares.contains(&op) || loads.contains(&op);
        let uses_destination = !loads.contains(&op);
        let wide = insn.mode == CodeMode::Long64;
        let address_size = if wide { 8 } else { 4 };
        // A destination running over 4 GiB is #GP before the source is read: see
        // `emit::Gen::legacy_string`.
        if !wide && size > 1 && reads_source && uses_destination {
            self.read_reg(GUEST_RDI, false, address_size);
            self.c
                .i64_const(LOW_DWORD - (size as i64 - 1))
                .op(op::I64_GT_U)
                .begin_if(BLOCK_VOID);
            self.leave_through_interpreter(index, rip);
            self.end();
        }
        if reads_source {
            self.read_reg(GUEST_RSI, false, address_size);
            self.c.local_set(ADDR);
            if !wide {
                self.legacy_segment(insn);
            }
            self.mem_load(size, false, index, rip, false);
            self.c.local_set(VALUE);
        }
        let mut stored = false;
        if moves.contains(&op) || stores.contains(&op) {
            if stores.contains(&op) {
                self.read_reg(GUEST_RAX, false, size);
                self.c.local_set(VALUE);
            }
            self.read_reg(GUEST_RDI, false, address_size);
            self.c.local_set(ADDR);
            self.mem_store(size, VALUE, index, rip, false, None);
            stored = true;
        } else if loads.contains(&op) {
            self.write_reg(GUEST_RAX, false, size, VALUE);
        } else {
            // cmps: [esi] - [edi]; scas: accumulator - [edi]
            if !compares.contains(&op) {
                self.read_reg(GUEST_RAX, false, size);
                self.c.local_set(VALUE);
            }
            self.read_reg(GUEST_RDI, false, address_size);
            self.c.local_set(ADDR);
            self.mem_load(size, false, index, rip, false);
            self.c.local_set(RHS);
            self.c
                .local_get(VALUE)
                .local_get(RHS)
                .op(op::I64_SUB)
                .i64_const(width_mask(size))
                .op(op::I64_AND)
                .local_set(RES);
            self.store_lazy(LazyFlagsOp::Sub, size, RHS);
            self.flags = None;
        }
        // step = size - 2 * size * DF
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .i64_const(DF.trailing_zeros() as i64)
            .op(op::I64_SHR_U)
            .i64_const(1)
            .op(op::I64_AND)
            .i64_const(size.trailing_zeros() as i64 + 1)
            .op(op::I64_SHL)
            .local_set(SCRATCH);
        for (register, used) in [(GUEST_RSI, reads_source), (GUEST_RDI, uses_destination)] {
            if used {
                self.read_reg(register, false, 8);
                self.c
                    .i64_const(size as i64)
                    .op(op::I64_ADD)
                    .local_get(SCRATCH)
                    .op(op::I64_SUB);
                if !wide {
                    self.c.i64_const(LOW_DWORD).op(op::I64_AND);
                }
                self.c.local_set(SCRATCH_B);
                self.write_reg(register, false, 8, SCRATCH_B);
            }
        }
        stored
    }

    /// Opens a guest access, whose value has type `result`: its fast side, which a check that
    /// fails (`require`, `probe`) leaves for the slow one. `slow_side` ends the fast side and
    /// begins the other, and `end` closes both.
    fn begin_access(&mut self, result: u8) {
        self.c.begin_block_of(result).begin_block();
    }

    /// Goes to the slow side of the access just begun unless the i32 on the stack is set.
    fn require(&mut self) {
        self.c.op(op::I32_EQZ).hint(false).br_if(0);
    }

    fn slow_side(&mut self) {
        self.c.br(1).op(op::END);
    }

    /// Leaves in `SLOT` a host address that is the operand's minus the offset returned, or goes to
    /// the slow side of the access just begun with the operand's guest address in `ADDR`. Through a
    /// translation the block holds, or with a probe that makes one when later accesses can use it
    /// (`probe_groups::plan`), or with its own.
    fn reach(&mut self, bytes: u32, stores: bool) -> u32 {
        // What the instruction has written so far, not how: an address through it is a new one.
        self.sync_translations(None);
        let Some(address) = self.operand else {
            self.probe(bytes, stores);
            self.host_address();
            self.c.local_set(SLOT);
            return 0;
        };
        let held = self
            .translations
            .iter()
            .position(|held| held.is_some_and(|held| held.covers(address, bytes, stores)));
        let made = match held {
            Some(_) => None,
            // Not in an arm of the instruction: the code after it would use what only that arm set.
            None if self.c.depth() == self.instruction_depth + ACCESS_BLOCKS => {
                self.translation_slot(address, bytes, stores)
            }
            None => None,
        };
        let slot = match (held, made) {
            (Some(slot), _) => slot,
            (None, Some((slot, translation))) => {
                self.translations[slot] = Some(translation);
                self.translations_used |= 1 << slot;
                slot
            }
            (None, None) => {
                self.push_address(address);
                self.c.local_set(ADDR);
                self.probe(bytes, stores);
                self.host_address();
                self.c.local_set(SLOT);
                return 0;
            }
        };
        let translation = self.translations[slot]
            .as_mut()
            .expect("just found or made");
        translation.expected_uses = translation
            .expected_uses
            .saturating_sub(probe_groups::CERTAIN);
        let Translation {
            key,
            low,
            high,
            writable,
            ..
        } = *translation;
        let host = TRANSLATION_HOSTS + slot as u32;
        let offset = (address.displacement - low) as u32;
        let outer = self.c.enter_role(Role::Probe);
        self.c.begin_block();
        if made.is_some() {
            let range = (high - low + 1) as u32;
            self.push_address(GuestAddress {
                key,
                displacement: low,
            });
            self.c.local_set(ADDR);
            self.c.begin_block().begin_block();
            self.tlb_probe(range, writable);
            self.c.hint(true).br_if(0);
            let arm = self.c.count_arm("displaced entry");
            self.find_tlb_entry(range, writable);
            self.c.op(op::I32_EQZ).br_if(1);
            self.c.resume_count(arm);
            self.end();
            self.host_address();
            self.c.local_tee(SLOT).local_set(host).br(1);
            self.end();
            self.c.i32_const(0).local_set(host);
        } else {
            self.c.local_get(host).local_tee(SLOT).hint(true).br_if(0);
        }
        // No translation for the whole range: this access looks for its own.
        let arm = self.c.count_arm("no translation held");
        self.push_address(address);
        self.c.local_set(ADDR);
        self.find_tlb_entry(bytes, stores);
        self.c.op(op::I32_EQZ).br_if(1);
        // RAM is never in the first bytes of the wasm memory, so this does not wrap.
        self.host_address();
        self.c
            .i32_const(offset as i32)
            .op(op::I32_SUB)
            .local_set(SLOT);
        self.c.resume_count(arm);
        self.end();
        self.c.leave_role(outer);
        offset
    }

    /// The translation the access should make for others to use, and in which slot.
    fn translation_slot(
        &self,
        address: GuestAddress,
        bytes: u32,
        stores: bool,
    ) -> Option<(usize, Translation)> {
        let index = self.current.0;
        let mut group = probe_groups::plan(
            self.insns,
            &self.rips,
            &self.plan,
            index,
            address,
            bytes as u8,
            stores,
        );
        // Pushes and pops are no operands to `plan`. A run of them moves rsp by constants, which
        // the translation follows.
        if let Some(run) = stack_run::stack_run(self.insns, &self.plan, index)
            && run.accesses > 1
            && self.is_stack_slot(address)
        {
            let low = group.low.min(run.low);
            let high = group.high.max(run.low + run.span - 1);
            if high - low < probe_groups::GROUP_BYTES {
                (group.low, group.high) = (low, high);
                group.stores |= run.stores;
                group.reuse += (run.accesses as u32 - 1) * probe_groups::CERTAIN;
            }
        }
        if !group.is_worthwhile() {
            return None;
        }
        // The one with the least left to do; a worse trade is not made.
        let uses = |slot: usize| self.translations[slot].map_or(0, |held| held.expected_uses);
        let slot = (0..TRANSLATION_SLOTS)
            .min_by_key(|&slot| (uses(slot), self.translations[slot].is_some()))?;
        if uses(slot) >= group.reuse {
            return None;
        }
        let translation = Translation {
            key: address.key,
            low: group.low,
            high: group.high,
            writable: group.stores,
            // The access that makes it takes one off again.
            expected_uses: group.reuse + probe_groups::CERTAIN,
        };
        translation
            .covers(address, bytes, stores)
            .then_some((slot, translation))
    }

    /// Whether the current instruction is a push or a pop, and `address` the slot it accesses.
    fn is_stack_slot(&self, address: GuestAddress) -> bool {
        matches!(
            stack_run::stack_step(&self.insns[self.current.0]),
            Some(StackStep::PushRegister(_) | StackStep::PushImmediate(_) | StackStep::Pop(_))
        ) && address.key.reads(GUEST_RSP)
    }

    /// Forgets the translations through a register written since the last time. After the whole
    /// of `instruction`, one it only moved by a constant takes its translations along.
    fn sync_translations(&mut self, instruction: Option<usize>) {
        let written = core::mem::take(&mut self.written);
        let step = instruction.and_then(|index| probe_groups::constant_step(&self.insns[index]));
        for held in &mut self.translations {
            let Some(translation) = held else {
                continue;
            };
            let mut moved = Some(0i64);
            for register in 0..u16::BITS as u8 {
                if written >> register & 1 == 0 || !translation.key.reads(register) {
                    continue;
                }
                moved = match (moved, step) {
                    (Some(moved), Some((stepped, step))) if stepped == register => {
                        Some(moved.wrapping_add(translation.key.shift(register, step)))
                    }
                    _ => None,
                };
            }
            let shifted = moved.and_then(|moved| {
                Some(Translation {
                    low: translation.low.checked_sub(moved)?,
                    high: translation.high.checked_sub(moved)?,
                    ..*translation
                })
            });
            *held = shifted;
        }
    }

    /// After a call on a slow path that comes back into the block: see `Translation`.
    fn zero_translations(&mut self) {
        for slot in 0..TRANSLATION_SLOTS as u32 {
            if self.translations_used >> slot & 1 != 0 {
                self.c.i32_const(0).local_set(TRANSLATION_HOSTS + slot);
            }
        }
    }

    /// Selects in `SLOT` the TLB entry that lets an access of `bytes` at `ADDR` through, the
    /// displaced one too, or goes to the slow side of the access just begun.
    fn probe(&mut self, bytes: u32, stores: bool) {
        let outer = self.c.enter_role(Role::Probe);
        self.c.begin_block();
        self.tlb_probe(bytes, stores);
        self.c.hint(true).br_if(0);
        let arm = self.c.count_arm("displaced entry");
        self.find_tlb_entry(bytes, stores);
        self.c.op(op::I32_EQZ).br_if(1);
        self.c.resume_count(arm);
        self.end();
        self.c.leave_role(outer);
    }

    /// `probe` as an i32 condition.
    fn probe_condition(&mut self, bytes: u32, stores: bool) {
        let outer = self.c.enter_role(Role::Probe);
        self.tlb_probe(bytes, stores);
        self.c.hint(true).begin_if(BLOCK_I32).i32_const(1);
        self.c.op(op::ELSE);
        let arm = self.c.count_arm("displaced entry");
        self.find_tlb_entry(bytes, stores);
        self.c.i32_const(0).op(op::I32_NE);
        self.c.resume_count(arm);
        self.end();
        self.c.leave_role(outer);
    }

    /// `SLOT`, left on the stack too, from `helper_tlb_entry`: 0 when no entry will do.
    fn find_tlb_entry(&mut self, bytes: u32, stores: bool) {
        let access = (bytes - 1) | if stores { TLB_ENTRY_STORES } else { 0 };
        self.c
            .local_get(CPU)
            .i32_const(access as i32)
            .local_get(ADDR)
            .call_import(import::TLB_ENTRY, &self.addrs.calls)
            .op(op::I32_WRAP_I64)
            .local_tee(SLOT);
    }

    /// Leaves 1 on the stack if the data entry for `ADDR` lets an access of `bytes` through (and
    /// selects that entry in `SLOT`). Mirrors the fast path of `Cpu::mem_read`/`mem_write`: the
    /// entry is picked by the first byte's page and compared with the last byte's, so an access
    /// that crosses a page never matches (the next page maps to a different slot) and takes the
    /// slow path, which splits it. A load hits when the tag names that page, a store when it is
    /// the bare page (`TlbEntry`); an empty tag differs from every address of its slot and the
    /// next (`TlbEntry::empty`).
    fn tlb_probe(&mut self, bytes: u32, stores: bool) {
        let outer = self.c.enter_role(Role::Probe);
        self.tlb_probe_tagged(bytes, stores, 0);
        self.c.leave_role(outer);
    }

    /// `tlb_probe` for a store whose tag is the page plus `tag_bits` (`TLB_TAG_SHADOW_STACK`).
    fn tlb_probe_tagged(&mut self, bytes: u32, stores: bool, tag_bits: u64) {
        self.c
            .local_get(ADDR)
            .i64_const(PAGE_SHIFT)
            .op(op::I64_SHR_U)
            .i64_const(TLB_ENTRIES_PER_MODE as i64 - 1)
            .op(op::I64_AND)
            .op(op::I32_WRAP_I64)
            .i32_const(TLB_ENTRY_SHIFT)
            .op(op::I32_SHL)
            .local_get(TLB_BASE)
            .op(op::I32_ADD)
            .local_tee(SLOT)
            .mem(op::I64_LOAD, TLB_TAG)
            .local_get(ADDR);
        if bytes > 1 {
            self.c.i64_const(bytes as i64 - 1).op(op::I64_ADD);
        }
        if !stores {
            // Any rights bits let a read through: equal above the page offset is a hit.
            self.c
                .op(op::I64_XOR)
                .i64_const(PAGE_SHIFT)
                .op(op::I64_SHR_U)
                .op(op::I64_EQZ);
            return;
        }
        self.c.i64_const(PAGE_MASK_NEG).op(op::I64_AND);
        if tag_bits != 0 {
            self.c.i64_const(tag_bits as i64).op(op::I64_OR);
        }
        self.c.op(op::I64_EQ);
    }

    /// The host address of `ADDR` through the entry `tlb_probe` selected: `la + addend`, wrapped to
    /// the 32 bits of a wasm address.
    fn host_address(&mut self) {
        let outer = self.c.enter_role(Role::Probe);
        self.c
            .local_get(ADDR)
            .local_get(SLOT)
            .mem(op::I64_LOAD, TLB_ADDEND)
            .op(op::I64_ADD)
            .op(op::I32_WRAP_I64);
        self.c.leave_role(outer);
    }

    /// What the slow-path helpers need that they do not set themselves: the faulting instruction's
    /// `rip`, and where in the block the access is, for the device clock
    /// (`Cpu::slow_access_insn`, index + 1; the helper clears it).
    fn prepare_slow_access(&mut self, insn_index: u32, rip: u64) {
        self.store_rip(rip);
        self.store_cpu_u64(SLOW_ACCESS_INSN, insn_index as u64 + 1);
    }

    /// Leaves the operand's `size`-byte value on the stack as an i64 (zero- or
    /// sign-extended). A TLB miss runs the helper inline; a fault leaves the block.
    fn mem_load(&mut self, size: u8, signed: bool, insn_index: u32, rip: u64, stack: bool) {
        self.begin_access(BLOCK_I64);
        let offset = self.reach(size as u32, false);
        self.c
            .local_get(SLOT)
            .mem(load_opcode(size, signed), offset);
        self.slow_side();
        let arm = self.c.count_arm("slow path");
        // The helper may fault, and the exception frame takes the flags from the record.
        self.materialize_flags();
        self.prepare_slow_access(insn_index, rip);
        self.c
            .local_get(CPU)
            .local_get(ADDR)
            .i64_const(size as i64)
            .i32_const(self.addrs.out as i32)
            .call_import(
                if stack {
                    import::LOAD_STACK
                } else {
                    import::LOAD
                },
                &self.addrs.calls,
            );
        self.check_status(insn_index, false);
        self.zero_translations();
        self.c.i32_const(self.addrs.out as i32).mem(op::I64_LOAD, 0);
        if signed && let Some(extend) = sign_extend_opcode(size) {
            self.c.op(extend);
        }
        self.c.resume_count(arm);
        self.end();
    }

    /// Stores the low `size` bytes of local `value` in the operand. The write tag is
    /// invalidated for pages holding translated code, so stores to code always miss and reach
    /// `Cpu::code_written`.
    ///
    /// Such a store asks for the block to end (`block_exit_requested`), so that the rest of it does
    /// not run from stale code, and nothing but a slow path can: `completion` is what is left of
    /// the instruction, with the `rip` after it, for the way out from there. Without one the
    /// caller follows with `smc_check` or an exit of the block, which checks it.
    fn mem_store(
        &mut self,
        size: u8,
        value: u32,
        insn_index: u32,
        rip: u64,
        stack: bool,
        completion: Option<Completion<'a, '_>>,
    ) {
        self.begin_access(BLOCK_VOID);
        let offset = self.reach(size as u32, true);
        self.c
            .local_get(SLOT)
            .local_get(value)
            .mem(memory_store_opcode(size), offset);
        self.slow_side();
        let arm = self.c.count_arm("slow path");
        self.materialize_flags();
        self.prepare_slow_access(insn_index, rip);
        self.c
            .local_get(CPU)
            .local_get(ADDR)
            .i64_const(size as i64)
            .local_get(value)
            .call_import(
                if stack {
                    import::STORE_STACK
                } else {
                    import::STORE
                },
                &self.addrs.calls,
            );
        self.check_status(insn_index, false);
        self.zero_translations();
        if let Some(Completion { next, finish }) = completion {
            // The flags from before the instruction are in `Cpu` already.
            self.exit_if_requested(insn_index, next, finish);
        }
        self.c.resume_count(arm);
        self.end();
    }

    /// `mem_store` as the last thing an instruction does.
    fn final_store(&mut self, size: u8, value: u32, next: u64, insn_index: u32, rip: u64) {
        let completion = Completion {
            next,
            finish: &|_| {},
        };
        self.mem_store(size, value, insn_index, rip, false, Some(completion));
    }

    /// After a store: if it invalidated translated code (`Cpu::code_written` sets
    /// `block_exit_requested`), leave the block so the rest of it does not run from stale code.
    fn smc_check(&mut self, insn_index: u32, next: u64) {
        self.exit_if_requested(insn_index, next, &Self::materialize_flags);
    }

    fn exit_if_requested(&mut self, insn_index: u32, next: u64, finish: &dyn Fn(&mut Self)) {
        let outer = self.c.enter_role(Role::CodeCheck);
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, BLOCK_EXIT_REQUESTED)
            .hint(false)
            .begin_if(BLOCK_VOID);
        let arm = self.c.count_arm("code-check exit");
        finish(self);
        self.store_rip(next);
        self.exit_ok(insn_index + 1);
        self.c.resume_count(arm);
        self.end();
        self.c.leave_role(outer);
    }

    /// Pushes the low `size` bytes of guest register `reg` (or its bits 15:8), zero-extended.
    fn read_reg(&mut self, reg: u8, high: bool, size: u8) {
        let outer = self.c.enter_role(Role::Registers);
        self.c
            .local_get(CPU)
            .mem(load_opcode(size, false), register_offset(reg, high));
        self.c.leave_role(outer);
    }

    /// Writes the low `size` bytes of local `value` to guest register `reg`.
    fn write_reg(&mut self, reg: u8, high: bool, size: u8, value: u32) {
        let outer = self.c.enter_role(Role::Registers);
        self.written |= 1 << reg;
        self.c
            .local_get(CPU)
            .local_get(value)
            .mem(register_store_opcode(size), register_offset(reg, high));
        self.c.leave_role(outer);
    }

    fn named_register(insn: &Insn, reg: u8, size: u8) -> (u8, bool) {
        lower::named_register(insn, reg, size)
    }

    fn rm_dst(insn: &Insn, size: u8) -> Dst {
        lower::rm_dst(insn, size)
    }

    fn rm_src(insn: &Insn, size: u8) -> Src {
        lower::rm_src(insn, size)
    }

    /// An immediate as the operand of an operation of `size` bytes: truncated to the width.
    fn imm_for(size: u8, imm: i64) -> u64 {
        lower::imm_for(size, imm)
    }

    /// Truncates the i64 on the stack to `size` bytes.
    fn mask_to(&mut self, size: u8) {
        if size < 8 {
            self.c.i64_const(width_mask(size)).op(op::I64_AND);
        }
    }

    /// Loads the `size`-byte operand `dst` names into local `into`, zero-extended.
    #[allow(clippy::too_many_arguments)]
    fn load_dst(
        &mut self,
        insn: &Insn,
        dst: Dst,
        into: u32,
        size: u8,
        next: u64,
        index: u32,
        rip: u64,
    ) {
        match dst {
            Dst::Reg(reg, high) => self.read_reg(reg, high, size),
            Dst::Mem => {
                self.operand(insn, next);
                self.mem_load(size, false, index, rip, false);
            }
        }
        self.c.local_set(into);
    }

    /// Writes local `value` to the operand `dst` names. The address is the one `load_dst` computed
    /// (`ADDR` survives everything in between), and the store may fault, which is why flags are
    /// recorded only after it, by the caller and in `completion`. Instructions that leave the
    /// flags alone must not use `LHS`, `RHS` or `RES` for their value (`Fused`).
    fn store_dst(
        &mut self,
        dst: Dst,
        size: u8,
        value: u32,
        index: u32,
        rip: u64,
        completion: Completion<'a, '_>,
    ) {
        match dst {
            Dst::Reg(reg, high) => self.write_reg(reg, high, size, value),
            Dst::Mem => self.mem_store(size, value, index, rip, false, Some(completion)),
        }
    }

    /// Records the flags of the instruction just emitted: result in `RES`, second operand in local
    /// `src`. `lazy_op` and `lazy_size` are adjacent bytes, written with one 16-bit store. For
    /// logic ops the interpreter stores 0 in `lazy_src` while this stores the operand; that is
    /// equivalent because `flags::compute` derives a Logic result from the result alone.
    fn store_lazy(&mut self, lazy: LazyFlagsOp, size: u8, src: u32) {
        let outer = self.c.enter_role(Role::FlagRecord);
        self.c
            .local_get(CPU)
            .i32_const((lazy as u32 | (size as u32) << LAZY_SIZE_SHIFT) as i32)
            .mem(op::I32_STORE16, LAZY_OP);
        self.c
            .local_get(CPU)
            .local_get(RES)
            .mem(op::I64_STORE, LAZY_DST);
        self.c
            .local_get(CPU)
            .local_get(src)
            .mem(op::I64_STORE, LAZY_SRC);
        self.c.leave_role(outer);
    }

    /// Defers the record of an instruction whose flags `Fused` can also serve (`pending_record`).
    /// Its record replaces the pending one whole (an inc or dec carries CF in `CARRY`), so that
    /// one is dropped unstored.
    fn record_flags(
        &mut self,
        lazy: LazyFlagsOp,
        fused: FusedOp,
        size: u8,
        carry_known: bool,
        src: u32,
    ) {
        if self.pending_record.replace((lazy, size, src)).is_some() {
            self.flag_records_skipped += 1;
        }
        self.flags = Some(Fused {
            op: fused,
            size,
            carry_known,
        });
    }

    /// Stores the pending record, here where every path from now on has it in `Cpu`: before a
    /// helper call or an instruction lowered without deferring its flags.
    fn flush_flags(&mut self) {
        if let Some((lazy, size, src)) = self.pending_record.take() {
            self.store_lazy(lazy, size, src);
        }
    }

    /// Stores the pending record on a path that leaves the block or calls out (inside a branch,
    /// like a slow-path access or a side exit), leaving it pending for the path that does not.
    fn materialize_flags(&mut self) {
        if let Some((lazy, size, src)) = self.pending_record {
            self.store_lazy(lazy, size, src);
        }
    }

    /// The pieces of a condition from the fused locals, each leaving an i32 0/1.
    fn zero_flag(&mut self) {
        self.c.local_get(RES).op(op::I64_EQZ);
    }

    fn sign_flag(&mut self, size: u8) {
        self.c
            .local_get(RES)
            .i64_const(sign_bit(size))
            .op(op::I64_AND)
            .op(op::I64_EQZ)
            .op(op::I32_EQZ);
    }

    fn carry_flag(&mut self, fused: Fused) {
        match fused.op {
            FusedOp::Sub => {
                self.c.local_get(LHS).local_get(RHS).op(op::I64_LT_U);
            }
            FusedOp::Add => {
                self.c.local_get(RES).local_get(LHS).op(op::I64_LT_U);
            }
            FusedOp::Logic => {
                self.c.i32_const(0);
            }
        }
    }

    fn overflow_flag(&mut self, fused: Fused) {
        match fused.op {
            FusedOp::Sub => {
                // ((a ^ b) & (a ^ res)) sign
                self.c
                    .local_get(LHS)
                    .local_get(RHS)
                    .op(op::I64_XOR)
                    .local_get(LHS)
                    .local_get(RES)
                    .op(op::I64_XOR)
                    .op(op::I64_AND);
            }
            FusedOp::Add => {
                // ((a ^ res) & (b ^ res)) sign
                self.c
                    .local_get(LHS)
                    .local_get(RES)
                    .op(op::I64_XOR)
                    .local_get(RHS)
                    .local_get(RES)
                    .op(op::I64_XOR)
                    .op(op::I64_AND);
            }
            FusedOp::Logic => {
                self.c.i32_const(0);
                return;
            }
        }
        self.c
            .i64_const(sign_bit(fused.size))
            .op(op::I64_AND)
            .op(op::I64_EQZ)
            .op(op::I32_EQZ);
    }

    fn parity_flag(&mut self) {
        self.c
            .local_get(RES)
            .i64_const(PARITY_BYTE_MASK)
            .op(op::I64_AND)
            .op(op::I64_POPCNT)
            .i64_const(1)
            .op(op::I64_AND)
            .op(op::I64_EQZ);
    }

    /// `sf != of`, the condition of `l`.
    fn sign_differs_from_overflow(&mut self, fused: Fused) {
        match fused.op {
            // after a subtraction, a signed compare of the operands is exactly that (the operands
            // of a narrow one are zero-extended, so they are first moved to the top of the word)
            FusedOp::Sub => {
                if fused.size == 8 {
                    self.c.local_get(LHS).local_get(RHS).op(op::I64_LT_S);
                } else {
                    let align = 64 - 8 * fused.size as i64;
                    self.c
                        .local_get(LHS)
                        .i64_const(align)
                        .op(op::I64_SHL)
                        .local_get(RHS)
                        .i64_const(align)
                        .op(op::I64_SHL)
                        .op(op::I64_LT_S);
                }
            }
            FusedOp::Add | FusedOp::Logic => {
                self.sign_flag(fused.size);
                self.overflow_flag(fused);
                self.c.op(op::I32_XOR);
            }
        }
    }

    /// Whether `condition` can compute guest condition code `cc` without a call.
    fn fused_serves(fused: Fused, cc: u8) -> bool {
        // B, AE, BE and A read CF, which inc and dec do not recompute.
        fused.carry_known || !matches!(cc & 15, 2 | 3 | 6 | 7)
    }

    /// Leaves 1 or 0 on the stack (i32) according to guest condition code `cc`: from the locals
    /// when the flags are still the ones the last flag writer left in them, else from
    /// `helper_cond` over the lazy record.
    fn condition(&mut self, cc: u8) {
        let outer = self.c.enter_role(Role::FlagRead);
        let cc = cc & 15;
        let Some(fused) = self.flags.filter(|fused| Self::fused_serves(*fused, cc)) else {
            // `helper_cond` reads the record.
            self.count_transition(Transition::LazyCondition);
            self.flush_flags();
            self.c
                .local_get(CPU)
                .i64_const(cc as i64)
                .call_import(import::COND, &self.addrs.calls)
                .op(op::I32_WRAP_I64);
            self.c.leave_role(outer);
            return;
        };
        let negate = cc & 1 != 0;
        match cc >> 1 {
            0 => self.overflow_flag(fused),
            1 => self.carry_flag(fused),
            2 => self.zero_flag(),
            3 => {
                // be: CF or ZF. After a subtraction that is a <= b unsigned.
                if fused.op == FusedOp::Sub {
                    self.c.local_get(LHS).local_get(RHS).op(op::I64_LE_U);
                } else {
                    self.carry_flag(fused);
                    self.zero_flag();
                    self.c.op(op::I32_OR);
                }
            }
            4 => self.sign_flag(fused.size),
            5 => self.parity_flag(),
            6 => self.sign_differs_from_overflow(fused),
            _ => {
                // le: ZF or SF != OF
                self.zero_flag();
                self.sign_differs_from_overflow(fused);
                self.c.op(op::I32_OR);
            }
        }
        if negate {
            self.c.op(op::I32_EQZ);
        }
        self.c.leave_role(outer);
    }

    /// Emits `dst = dst <alu_op> src` at `size` (1, 2, 4 or 8) and records its flags. `alu_op` is
    /// a group-1 number or `ALU_TEST`; `ALU_CMP` and `ALU_TEST` discard the result.
    ///
    /// adc and sbb take CF first, before the operand loads overwrite the fused locals it may be
    /// computed from, and record `Adc`/`Sbb` with the carry-in in `lazy_src2`. The fused locals
    /// cannot express a borrow with a carry-in, so conditions after them use the record.
    #[allow(clippy::too_many_arguments)]
    fn alu(
        &mut self,
        insn: &Insn,
        alu_op: u8,
        dst: Dst,
        src: Src,
        size: u8,
        next: u64,
        index: u32,
        rip: u64,
    ) {
        let with_carry = matches!(alu_op, ALU_ADC | ALU_SBB);
        if with_carry {
            self.condition(CONDITION_BELOW);
            self.c.op(op::I64_EXTEND_I32_U).local_set(CARRY);
        }
        // The memory operand is loaded first: it may fault, and nothing has been written yet.
        match (dst, src) {
            (Dst::Mem, Src::Reg(reg, high)) => {
                self.load_dst(insn, dst, LHS, size, next, index, rip);
                self.read_reg(reg, high, size);
                self.c.local_set(RHS);
            }
            (Dst::Mem, Src::Imm(value)) => {
                self.load_dst(insn, dst, LHS, size, next, index, rip);
                self.c.i64_const(value as i64).local_set(RHS);
            }
            (Dst::Reg(reg, high), Src::Mem) => {
                self.operand(insn, next);
                self.mem_load(size, false, index, rip, false);
                self.c.local_set(RHS);
                self.read_reg(reg, high, size);
                self.c.local_set(LHS);
            }
            (Dst::Reg(dst_reg, dst_high), Src::Reg(src_reg, src_high)) => {
                self.read_reg(dst_reg, dst_high, size);
                self.c.local_set(LHS);
                self.read_reg(src_reg, src_high, size);
                self.c.local_set(RHS);
            }
            (Dst::Reg(reg, high), Src::Imm(value)) => {
                self.read_reg(reg, high, size);
                self.c.local_set(LHS);
                self.c.i64_const(value as i64).local_set(RHS);
            }
            (Dst::Mem, Src::Mem) => unreachable!(),
        }
        self.c.local_get(LHS).local_get(RHS);
        let (lazy, fused) = match alu_op {
            ALU_ADD => {
                self.c.op(op::I64_ADD);
                self.mask_to(size);
                (LazyFlagsOp::Add, FusedOp::Add)
            }
            ALU_ADC | ALU_SBB => {
                let (arithmetic, lazy) = if alu_op == ALU_ADC {
                    (op::I64_ADD, LazyFlagsOp::Adc)
                } else {
                    (op::I64_SUB, LazyFlagsOp::Sbb)
                };
                self.c.op(arithmetic).local_get(CARRY).op(arithmetic);
                self.mask_to(size);
                self.c.local_set(RES);
                let finish = |generator: &mut Self| {
                    generator.store_lazy(lazy, size, RHS);
                    generator
                        .c
                        .local_get(CPU)
                        .local_get(CARRY)
                        .mem(op::I64_STORE, LAZY_SRC2);
                };
                let completion = Completion {
                    next,
                    finish: &finish,
                };
                self.store_dst(dst, size, RES, index, rip, completion);
                finish(self);
                self.flags = None;
                return;
            }
            ALU_SUB | ALU_CMP => {
                self.c.op(op::I64_SUB);
                self.mask_to(size);
                (LazyFlagsOp::Sub, FusedOp::Sub)
            }
            ALU_OR => {
                self.c.op(op::I64_OR);
                (LazyFlagsOp::Logic, FusedOp::Logic)
            }
            ALU_AND | ALU_TEST => {
                self.c.op(op::I64_AND);
                (LazyFlagsOp::Logic, FusedOp::Logic)
            }
            _ => {
                self.c.op(op::I64_XOR);
                (LazyFlagsOp::Logic, FusedOp::Logic)
            }
        };
        self.c.local_set(RES);
        if alu_op != ALU_CMP && alu_op != ALU_TEST {
            let completion = Completion {
                next,
                finish: &|generator| generator.store_lazy(lazy, size, RHS),
            };
            self.store_dst(dst, size, RES, index, rip, completion);
        }
        self.record_flags(lazy, fused, size, true, RHS);
    }

    /// `inc`/`dec` of a register or memory operand. x86 leaves CF alone, so the lazy record
    /// carries the current CF in as its second operand; it is read before the operand load.
    #[allow(clippy::too_many_arguments)]
    fn inc_dec(
        &mut self,
        insn: &Insn,
        decrement: bool,
        dst: Dst,
        size: u8,
        next: u64,
        index: u32,
        rip: u64,
    ) {
        self.condition(CONDITION_BELOW);
        self.c.op(op::I64_EXTEND_I32_U).local_set(CARRY);
        self.load_dst(insn, dst, LHS, size, next, index, rip);
        self.c.i64_const(1).local_set(RHS);
        self.c.local_get(LHS).local_get(RHS);
        self.c.op(if decrement { op::I64_SUB } else { op::I64_ADD });
        self.mask_to(size);
        self.c.local_set(RES);
        let lazy = if decrement {
            LazyFlagsOp::Dec
        } else {
            LazyFlagsOp::Inc
        };
        let completion = Completion {
            next,
            finish: &|generator| generator.store_lazy(lazy, size, CARRY),
        };
        self.store_dst(dst, size, RES, index, rip, completion);
        self.record_flags(
            lazy,
            if decrement {
                FusedOp::Sub
            } else {
                FusedOp::Add
            },
            size,
            false,
            CARRY,
        );
    }

    /// `neg`: flags are those of `0 - operand`, recorded as a subtraction whose second operand is
    /// the original value.
    fn neg(&mut self, insn: &Insn, dst: Dst, size: u8, next: u64, index: u32, rip: u64) {
        self.load_dst(insn, dst, RHS, size, next, index, rip);
        self.c.i64_const(0).local_set(LHS);
        self.c.local_get(LHS).local_get(RHS).op(op::I64_SUB);
        self.mask_to(size);
        self.c.local_set(RES);
        let completion = Completion {
            next,
            finish: &|generator| generator.store_lazy(LazyFlagsOp::Sub, size, RHS),
        };
        self.store_dst(dst, size, RES, index, rip, completion);
        self.record_flags(LazyFlagsOp::Sub, FusedOp::Sub, size, true, RHS);
    }

    /// `not`: no flags change.
    fn not(&mut self, insn: &Insn, dst: Dst, size: u8, next: u64, index: u32, rip: u64) {
        self.load_dst(insn, dst, SCRATCH, size, next, index, rip);
        self.c.local_get(SCRATCH).i64_const(-1).op(op::I64_XOR);
        self.mask_to(size);
        self.c.local_set(SCRATCH_B);
        let completion = Completion {
            next,
            finish: &|_| {},
        };
        self.store_dst(dst, size, SCRATCH_B, index, rip, completion);
    }

    /// `shl`/`shr`/`sar` of an operand of any size by an immediate (`count` is Some: already
    /// masked, non-zero and below the width) or by CL. The flags are recorded as
    /// `LazyFlagsOp::SzpCfOf` with CF the last bit shifted out and OF as `Cpu::shift_rotate`
    /// computes it for every count: shl = MSB of the result xor CF, shr = MSB of the original,
    /// sar = 0. A CL count of zero changes neither flags nor value; the destination is still
    /// written, as the interpreter does (a 32-bit destination zero-extends, which the
    /// zero-extending load did).
    ///
    /// A CL count of an 8- or 16-bit operand is masked to five bits, so it can reach past the
    /// width. The i64 arithmetic of `shift_value` gives the interpreter's answer there without a
    /// special case: the operand is zero-extended (sign-extended for sar), so the result is 0 or
    /// the sign, and shl's CF position `bits - count` goes negative, which wasm takes modulo 64,
    /// far above the operand's bits.
    #[allow(clippy::too_many_arguments)]
    fn shift(
        &mut self,
        insn: &Insn,
        kind: ShiftKind,
        dst: Dst,
        count: Option<u32>,
        size: u8,
        next: u64,
        index: u32,
        rip: u64,
    ) {
        let bits = 8 * size as i64;
        self.load_dst(insn, dst, LHS, size, next, index, rip);
        // RES = the value as the destination will hold it if the count is zero.
        self.c.local_get(LHS).local_set(RES);
        match count {
            Some(count) => {
                self.c.i64_const(count as i64).local_set(SCRATCH);
                self.shift_value(kind, size, bits);
            }
            None => {
                self.read_reg(GUEST_RCX, false, 8);
                self.c
                    .i64_const(if size == 8 {
                        WIDE_SHIFT_COUNT_MASK
                    } else {
                        NARROW_SHIFT_COUNT_MASK
                    })
                    .op(op::I64_AND)
                    .local_set(SCRATCH);
                self.c
                    .local_get(SCRATCH)
                    .op(op::I64_EQZ)
                    .op(op::I32_EQZ)
                    .begin_if(BLOCK_VOID);
                self.shift_value(kind, size, bits);
                self.end();
            }
        }
        let finish = |generator: &mut Self| {
            if count.is_none() {
                generator
                    .c
                    .local_get(SCRATCH)
                    .op(op::I64_EQZ)
                    .op(op::I32_EQZ)
                    .begin_if(BLOCK_VOID);
            }
            generator.store_lazy(LazyFlagsOp::SzpCfOf, size, SCRATCH_B);
            if count.is_none() {
                generator.end();
            }
        };
        let completion = Completion {
            next,
            finish: &finish,
        };
        self.store_dst(dst, size, RES, index, rip, completion);
        finish(self);
        self.flags = None;
    }

    /// With the count in `SCRATCH` (1..bits) and the operand in `LHS`: sets `RES` to the shifted
    /// value and `SCRATCH_B` to the `SzpCfOf` word (CF in bit 0, OF in bit 1).
    fn shift_value(&mut self, kind: ShiftKind, size: u8, bits: i64) {
        // The value to shift: sar works on the sign-extended operand.
        self.c.local_get(LHS);
        if kind == ShiftKind::Sar
            && let Some(extend) = sign_extend_opcode(size)
        {
            self.c.op(extend);
        }
        self.c.local_set(VALUE);
        // CF: shl takes bit `bits - count` of the operand, shr and sar bit `count - 1`.
        self.c.local_get(VALUE);
        match kind {
            ShiftKind::Shl => {
                self.c.i64_const(bits).local_get(SCRATCH).op(op::I64_SUB);
            }
            _ => {
                self.c.local_get(SCRATCH).i64_const(1).op(op::I64_SUB);
            }
        }
        self.c
            .op(op::I64_SHR_U)
            .i64_const(1)
            .op(op::I64_AND)
            .local_set(SCRATCH_B);
        self.c.local_get(VALUE).local_get(SCRATCH);
        self.c.op(match kind {
            ShiftKind::Shl => op::I64_SHL,
            ShiftKind::Shr => op::I64_SHR_U,
            ShiftKind::Sar => op::I64_SHR_S,
        });
        self.mask_to(size);
        self.c.local_set(RES);
        match kind {
            ShiftKind::Shl => {
                // OF = MSB(result) ^ CF
                self.c
                    .local_get(RES)
                    .i64_const(bits - 1)
                    .op(op::I64_SHR_U)
                    .local_get(SCRATCH_B)
                    .op(op::I64_XOR)
                    .i64_const(SHIFT_OF_BIT)
                    .op(op::I64_SHL)
                    .local_get(SCRATCH_B)
                    .op(op::I64_OR)
                    .local_set(SCRATCH_B);
            }
            ShiftKind::Shr => {
                // OF = MSB(original)
                self.c
                    .local_get(LHS)
                    .i64_const(bits - 1)
                    .op(op::I64_SHR_U)
                    .i64_const(SHIFT_OF_BIT)
                    .op(op::I64_SHL)
                    .local_get(SCRATCH_B)
                    .op(op::I64_OR)
                    .local_set(SCRATCH_B);
            }
            ShiftKind::Sar => {}
        }
    }

    /// `imul r, r/m` and the three-operand `imul r, r/m, imm` at 32 bits: the product of the
    /// sign-extended operands fits in 64 bits, so CF = OF = (it differs from its own low 32 bits
    /// sign-extended), which is what the interpreter computes. The 64-bit forms need the high half
    /// of a 128-bit product, which wasm lacks, and go to the interpreter.
    fn imul32(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        let (first, second) = if insn.op == 0x1af {
            (RHS, LHS)
        } else {
            (LHS, RHS)
        };
        match Self::rm_src(insn, 4) {
            Src::Reg(reg, _) => self.read_reg(reg, false, 4),
            _ => {
                self.operand(insn, next);
                self.mem_load(4, false, index, rip, false);
            }
        }
        self.c.op(op::I64_EXTEND32_S).local_set(first);
        if insn.op == 0x1af {
            self.read_reg(insn.reg, false, 4);
            self.c.op(op::I64_EXTEND32_S).local_set(second);
        } else {
            self.c.i64_const(insn.imm as i32 as i64).local_set(second);
        }
        self.c
            .local_get(LHS)
            .local_get(RHS)
            .op(op::I64_MUL)
            .local_set(VALUE);
        // truncated result
        self.c
            .local_get(VALUE)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .local_set(RES);
        self.write_reg(insn.reg, false, 4, RES);
        // CF = OF = 3 when the product does not fit
        self.c
            .local_get(VALUE)
            .local_get(VALUE)
            .op(op::I64_EXTEND32_S)
            .op(op::I64_NE)
            .op(op::I64_EXTEND_I32_U)
            .i64_const(CF_AND_OF)
            .op(op::I64_MUL)
            .local_set(SCRATCH_B);
        self.store_lazy(LazyFlagsOp::SzpCfOf, 4, SCRATCH_B);
        self.flags = None;
    }

    /// The 64-bit `imul r, r/m` and `imul r, r/m, imm` when their flags are dead
    /// (`flags_dead_after`): the low half of the product is one `i64.mul`, and CF/OF, which need
    /// the high half wasm has no instruction for, are never computed. The flags the record holds
    /// are then stale, which is fine because the instruction that overwrites them comes before
    /// anything that could look.
    fn imul64_without_flags(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        match Self::rm_src(insn, 8) {
            Src::Reg(reg, _) => self.read_reg(reg, false, 8),
            _ => {
                self.operand(insn, next);
                self.mem_load(8, false, index, rip, false);
            }
        }
        if insn.op == 0x1af {
            self.read_reg(insn.reg, false, 8);
        } else {
            self.c.i64_const(insn.imm as i32 as i64);
        }
        self.c.op(op::I64_MUL).local_set(VALUE);
        self.write_reg(insn.reg, false, 8, VALUE);
        self.flags = None;
    }

    /// Pushes the high 64 bits of the 128-bit product of locals `first` and `second`, signed or
    /// unsigned.
    /// wasm has no such instruction, so it is schoolbook multiplication on 32-bit limbs (each
    /// partial product fits in 64 bits, and the middle column, three 32-bit values, in 34), then
    /// the signed correction: as a two's complement number a negative operand stands for itself
    /// plus 2^64, which adds the other operand to the high half. Clobbers `SCRATCH` and
    /// `SCRATCH_B`.
    fn mul_high(&mut self, signed: bool, first: u32, second: u32) {
        // SCRATCH = lo(first) * hi(second), SCRATCH_B = hi(first) * lo(second)
        self.c
            .local_get(first)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .local_get(second)
            .i64_const(LIMB_BITS)
            .op(op::I64_SHR_U)
            .op(op::I64_MUL)
            .local_set(SCRATCH);
        self.c
            .local_get(first)
            .i64_const(LIMB_BITS)
            .op(op::I64_SHR_U)
            .local_get(second)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .op(op::I64_MUL)
            .local_set(SCRATCH_B);
        // hi(first) * hi(second) + hi(SCRATCH) + hi(SCRATCH_B)
        self.c
            .local_get(first)
            .i64_const(LIMB_BITS)
            .op(op::I64_SHR_U)
            .local_get(second)
            .i64_const(LIMB_BITS)
            .op(op::I64_SHR_U)
            .op(op::I64_MUL)
            .local_get(SCRATCH)
            .i64_const(LIMB_BITS)
            .op(op::I64_SHR_U)
            .op(op::I64_ADD)
            .local_get(SCRATCH_B)
            .i64_const(LIMB_BITS)
            .op(op::I64_SHR_U)
            .op(op::I64_ADD);
        // + the carry out of the middle column: hi(lo * lo) + lo(SCRATCH) + lo(SCRATCH_B)
        self.c
            .local_get(first)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .local_get(second)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .op(op::I64_MUL)
            .i64_const(LIMB_BITS)
            .op(op::I64_SHR_U)
            .local_get(SCRATCH)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .op(op::I64_ADD)
            .local_get(SCRATCH_B)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .op(op::I64_ADD)
            .i64_const(LIMB_BITS)
            .op(op::I64_SHR_U)
            .op(op::I64_ADD);
        if signed {
            // - (first < 0 ? second : 0) - (second < 0 ? first : 0)
            self.c
                .local_get(first)
                .i64_const(SIGN_FILL_SHIFT)
                .op(op::I64_SHR_S)
                .local_get(second)
                .op(op::I64_AND)
                .op(op::I64_SUB)
                .local_get(second)
                .i64_const(SIGN_FILL_SHIFT)
                .op(op::I64_SHR_S)
                .local_get(first)
                .op(op::I64_AND)
                .op(op::I64_SUB);
        }
    }

    /// The 64-bit `imul r, r/m` and `imul r, r/m, imm` with their flags: SF/ZF/PF from the
    /// truncated product and CF = OF set when the full product does not fit, that is when its
    /// high half is not the sign of the low one (`LazyFlagsOp::SzpCfOf`, as the interpreter).
    fn imul64(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        match Self::rm_src(insn, 8) {
            Src::Reg(reg, _) => self.read_reg(reg, false, 8),
            _ => {
                self.operand(insn, next);
                self.mem_load(8, false, index, rip, false);
            }
        }
        self.c.local_set(LHS);
        if insn.op == 0x1af {
            self.read_reg(insn.reg, false, 8);
        } else {
            self.c.i64_const(insn.imm as i32 as i64);
        }
        self.c.local_set(RHS);
        self.c
            .local_get(LHS)
            .local_get(RHS)
            .op(op::I64_MUL)
            .local_set(RES);
        self.mul_high(true, LHS, RHS);
        self.c
            .local_get(RES)
            .i64_const(SIGN_FILL_SHIFT)
            .op(op::I64_SHR_S)
            .op(op::I64_NE)
            .op(op::I64_EXTEND_I32_U)
            .i64_const(CF_AND_OF)
            .op(op::I64_MUL)
            .local_set(SCRATCH_B);
        self.write_reg(insn.reg, false, 8, RES);
        self.store_lazy(LazyFlagsOp::SzpCfOf, 8, SCRATCH_B);
        self.flags = None;
    }

    /// One-operand `mul` and `imul` (group 3 /4 and /5) at 32 and 64 bits: rDX:rAX = rAX * r/m.
    /// CF = OF = (the high half is not zero for `mul`, not the sign of the low half for `imul`),
    /// SF/ZF/PF from the low half: `LazyFlagsOp::SzpCfOf`, as `Cpu::mul_div` leaves them. The
    /// memory operand is read first (it may fault; nothing is written yet).
    fn mul_wide(&mut self, insn: &Insn, signed: bool, next: u64, index: u32, rip: u64) {
        let size = insn.opsize;
        self.bmi_source(insn, next, index, rip);
        self.c.local_set(RHS);
        self.read_reg(GUEST_RAX, false, size);
        self.c.local_set(LHS);
        if size == 8 {
            self.c
                .local_get(LHS)
                .local_get(RHS)
                .op(op::I64_MUL)
                .local_set(RES);
            self.mul_high(signed, LHS, RHS);
            self.c.local_tee(VALUE);
            if signed {
                self.c
                    .local_get(RES)
                    .i64_const(SIGN_FILL_SHIFT)
                    .op(op::I64_SHR_S)
                    .op(op::I64_NE);
            } else {
                self.c.op(op::I64_EQZ).op(op::I32_EQZ);
            }
        } else {
            // Two 32-bit operands extended to 64 bits multiply exactly in 64 bits.
            if signed {
                for operand in [LHS, RHS] {
                    self.c
                        .local_get(operand)
                        .op(op::I64_EXTEND32_S)
                        .local_set(operand);
                }
            }
            self.c
                .local_get(LHS)
                .local_get(RHS)
                .op(op::I64_MUL)
                .local_tee(SCRATCH)
                .i64_const(LIMB_BITS)
                .op(op::I64_SHR_U)
                .i64_const(LOW_DWORD)
                .op(op::I64_AND)
                .local_set(VALUE);
            self.c
                .local_get(SCRATCH)
                .i64_const(LOW_DWORD)
                .op(op::I64_AND)
                .local_set(RES);
            if signed {
                self.c
                    .local_get(SCRATCH)
                    .local_get(SCRATCH)
                    .op(op::I64_EXTEND32_S)
                    .op(op::I64_NE);
            } else {
                self.c.local_get(VALUE).op(op::I64_EQZ).op(op::I32_EQZ);
            }
        }
        self.c
            .op(op::I64_EXTEND_I32_U)
            .i64_const(CF_AND_OF)
            .op(op::I64_MUL)
            .local_set(SCRATCH_B);
        self.write_reg(GUEST_RAX, false, 8, RES);
        self.write_reg(GUEST_RDX, false, 8, VALUE);
        self.store_lazy(LazyFlagsOp::SzpCfOf, size, SCRATCH_B);
        self.flags = None;
    }

    /// mulx: rdx times r/m, unsigned, the low half to vvvv and then the high half to ModRM.reg
    /// (which wins when they are one register), at 32 or 64 bits. No flags change, so the
    /// operands go in `VALUE` and `ADDR` (free once the memory operand is loaded), not in the
    /// fused locals.
    fn mulx(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        let size = insn.opsize;
        self.bmi_source(insn, next, index, rip);
        self.c.local_set(ADDR);
        self.read_reg(GUEST_RDX, false, size);
        self.c.local_set(VALUE);
        if size == 8 {
            self.c
                .local_get(CPU)
                .local_get(VALUE)
                .local_get(ADDR)
                .op(op::I64_MUL)
                .mem(op::I64_STORE, register_offset(insn.vex_v, false));
            self.c.local_get(CPU);
            self.mul_high(false, VALUE, ADDR);
            self.c.mem(op::I64_STORE, register_offset(insn.reg, false));
            self.written |= 1 << insn.reg | 1 << insn.vex_v;
        } else {
            // Two zero-extended 32-bit operands multiply exactly in 64 bits.
            self.c
                .local_get(VALUE)
                .local_get(ADDR)
                .op(op::I64_MUL)
                .local_set(SCRATCH);
            self.c
                .local_get(CPU)
                .local_get(SCRATCH)
                .i64_const(LOW_DWORD)
                .op(op::I64_AND)
                .mem(op::I64_STORE, register_offset(insn.vex_v, false));
            self.c
                .local_get(CPU)
                .local_get(SCRATCH)
                .i64_const(LIMB_BITS)
                .op(op::I64_SHR_U)
                .mem(op::I64_STORE, register_offset(insn.reg, false));
            self.written |= 1 << insn.reg | 1 << insn.vex_v;
        }
    }

    /// adcx (`overflow` false) and adox: ModRM.reg += r/m + CF (OF), and only that flag takes
    /// the carry out. The other flags must survive, which only `Cpu::eflags` can hold, so the
    /// lazy record is materialized there first (`helper_materialize_flags`, skipped when
    /// `lazy_op` is already `Eflags`, as after the previous adcx or adox: bignum code interleaves
    /// a chain of them) and the carry is then a bit of `eflags`. The caller has stored any
    /// pending record (`keeps_pending_record` is false for this opcode), so the helper sees it.
    fn add_carry_chain(&mut self, insn: &Insn, overflow: bool, next: u64, index: u32, rip: u64) {
        // The 66 or F3 is part of the opcode, so `opsize` may say 2: the size is 8 or 4.
        let size = if insn.opsize == 8 { 8 } else { 4 };
        let chain_bit = if overflow { OF } else { CF }.trailing_zeros() as i64;
        // The source first: a faulting load leaves the record as it was.
        if insn.md == MODRM_MOD_REGISTER {
            self.read_reg(insn.rm, false, size);
        } else {
            self.operand(insn, next);
            self.mem_load(size, false, index, rip, false);
        }
        self.c.local_set(VALUE);
        self.materialize_eflags();
        // SCRATCH = eflags, CARRY = the chain flag's bit.
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .local_tee(SCRATCH)
            .i64_const(chain_bit)
            .op(op::I64_SHR_U)
            .i64_const(1)
            .op(op::I64_AND)
            .local_set(CARRY);
        if size == 8 {
            // SCRATCH_B = dst + src, which wrapped exactly when it is below src; adding the
            // carry-in wraps it again only from all ones, and the two never both wrap.
            self.read_reg(insn.reg, false, 8);
            self.c
                .local_get(VALUE)
                .op(op::I64_ADD)
                .local_tee(SCRATCH_B)
                .local_get(VALUE)
                .op(op::I64_LT_U)
                .local_get(SCRATCH_B)
                .local_get(CARRY)
                .op(op::I64_ADD)
                .local_tee(VALUE)
                .local_get(SCRATCH_B)
                .op(op::I64_LT_U)
                .op(op::I32_OR)
                .op(op::I64_EXTEND_I32_U)
                .local_set(CARRY);
        } else {
            // Zero-extended 32-bit operands sum exactly in 64 bits; bit 32 is the carry out.
            self.read_reg(insn.reg, false, 4);
            self.c
                .local_get(VALUE)
                .op(op::I64_ADD)
                .local_get(CARRY)
                .op(op::I64_ADD)
                .local_tee(SCRATCH_B)
                .i64_const(LIMB_BITS)
                .op(op::I64_SHR_U)
                .local_set(CARRY);
            self.c
                .local_get(SCRATCH_B)
                .i64_const(LOW_DWORD)
                .op(op::I64_AND)
                .local_set(VALUE);
        }
        // A 32-bit destination is zero-extended, so both sizes store all 64 bits.
        self.write_reg(insn.reg, false, 8, VALUE);
        self.c
            .local_get(CPU)
            .local_get(SCRATCH)
            .i64_const(!(1i64 << chain_bit))
            .op(op::I64_AND)
            .local_get(CARRY)
            .i64_const(chain_bit)
            .op(op::I64_SHL)
            .op(op::I64_OR)
            .mem(op::I64_STORE, EFLAGS);
        self.flags = None;
    }

    /// Makes `Cpu::eflags` hold the arithmetic flags (`helper_materialize_flags`) unless they
    /// already do (`lazy_op` is `Eflags`), for code that reads or replaces single flags there.
    /// The helper reads the record from `Cpu`, so a pending one must have been stored first
    /// (`try_inline` does that for everything `keeps_pending_record` does not list).
    fn materialize_eflags(&mut self) {
        debug_assert!(self.pending_record.is_none());
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, LAZY_OP)
            .begin_if(BLOCK_VOID);
        self.c
            .local_get(CPU)
            .i64_const(0)
            .call_import(import::MATERIALIZE_FLAGS, &self.addrs.calls)
            .op(op::DROP);
        self.end();
    }

    /// Replaces the single-bit flag `flag` of `Cpu::eflags` with local `value` (0 or 1). The
    /// flags must be materialized (`materialize_eflags`).
    fn set_eflags_bit(&mut self, flag: u64, value: u32) {
        self.c
            .local_get(CPU)
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .i64_const(!flag as i64)
            .op(op::I64_AND)
            .local_get(value)
            .i64_const(flag.trailing_zeros() as i64)
            .op(op::I64_SHL)
            .op(op::I64_OR)
            .mem(op::I64_STORE, EFLAGS);
    }

    /// Pushes an i32 1 while an SVM guest runs (its host may intercept the instruction, which
    /// the interpreter then handles), else 0.
    fn svm_guest_running(&mut self) {
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD, SVM_GUEST)
            .op(op::I32_EQZ)
            .op(op::I32_EQZ);
    }

    /// Pushes an i32 1 when the CPL is not 0.
    fn above_ring0(&mut self) {
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, CPL)
            .op(op::I32_EQZ)
            .op(op::I32_EQZ);
    }

    /// Stores the low `size` bytes of local `value` at the host address in `SLOT`.
    fn store_to_slot(&mut self, size: u8, value: u32) {
        self.c
            .local_get(SLOT)
            .local_get(value)
            .mem(memory_store_opcode(size), 0);
    }

    /// `rep movs` and `rep stos` (`helpers::inline_rep_string`) whose rcx elements all lie in
    /// the current destination page (and source page): through TLB hits, element by element so
    /// that an overlapping copy repeats what it just wrote, as x86's does (`memory.copy` is a
    /// memmove). A write-tag hit means a RAM page with no translated code that the dirty log has
    /// seen (`Cpu::translate`). DF set, a TLB miss, or more elements than the page holds go whole
    /// to `helper_exec`, so the interpreter's slices stay where they would be (the aarch64
    /// `Gen::rep_string` says why). Each element is one iteration in `icount` and `pmu.unretired`,
    /// as `Cpu::string_iterations` counts them. Uses the fused-flag locals, so the flags are flushed.
    fn rep_string(&mut self, insn: &Insn, index: u32, rip: u64) {
        let size = string_element_size(insn);
        let shift = size.trailing_zeros() as i64;
        let copies = matches!(insn.op, 0xa4 | 0xa5);
        const WIDE_STEP: i64 = 8;
        let (destination, source, bytes, elements, offset, element) =
            (VALUE, LHS, RHS, RES, SCRATCH, SCRATCH_B);
        // In 32-bit code ECX, ESI and EDI are what count: the interpreter masks the upper
        // halves off (compatibility mode keeps them).
        let index_size = if self.legacy32 { 4 } else { 8 };
        self.flush_flags();
        self.flags = None;
        let room = |generator: &mut Self, dst: u32| {
            generator
                .c
                .i64_const(1 << PAGE_SHIFT)
                .local_get(ADDR)
                .i64_const(!PAGE_MASK_NEG)
                .op(op::I64_AND)
                .op(op::I64_SUB)
                .local_set(dst);
        };
        // min(a, b) into `a`
        let minimum = |generator: &mut Self, a: u32, b: u32| {
            generator
                .c
                .local_get(a)
                .local_get(b)
                .local_get(a)
                .local_get(b)
                .op(op::I64_LT_U)
                .op(op::SELECT)
                .local_set(a);
        };
        self.read_reg(GUEST_RCX, false, index_size);
        self.c.op(op::I64_EQZ).op(op::I32_EQZ).begin_if(BLOCK_VOID);
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .i64_const(DF as i64)
            .op(op::I64_AND)
            .op(op::I64_EQZ)
            .begin_if(BLOCK_VOID);
        self.read_reg(GUEST_RDI, false, index_size);
        self.c.local_set(ADDR);
        self.probe_condition(1, true);
        self.c.begin_if(BLOCK_VOID);
        self.host_address();
        self.c.op(op::I64_EXTEND_I32_U).local_set(destination);
        room(self, bytes);
        if copies {
            self.read_reg(GUEST_RSI, false, index_size);
            self.c.local_set(ADDR);
            self.probe_condition(1, false);
            self.c.begin_if(BLOCK_VOID);
            self.host_address();
            self.c.op(op::I64_EXTEND_I32_U).local_set(source);
            room(self, elements);
            minimum(self, bytes, elements);
        }
        self.c
            .i64_const(INLINE_REP_MAX_BYTES as i64)
            .local_set(elements);
        minimum(self, bytes, elements);
        // Whole elements: rcx must fit.
        self.read_reg(GUEST_RCX, false, index_size);
        self.c.local_set(elements);
        self.c
            .local_get(elements)
            .local_get(bytes)
            .i64_const(shift)
            .op(op::I64_SHR_U)
            .op(op::I64_LE_U)
            .begin_if(BLOCK_VOID);
        self.c.i64_const(0).local_set(offset);
        self.write_reg(GUEST_RCX, false, 8, offset);
        for counter in [ICOUNT, PMU_UNRETIRED] {
            self.c
                .local_get(CPU)
                .local_get(CPU)
                .mem(op::I64_LOAD, counter)
                .local_get(elements)
                .op(op::I64_ADD)
                .mem(op::I64_STORE, counter);
        }
        self.c
            .local_get(elements)
            .i64_const(shift)
            .op(op::I64_SHL)
            .local_set(bytes);
        if !copies {
            self.read_reg(GUEST_RAX, false, 8);
            if size < 8 {
                self.c
                    .i64_const(((1u128 << (size as u32 * 8)) - 1) as i64)
                    .op(op::I64_AND)
                    .i64_const(replicate_multiplier(size) as i64)
                    .op(op::I64_MUL);
            }
            self.c.local_set(element);
        }
        self.c.i64_const(0).local_set(offset);
        // 8 bytes a step while 8 are left, then an element a step. A copy whose destination
        // starts less than 8 bytes above its source would read bytes the same step writes, so it
        // goes an element at a time; one below its source, or 8 or more above, cannot.
        if copies {
            self.c
                .local_get(destination)
                .local_get(source)
                .op(op::I64_SUB)
                .i64_const(WIDE_STEP)
                .op(op::I64_GE_U)
                .begin_if(BLOCK_VOID);
        }
        self.c.begin_block().begin_loop(BLOCK_VOID);
        self.c
            .local_get(offset)
            .i64_const(WIDE_STEP)
            .op(op::I64_ADD)
            .local_get(bytes)
            .op(op::I64_GT_U)
            .br_if(1);
        self.step(destination, copies.then_some(source), offset, element, 8);
        self.c
            .local_get(offset)
            .i64_const(WIDE_STEP)
            .op(op::I64_ADD)
            .local_set(offset)
            .br(0);
        self.end();
        self.end();
        if copies {
            self.end();
        }
        self.c.begin_block().begin_loop(BLOCK_VOID);
        self.c
            .local_get(offset)
            .local_get(bytes)
            .op(op::I64_GE_U)
            .br_if(1);
        self.step(destination, copies.then_some(source), offset, element, size);
        self.c
            .local_get(offset)
            .i64_const(size as i64)
            .op(op::I64_ADD)
            .local_set(offset)
            .br(0);
        self.end();
        self.end();
        // A 32-bit run ending at the top of the address space leaves the index at 0.
        let advance = |generator: &mut Self, reg: u8| {
            generator.read_reg(reg, false, index_size);
            generator.c.local_get(bytes).op(op::I64_ADD);
            if generator.legacy32 {
                generator.c.i64_const(LOW_DWORD).op(op::I64_AND);
            }
            generator.c.local_set(offset);
            generator.write_reg(reg, false, 8, offset);
        };
        advance(self, GUEST_RDI);
        if copies {
            advance(self, GUEST_RSI);
        }
        self.end();
        if copies {
            self.end();
        }
        self.end();
        self.end();
        // Not run inline: the interpreter does all of it.
        self.read_reg(GUEST_RCX, false, index_size);
        self.c.op(op::I64_EQZ).op(op::I32_EQZ).begin_if(BLOCK_VOID);
        self.helper_in_branch(index as usize, rip);
        self.end();
        self.end();
        self.flags = None;
    }

    /// `repe`/`repne` cmps and scas in 32-bit code (`helpers::inline_rep_compare`), scanned
    /// without committing anything while the elements lie in the current destination (and
    /// source) page, and committed only when the scan stops on its own: the aarch64
    /// `Gen::rep_compare` says why. `STATUS` is 1 once the instruction is done (or ECX was 0,
    /// which changes nothing); otherwise the interpreter runs it whole. Flushes the fused flags.
    fn rep_compare(&mut self, insn: &Insn, index: u32, rip: u64) {
        let size = string_element_size(insn);
        let shift = size.trailing_zeros() as i64;
        let compares = matches!(insn.op, 0xa6 | 0xa7);
        let (destination, source, limit, offset, count_bytes, first, second) =
            (VALUE, LHS, CARRY, SCRATCH, SCRATCH_B, ADDR, RHS);
        self.flush_flags();
        self.flags = None;
        let room = |generator: &mut Self, dst: u32| {
            generator
                .c
                .i64_const(1 << PAGE_SHIFT)
                .local_get(ADDR)
                .i64_const(!PAGE_MASK_NEG)
                .op(op::I64_AND)
                .op(op::I64_SUB)
                .local_set(dst);
        };
        self.c.i64_const(0).local_set(STATUS);
        self.c.begin_block();
        self.read_reg(GUEST_RCX, false, 4);
        self.c.local_set(count_bytes);
        self.c
            .local_get(count_bytes)
            .op(op::I64_EQZ)
            .begin_if(BLOCK_VOID);
        self.c.i64_const(1).local_set(STATUS).br(1);
        self.end();
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .i64_const(DF as i64)
            .op(op::I64_AND)
            .op(op::I64_EQZ)
            .op(op::I32_EQZ)
            .br_if(0);
        self.read_reg(GUEST_RDI, false, 4);
        self.c.local_set(ADDR);
        self.probe_condition(1, false);
        self.c.op(op::I32_EQZ).br_if(0);
        self.host_address();
        self.c.op(op::I64_EXTEND_I32_U).local_set(destination);
        room(self, limit);
        if compares {
            self.read_reg(GUEST_RSI, false, 4);
            self.c.local_set(ADDR);
            self.probe_condition(1, false);
            self.c.op(op::I32_EQZ).br_if(0);
            self.host_address();
            self.c.op(op::I64_EXTEND_I32_U).local_set(source);
            room(self, offset);
            self.c
                .local_get(limit)
                .local_get(offset)
                .local_get(limit)
                .local_get(offset)
                .op(op::I64_LT_U)
                .op(op::SELECT)
                .local_set(limit);
        }
        // Whole elements only: an element straddling the page end is not in the page.
        self.c
            .local_get(limit)
            .i64_const(shift)
            .op(op::I64_SHR_U)
            .i64_const(shift)
            .op(op::I64_SHL)
            .local_set(limit);
        self.c
            .local_get(count_bytes)
            .i64_const(shift)
            .op(op::I64_SHL)
            .local_set(count_bytes);
        self.c.i64_const(0).local_set(offset);
        self.c.begin_loop(BLOCK_VOID);
        self.c
            .local_get(offset)
            .local_get(limit)
            .op(op::I64_GE_U)
            .br_if(1);
        if compares {
            self.c
                .local_get(source)
                .local_get(offset)
                .op(op::I64_ADD)
                .op(op::I32_WRAP_I64)
                .mem(load_opcode(size, false), 0)
                .local_set(first);
        } else {
            self.read_reg(GUEST_RAX, false, size);
            self.c.local_set(first);
        }
        self.c
            .local_get(destination)
            .local_get(offset)
            .op(op::I64_ADD)
            .op(op::I32_WRAP_I64)
            .mem(load_opcode(size, false), 0)
            .local_set(second);
        self.c
            .local_get(offset)
            .i64_const(size as i64)
            .op(op::I64_ADD)
            .local_set(offset);
        // Equal elements stop repne, different ones repe; ECX running out stops both.
        self.c
            .local_get(first)
            .local_get(second)
            .op(op::I64_XOR)
            .i64_const(width_mask(size))
            .op(op::I64_AND)
            .op(op::I64_EQZ);
        if insn.rep == PREFIX_F3 {
            self.c.op(op::I32_EQZ);
        }
        self.c
            .local_get(offset)
            .local_get(count_bytes)
            .op(op::I64_EQ)
            .op(op::I32_OR)
            .begin_if(BLOCK_VOID);
        self.c
            .local_get(first)
            .local_get(second)
            .op(op::I64_SUB)
            .i64_const(width_mask(size))
            .op(op::I64_AND)
            .local_set(RES);
        self.store_lazy(LazyFlagsOp::Sub, size, second);
        // `limit` is free now: the elements compared.
        self.c
            .local_get(offset)
            .i64_const(shift)
            .op(op::I64_SHR_U)
            .local_set(limit);
        for counter in [ICOUNT, PMU_UNRETIRED] {
            self.c
                .local_get(CPU)
                .local_get(CPU)
                .mem(op::I64_LOAD, counter)
                .local_get(limit)
                .op(op::I64_ADD)
                .mem(op::I64_STORE, counter);
        }
        self.read_reg(GUEST_RCX, false, 4);
        self.c
            .local_get(limit)
            .op(op::I64_SUB)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .local_set(first);
        self.write_reg(GUEST_RCX, false, 8, first);
        for (register, used) in [(GUEST_RDI, true), (GUEST_RSI, compares)] {
            if used {
                self.read_reg(register, false, 4);
                self.c
                    .local_get(offset)
                    .op(op::I64_ADD)
                    .i64_const(LOW_DWORD)
                    .op(op::I64_AND)
                    .local_set(first);
                self.write_reg(register, false, 8, first);
            }
        }
        self.c.i64_const(1).local_set(STATUS).br(2);
        self.end();
        self.c.br(0);
        self.end();
        self.end();
        // Not finished inline: the interpreter does all of it.
        self.c
            .local_get(STATUS)
            .op(op::I64_EQZ)
            .begin_if(BLOCK_VOID);
        self.helper_in_branch(index as usize, rip);
        self.end();
        self.flags = None;
    }

    /// One step of `rep_string`'s loops: `size` bytes from `source + offset` (or of `value`) to
    /// `destination + offset`, host addresses in i64 locals.
    fn step(&mut self, destination: u32, source: Option<u32>, offset: u32, value: u32, size: u8) {
        self.c
            .local_get(destination)
            .local_get(offset)
            .op(op::I64_ADD)
            .op(op::I32_WRAP_I64);
        match source {
            Some(source) => {
                self.c
                    .local_get(source)
                    .local_get(offset)
                    .op(op::I64_ADD)
                    .op(op::I32_WRAP_I64)
                    .mem(load_opcode(size, false), 0);
            }
            None => {
                self.c.local_get(value);
            }
        }
        self.c.mem(memory_store_opcode(size), 0);
    }

    /// What `memory_rmw` does for `insn`, if it is one of the read-modify-writes it handles (at
    /// any prefix: the caller checks LOCK, the operand size and that the operand is memory).
    fn memory_rmw_op(insn: &Insn) -> Option<RmwOp> {
        let size = rmw_operand_size(insn);
        let alu = |alu_op: u8| matches!(alu_op, ALU_ADD | ALU_OR | ALU_AND | ALU_SUB | ALU_XOR);
        match insn.op {
            // add/or/and/sub/xor r/m8, r8 and r/m, r
            0x00 | 0x08 | 0x20 | 0x28 | 0x30 | 0x01 | 0x09 | 0x21 | 0x29 | 0x31 => {
                let (reg, high) = Self::named_register(insn, insn.reg, size);
                Some(RmwOp::Alu((insn.op >> 3) as u8, Src::Reg(reg, high)))
            }
            0x80 | 0x81 | 0x83 if alu(insn.reg & 7) => Some(RmwOp::Alu(
                insn.reg & 7,
                Src::Imm(Self::imm_for(size, insn.imm)),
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

    /// A read-modify-write of the 4- or 8-byte memory operand of `insn`: a locked one, xchg with
    /// memory, or cmpxchg/xadd. The vCPUs of the web build take turns on one thread (no
    /// `thread_spawner`, `crates/uemulator-web`), so a plain load and store are atomic already
    /// and LOCK changes nothing here; were the build to get threads, this would need wasm's
    /// atomic read-modify-writes. A misaligned operand (a split lock, which raises #DB under
    /// DEBUGCTL.BLD, as Linux sets it) and a write-TLB miss go to the interpreter, which does the
    /// locked access its own way. The fast path stores its flag record at once: the interpreter
    /// path writes its own, so none can stay pending across the merge.
    fn memory_rmw(&mut self, insn: &Insn, operation: RmwOp, next: u64, index: u32, rip: u64) {
        let size = rmw_operand_size(insn);
        let (named, named_high) = Self::named_register(insn, insn.reg, size);
        // A register write of the old value: zero-extended at 32 bits, merged below that.
        let register_write_size = if size == 4 { 8 } else { size };
        if matches!(operation, RmwOp::BitTest(..)) {
            // Only CF changes, in `Cpu::eflags` (see `bit_test`).
            self.materialize_eflags();
        }
        if matches!(operation, RmwOp::Inc | RmwOp::Dec) {
            // The CF they keep goes into the record as its second operand, as in `inc_dec`. It
            // is read first: fused flags compute it from LHS and RHS, which the load below
            // overwrites.
            self.condition(CONDITION_BELOW);
            self.c.op(op::I64_EXTEND_I32_U).local_set(CARRY);
        }
        self.ea(insn, next);
        self.c
            .local_get(ADDR)
            .i64_const(size as i64 - 1)
            .op(op::I64_AND)
            .op(op::I64_EQZ);
        self.probe_condition(size as u32, true);
        self.c.op(op::I32_AND).begin_if(BLOCK_VOID);
        self.host_address();
        self.c.local_set(SLOT);
        self.c
            .local_get(SLOT)
            .mem(load_opcode(size, false), 0)
            .local_set(LHS);
        match operation {
            RmwOp::Alu(alu_op, source) => {
                match source {
                    Src::Reg(reg, high) => self.read_reg(reg, high, size),
                    Src::Imm(value) => {
                        self.c.i64_const(value as i64);
                    }
                    Src::Mem => unreachable!("an ALU source of a memory destination is not memory"),
                }
                self.c.local_set(RHS).local_get(LHS).local_get(RHS);
                let lazy = match alu_op {
                    ALU_ADD => {
                        self.c.op(op::I64_ADD);
                        LazyFlagsOp::Add
                    }
                    ALU_SUB => {
                        self.c.op(op::I64_SUB);
                        LazyFlagsOp::Sub
                    }
                    ALU_OR => {
                        self.c.op(op::I64_OR);
                        LazyFlagsOp::Logic
                    }
                    ALU_AND => {
                        self.c.op(op::I64_AND);
                        LazyFlagsOp::Logic
                    }
                    _ => {
                        self.c.op(op::I64_XOR);
                        LazyFlagsOp::Logic
                    }
                };
                self.mask_to(size);
                self.c.local_set(RES);
                self.store_to_slot(size, RES);
                self.store_lazy(lazy, size, RHS);
            }
            RmwOp::Inc | RmwOp::Dec => {
                let decrement = matches!(operation, RmwOp::Dec);
                self.c.local_get(LHS).i64_const(1).op(if decrement {
                    op::I64_SUB
                } else {
                    op::I64_ADD
                });
                self.mask_to(size);
                self.c.local_set(RES);
                self.store_to_slot(size, RES);
                let lazy = if decrement {
                    LazyFlagsOp::Dec
                } else {
                    LazyFlagsOp::Inc
                };
                self.store_lazy(lazy, size, CARRY);
            }
            RmwOp::Xadd => {
                self.read_reg(named, named_high, size);
                self.c.local_tee(RHS).local_get(LHS).op(op::I64_ADD);
                self.mask_to(size);
                self.c.local_set(RES);
                self.store_to_slot(size, RES);
                self.write_reg(named, named_high, register_write_size, LHS);
                self.store_lazy(LazyFlagsOp::Add, size, RHS);
            }
            RmwOp::Xchg => {
                self.read_reg(named, named_high, size);
                self.c.local_set(RHS);
                self.store_to_slot(size, RHS);
                self.write_reg(named, named_high, register_write_size, LHS);
            }
            RmwOp::Cmpxchg => {
                // The flags of `cmp accumulator, old`.
                self.read_reg(GUEST_RAX, false, size);
                self.c.local_get(LHS).op(op::I64_SUB);
                self.mask_to(size);
                self.c.local_set(RES);
                self.store_lazy(LazyFlagsOp::Sub, size, LHS);
                // Equal, the source is stored; else the accumulator takes the old value and
                // nothing is stored (writing the old value back, as hardware does, would only
                // matter for a write fault, which the write-tag probe already ruled out).
                self.c.local_get(RES).op(op::I64_EQZ).begin_if(BLOCK_VOID);
                self.read_reg(named, named_high, size);
                self.c.local_set(RHS);
                self.store_to_slot(size, RHS);
                self.c.op(op::ELSE);
                self.write_reg(GUEST_RAX, false, register_write_size, LHS);
                self.end();
            }
            RmwOp::BitTest(operation, bit) => {
                self.c
                    .local_get(LHS)
                    .i64_const(bit as i64)
                    .op(op::I64_SHR_U)
                    .i64_const(1)
                    .op(op::I64_AND)
                    .local_set(CARRY);
                self.c.local_get(LHS);
                self.bit_update(operation, |generator| {
                    generator.c.i64_const(1 << bit);
                });
                self.c.local_set(RES);
                self.store_to_slot(size, RES);
                self.set_eflags_bit(CF, CARRY);
            }
        }
        self.c.op(op::ELSE);
        self.helper_in_branch(index as usize, rip);
        self.end();
        self.flags = None;
    }

    /// With the operand on the stack, applies bts (`BIT_SET`), btr (`BIT_RESET`) or btc to it
    /// with the single-bit mask `push_mask` pushes.
    fn bit_update(&mut self, operation: u8, push_mask: impl Fn(&mut Self)) {
        push_mask(self);
        match operation {
            BIT_SET => {
                self.c.op(op::I64_OR);
            }
            BIT_RESET => {
                self.c.i64_const(-1).op(op::I64_XOR).op(op::I64_AND);
            }
            _ => {
                self.c.op(op::I64_XOR);
            }
        }
    }

    /// bt, bts, btr and btc (`operation` 0..3) at 16, 32 and 64 bits without LOCK: CF takes the
    /// selected bit, which the last three then set, clear or flip; every other flag stays (the
    /// interpreter keeps them; the architecture leaves OF/SF/AF/PF undefined and ZF alone), so
    /// the flags are materialized first and CF is replaced in `Cpu::eflags` once the store has
    /// succeeded. With a register offset into memory the operand is the operand-size word at the
    /// address plus the sign-extended offset divided by the width, rounded down, as for a bit
    /// string. Returns true for a store to memory.
    #[allow(clippy::too_many_arguments)]
    fn bit_test(
        &mut self,
        insn: &Insn,
        operation: u8,
        immediate_offset: Option<u32>,
        next: u64,
        index: u32,
        rip: u64,
    ) -> bool {
        let size = insn.opsize;
        let bits = 8 * size as i64;
        let memory = insn.md != MODRM_MOD_REGISTER;
        self.materialize_eflags();
        // SCRATCH = the bit offset, sign-extended
        match immediate_offset {
            Some(offset) => {
                self.c.i64_const(offset as i64);
            }
            None => {
                self.read_reg(insn.reg, false, size);
                if let Some(extend) = sign_extend_opcode(size) {
                    self.c.op(extend);
                }
            }
        }
        self.c.local_set(SCRATCH);
        if memory {
            self.ea(insn, next);
            if immediate_offset.is_none() {
                self.c
                    .local_get(ADDR)
                    .local_get(SCRATCH)
                    .i64_const(bits.trailing_zeros() as i64)
                    .op(op::I64_SHR_S)
                    .i64_const(size.trailing_zeros() as i64)
                    .op(op::I64_SHL)
                    .op(op::I64_ADD);
                // The moved address wraps at the address size too (SDM Vol. 2A, bt).
                self.wrap_to_32_bits();
                self.c.local_set(ADDR);
            }
            self.mem_load(size, false, index, rip, false);
        } else {
            self.read_reg(insn.rm, false, size);
        }
        self.c.local_set(VALUE);
        self.c
            .local_get(SCRATCH)
            .i64_const(bits - 1)
            .op(op::I64_AND)
            .local_set(SCRATCH);
        self.c
            .local_get(VALUE)
            .local_get(SCRATCH)
            .op(op::I64_SHR_U)
            .i64_const(1)
            .op(op::I64_AND)
            .local_set(CARRY);
        let mut stored = false;
        if operation != 0 {
            self.c.local_get(VALUE);
            self.bit_update(operation, |generator| {
                generator.c.i64_const(1).local_get(SCRATCH).op(op::I64_SHL);
            });
            self.c.local_set(SCRATCH_B);
            if memory {
                self.mem_store(size, SCRATCH_B, index, rip, false, None);
                stored = true;
            } else {
                // A 32-bit result, already zero-extended, replaces the register (as a 4-byte
                // `write_reg` does); a 16-bit one is merged into it.
                self.write_reg(insn.rm, false, size, SCRATCH_B);
            }
        }
        self.set_eflags_bit(CF, CARRY);
        self.flags = None;
        stored
    }

    /// div and idiv r/m at 32 and 64 bits: rdx:rax (edx:eax) by r/m, quotient to rax and
    /// remainder to rdx; the flags stay as they are (the interpreter leaves them alone, which
    /// the architecture allows: they are undefined), and so do the fused locals, which this
    /// does not touch. A zero divisor and a quotient that does not fit raise #DE, which the
    /// interpreter does; so does a 64-bit form whose dividend needs 128 bits (rdx not zero for
    /// div, not the sign of rax for idiv), which wasm cannot divide and which compiled code does
    /// not produce (`xor edx, edx` and `cqo` come first). wasm's division traps on a zero
    /// divisor and on `i64::MIN / -1`, which would take the emulator down, so the division
    /// runs with 1 in their place and the result is only kept when neither was the case.
    fn divide(&mut self, insn: &Insn, signed: bool, next: u64, index: u32, rip: u64) {
        let size = insn.opsize;
        let wide = size == 8;
        // VALUE = divisor (a 32-bit idiv's sign-extended), SCRATCH = dividend (the low 64 bits),
        // ADDR = rdx (the high half of the 64-bit forms), SLOT = whether the division would trap
        if insn.md == MODRM_MOD_REGISTER {
            self.read_reg(insn.rm, false, size);
        } else {
            self.operand(insn, next);
            self.mem_load(size, false, index, rip, false);
        }
        if signed && !wide {
            self.c.op(op::I64_EXTEND32_S);
        }
        self.c.local_set(VALUE);
        if wide {
            self.read_reg(GUEST_RAX, false, 8);
            self.c.local_set(SCRATCH);
            self.read_reg(GUEST_RDX, false, 8);
            self.c.local_set(ADDR);
        } else {
            self.read_reg(GUEST_RDX, false, 4);
            self.c.i64_const(LIMB_BITS).op(op::I64_SHL);
            self.read_reg(GUEST_RAX, false, 4);
            self.c.op(op::I64_OR).local_set(SCRATCH);
        }
        self.c.local_get(VALUE).op(op::I64_EQZ);
        if signed {
            self.c
                .local_get(SCRATCH)
                .i64_const(i64::MIN)
                .op(op::I64_EQ)
                .local_get(VALUE)
                .i64_const(-1)
                .op(op::I64_EQ)
                .op(op::I32_AND)
                .op(op::I32_OR);
        }
        self.c.local_set(SLOT);
        // SCRATCH_B = quotient
        self.c
            .local_get(SCRATCH)
            .i64_const(1)
            .local_get(VALUE)
            .local_get(SLOT)
            .op(op::SELECT)
            .op(if signed { op::I64_DIV_S } else { op::I64_DIV_U })
            .local_set(SCRATCH_B);
        self.c.local_get(SLOT).op(op::I32_EQZ);
        if wide {
            self.c.local_get(ADDR);
            if signed {
                self.c
                    .local_get(SCRATCH)
                    .i64_const(SIGN_FILL_SHIFT)
                    .op(op::I64_SHR_S);
            } else {
                self.c.i64_const(0);
            }
            self.c.op(op::I64_EQ);
        } else if signed {
            self.c
                .local_get(SCRATCH_B)
                .op(op::I64_EXTEND32_S)
                .local_get(SCRATCH_B)
                .op(op::I64_EQ);
        } else {
            self.c
                .local_get(SCRATCH_B)
                .i64_const(LIMB_BITS)
                .op(op::I64_SHR_U)
                .op(op::I64_EQZ);
        }
        self.c.op(op::I32_AND).begin_if(BLOCK_VOID);
        // remainder = dividend - quotient * divisor, exact in wrapping arithmetic
        self.c
            .local_get(SCRATCH)
            .local_get(SCRATCH_B)
            .local_get(VALUE)
            .op(op::I64_MUL)
            .op(op::I64_SUB);
        if !wide {
            self.c.i64_const(LOW_DWORD).op(op::I64_AND);
            self.c
                .local_get(SCRATCH_B)
                .i64_const(LOW_DWORD)
                .op(op::I64_AND)
                .local_set(SCRATCH_B);
        }
        self.c.local_set(SCRATCH);
        self.write_reg(GUEST_RAX, false, 8, SCRATCH_B);
        self.write_reg(GUEST_RDX, false, 8, SCRATCH);
        self.c.op(op::ELSE);
        self.helper_in_branch(index as usize, rip);
        self.end();
    }

    /// div and idiv r/m8 (ax by r/m8, quotient to al and remainder to ah) and r/m16 (dx:ax by
    /// r/m16, to ax and dx), merged into the registers' other bits by narrow stores; the flags
    /// and the fused locals stay, as in `divide`. The dividend has at most 32 bits, so the
    /// 64-bit division of the extended operands only traps on a zero divisor: it runs with 1 in
    /// its place, and a zero divisor or a quotient outside the operand width goes to the
    /// interpreter, which raises #DE.
    fn divide_narrow(
        &mut self,
        insn: &Insn,
        size: u8,
        signed: bool,
        next: u64,
        index: u32,
        rip: u64,
    ) {
        let bits = 8 * size as i64;
        let extend = |size: u8| match size {
            1 => op::I64_EXTEND8_S,
            2 => op::I64_EXTEND16_S,
            _ => op::I64_EXTEND32_S,
        };
        // VALUE = divisor, SCRATCH = dividend, SLOT = whether the divisor is zero, SCRATCH_B =
        // quotient
        if insn.md == MODRM_MOD_REGISTER {
            let (reg, high) = Self::named_register(insn, insn.rm, size);
            self.read_reg(reg, high, size);
        } else {
            self.operand(insn, next);
            self.mem_load(size, false, index, rip, false);
        }
        if signed {
            self.c.op(extend(size));
        }
        self.c.local_set(VALUE);
        if size == 1 {
            self.read_reg(GUEST_RAX, false, 2);
            if signed {
                self.c.op(extend(2));
            }
        } else {
            self.read_reg(GUEST_RDX, false, 2);
            self.c.i64_const(16).op(op::I64_SHL);
            self.read_reg(GUEST_RAX, false, 2);
            self.c.op(op::I64_OR);
            if signed {
                self.c.op(extend(4));
            }
        }
        self.c.local_set(SCRATCH);
        self.c.local_get(VALUE).op(op::I64_EQZ).local_set(SLOT);
        self.c
            .local_get(SCRATCH)
            .i64_const(1)
            .local_get(VALUE)
            .local_get(SLOT)
            .op(op::SELECT)
            .op(if signed { op::I64_DIV_S } else { op::I64_DIV_U })
            .local_set(SCRATCH_B);
        self.c.local_get(SLOT).op(op::I32_EQZ);
        if signed {
            self.c
                .local_get(SCRATCH_B)
                .op(extend(size))
                .local_get(SCRATCH_B)
                .op(op::I64_EQ);
        } else {
            self.c
                .local_get(SCRATCH_B)
                .i64_const(bits)
                .op(op::I64_SHR_U)
                .op(op::I64_EQZ);
        }
        self.c.op(op::I32_AND).begin_if(BLOCK_VOID);
        // remainder = dividend - quotient * divisor
        self.c
            .local_get(SCRATCH)
            .local_get(SCRATCH_B)
            .local_get(VALUE)
            .op(op::I64_MUL)
            .op(op::I64_SUB)
            .local_set(SCRATCH);
        if size == 1 {
            self.write_reg(GUEST_RAX, false, 1, SCRATCH_B);
            self.write_reg(GUEST_RAX, true, 1, SCRATCH);
        } else {
            self.write_reg(GUEST_RAX, false, 2, SCRATCH_B);
            self.write_reg(GUEST_RDX, false, 2, SCRATCH);
        }
        self.c.op(op::ELSE);
        self.helper_in_branch(index as usize, rip);
        self.end();
    }

    /// pause: nothing with one vCPU; with more, `helper_pause`, which may ask the block to end
    /// (so the exit check follows). In an SVM guest the interpreter runs it: the intercept and
    /// its pause filter. Touches neither the flags nor the fused locals.
    fn pause(&mut self, index: u32, next: u64, rip: u64) {
        self.svm_guest_running();
        self.c.begin_if(BLOCK_VOID);
        self.helper_in_branch(index as usize, rip);
        self.c.op(op::ELSE);
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, MULTI)
            .begin_if(BLOCK_VOID);
        self.c
            .local_get(CPU)
            .i64_const(0)
            .call_import(import::PAUSE, &self.addrs.calls)
            .op(op::DROP);
        self.translations = [None; TRANSLATION_SLOTS];
        self.vector_clobbering_calls += 1;
        self.end();
        self.end();
        self.smc_check(index, next);
    }

    /// rdtsc, and rdtscp (`with_aux`, which also loads IA32_TSC_AUX into ecx): edx:eax = the TSC
    /// from `helper_rdtsc`, after paying the block's instructions so far (the virtual clock is
    /// the instruction count). CR4.TSD above CPL 0 (#GP) and an SVM guest go to the interpreter.
    fn rdtsc(&mut self, index: usize, with_aux: bool, rip: u64) {
        self.prepay(index);
        self.svm_guest_running();
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, CR4)
            .i64_const(CR4_TSD)
            .op(op::I64_AND)
            .op(op::I64_EQZ)
            .op(op::I32_EQZ);
        self.above_ring0();
        self.c.op(op::I32_AND).op(op::I32_OR).begin_if(BLOCK_VOID);
        self.helper_in_branch(index, rip);
        self.c.op(op::ELSE);
        self.c
            .local_get(CPU)
            .i64_const(0)
            .call_import(import::RDTSC, &self.addrs.calls)
            .local_tee(SCRATCH)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .local_set(VALUE);
        self.write_reg(GUEST_RAX, false, 8, VALUE);
        self.c
            .local_get(SCRATCH)
            .i64_const(LIMB_BITS)
            .op(op::I64_SHR_U)
            .local_set(VALUE);
        self.write_reg(GUEST_RDX, false, 8, VALUE);
        if with_aux {
            self.c
                .local_get(CPU)
                .mem(op::I64_LOAD32_U, TSC_AUX)
                .local_set(VALUE);
            self.write_reg(GUEST_RCX, false, 8, VALUE);
        }
        self.end();
    }

    /// rdpkru: eax = PKRU, edx = 0. Without CR4.PKE (#UD) or with ecx not zero (#GP) the
    /// interpreter runs it.
    fn rdpkru(&mut self, index: usize, rip: u64) {
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, CR4)
            .i64_const(CR4_PKE)
            .op(op::I64_AND)
            .op(op::I64_EQZ)
            .op(op::I32_EQZ);
        self.read_reg(GUEST_RCX, false, 4);
        self.c.op(op::I64_EQZ).op(op::I32_AND).begin_if(BLOCK_VOID);
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD32_U, PKRU)
            .local_set(VALUE);
        self.write_reg(GUEST_RAX, false, 8, VALUE);
        self.c.i64_const(0).local_set(VALUE);
        self.write_reg(GUEST_RDX, false, 8, VALUE);
        self.c.op(op::ELSE);
        self.helper_in_branch(index, rip);
        self.end();
    }

    /// pushf: the flags with RF and VM clear, pushed as 8 bytes, the arithmetic ones
    /// materialized first. An SVM guest goes to the interpreter (its host may intercept pushf).
    fn pushf(&mut self, next: u64, index: u32, rip: u64) {
        self.svm_guest_running();
        self.c.begin_if(BLOCK_VOID);
        self.helper_in_branch(index as usize, rip);
        self.c.op(op::ELSE);
        self.materialize_eflags();
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .i64_const(!PUSHF_CLEARED as i64)
            .op(op::I64_AND)
            .local_set(VALUE);
        self.push_value(next, index, rip);
        self.end();
        self.flags = None;
    }

    /// popf (64-bit, or 32-bit in 32-bit code): the popped image replaces the flags this
    /// privilege may load (IF only at CPL <= IOPL, IOPL only at CPL 0, never RF or VM), as the
    /// interpreter's popf does; it ends the block. An image with TF set, which single-steps the
    /// next instruction, and an SVM guest go to the interpreter (the aarch64 `Gen::popf`).
    fn popf(&mut self, index: u32, rip: u64) {
        let (image, flags, loadable) = (VALUE, SCRATCH, SCRATCH_B);
        self.flush_flags();
        self.flags = None;
        self.svm_guest_running();
        // It may clear AC, which must empty the TLB's `tlb_needs_ac` entries.
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, TLB_HOLDS_AC)
            .op(op::I32_OR);
        self.c.begin_if(BLOCK_VOID);
        self.helper_in_branch(index as usize, rip);
        self.c.op(op::ELSE);
        self.materialize_eflags();
        self.stack_address(0);
        self.stack_load(index, rip);
        self.c.local_set(image);
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .local_set(flags);
        // EFLAGS_ALWAYS_LOADABLE, IF when CPL <= IOPL, IOPL at CPL 0
        self.c
            .i64_const(EFLAGS_ALWAYS_LOADABLE as i64)
            .i64_const(IF as i64)
            .i64_const(0);
        self.c.local_get(CPU).mem(op::I32_LOAD8_U, CPL);
        self.c
            .local_get(flags)
            .i64_const(IOPL_SHIFT)
            .op(op::I64_SHR_U)
            .i64_const(IOPL_MASK)
            .op(op::I64_AND)
            .op(op::I32_WRAP_I64)
            .op(op::I32_LE_U)
            .op(op::SELECT)
            .op(op::I64_OR)
            .i64_const(IOPL as i64)
            .i64_const(0);
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, CPL)
            .op(op::I32_EQZ)
            .op(op::SELECT)
            .op(op::I64_OR)
            .local_set(loadable);
        // (flags & !loadable) | (image & loadable) | RESERVED_ONE
        self.c
            .local_get(flags)
            .local_get(flags)
            .local_get(loadable)
            .op(op::I64_AND)
            .op(op::I64_XOR)
            .local_get(image)
            .local_get(loadable)
            .op(op::I64_AND)
            .op(op::I64_OR)
            .i64_const(RESERVED_ONE as i64)
            .op(op::I64_OR)
            .local_set(flags);
        self.c
            .local_get(flags)
            .i64_const(TF as i64)
            .op(op::I64_AND)
            .op(op::I64_EQZ)
            .begin_if(BLOCK_VOID);
        self.c
            .local_get(CPU)
            .local_get(flags)
            .mem(op::I64_STORE, EFLAGS);
        self.set_rsp(GUEST_RSP, self.stack_slot());
        self.c.op(op::ELSE);
        self.helper_in_branch(index as usize, rip);
        self.end();
        self.end();
    }

    /// cmpxchg8b m64 (`0f c7 /1` without REX.W): edx:eax against the 8 aligned bytes; equal,
    /// they become ecx:ebx and ZF is set, else edx:eax take them (zero-extended) and ZF is
    /// clear, the only flag that changes, so the flags are materialized first. A misaligned
    /// operand and a write-TLB miss go to the interpreter (the aarch64 `Gen::cmpxchg8b`).
    fn cmpxchg8b(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        const OPERAND_BYTES: u8 = 8;
        let (found, expected, half) = (LHS, RHS, SCRATCH);
        self.flush_flags();
        self.flags = None;
        self.materialize_eflags();
        self.ea(insn, next);
        self.c
            .local_get(ADDR)
            .i64_const(OPERAND_BYTES as i64 - 1)
            .op(op::I64_AND)
            .op(op::I64_EQZ);
        // An aligned 8-byte access never crosses a page.
        self.probe_condition(OPERAND_BYTES as u32, true);
        self.c.op(op::I32_AND).begin_if(BLOCK_VOID);
        self.host_address();
        self.c.local_set(SLOT);
        self.c.local_get(SLOT).mem(op::I64_LOAD, 0).local_set(found);
        self.read_reg(GUEST_RDX, false, 4);
        self.c.i64_const(32).op(op::I64_SHL);
        self.read_reg(GUEST_RAX, false, 4);
        self.c.op(op::I64_OR).local_set(expected);
        self.c
            .local_get(found)
            .local_get(expected)
            .op(op::I64_EQ)
            .op(op::I64_EXTEND_I32_U)
            .local_tee(CARRY)
            .op(op::I32_WRAP_I64)
            .begin_if(BLOCK_VOID);
        self.c.local_get(SLOT);
        self.read_reg(GUEST_RCX, false, 4);
        self.c.i64_const(32).op(op::I64_SHL);
        self.read_reg(GUEST_RBX, false, 4);
        self.c.op(op::I64_OR).mem(op::I64_STORE, 0);
        self.c.op(op::ELSE);
        self.c
            .local_get(found)
            .i64_const(LOW_DWORD)
            .op(op::I64_AND)
            .local_set(half);
        self.write_reg(GUEST_RAX, false, 8, half);
        self.c
            .local_get(found)
            .i64_const(32)
            .op(op::I64_SHR_U)
            .local_set(half);
        self.write_reg(GUEST_RDX, false, 8, half);
        self.end();
        self.set_eflags_bit(ZF, CARRY);
        self.c.op(op::ELSE);
        self.helper_in_branch(index as usize, rip);
        self.end();
        self.flags = None;
    }

    /// sti at CPL <= IOPL: nothing when IF is set, else `helper_sti`, which may ask the block to
    /// end here (the exit check follows). Above IOPL (#GP, or VME/PVI's virtual flag) the
    /// interpreter runs it.
    fn sti(&mut self, index: u32, next: u64, rip: u64) {
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .local_set(VALUE);
        self.c.local_get(CPU).mem(op::I32_LOAD8_U, CPL);
        self.c
            .local_get(VALUE)
            .i64_const(IOPL_SHIFT)
            .op(op::I64_SHR_U)
            .i64_const(IOPL_MASK)
            .op(op::I64_AND)
            .op(op::I32_WRAP_I64)
            .op(op::I32_LE_U)
            .begin_if(BLOCK_VOID);
        self.c
            .local_get(VALUE)
            .i64_const(IF as i64)
            .op(op::I64_AND)
            .op(op::I64_EQZ)
            .begin_if(BLOCK_VOID);
        let ends_block = if self.last { STI_ENDS_BLOCK } else { 0 };
        self.c
            .local_get(CPU)
            .i64_const(ends_block as i64)
            .call_import(import::STI, &self.addrs.calls)
            .op(op::DROP);
        self.translations = [None; TRANSLATION_SLOTS];
        self.vector_clobbering_calls += 1;
        self.end();
        self.c.op(op::ELSE);
        self.helper_in_branch(index as usize, rip);
        self.end();
        self.smc_check(index, next);
    }

    /// swapgs, clac, stac or cli, inline at CPL 0. At any other CPL (or, for cli, CPL > IOPL,
    /// which CPL 0 never is) the interpreter raises #GP or #UD. None of the four can be
    /// intercepted by an SVM guest's host, so a nested guest runs them here too.
    fn ring0_system(&mut self, insn: &Insn, index: u32, rip: u64) {
        const GS_BASE: u32 = SEG_BASE + SEG_SIZE * SEG_GS as u32;
        self.above_ring0();
        // clac also goes out of line while the TLB holds translations only AC allows.
        if insn.op == 0x101 && insn.modrm == MODRM_CLAC {
            self.c
                .local_get(CPU)
                .mem(op::I32_LOAD8_U, TLB_HOLDS_AC)
                .op(op::I32_OR);
        }
        self.c.op(op::I32_EQZ).begin_if(BLOCK_VOID);
        if insn.op == 0x101 && insn.modrm == MODRM_SWAPGS {
            self.c
                .local_get(CPU)
                .mem(op::I64_LOAD, GS_BASE)
                .local_set(VALUE);
            self.c
                .local_get(CPU)
                .local_get(CPU)
                .mem(op::I64_LOAD, KGSBASE)
                .mem(op::I64_STORE, GS_BASE);
            self.c
                .local_get(CPU)
                .local_get(VALUE)
                .mem(op::I64_STORE, KGSBASE);
        } else {
            self.c
                .local_get(CPU)
                .local_get(CPU)
                .mem(op::I64_LOAD, EFLAGS);
            match (insn.op, insn.modrm) {
                (0xfa, _) => self.c.i64_const(!IF as i64).op(op::I64_AND),
                (_, MODRM_CLAC) => self.c.i64_const(!AC as i64).op(op::I64_AND),
                _ => self.c.i64_const(AC as i64).op(op::I64_OR),
            };
            self.c.mem(op::I64_STORE, EFLAGS);
        }
        self.c.op(op::ELSE);
        self.helper_in_branch(index as usize, rip);
        self.end();
    }

    /// kortest (`or`) and ktest k1, k2 at 8, 16, 32 or 64 bits (66 and VEX.W pick the width):
    /// ZF and CF from the opmask registers, the other arithmetic flags clear, written straight
    /// into `Cpu::eflags` with `lazy_op` set to `Eflags`. Behind the AVX-512 state gate.
    fn opmask_test(&mut self, insn: &Insn, or: bool, index: usize, rip: u64) {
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
        } as i64;
        let gated = self.vector_gate(Some(VectorGate::Avx512));
        if gated {
            self.c.begin_if(BLOCK_VOID);
        }
        let opmask = |register: u8| OPMASK + OPMASK_SIZE * (register & OPMASK_REGISTER_MASK) as u32;
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, opmask(insn.reg))
            .i64_const(full)
            .op(op::I64_AND)
            .local_set(VALUE);
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, opmask(insn.rm))
            .i64_const(full)
            .op(op::I64_AND)
            .local_set(SCRATCH);
        // SCRATCH_B = ZF, CARRY = CF
        if or {
            // ZF: k1 | k2 is zero; CF: it is all ones
            self.c
                .local_get(VALUE)
                .local_get(SCRATCH)
                .op(op::I64_OR)
                .local_tee(SCRATCH_B)
                .i64_const(full)
                .op(op::I64_EQ)
                .op(op::I64_EXTEND_I32_U)
                .local_set(CARRY);
            self.c
                .local_get(SCRATCH_B)
                .op(op::I64_EQZ)
                .op(op::I64_EXTEND_I32_U)
                .local_set(SCRATCH_B);
        } else {
            // ZF: k1 & k2 is zero; CF: !k1 & k2 is
            self.c
                .local_get(VALUE)
                .local_get(SCRATCH)
                .op(op::I64_AND)
                .op(op::I64_EQZ)
                .op(op::I64_EXTEND_I32_U)
                .local_set(SCRATCH_B);
            self.c
                .local_get(VALUE)
                .i64_const(-1)
                .op(op::I64_XOR)
                .local_get(SCRATCH)
                .op(op::I64_AND)
                .op(op::I64_EQZ)
                .op(op::I64_EXTEND_I32_U)
                .local_set(CARRY);
        }
        self.c
            .local_get(CPU)
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .i64_const(!ARITH as i64)
            .op(op::I64_AND)
            .local_get(SCRATCH_B)
            .i64_const(ZF.trailing_zeros() as i64)
            .op(op::I64_SHL)
            .op(op::I64_OR)
            .local_get(CARRY)
            .i64_const(CF.trailing_zeros() as i64)
            .op(op::I64_SHL)
            .op(op::I64_OR)
            .mem(op::I64_STORE, EFLAGS);
        self.c
            .local_get(CPU)
            .i64_const(LazyFlagsOp::Eflags as i64)
            .mem(op::I64_STORE8, LAZY_OP);
        if gated {
            self.c.op(op::ELSE);
            self.helper_in_branch(index, rip);
            self.end();
        }
        self.flags = None;
    }

    /// vzeroupper (`all` false: bits 511:128 of zmm0-15) and vzeroall (all of them), behind the
    /// AVX state gate.
    fn vzero(&mut self, all: bool, index: usize, rip: u64) {
        let gated = self.vector_gate(Some(VectorGate::Avx));
        if gated {
            self.c.begin_if(BLOCK_VOID);
        }
        let first_lane = if all { 0 } else { 1 };
        self.uses_vector_cache = true;
        for register in 0..VZERO_REGISTERS {
            for lane in first_lane..VECTOR_LANES {
                self.forget_lane(vector_lane_offset(register, lane) as u32);
                for half in [0, HALF_LANE_BYTES] {
                    self.c.local_get(CPU).i64_const(0).mem(
                        op::I64_STORE,
                        vector_lane_offset(register, lane) as u32 + half,
                    );
                }
            }
        }
        if gated {
            self.c.op(op::ELSE);
            self.helper_in_branch(index, rip);
            self.end();
        }
    }

    /// cmpxchg16b, with or without LOCK (the vCPUs take turns on one thread: see `memory_rmw`):
    /// rdx:rax against the 16 aligned bytes; equal, they become rcx:rbx and ZF is set, else
    /// rdx:rax takes them and ZF is clear (the only flag that changes, so the flags are
    /// materialized first). A misaligned operand (#GP) and a write-TLB miss go to the
    /// interpreter.
    fn cmpxchg16b(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        self.materialize_eflags();
        self.ea(insn, next);
        self.c
            .local_get(ADDR)
            .i64_const(DOUBLE_QUADWORD_BYTES as i64 - 1)
            .op(op::I64_AND)
            .op(op::I64_EQZ);
        // An aligned 16-byte access never crosses a page, so the probe's one entry covers it.
        self.probe_condition(DOUBLE_QUADWORD_BYTES as u32, true);
        self.c.op(op::I32_AND).begin_if(BLOCK_VOID);
        self.host_address();
        self.c.local_set(SLOT);
        self.c.local_get(SLOT).mem(op::I64_LOAD, 0).local_set(LHS);
        self.c
            .local_get(SLOT)
            .mem(op::I64_LOAD, HALF_LANE_BYTES)
            .local_set(RHS);
        self.c.local_get(LHS);
        self.read_reg(GUEST_RAX, false, 8);
        self.c.op(op::I64_EQ).local_get(RHS);
        self.read_reg(GUEST_RDX, false, 8);
        self.c
            .op(op::I64_EQ)
            .op(op::I32_AND)
            .op(op::I64_EXTEND_I32_U)
            .local_tee(CARRY)
            .op(op::I32_WRAP_I64)
            .begin_if(BLOCK_VOID);
        self.c.local_get(SLOT);
        self.read_reg(GUEST_RBX, false, 8);
        self.c.mem(op::I64_STORE, 0).local_get(SLOT);
        self.read_reg(GUEST_RCX, false, 8);
        self.c.mem(op::I64_STORE, HALF_LANE_BYTES);
        self.c.op(op::ELSE);
        self.write_reg(GUEST_RAX, false, 8, LHS);
        self.write_reg(GUEST_RDX, false, 8, RHS);
        self.end();
        self.set_eflags_bit(ZF, CARRY);
        self.c.op(op::ELSE);
        self.helper_in_branch(index as usize, rip);
        self.end();
        self.flags = None;
    }

    /// Whether `mmx` lowers `form` here: the lane forms need SIMD and a lane operation
    /// `lane_alu` has.
    fn mmx_form_inline(&self, form: MmxForm) -> bool {
        match form {
            MmxForm::Alu(alu) => {
                self.addrs.simd
                    && (single_lane_op(alu.op, alu.lane_log2).is_some()
                        || alu.op == VectorOp::AndNot
                        || (matches!(
                            alu.op,
                            VectorOp::MultiplyHighSigned | VectorOp::MultiplyHighUnsigned
                        ) && alu.lane_log2 == 1))
            }
            MmxForm::UnpackLow(_) => self.addrs.simd,
            _ => true,
        }
    }

    /// An `MmxForm`, as in `emit.rs`: the mm register is the low 8 bytes of a `Cpu::st` entry
    /// and goes through an i64; the lane forms splat it into `VECTOR_FIRST` and the source into
    /// `VECTOR_SECOND` and keep the low quadword of the result. `pshufw` picks its words with
    /// i64 shifts. The vector cache holds xmm registers only and stays.
    fn mmx(&mut self, insn: &Insn, form: MmxForm, next: u64, index: usize, rip: u64) {
        const MMX_REGISTER_MASK: u8 = 7;
        const X87_REGISTER_BYTES: u32 = 10;
        const QUADWORD_BYTES: u32 = 8;
        const MMX_EXPONENT_FIELD: i64 = 0xffff;
        const FSW_TOP_MASK: i64 = 7 << 11;
        const ALL_X87_REGISTERS_VALID: i64 = 0xff;
        const WORD_BITS: i64 = 16;
        const WORD_MASK: i64 = 0xffff;
        let mm = |reg: u8| ST + X87_REGISTER_BYTES * (reg & MMX_REGISTER_MASK) as u32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let bytes = form.memory_bytes(insn);
        let stores = memory && form.stores();
        let opened = self.begin_vector_access(
            insn,
            bytes as u32,
            false,
            stores,
            Some(VectorGate::Mmx),
            next,
        );
        // Pushes the r/m operand, zero-extended: memory, an mm register, or for `FromGeneral`
        // a general register.
        let push_source = |this: &mut Self| {
            if memory {
                this.c.local_get(SLOT).mem(load_opcode(bytes, false), 0);
            } else if form == MmxForm::FromGeneral {
                this.read_reg(insn.rm, false, bytes);
            } else {
                this.c.local_get(CPU).mem(op::I64_LOAD, mm(insn.rm));
            }
        };
        let mut written = None;
        match form {
            MmxForm::Load | MmxForm::FromGeneral => {
                push_source(self);
                written = Some(insn.reg);
            }
            MmxForm::Store if memory => {
                self.c.local_get(SLOT);
                self.c.local_get(CPU).mem(op::I64_LOAD, mm(insn.reg));
                self.c.mem(op::I64_STORE, 0);
            }
            MmxForm::ToGeneral if memory => {
                self.c.local_get(SLOT);
                self.c.local_get(CPU).mem(op::I64_LOAD, mm(insn.reg));
                self.c.mem(memory_store_opcode(bytes), 0);
            }
            MmxForm::Store => {
                self.c.local_get(CPU).mem(op::I64_LOAD, mm(insn.reg));
                written = Some(insn.rm);
            }
            MmxForm::ToGeneral => {
                // A 32-bit write clears the upper half.
                self.c
                    .local_get(CPU)
                    .mem(load_opcode(bytes, false), mm(insn.reg))
                    .local_set(VALUE);
                self.write_reg(insn.rm, false, 8, VALUE);
            }
            MmxForm::Alu(_) | MmxForm::UnpackLow(_) => {
                self.vector_locals = true;
                self.c
                    .local_get(CPU)
                    .mem(op::I64_LOAD, mm(insn.reg))
                    .simd(simd::I64X2_SPLAT)
                    .local_set(VECTOR_FIRST);
                push_source(self);
                self.c.simd(simd::I64X2_SPLAT).local_set(VECTOR_SECOND);
                match form {
                    MmxForm::Alu(alu) => self.lane_alu(alu.op, alu.lane_log2),
                    // The low halves interleaved, an element of the first operand first: with
                    // `n`-byte elements, result byte `b` is byte `b % n` of element `b / 2n`
                    // of the first operand (`b / n` even) or of the second (odd, 16 on).
                    MmxForm::UnpackLow(lane_log2) => {
                        let width = 1usize << lane_log2;
                        let lanes = core::array::from_fn(|byte| {
                            let element = byte / (2 * width);
                            let second = (byte / width) % 2 == 1;
                            (u8::from(second) * 16) + (element * width + byte % width) as u8
                        });
                        self.c
                            .local_get(VECTOR_FIRST)
                            .local_get(VECTOR_SECOND)
                            .shuffle(lanes);
                    }
                    _ => unreachable!(),
                }
                self.c.extract_lane(simd::I64X2_EXTRACT_LANE, 0);
                written = Some(insn.reg);
            }
            MmxForm::ShuffleWords => {
                push_source(self);
                self.c.local_set(VALUE);
                let selectors = insn.imm as u8 as i64;
                for word in 0..4 {
                    let selected = (selectors >> (2 * word)) & 3;
                    self.c
                        .local_get(VALUE)
                        .i64_const(WORD_BITS * selected)
                        .op(op::I64_SHR_U)
                        .i64_const(WORD_MASK)
                        .op(op::I64_AND)
                        .i64_const(WORD_BITS * word)
                        .op(op::I64_SHL);
                    if word > 0 {
                        self.c.op(op::I64_OR);
                    }
                }
                written = Some(insn.reg);
            }
        }
        if let Some(reg) = written {
            self.c.local_set(VALUE);
            self.c
                .local_get(CPU)
                .local_get(VALUE)
                .mem(op::I64_STORE, mm(reg));
            self.c
                .local_get(CPU)
                .i64_const(MMX_EXPONENT_FIELD)
                .mem(op::I64_STORE16, mm(reg) + QUADWORD_BYTES);
        }
        // MMX state: TOP = 0 and every tag valid (`Cpu::mmx_enter`), after the memory access.
        self.c
            .local_get(CPU)
            .local_get(CPU)
            .mem(op::I64_LOAD16_U, FSW)
            .i64_const(!FSW_TOP_MASK)
            .op(op::I64_AND)
            .mem(op::I64_STORE16, FSW);
        self.c
            .local_get(CPU)
            .i64_const(ALL_X87_REGISTERS_VALID)
            .mem(op::I64_STORE16, FTW);
        self.uses_vector_cache = true;
        self.end_vector_access(opened, index, rip);
    }

    /// A `PartialMove`: 4 or 8 bytes between part of an xmm register and memory (one access
    /// through the TLB probe, at any alignment that stays in the page) or another xmm register,
    /// behind the SSE gate.
    fn partial_move(&mut self, insn: &Insn, form: PartialMove, next: u64, index: usize, rip: u64) {
        let xmm = |register: u8| vector_lane_offset(register, 0) as u32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let bytes = form.bytes;
        let part = xmm(insn.reg) + form.offset as u32;
        let opened =
            self.begin_vector_access(insn, bytes as u32, false, form.from_register, None, next);
        self.uses_vector_cache = true;
        if form.from_register {
            if memory {
                self.c.local_get(SLOT);
            } else {
                self.c.local_get(CPU);
            }
            self.push_register_part(insn.reg, form.offset as u32, bytes);
            // after the read, which may have cached the same lane (`rm` = `reg`)
            if !memory {
                self.forget_lane(xmm(insn.rm));
            }
            let at = if memory { 0 } else { xmm(insn.rm) };
            self.c.mem(memory_store_opcode(bytes), at);
        } else {
            self.c.local_get(CPU);
            if memory {
                self.c.local_get(SLOT).mem(load_opcode(bytes, false), 0);
            } else {
                self.push_register_part(insn.rm, 0, bytes);
            }
            // a zero-extending move of the low part makes the whole lane: written through
            if form.zero_rest && form.offset == 0 && self.addrs.simd {
                self.low_quadword_lane();
                self.store_lane(xmm(insn.reg));
                self.end_vector_access(opened, index, rip);
                return;
            }
            self.forget_lane(xmm(insn.reg));
            self.c.mem(memory_store_opcode(bytes), part);
            if form.zero_rest {
                if bytes == 4 {
                    self.c
                        .local_get(CPU)
                        .i64_const(0)
                        .mem(memory_store_opcode(4), part + 4);
                }
                self.c
                    .local_get(CPU)
                    .i64_const(0)
                    .mem(op::I64_STORE, xmm(insn.reg) + HALF_LANE_BYTES);
            }
        }
        self.end_vector_access(opened, index, rip);
    }

    /// Pushes the r/m operand of a BMI-style instruction at its operand size, zero-extended.
    fn bmi_source(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        if insn.md == MODRM_MOD_REGISTER {
            self.read_reg(insn.rm, false, insn.opsize);
        } else {
            self.operand(insn, next);
            self.mem_load(insn.opsize, false, index, rip, false);
        }
    }

    /// shlx/shrx/sarx: ModRM.reg = r/m shifted by the count in vvvv, modulo the width. No flags,
    /// so the fused locals stay as they are and are not touched.
    fn bmi_shift(&mut self, insn: &Insn, kind: ShiftKind, next: u64, index: u32, rip: u64) {
        let size = insn.opsize;
        self.bmi_source(insn, next, index, rip);
        if kind == ShiftKind::Sar && size == 4 {
            self.c.op(op::I64_EXTEND32_S);
        }
        self.read_reg(insn.vex_v, false, 8);
        self.c.i64_const(8 * size as i64 - 1).op(op::I64_AND);
        self.c.op(match kind {
            ShiftKind::Shl => op::I64_SHL,
            ShiftKind::Shr => op::I64_SHR_U,
            ShiftKind::Sar => op::I64_SHR_S,
        });
        self.mask_to(size);
        self.c.local_set(VALUE);
        self.write_reg(insn.reg, false, 8, VALUE);
    }

    /// bzhi: ModRM.reg = r/m with the bits from index (vvvv bits 7:0) up cleared; an index at or
    /// above the width leaves it whole and sets CF. SF/ZF/PF follow the result, OF and AF clear:
    /// `LazyFlagsOp::SzpCfOf` with CF in the packed word.
    fn bzhi(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        let size = insn.opsize;
        self.bmi_source(insn, next, index, rip);
        self.c.local_set(VALUE);
        self.read_reg(insn.vex_v, false, 8);
        self.c
            .i64_const(BZHI_INDEX_MASK)
            .op(op::I64_AND)
            .local_set(SCRATCH);
        // CF = index >= width; the mask is then all ones (wasm would shift by index modulo 64).
        self.c
            .local_get(SCRATCH)
            .i64_const(8 * size as i64)
            .op(op::I64_GE_U)
            .op(op::I64_EXTEND_I32_U)
            .local_set(SCRATCH_B);
        self.c
            .local_get(VALUE)
            .local_get(VALUE)
            .i64_const(1)
            .local_get(SCRATCH)
            .op(op::I64_SHL)
            .i64_const(1)
            .op(op::I64_SUB)
            .op(op::I64_AND)
            .local_get(SCRATCH_B)
            .op(op::I32_WRAP_I64)
            .op(op::SELECT)
            .local_set(RES);
        self.write_reg(insn.reg, false, 8, RES);
        self.store_lazy(LazyFlagsOp::SzpCfOf, size, SCRATCH_B);
        self.flags = None;
    }

    /// rorx: ModRM.reg = r/m rotated right by imm8 modulo the width. No flags, so the fused
    /// locals stay as they are. A 32-bit rotate has to be an i32 one: i64.rotr would bring the
    /// low bits round into bits 63:32.
    fn rorx(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        let size = insn.opsize;
        let count = insn.imm & (8 * size as i64 - 1);
        self.bmi_source(insn, next, index, rip);
        if size == 8 {
            self.c.i64_const(count).op(op::I64_ROTR);
        } else {
            self.c
                .op(op::I32_WRAP_I64)
                .i32_const(count as i32)
                .op(op::I32_ROTR)
                .op(op::I64_EXTEND_I32_U);
        }
        self.c.local_set(VALUE);
        self.write_reg(insn.reg, false, 8, VALUE);
    }

    /// andn: ModRM.reg = r/m & !vvvv, flags from the result with CF and OF clear.
    fn andn(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        let size = insn.opsize;
        self.bmi_source(insn, next, index, rip);
        self.read_reg(insn.vex_v, false, size);
        self.c
            .i64_const(-1)
            .op(op::I64_XOR)
            .op(op::I64_AND)
            .local_set(RES);
        self.c.i64_const(0).local_set(SCRATCH_B);
        self.write_reg(insn.reg, false, 8, RES);
        self.store_lazy(LazyFlagsOp::SzpCfOf, size, SCRATCH_B);
        self.flags = None;
    }

    /// blsr, blsmsk and blsi (`group` 1, 2 and 3): vvvv = r/m with its lowest set bit cleared,
    /// the mask up to and including it, or just it. Flags from the result; CF is set when the
    /// source is zero (blsr, blsmsk) or not zero (blsi).
    fn lowest_set_bit(&mut self, insn: &Insn, group: u8, next: u64, index: u32, rip: u64) {
        let size = insn.opsize;
        self.bmi_source(insn, next, index, rip);
        self.c.local_tee(VALUE).op(op::I64_EQZ);
        if group == BMI_GROUP_BLSI {
            self.c.op(op::I32_EQZ);
        }
        self.c.op(op::I64_EXTEND_I32_U).local_set(SCRATCH_B);
        self.c.local_get(VALUE);
        if group == BMI_GROUP_BLSI {
            self.c.i64_const(0).local_get(VALUE).op(op::I64_SUB);
        } else {
            self.c.local_get(VALUE).i64_const(1).op(op::I64_SUB);
        }
        self.c.op(if group == BMI_GROUP_BLSMSK {
            op::I64_XOR
        } else {
            op::I64_AND
        });
        self.mask_to(size);
        self.c.local_set(RES);
        self.write_reg(insn.vex_v, false, 8, RES);
        self.store_lazy(LazyFlagsOp::SzpCfOf, size, SCRATCH_B);
        self.flags = None;
    }

    /// bsf, bsr, tzcnt and lzcnt of a 32- or 64-bit operand. tzcnt/lzcnt write the count (the
    /// width for a zero source) with CF = (source is zero) and SF/ZF/PF from the count; bsf/bsr
    /// leave the whole destination alone for a zero source, else write the bit index, and take
    /// SF/ZF/PF from the source with CF clear. Both are `LazyFlagsOp::SzpCfOf`, which is what the
    /// interpreter leaves (every flag but ZF is undefined for bsf/bsr, and QEMU does the same).
    fn bit_scan(&mut self, insn: &Insn, scan: BitScan, next: u64, index: u32, rip: u64) {
        let size = insn.opsize;
        self.bmi_source(insn, next, index, rip);
        self.c.local_set(VALUE);
        // The count instructions of the operand's own width: i32.clz/ctz of zero is 32.
        let count = |generator: &mut Self, leading: bool| {
            generator.c.local_get(VALUE);
            if size == 8 {
                generator
                    .c
                    .op(if leading { op::I64_CLZ } else { op::I64_CTZ });
            } else {
                generator
                    .c
                    .op(op::I32_WRAP_I64)
                    .op(if leading { op::I32_CLZ } else { op::I32_CTZ })
                    .op(op::I64_EXTEND_I32_U);
            }
        };
        match scan {
            BitScan::Tzcnt | BitScan::Lzcnt => {
                count(self, scan == BitScan::Lzcnt);
                self.c.local_set(RES);
                self.c
                    .local_get(VALUE)
                    .op(op::I64_EQZ)
                    .op(op::I64_EXTEND_I32_U)
                    .local_set(SCRATCH_B);
                self.write_reg(insn.reg, false, 8, RES);
            }
            BitScan::Bsf | BitScan::Bsr => {
                if scan == BitScan::Bsf {
                    count(self, false);
                } else {
                    self.c.i64_const(8 * size as i64 - 1);
                    count(self, true);
                    self.c.op(op::I64_SUB);
                }
                self.read_reg(insn.reg, false, 8);
                self.c
                    .local_get(VALUE)
                    .op(op::I64_EQZ)
                    .op(op::I32_EQZ)
                    .op(op::SELECT)
                    .local_set(SCRATCH);
                self.write_reg(insn.reg, false, 8, SCRATCH);
                // SzpCfOf of the source with CF = OF = 0
                self.c.local_get(VALUE).local_set(RES);
                self.c.i64_const(0).local_set(SCRATCH_B);
            }
        }
        self.store_lazy(LazyFlagsOp::SzpCfOf, size, SCRATCH_B);
        self.flags = None;
    }

    /// popcnt of a 32- or 64-bit operand (`bmi_source` leaves it zero-extended, so `i64.popcnt`
    /// counts the operand alone). As on the native backends the flags (all clear but ZF, for a
    /// zero source) go straight into `Cpu::eflags`: no lazy record has them.
    fn popcnt(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        self.bmi_source(insn, next, index, rip);
        self.c.op(op::I64_POPCNT).local_set(VALUE);
        self.write_reg(insn.reg, false, insn.opsize, VALUE);
        self.only_zero_flag(VALUE);
    }

    /// crc32 r, r/m: wasm has no CRC instruction, so the source goes through the reflected
    /// CRC-32C tables (`Addrs::crc32c_tables`): a byte or word a byte at a time,
    /// `crc = table0[(crc ^ byte) & 0xff] ^ crc >> 8`, and each 32-bit half of a wider source in
    /// one step, `w = crc ^ half; crc = table3[w & 0xff] ^ table2[w >> 8 & 0xff] ^ ...`, four
    /// lookups that do not wait on each other. The CRC runs in the i32 local `SLOT` (free once
    /// the load is done): i64 arithmetic with a wrap per byte made the chain slower than the
    /// interpreter's. The 32-bit result zero-extends into the destination; no flags change.
    fn crc32(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        const TABLE_ENTRY_SHIFT: i32 = 2;
        const TABLE_BYTES: u32 = 256 * 4;
        const WORD_BYTES: u8 = 4;
        let size = if insn.op == CRC32_BYTE {
            1
        } else {
            insn.opsize
        };
        if insn.md == MODRM_MOD_REGISTER {
            let (reg, high) = Self::named_register(insn, insn.rm, size);
            self.read_reg(reg, high, size);
        } else {
            self.operand(insn, next);
            self.mem_load(size, false, index, rip, false);
        }
        self.c.local_set(VALUE);
        self.read_reg(insn.reg, false, 4);
        self.c.op(op::I32_WRAP_I64).local_set(SLOT);
        // The source bits from `shift` up, as an i32.
        let source_from = |generator: &mut Self, shift: i64| {
            generator.c.local_get(VALUE);
            if shift > 0 {
                generator.c.i64_const(shift).op(op::I64_SHR_U);
            }
            generator.c.op(op::I32_WRAP_I64);
        };
        // Entry `(w >> shift) & 0xff` of table `table`, with `w` in `SLOT`.
        let lookup = |generator: &mut Self, table: u32, shift: i32| {
            generator.c.local_get(SLOT);
            if shift > 0 {
                generator.c.i32_const(shift).op(op::I32_SHR_U);
            }
            generator
                .c
                .i32_const(u8::MAX as i32)
                .op(op::I32_AND)
                .i32_const(TABLE_ENTRY_SHIFT)
                .op(op::I32_SHL)
                .mem(
                    op::I32_LOAD,
                    generator.addrs.crc32c_tables + table * TABLE_BYTES,
                );
        };
        if size >= WORD_BYTES {
            for word in 0..(size / WORD_BYTES) as i64 {
                self.c.local_get(SLOT);
                source_from(self, 32 * word);
                self.c.op(op::I32_XOR).local_set(SLOT);
                // The lowest byte has the most bytes after it, so the highest table.
                for byte in 0..WORD_BYTES as u32 {
                    lookup(self, WORD_BYTES as u32 - 1 - byte, 8 * byte as i32);
                    if byte > 0 {
                        self.c.op(op::I32_XOR);
                    }
                }
                self.c.local_set(SLOT);
            }
        } else {
            for byte in 0..size as i64 {
                // Only this byte goes in: the bits above it are still to come and would
                // otherwise spoil `crc >> 8`.
                self.c.local_get(SLOT);
                source_from(self, 8 * byte);
                self.c
                    .i32_const(u8::MAX as i32)
                    .op(op::I32_AND)
                    .op(op::I32_XOR)
                    .local_set(SLOT);
                lookup(self, 0, 0);
                self.c
                    .local_get(SLOT)
                    .i32_const(8)
                    .op(op::I32_SHR_U)
                    .op(op::I32_XOR)
                    .local_set(SLOT);
            }
        }
        self.c
            .local_get(SLOT)
            .op(op::I64_EXTEND_I32_U)
            .local_set(SCRATCH);
        self.write_reg(insn.reg, false, 8, SCRATCH);
    }

    /// The flags of popcnt and bextr: ZF from the local `result`, every other arithmetic flag
    /// clear. No lazy record makes a zero result with PF clear, so they go straight into
    /// `Cpu::eflags`.
    fn only_zero_flag(&mut self, result: u32) {
        self.c
            .local_get(CPU)
            .local_get(CPU)
            .mem(op::I64_LOAD, EFLAGS)
            .i64_const(!ARITH as i64)
            .op(op::I64_AND)
            .local_get(result)
            .op(op::I64_EQZ)
            .op(op::I64_EXTEND_I32_U)
            .i64_const(ZF.trailing_zeros() as i64)
            .op(op::I64_SHL)
            .op(op::I64_OR)
            .mem(op::I64_STORE, EFLAGS);
        self.c
            .local_get(CPU)
            .i64_const(LazyFlagsOp::Eflags as i64)
            .mem(op::I64_STORE8, LAZY_OP);
        self.flags = None;
    }

    /// bextr: ModRM.reg = r/m shifted right by start (vvvv bits 7:0) with only its low length
    /// (vvvv bits 15:8) bits kept. wasm shifts modulo 64, so a start of 64 or more (zero) and a
    /// length of 64 or more (everything) are selected in. Only ZF can be set.
    fn bextr(&mut self, insn: &Insn, next: u64, index: u32, rip: u64) {
        self.bmi_source(insn, next, index, rip);
        self.c.local_set(VALUE);
        self.read_reg(insn.vex_v, false, 8);
        self.c
            .local_tee(SCRATCH_B)
            .i64_const(BEXTR_FIELD_MASK as i64)
            .op(op::I64_AND)
            .local_set(SCRATCH);
        // VALUE = start < 64 ? VALUE >> start : 0
        self.c
            .local_get(VALUE)
            .local_get(SCRATCH)
            .op(op::I64_SHR_U)
            .i64_const(0)
            .local_get(SCRATCH)
            .i64_const(u64::BITS as i64)
            .op(op::I64_LT_U)
            .op(op::SELECT)
            .local_set(VALUE);
        // SCRATCH = length; RES = length < 64 ? VALUE & ((1 << length) - 1) : VALUE
        self.c
            .local_get(SCRATCH_B)
            .i64_const(BEXTR_LENGTH_SHIFT as i64)
            .op(op::I64_SHR_U)
            .i64_const(BEXTR_FIELD_MASK as i64)
            .op(op::I64_AND)
            .local_set(SCRATCH);
        self.c
            .local_get(VALUE)
            .i64_const(1)
            .local_get(SCRATCH)
            .op(op::I64_SHL)
            .i64_const(1)
            .op(op::I64_SUB)
            .op(op::I64_AND)
            .local_get(VALUE)
            .local_get(SCRATCH)
            .i64_const(u64::BITS as i64)
            .op(op::I64_LT_U)
            .op(op::SELECT)
            .local_set(RES);
        self.write_reg(insn.reg, false, 8, RES);
        self.only_zero_flag(RES);
    }

    /// `shld`/`shrd r/m, r, imm8` at 32 and 64 bits with a count of 1 to the width minus 1 (a
    /// masked immediate of zero changes nothing and stays in the interpreter), or by CL. CF is
    /// the last bit shifted out of r/m, OF is set when the sign changed.
    #[allow(clippy::too_many_arguments)]
    fn double_shift(
        &mut self,
        insn: &Insn,
        left: bool,
        dst: Dst,
        count: Option<u32>,
        next: u64,
        index: u32,
        rip: u64,
    ) {
        let size = insn.opsize;
        let bits = 8 * size as i64;
        self.load_dst(insn, dst, LHS, size, next, index, rip);
        self.read_reg(insn.reg, false, size);
        self.c.local_set(RHS);
        // A CL count goes in `CARRY`, masked as x86 masks it, as `rotate` keeps its count (the
        // pending inc/dec record that uses it was flushed: this is no `keeps_pending_record`
        // instruction). A masked CL count of zero writes the destination back unchanged and
        // records no flags.
        if count.is_none() {
            self.read_reg(GUEST_RCX, false, 8);
            self.c.i64_const(bits - 1).op(op::I64_AND).local_set(CARRY);
        }
        let push_count = |generator: &mut Self| match count {
            Some(count) => {
                generator.c.i64_const(count as i64);
            }
            None => {
                generator.c.local_get(CARRY);
            }
        };
        // RES = left: LHS << n | RHS >> (bits - n); right: LHS >> n | RHS << (bits - n). For a
        // zero count the second shift is by `bits`, which wasm takes modulo 64: a 64-bit operand
        // would OR in RHS itself, so it is selected away below.
        let (dst_op, src_op) = if left {
            (op::I64_SHL, op::I64_SHR_U)
        } else {
            (op::I64_SHR_U, op::I64_SHL)
        };
        self.c.local_get(LHS);
        push_count(self);
        self.c.op(dst_op).local_get(RHS).i64_const(bits);
        push_count(self);
        self.c.op(op::I64_SUB).op(src_op).op(op::I64_OR);
        self.mask_to(size);
        if count.is_none() {
            // `select` keeps the shifted value when the count is not zero, else the original.
            self.c
                .local_get(LHS)
                .local_get(CARRY)
                .op(op::I64_EQZ)
                .op(op::I32_EQZ)
                .op(op::SELECT);
        }
        self.c.local_set(RES);
        // SCRATCH_B = CF | OF << 1, OF = MSB(result ^ original); CF is bit bits - n (left) or
        // n - 1 (right) of the original.
        self.c.local_get(LHS);
        if left {
            self.c.i64_const(bits);
            push_count(self);
            self.c.op(op::I64_SUB);
        } else {
            push_count(self);
            self.c.i64_const(1).op(op::I64_SUB);
        }
        self.c
            .op(op::I64_SHR_U)
            .i64_const(1)
            .op(op::I64_AND)
            .local_get(RES)
            .local_get(LHS)
            .op(op::I64_XOR)
            .i64_const(bits - 1)
            .op(op::I64_SHR_U)
            .i64_const(1)
            .op(op::I64_AND)
            .i64_const(SHIFT_OF_BIT)
            .op(op::I64_SHL)
            .op(op::I64_OR)
            .local_set(SCRATCH_B);
        let finish = |generator: &mut Self| {
            if count.is_none() {
                generator
                    .c
                    .local_get(CARRY)
                    .op(op::I64_EQZ)
                    .op(op::I32_EQZ)
                    .begin_if(BLOCK_VOID);
            }
            generator.store_lazy(LazyFlagsOp::SzpCfOf, size, SCRATCH_B);
            if count.is_none() {
                generator.end();
            }
        };
        let completion = Completion {
            next,
            finish: &finish,
        };
        self.store_dst(dst, size, RES, index, rip, completion);
        finish(self);
        self.flags = None;
    }

    /// `bswap r32`/`bswap r64`: swap neighbouring bytes, then neighbouring 16-bit words, then
    /// rotate the halves (wasm has no byte swap). No flags.
    fn bswap(&mut self, reg: u8, size: u8) {
        if size == 8 {
            self.read_reg(reg, false, 8);
            self.c
                .local_tee(VALUE)
                .i64_const(8)
                .op(op::I64_SHR_U)
                .i64_const(ALTERNATE_BYTES_64)
                .op(op::I64_AND)
                .local_get(VALUE)
                .i64_const(ALTERNATE_BYTES_64)
                .op(op::I64_AND)
                .i64_const(8)
                .op(op::I64_SHL)
                .op(op::I64_OR)
                .local_tee(VALUE)
                .i64_const(16)
                .op(op::I64_SHR_U)
                .i64_const(ALTERNATE_WORDS_64)
                .op(op::I64_AND)
                .local_get(VALUE)
                .i64_const(ALTERNATE_WORDS_64)
                .op(op::I64_AND)
                .i64_const(16)
                .op(op::I64_SHL)
                .op(op::I64_OR)
                .i64_const(32)
                .op(op::I64_ROTL)
                .local_set(VALUE);
        } else {
            // On the zero-extended value: swap the bytes of each 16-bit half, then the halves.
            self.read_reg(reg, false, 4);
            self.c
                .local_tee(VALUE)
                .i64_const(8)
                .op(op::I64_SHR_U)
                .i64_const(ALTERNATE_BYTES_32)
                .op(op::I64_AND)
                .local_get(VALUE)
                .i64_const(ALTERNATE_BYTES_32)
                .op(op::I64_AND)
                .i64_const(8)
                .op(op::I64_SHL)
                .op(op::I64_OR)
                .local_tee(VALUE)
                .i64_const(16)
                .op(op::I64_SHR_U)
                .local_get(VALUE)
                .i64_const(16)
                .op(op::I64_SHL)
                .op(op::I64_OR)
                .i64_const(LOW_DWORD)
                .op(op::I64_AND)
                .local_set(VALUE);
        }
        self.write_reg(reg, false, 8, VALUE);
    }

    /// `rol`/`ror` of a 32- or 64-bit operand by an immediate (`count`: masked, non-zero) or CL.
    /// The wasm rotates take their count modulo the width, which is the x86 count mask at these
    /// sizes; a CL count of zero still writes the destination, zero-extending a 32-bit one, as the
    /// interpreter does, and changes no flag.
    ///
    /// A rotate replaces CF and OF and keeps SF/ZF/PF/AF, which only the lazy record of whatever
    /// wrote them can tell, so with `merge_flags` CF and OF are packed (CF in bit 0, OF in bit 1,
    /// OF for every count as `Cpu::shift_rotate` computes it) for `helper_set_rotate_flags`, which
    /// merges them after the store succeeded. Without it (`flags_dead_after`: a later instruction
    /// of the block overwrites every flag, and the destination is a register, since a store can
    /// end the block) the flags are not computed at all. A rotate whose block
    /// ends right after it (`rol; jmp`, Linux's PV start-up runs 134M of them) needs the merge:
    /// the successor, an interrupt frame or `--verify` may look.
    #[allow(clippy::too_many_arguments)]
    fn rotate(
        &mut self,
        insn: &Insn,
        left: bool,
        dst: Dst,
        count: Option<u32>,
        size: u8,
        next: u64,
        index: u32,
        rip: u64,
        merge_flags: bool,
    ) {
        self.load_dst(insn, dst, VALUE, size, next, index, rip);
        self.c.local_get(VALUE);
        if size == 8 {
            match count {
                Some(count) => {
                    self.c.i64_const(count as i64);
                }
                None => self.read_reg(GUEST_RCX, false, 1),
            }
            self.c.op(if left { op::I64_ROTL } else { op::I64_ROTR });
        } else {
            self.c.op(op::I32_WRAP_I64);
            // A byte or word copied into every byte or word of an i32 rotates as 32 bits, by any
            // count (wasm takes it modulo 32, which is the 5-bit narrow mask), into the narrow
            // rotation by count modulo the width in the low bits; the rest is dropped by the
            // narrow store and unread by the flag bits.
            match size {
                1 => {
                    self.c.i32_const(BYTE_REPLICATE).op(op::I32_MUL);
                }
                2 => {
                    self.c.i32_const(WORD_REPLICATE).op(op::I32_MUL);
                }
                _ => {}
            }
            match count {
                Some(count) => {
                    self.c.i32_const(count as i32);
                }
                None => {
                    self.c
                        .local_get(CPU)
                        .mem(op::I32_LOAD8_U, register_offset(GUEST_RCX, false));
                }
            }
            self.c
                .op(if left { op::I32_ROTL } else { op::I32_ROTR })
                .op(op::I64_EXTEND_I32_U);
        }
        self.c.local_set(SCRATCH_B);
        self.flags = None;
        if merge_flags {
            // SCRATCH = CF | OF << 1. A left rotation's CF is the new low bit and OF the new
            // msb ^ CF; a right rotation's CF is the new msb and OF the msb ^ the bit below it.
            let msb = 8 * size as i64 - 1;
            let (carry_bit, other_bit) = if left { (0, msb) } else { (msb, msb - 1) };
            self.result_bit(carry_bit);
            self.c.local_tee(SCRATCH);
            self.result_bit(other_bit);
            self.c
                .op(op::I64_XOR)
                .i64_const(1)
                .op(op::I64_SHL)
                .local_get(SCRATCH)
                .op(op::I64_OR)
                .local_set(SCRATCH);
            if count.is_none() {
                // The masked count, read before the store: `rol rcx, cl` overwrites it. Narrow
                // counts are masked to 5 bits too.
                self.read_reg(GUEST_RCX, false, 1);
                self.c
                    .i64_const(8 * size.max(4) as i64 - 1)
                    .op(op::I64_AND)
                    .local_set(CARRY);
            }
        }
        let finish = |generator: &mut Self| {
            if !merge_flags {
                return;
            }
            if count.is_none() {
                generator
                    .c
                    .local_get(CARRY)
                    .op(op::I64_EQZ)
                    .op(op::I32_EQZ)
                    .begin_if(BLOCK_VOID);
            }
            generator
                .c
                .local_get(CPU)
                .local_get(SCRATCH)
                .call_import(import::ROTATE_FLAGS, &generator.addrs.calls)
                .op(op::DROP);
            if count.is_none() {
                generator.end();
            }
        };
        let completion = Completion {
            next,
            finish: &finish,
        };
        self.store_dst(dst, size, SCRATCH_B, index, rip, completion);
        finish(self);
    }

    /// Pushes bit `bit` of the rotated value in `SCRATCH_B` as an i64 0 or 1.
    fn result_bit(&mut self, bit: i64) {
        self.c
            .local_get(SCRATCH_B)
            .i64_const(bit)
            .op(op::I64_SHR_U)
            .i64_const(1)
            .op(op::I64_AND);
    }

    fn jcc(&mut self, cc: u8, target: u64, next: u64, retired: u32) {
        self.condition(cc);
        self.c.begin_if(BLOCK_VOID);
        self.count_exit(ExitSource::Branch, next, target);
        self.chain_to(target, retired);
        self.end();
        self.count_exit(ExitSource::FallThrough, next, next);
        self.chain_to(next, retired);
    }

    /// The size of a push or pop without a 66 prefix: 8 bytes, 4 in 32-bit code.
    fn stack_slot(&self) -> i64 {
        if self.legacy32 {
            LEGACY_SLOT_SIZE
        } else {
            PUSH_POP_SIZE
        }
    }

    /// The operand is rsp moved by `delta` (wrapping at 4 GiB in 32-bit code).
    fn stack_address(&mut self, delta: i64) {
        self.register_address(GUEST_RSP, delta);
    }

    /// The operand is guest register `base` plus `delta` (wrapping at 4 GiB in 32-bit code).
    fn register_address(&mut self, base: u8, delta: i64) {
        let address = GuestAddress {
            key: AddressKey::Registers {
                base: Some(base),
                index: None,
            },
            displacement: delta,
        };
        self.operand = (!self.legacy32).then_some(address);
        if self.legacy32 {
            self.push_address(address);
            self.wrap_to_32_bits();
            self.c.local_set(ADDR);
        }
    }

    /// rsp = guest register `base` + `delta` (wrapping at 4 GiB in 32-bit code).
    fn set_rsp(&mut self, base: u8, delta: i64) {
        self.written |= 1 << GUEST_RSP;
        self.c.local_get(CPU);
        self.read_reg(base, false, 8);
        self.c.i64_const(delta).op(op::I64_ADD);
        self.wrap_to_32_bits();
        self.c.mem(op::I64_STORE, register_offset(GUEST_RSP, false));
    }

    /// One stack slot (`stack_slot`) from the operand.
    fn stack_load(&mut self, index: u32, rip: u64) {
        let size = self.stack_slot() as u8;
        self.mem_load(size, false, index, rip, true);
    }

    fn stack_store(
        &mut self,
        value: u32,
        index: u32,
        rip: u64,
        completion: Option<Completion<'a, '_>>,
    ) {
        let size = self.stack_slot() as u8;
        self.mem_store(size, value, index, rip, true, completion);
    }

    /// In 32-bit code, sends a near call or ret to the interpreter while a shadow stack is in use
    /// (its 4-byte entries are not lowered). Before anything of the instruction is committed.
    fn legacy_shadow_stack_guard(&mut self, index: u32, rip: u64) {
        if !self.legacy32 {
            return;
        }
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, SHADOW_STACK_ON)
            .begin_if(BLOCK_VOID);
        self.leave_through_interpreter(index, rip);
        self.end();
    }

    /// `push` of the value in local `VALUE` onto the guest stack. `rsp` is updated only after the
    /// store succeeded.
    fn push_value(&mut self, next: u64, index: u32, rip: u64) {
        let slot = self.stack_slot();
        self.stack_address(-slot);
        let completion = Completion {
            next,
            finish: &|generator| generator.set_rsp(GUEST_RSP, -slot),
        };
        self.stack_store(VALUE, index, rip, Some(completion));
        self.set_rsp(GUEST_RSP, -slot);
    }

    /// A near call's push of the return address in local `VALUE`, on the shadow stack too when
    /// `shadow` (not for `call` to the next instruction, which leaves it alone). 32-bit code
    /// checked `legacy_shadow_stack_guard` instead.
    fn push_return_address(&mut self, index: u32, rip: u64, shadow: bool) {
        let slot = self.stack_slot();
        if !self.legacy32 && self.insns[index as usize].is_call_through_memory() {
            self.push_past_operand(index, rip);
            self.set_rsp(GUEST_RSP, -slot);
            return;
        }
        self.stack_address(-slot);
        self.stack_store(VALUE, index, rip, None);
        if shadow && !self.legacy32 {
            self.shadow_stack_push(index, rip);
        }
        self.set_rsp(GUEST_RSP, -slot);
    }

    /// A near `ret`'s pop of its target into local `VALUE`, checked against the shadow stack,
    /// with `release` more bytes taken off the stack (ret imm16).
    fn pop_return_address(&mut self, index: u32, rip: u64, release: i64) {
        let slot = self.stack_slot();
        self.stack_address(0);
        self.stack_load(index, rip);
        self.c.local_set(VALUE);
        if !self.legacy32 {
            self.shadow_stack_pop(index, rip);
        }
        self.set_rsp(GUEST_RSP, slot + release);
    }

    /// CET: with a shadow stack in use, pushes local `VALUE` on it too. The run-time test of
    /// `Cpu::shadow_stack_on`, the shadow-stack TLB tag and the whole-instruction fallback are
    /// explained at `shadow_stack_push` in `emit.rs`. Runs after the ordinary push's store and
    /// before rsp is written.
    fn shadow_stack_push(&mut self, index: u32, rip: u64) {
        let outer = self.c.enter_role(Role::ShadowStack);
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, SHADOW_STACK_ON)
            .begin_if(BLOCK_VOID);
        let arm = self.c.count_arm("shadow stack");
        self.shadow_stack_entry(index, rip);
        self.c
            .local_get(CPU)
            .local_get(ADDR)
            .mem(op::I64_STORE, SSP);
        self.c.resume_count(arm);
        self.end();
        self.c.leave_role(outer);
    }

    /// Stores local `VALUE` in the shadow-stack entry below SSP, whose address it leaves in `ADDR`,
    /// and leaves SSP alone.
    fn shadow_stack_entry(&mut self, index: u32, rip: u64) {
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, SSP)
            .i64_const(SHADOW_STACK_ENTRY)
            .op(op::I64_SUB)
            .local_set(ADDR);
        self.tlb_probe_tagged(8, true, TLB_TAG_SHADOW_STACK);
        self.c.begin_if(BLOCK_VOID);
        self.host_address();
        self.c.local_get(VALUE).mem(op::I64_STORE, 0);
        self.c.op(op::ELSE);
        self.leave_through_interpreter(index, rip);
        self.end();
    }

    /// Both pushes of a near call that read its target from memory, of local `VALUE`, up to the
    /// write of rsp; see `push_past_operand` in `emit.rs`. The store is emitted twice so that code
    /// without a shadow stack still pays for one test.
    fn push_past_operand(&mut self, index: u32, rip: u64) {
        let slot = self.stack_slot();
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, SHADOW_STACK_ON)
            .begin_if(BLOCK_VOID);
        let arm = self.c.count_arm("shadow stack");
        self.shadow_stack_entry(index, rip);
        self.stack_address(-slot);
        self.stack_store(VALUE, index, rip, None);
        self.c
            .local_get(CPU)
            .local_get(CPU)
            .mem(op::I64_LOAD, SSP)
            .i64_const(SHADOW_STACK_ENTRY)
            .op(op::I64_SUB)
            .mem(op::I64_STORE, SSP);
        self.c.resume_count(arm);
        self.c.op(op::ELSE);
        self.stack_address(-slot);
        self.stack_store(VALUE, index, rip, None);
        self.end();
    }

    /// The shadow-stack half of a near `ret` whose target is in local `VALUE`: pops the shadow
    /// stack's copy and compares, leaving a mismatch (#CP) to the interpreter like a TLB miss.
    fn shadow_stack_pop(&mut self, index: u32, rip: u64) {
        let outer = self.c.enter_role(Role::ShadowStack);
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD8_U, SHADOW_STACK_ON)
            .begin_if(BLOCK_VOID);
        let arm = self.c.count_arm("shadow stack");
        self.c.local_get(CPU).mem(op::I64_LOAD, SSP).local_set(ADDR);
        self.tlb_probe_tagged(8, true, TLB_TAG_SHADOW_STACK);
        self.c.begin_if(BLOCK_VOID);
        self.host_address();
        self.c
            .mem(op::I64_LOAD, 0)
            .local_get(VALUE)
            .op(op::I64_NE)
            .begin_if(BLOCK_VOID);
        self.leave_through_interpreter(index, rip);
        self.end();
        self.c
            .local_get(CPU)
            .local_get(ADDR)
            .i64_const(SHADOW_STACK_ENTRY)
            .op(op::I64_ADD)
            .mem(op::I64_STORE, SSP);
        self.c.op(op::ELSE);
        self.leave_through_interpreter(index, rip);
        self.end();
        self.c.resume_count(arm);
        self.end();
        self.c.leave_role(outer);
    }

    /// Runs instruction `index` again in the interpreter from scratch and leaves the block at the
    /// `rip` it sets. Only right while nothing of the instruction is committed yet.
    fn leave_through_interpreter(&mut self, index: u32, rip: u64) {
        let arm = self.c.count_arm("slow path");
        self.materialize_flags();
        let insn = &self.insns[index as usize] as *const Insn as usize as i32;
        self.c.local_get(CPU).i32_const(insn);
        self.rip_to(rip);
        self.c.call_import(import::EXEC, &self.addrs.calls);
        self.check_status(index, true);
        self.exit_ok(index + 1);
        self.c.resume_count(arm);
    }

    /// `pop` into local `VALUE`; `rsp` moves after the load succeeded.
    fn pop_value(&mut self, index: u32, rip: u64) {
        let slot = self.stack_slot();
        self.stack_address(0);
        self.stack_load(index, rip);
        self.c.local_set(VALUE);
        self.set_rsp(GUEST_RSP, slot);
    }

    /// `try_inline`, inside a wasm `block` when the instruction may need the inline FS/GS
    /// check's interpreter fallback (`legacy_segment`), which leaves the block having run the
    /// whole instruction. Both paths join after it with the flags in `Cpu` and no fused locals:
    /// the fallback path never computed them.
    fn lower_inline(&mut self, index: usize, rip: u64, next: u64) -> bool {
        self.current = (index, rip);
        self.instruction_depth = self.c.depth();
        if !(self.legacy32 && has_segment_base(&self.insns[index])) {
            return self.try_inline(index, rip, next);
        }
        self.c.begin_block();
        self.segment_exit = Some(self.c.depth());
        self.segment_checked = false;
        let inlined = self.try_inline(index, rip, next);
        assert!(
            inlined || !self.segment_checked,
            "a declined form emitted a segment check"
        );
        if self.segment_checked {
            self.flush_flags();
            self.flags = None;
        }
        self.segment_exit = None;
        self.end();
        inlined
    }

    /// Lower instruction `index` inline if it is a supported form. Returns false with nothing
    /// emitted otherwise (callers fall back to `helper_exec`), so every `return false` below must
    /// come before the first emit for that arm. Which forms are lowered follows the aarch64
    /// backend (`emit.rs`), plus bswap; a 64-bit imul whose flags are dead (`flags_dead_after`)
    /// skips the high half of the product.
    fn try_inline(&mut self, index: usize, rip: u64, next: u64) -> bool {
        // Outside 64-bit mode only the forms checked for it (docs/plans/42-legacy-jit.md).
        if !inlinable_in_mode(&self.insns[index]) {
            return false;
        }
        let insn: Insn = self.insns[index];
        if !keeps_pending_record(&insn) {
            self.flush_flags();
        }
        let k = index as u32;
        let retired = k + 1;
        let osz = insn.opsize;
        let is_mem = insn.md != MODRM_MOD_REGISTER;
        // A 67 prefix only changes how a memory operand's address is formed, so a register form
        // with one (compilers pad with it) is the same instruction.
        let register_form = insn.has_modrm && !is_mem;
        let addressing_ok = plain_address_size(&insn) || register_form;
        // No LOCK, 66 or effective 67 prefix and a 32- or 64-bit operand size.
        let wide = addressing_ok && !insn.lock && !insn.p66 && (osz == 4 || osz == 8);
        // No LOCK prefix, nor a 67 one on a memory operand: memory operands can use the inline
        // access path.
        let plain = addressing_ok && !insn.lock;
        // A 66 prefix alone: a 16-bit operation (REX.W would have made it 64-bit).
        let word = plain && insn.p66 && osz == 2;
        let mut store = false;
        match insn.op {
            // rep movs and rep stos, forward and within a page
            0xa6 | 0xa7 | 0xae | 0xaf if inline_rep_compare(&insn) => {
                self.rep_compare(&insn, k, rip);
            }
            0xa4 | 0xa5 | 0xaa | 0xab if inline_rep_string(&insn) => {
                self.rep_string(&insn, k, rip);
            }
            // Memory read-modify-writes with LOCK (add/or/and/sub/xor, inc/dec, xadd, cmpxchg,
            // bts/btr/btc with an immediate), xchg with memory (always locked), and cmpxchg/xadd
            // with memory without one, at every operand size
            _ if is_mem
                && plain_address_size(&insn)
                && Self::memory_rmw_op(&insn).is_some_and(|operation| {
                    insn.lock || matches!(operation, RmwOp::Xadd | RmwOp::Xchg | RmwOp::Cmpxchg)
                }) =>
            {
                let operation = Self::memory_rmw_op(&insn).unwrap();
                self.memory_rmw(&insn, operation, next, k, rip);
            }
            // cmpxchg16b m128 (REX.W 0f c7 /1), with or without LOCK
            0x1c7 if is_mem && insn.reg & 7 == 1 && osz == 8 && !insn.addr32 => {
                self.cmpxchg16b(&insn, next, k, rip);
            }
            // cmpxchg8b m64 (0f c7 /1), with or without LOCK
            0x1c7
                if is_mem
                    && insn.reg & 7 == 1
                    && osz != 8
                    && insn.rep == 0
                    && plain_address_size(&insn) =>
            {
                self.cmpxchg8b(&insn, next, k, rip);
            }
            // group 3 /6 div and /7 idiv r/m at 32 and 64 bits
            0xf7 if wide && plain && matches!(insn.reg & 7, GROUP3_DIV | GROUP3_IDIV) => {
                self.divide(&insn, insn.reg & 7 == GROUP3_IDIV, next, k, rip);
            }
            // group 3 /6 div and /7 idiv r/m8, and r/m16 (66, no REX.W)
            0xf6 | 0xf7
                if plain
                    && (insn.op == 0xf6 || osz == 2)
                    && matches!(insn.reg & 7, GROUP3_DIV | GROUP3_IDIV) =>
            {
                let size = if insn.op == 0xf6 { 1 } else { 2 };
                self.divide_narrow(&insn, size, insn.reg & 7 == GROUP3_IDIV, next, k, rip);
            }
            // bt/bts/btr/btc r/m, r and r/m, imm8 at 16, 32 and 64 bits
            0x1a3 | 0x1ab | 0x1b3 | 0x1bb if wide && plain || word => {
                let operation = BIT_TEST_REGISTER_OFFSET
                    .iter()
                    .position(|&op| op == insn.op)
                    .unwrap() as u8;
                store = self.bit_test(&insn, operation, None, next, k, rip);
            }
            BIT_TEST_IMMEDIATE
                if (wide && plain || word) && insn.reg & 7 >= GROUP8_FIRST_BIT_OP =>
            {
                let operation = (insn.reg & 7) - GROUP8_FIRST_BIT_OP;
                let offset = insn.imm as u32 & (8 * osz as u32 - 1);
                store = self.bit_test(&insn, operation, Some(offset), next, k, rip);
            }
            // leave: rsp = rbp, then pop rbp. The load comes first, so a faulting one changes
            // neither register.
            0xc9 if !insn.p66 => {
                let slot = self.stack_slot();
                self.register_address(GUEST_RBP, 0);
                self.stack_load(k, rip);
                self.c.local_set(VALUE);
                self.set_rsp(GUEST_RBP, slot);
                self.write_reg(GUEST_RBP, false, 8, VALUE);
            }
            // xchg r8, r8 (86 register form), high bytes included. The memory form is
            // `memory_rmw`'s.
            0x86 if !is_mem && !insn.lock => {
                let (first, first_high) = Self::named_register(&insn, insn.reg, 1);
                let (second, second_high) = Self::named_register(&insn, insn.rm, 1);
                self.read_reg(first, first_high, 1);
                self.c.local_set(VALUE);
                self.read_reg(second, second_high, 1);
                self.c.local_set(SCRATCH);
                self.write_reg(first, first_high, 1, SCRATCH);
                self.write_reg(second, second_high, 1, VALUE);
            }
            // xchg r, r (87 register form) and xchg rax, r (91..97, or 90 with REX.B) at 32 and
            // 64 bits; a 32-bit one zero-extends both, even `xchg eax, eax`. The memory form is
            // `memory_rmw`'s. Neither touches the fused locals (90 keeps a pending record).
            0x87 | 0x90..=0x97
                if wide
                    && (insn.op != 0x87 || !is_mem)
                    && (insn.op != 0x90 || insn.rex & GUEST_REX_B != 0 && insn.rep == 0) =>
            {
                let (first, second) = if insn.op == 0x87 {
                    (insn.reg, insn.rm)
                } else {
                    (GUEST_RAX, opcode_register(&insn))
                };
                self.read_reg(first, false, osz);
                self.c.local_set(VALUE);
                self.read_reg(second, false, osz);
                self.c.local_set(SCRATCH);
                self.write_reg(first, false, 8, SCRATCH);
                self.write_reg(second, false, 8, VALUE);
            }
            // pause (f3 90)
            0x90 if insn.rep == PREFIX_F3 && insn.rex & GUEST_REX_B == 0 && !insn.p66 => {
                self.pause(k, next, rip);
            }
            // rdtsc, and rdtscp, which also reads IA32_TSC_AUX into ecx
            0x131 => self.rdtsc(index, false, rip),
            0x101 if insn.modrm == MODRM_RDTSCP && !insn.lock => self.rdtsc(index, true, rip),
            0x101 if insn.modrm == MODRM_RDPKRU && !insn.lock => self.rdpkru(index, rip),
            // swapgs, clac and stac (0f 01 f8, ca, cb) and cli: the kernel's syscall entry and
            // exit
            0x101 if !insn.lock && matches!(insn.modrm, MODRM_SWAPGS | MODRM_CLAC | MODRM_STAC) => {
                self.ring0_system(&insn, k, rip)
            }
            0xfa if !insn.lock => self.ring0_system(&insn, k, rip),
            // pushf (64-bit operand)
            0x9c if !insn.p66 => {
                self.pushf(next, k, rip);
            }
            0xfb if !insn.lock => self.sti(k, next, rip),
            // popf; it ends the block like sti
            0x9d if !insn.p66 && !insn.lock => self.popf(k, rip),
            // cld / std: only DF changes; the string instructions read it from `Cpu::eflags`
            0xfc | 0xfd if !insn.lock => {
                self.c
                    .local_get(CPU)
                    .local_get(CPU)
                    .mem(op::I64_LOAD, EFLAGS);
                if insn.op == 0xfc {
                    self.c.i64_const(!DF as i64).op(op::I64_AND);
                } else {
                    self.c.i64_const(DF as i64).op(op::I64_OR);
                }
                self.c.mem(op::I64_STORE, EFLAGS);
            }
            // mov r/m, sreg: the selector, into a register at the operand size (zero-extended at
            // 32 and 64 bits, merged at 16) or 2 bytes of memory
            0x8c if insn.reg & 7 <= SEG_GS as u8 && plain => {
                const SELECTOR_BYTES: u8 = 2;
                self.c
                    .local_get(CPU)
                    .mem(
                        op::I64_LOAD16_U,
                        SEG_SELECTOR + SEG_SIZE * (insn.reg & 7) as u32,
                    )
                    .local_set(VALUE);
                if is_mem {
                    self.operand(&insn, next);
                    self.final_store(SELECTOR_BYTES, VALUE, next, k, rip);
                } else {
                    let size = if osz == SELECTOR_BYTES {
                        SELECTOR_BYTES
                    } else {
                        8
                    };
                    self.write_reg(insn.rm, false, size, VALUE);
                }
            }
            // vzeroupper / vzeroall
            VZERO if insn.vex && insn.rep == 0 && !insn.p66 && insn.vex_v == 0 => {
                self.vzero(insn.vex_l, index, rip);
            }
            // kortest and ktest k, k
            KORTEST | KTEST if insn.vex && insn.rep == 0 && !insn.vex_l && !is_mem => {
                self.opmask_test(&insn, insn.op == KORTEST, index, rip);
            }
            // add/or/adc/sbb/and/sub/xor/cmp and test (`Lowering::Alu`), 8- and
            // 16-bit mul and imul (`Lowering::NarrowMultiply`)
            _ if Lowering::of(&insn).is_some() => {
                if lower::emit(self, &insn, next, k, rip).is_none() {
                    return false;
                }
            }
            0xf6 | 0xf7 if plain && matches!(insn.reg & 7, 0 | 2 | 3) => {
                let size = if insn.op == 0xf6 { 1 } else { osz };
                let dst = Self::rm_dst(&insn, size);
                match insn.reg & 7 {
                    0 => self.alu(
                        &insn,
                        ALU_TEST,
                        dst,
                        Src::Imm(Self::imm_for(size, insn.imm)),
                        size,
                        next,
                        k,
                        rip,
                    ),
                    2 => self.not(&insn, dst, size, next, k, rip),
                    _ => self.neg(&insn, dst, size, next, k, rip),
                };
            }
            0xfe | 0xff if plain && insn.reg & 7 <= 1 => {
                let size = if insn.op == 0xfe { 1 } else { osz };
                self.inc_dec(
                    &insn,
                    insn.reg & 7 == 1,
                    Self::rm_dst(&insn, size),
                    size,
                    next,
                    k,
                    rip,
                );
            }
            // rol/ror r/m8 and r/m16 by imm8 | 1 | cl (a zero immediate count, after the 5-bit
            // mask x86 applies at every narrow width, goes to the interpreter)
            0xc0 | 0xc1 | 0xd0 | 0xd1 | 0xd2 | 0xd3
                if plain
                    && matches!(insn.reg & 7, SHIFT_ROL | SHIFT_ROR)
                    && (insn.op & 1 == 0 || word) =>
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
                self.rotate(
                    &insn,
                    insn.reg & 7 == SHIFT_ROL,
                    Self::rm_dst(&insn, size),
                    count,
                    size,
                    next,
                    k,
                    rip,
                    insn.md != 3 || !flags_dead_after(self.insns, index),
                );
            }
            // rol/ror at 32 and 64 bits; CF and OF are merged into the flags by a helper unless
            // a later instruction of the block overwrites them all.
            0xc1 | 0xd1 | 0xd3 if wide && matches!(insn.reg & 7, SHIFT_ROL | SHIFT_ROR) => {
                let count = match insn.op {
                    0xc1 => Some(insn.imm as u32 & (8 * osz as u32 - 1)),
                    0xd1 => Some(1),
                    _ => None,
                };
                if count == Some(0) {
                    return false;
                }
                self.rotate(
                    &insn,
                    insn.reg & 7 == SHIFT_ROL,
                    Self::rm_dst(&insn, osz),
                    count,
                    osz,
                    next,
                    k,
                    rip,
                    insn.md != 3 || !flags_dead_after(self.insns, index),
                );
            }
            // shl/shr/sar r/m8 and r/m16 by imm8 | 1 | cl. An immediate count of zero or at least
            // the width goes to the interpreter: it is rare, and CF there is not a fixed bit.
            0xc0 | 0xc1 | 0xd0 | 0xd1 | 0xd2 | 0xd3
                if plain
                    && matches!(insn.reg & 7, SHIFT_SHL..=SHIFT_SAR)
                    && (insn.op & 1 == 0 || (insn.p66 && osz == 2)) =>
            {
                let size = if insn.op & 1 == 0 { 1 } else { 2 };
                let count = match insn.op {
                    0xc0 | 0xc1 => Some(insn.imm as u32 & NARROW_SHIFT_COUNT_MASK as u32),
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
                self.shift(
                    &insn,
                    kind,
                    Self::rm_dst(&insn, size),
                    count,
                    size,
                    next,
                    k,
                    rip,
                );
            }
            0xc1 | 0xd1 | 0xd3 if wide && matches!(insn.reg & 7, SHIFT_SHL..=SHIFT_SAR) => {
                let kind = match insn.reg & 7 {
                    SHIFT_SHL | SHIFT_SAL_ALIAS => ShiftKind::Shl,
                    SHIFT_SHR => ShiftKind::Shr,
                    _ => ShiftKind::Sar,
                };
                let count = match insn.op {
                    0xc1 => Some(insn.imm as u32 & (8 * osz as u32 - 1)),
                    0xd1 => Some(1),
                    _ => None,
                };
                if count == Some(0) {
                    return false;
                }
                self.shift(
                    &insn,
                    kind,
                    Self::rm_dst(&insn, osz),
                    count,
                    osz,
                    next,
                    k,
                    rip,
                );
            }
            0x88..=0x8b if plain => {
                let size = if insn.op & 1 == 0 { 1 } else { osz };
                if insn.op < 0x8a {
                    let (src_reg, src_high) = Self::named_register(&insn, insn.reg, size);
                    self.read_reg(src_reg, src_high, size);
                    self.c.local_set(VALUE);
                    match Self::rm_dst(&insn, size) {
                        Dst::Mem => {
                            self.operand(&insn, next);
                            self.final_store(size, VALUE, next, k, rip);
                        }
                        Dst::Reg(reg, high) => self.write_reg(reg, high, size, VALUE),
                    }
                } else {
                    let (dst_reg, dst_high) = Self::named_register(&insn, insn.reg, size);
                    match Self::rm_src(&insn, size) {
                        Src::Reg(reg, high) => self.read_reg(reg, high, size),
                        _ => {
                            self.operand(&insn, next);
                            self.mem_load(size, false, k, rip, false);
                        }
                    }
                    self.c.local_set(VALUE);
                    self.write_reg(dst_reg, dst_high, size, VALUE);
                }
            }
            0xc6 | 0xc7 if plain && insn.reg & 7 == 0 => {
                let size = if insn.op == 0xc6 { 1 } else { osz };
                self.c
                    .i64_const(Self::imm_for(size, insn.imm) as i64)
                    .local_set(VALUE);
                match Self::rm_dst(&insn, size) {
                    Dst::Mem => {
                        self.operand(&insn, next);
                        self.final_store(size, VALUE, next, k, rip);
                    }
                    Dst::Reg(reg, high) => self.write_reg(reg, high, size, VALUE),
                }
            }
            0xb0..=0xbf if plain => {
                let size = if insn.op < 0xb8 { 1 } else { osz };
                let (reg, high) = Self::named_register(&insn, opcode_register(&insn), size);
                self.c
                    .i64_const(Self::imm_for(size, insn.imm) as i64)
                    .local_set(VALUE);
                self.write_reg(reg, high, size, VALUE);
            }
            // setcc r/m8
            0x190..=0x19f if plain => {
                self.condition((insn.op & 15) as u8);
                self.c.op(op::I64_EXTEND_I32_U).local_set(VALUE);
                match Self::rm_dst(&insn, 1) {
                    Dst::Reg(reg, high) => self.write_reg(reg, high, 1, VALUE),
                    Dst::Mem => {
                        self.operand(&insn, next);
                        self.final_store(1, VALUE, next, k, rip);
                    }
                }
            }
            // cmovcc r, r/m at 16, 32 and 64 bits. The source is always read (it can fault), a
            // 32-bit destination is zero-extended whether or not it moves, and a 16-bit one
            // keeps bits 63:16 either way (only the low word of the pick is stored).
            0x140..=0x14f if wide || word => {
                match Self::rm_src(&insn, osz) {
                    Src::Reg(reg, _) => self.read_reg(reg, false, osz),
                    _ => {
                        self.operand(&insn, next);
                        self.mem_load(osz, false, k, rip, false);
                    }
                }
                self.read_reg(insn.reg, false, osz);
                self.condition((insn.op & 15) as u8);
                self.c.op(op::SELECT).local_set(VALUE);
                self.write_reg(insn.reg, false, if word { 2 } else { 8 }, VALUE);
            }
            0x1af | 0x69 | 0x6b if wide && osz == 4 => self.imul32(&insn, next, k, rip),
            0x1af | 0x69 | 0x6b if wide && osz == 8 && flags_dead_after(self.insns, index) => {
                self.imul64_without_flags(&insn, next, k, rip);
            }
            0x1af | 0x69 | 0x6b if wide && osz == 8 => self.imul64(&insn, next, k, rip),
            // group 3 /4 mul and /5 imul r/m, one operand, at 32 and 64 bits
            0xf7 if wide && matches!(insn.reg & 7, 4 | 5) => {
                self.mul_wide(&insn, insn.reg & 7 == 5, next, k, rip);
            }
            // shld/shrd r/m, r, imm8 or cl at 32 and 64 bits
            0x1a4 | 0x1ac | 0x1a5 | 0x1ad if wide => {
                let count = if insn.op & 1 == 0 {
                    Some(insn.imm as u32 & (8 * osz as u32 - 1))
                } else {
                    None
                };
                if count == Some(0) {
                    return false;
                }
                self.double_shift(
                    &insn,
                    matches!(insn.op, 0x1a4 | 0x1a5),
                    Self::rm_dst(&insn, osz),
                    count,
                    next,
                    k,
                    rip,
                );
            }
            // BMI1/BMI2 (VEX.LZ, map 0f38): shlx/shrx/sarx f7 with 66/F2/F3, bzhi f5, andn f2,
            // the blsr/blsmsk/blsi group f3 and bextr f7, and rorx (map 0f3a f0). pdep and pext
            // go to the interpreter.
            VEX_BMI_SHIFT_OR_BEXTR
            | VEX_BMI_BZHI_PEXT_PDEP
            | VEX_BMI_ANDN
            | VEX_BMI_GROUP17
            | VEX_BMI_MULX
            | VEX_BMI_RORX
                if insn.vex && !insn.vex_l && plain && (osz == 4 || osz == 8) =>
            {
                match (insn.op, insn.rep, insn.p66) {
                    (VEX_BMI_SHIFT_OR_BEXTR, 0, true) => {
                        self.bmi_shift(&insn, ShiftKind::Shl, next, k, rip)
                    }
                    (VEX_BMI_SHIFT_OR_BEXTR, 2, false) => {
                        self.bmi_shift(&insn, ShiftKind::Shr, next, k, rip)
                    }
                    (VEX_BMI_SHIFT_OR_BEXTR, 1, false) => {
                        self.bmi_shift(&insn, ShiftKind::Sar, next, k, rip)
                    }
                    (VEX_BMI_BZHI_PEXT_PDEP, 0, false) => self.bzhi(&insn, next, k, rip),
                    (VEX_BMI_SHIFT_OR_BEXTR, 0, false) => self.bextr(&insn, next, k, rip),
                    (VEX_BMI_ANDN, 0, false) => self.andn(&insn, next, k, rip),
                    (VEX_BMI_MULX, PREFIX_F2, false) => self.mulx(&insn, next, k, rip),
                    // A nonzero vvvv is #UD, which the interpreter raises.
                    (VEX_BMI_RORX, PREFIX_F2, false) if insn.vex_v == 0 => {
                        self.rorx(&insn, next, k, rip)
                    }
                    (VEX_BMI_GROUP17, 0, false)
                        if matches!(
                            insn.reg & 7,
                            BMI_GROUP_BLSR | BMI_GROUP_BLSMSK | BMI_GROUP_BLSI
                        ) =>
                    {
                        self.lowest_set_bit(&insn, insn.reg & 7, next, k, rip)
                    }
                    _ => return false,
                }
            }
            // crc32 r, r/m8 and r, r/m16/32/64 (F2), through the CRC-32C tables
            CRC32_BYTE | CRC32 if !insn.vex && !insn.evex && plain && insn.rep == PREFIX_F2 => {
                self.crc32(&insn, next, k, rip);
            }
            // adcx (66) and adox (F3) r, r/m at 32 and 64 bits
            ADCX_ADOX
                if !insn.vex
                    && !insn.evex
                    && plain
                    && matches!((insn.p66, insn.rep), (true, 0) | (false, PREFIX_F3)) =>
            {
                self.add_carry_chain(&insn, insn.rep == PREFIX_F3, next, k, rip);
            }
            // bsf/bsr (no prefix) and tzcnt/lzcnt (F3) at 32 and 64 bits
            0x1bc | 0x1bd if wide && matches!(insn.rep, 0 | 1) => {
                let scan = match (insn.op, insn.rep) {
                    (0x1bc, 0) => BitScan::Bsf,
                    (0x1bd, 0) => BitScan::Bsr,
                    (0x1bc, _) => BitScan::Tzcnt,
                    _ => BitScan::Lzcnt,
                };
                self.bit_scan(&insn, scan, next, k, rip);
            }
            // popcnt r, r/m at 32 and 64 bits (F3)
            0x1b8 if (wide || word) && insn.rep == PREFIX_F3 => self.popcnt(&insn, next, k, rip),
            // movups/movupd, movaps/movapd, movntps/movntpd, movntdq(a), movdqu/movdqa
            0x110 | 0x111 | 0x128 | 0x129 | MOVNTPS | MOVNTDQ | MOVNTDQA | 0x16f | 0x17f
                if plain && vector_move(&insn).is_some() =>
            {
                let form = vector_move(&insn).unwrap();
                self.vector_move(&insn, form.load, form.aligned, 16, None, next, index, rip);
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
                if plain
                    && self.addrs.simd
                    // pmovmskb has no memory form (the decoder-level #UD stays with the
                    // interpreter); what `vector_alu` leaves may be `whole_vector`'s
                    && vector_alu(&insn)
                        .is_some_and(|form| form.op != VectorOp::MoveMask || !is_mem) =>
            {
                let form = vector_alu(&insn).unwrap();
                self.legacy_vector_alu(&insn, form, next, index, rip);
            }
            // psrlq/psllq/psrldq/pslldq xmm, imm8 (66 0f 73 /2 /6 /3 /7)
            PSHIFT_QUADWORD_IMMEDIATE if plain && self.addrs.simd => {
                let Some((shift, count)) = vector_shift(&insn) else {
                    return false;
                };
                self.vector_shift(&insn, shift, count, index, rip);
            }
            // movq xmm/m64, xmm (66 0f d6)
            MOVQ_STORE if plain && is_movq_store(&insn) => {
                self.movq_store(&insn, next, index, rip);
            }
            // movd/movq between xmm and a general register or memory
            MOVD_TO_VECTOR | MOVD_FROM_VECTOR if plain && insn.p66 && insn.rep == 0 => {
                self.movd(&insn, insn.op == MOVD_TO_VECTOR, next, index, rip);
            }
            // movmskps/movmskpd (`float_move_mask`)
            _ if plain && self.addrs.simd && float_move_mask_form(&insn).is_some() => {
                let form = float_move_mask_form(&insn).unwrap();
                self.float_move_mask(&insn, form, next, index, rip);
            }
            // pinsrb/w/d/q, pextrb/w/d/q, insertps and extractps (`insert_extract`)
            _ if plain && self.addrs.simd && insert_extract_form(&insn).is_some() => {
                let form = insert_extract_form(&insn).unwrap();
                self.insert_extract(&insn, form, next, index, rip);
            }
            // pmovzx/pmovsx in every encoding (`extend`)
            _ if plain && self.addrs.simd && extend_form(&insn).is_some() => {
                let form = extend_form(&insn).unwrap();
                self.extend(&insn, form, next, index, rip);
            }
            // vpsllv/vpsrlv/vpsrav (`variable_shift`)
            _ if plain && self.addrs.simd && variable_shift_form(&insn).is_some() => {
                let form = variable_shift_form(&insn).unwrap();
                self.variable_shift(&insn, form, next, index, rip);
            }
            // EVEX integer and floating-point compares into an opmask (`mask_compare`)
            _ if plain && self.addrs.simd && mask_compare_form(&insn).is_some() => {
                let form = mask_compare_form(&insn).unwrap();
                self.mask_compare(&insn, form, next, index, rip);
            }
            // vpternlogd/q (`ternary_logic`)
            _ if plain && self.addrs.simd && ternary_logic_form(&insn).is_some() => {
                let form = ternary_logic_form(&insn).unwrap();
                self.ternary_logic(&insn, form, next, index, rip);
            }
            // Lane-engine and floating-point forms with an EVEX.b broadcast memory operand
            _ if plain
                && self.addrs.simd
                && evex_broadcast_form(&insn).is_some_and(|form| lane_form_inline(&form.form)) =>
            {
                let form = evex_broadcast_form(&insn).unwrap();
                self.evex_vector(&insn, form.form, true, next, index, rip);
            }
            _ if plain
                && self.addrs.simd
                && float_broadcast_form(&insn).is_some_and(|form| float_form_inline(&form)) =>
            {
                let form = float_broadcast_form(&insn).unwrap();
                self.float_vector(&insn, form, true, next, index, rip);
            }
            // ucomis/comis and the scalar conversions in every encoding (`scalar_float`)
            _ if plain && scalar_float_form(&insn).is_some() => {
                let form = scalar_float_form(&insn).unwrap();
                self.scalar_float(&insn, form, next, index, rip);
            }
            // Packed conversions between dwords, singles and doubles (`float_convert`)
            _ if plain && self.addrs.simd && convert_form(&insn).is_some() => {
                let form = convert_form(&insn).unwrap();
                self.float_convert(&insn, form, next, index, rip);
            }
            // Floating-point sqrt/add/mul/sub/min/div/max in every encoding (`float_vector`)
            _ if plain
                && self.addrs.simd
                && float_form(&insn).is_some_and(|form| float_form_inline(&form)) =>
            {
                let form = float_form(&insn).unwrap();
                self.float_vector(&insn, form, false, next, index, rip);
            }
            // vextracti128 and its kin between registers (`lane_extract_form`)
            _ if plain && self.addrs.simd && lane_extract_form(&insn).is_some() => {
                let (insn, form) = lane_extract_form(&insn).unwrap();
                self.evex_vector(&insn, form, false, next, index, rip);
            }
            // AVX and AVX-512 moves, integer logic, arithmetic and compares, byte compares and
            // tests into an opmask register, broadcasts from a general register, vpmovmskb and
            // kmov (see `evex_form`). Unmasked moves are i64 copies; the rest need wasm SIMD.
            _ if (insn.evex || insn.vex) && (!is_mem || plain) => {
                let Some(form) = evex_form(&insn) else {
                    return false;
                };
                match form.kind {
                    EvexKind::Move { load, aligned } if insn.evex_mask == 0 => {
                        self.vector_move(
                            &insn,
                            load,
                            aligned,
                            form.bytes,
                            Some(form.gate),
                            next,
                            index,
                            rip,
                        );
                    }
                    EvexKind::MaskToGeneral { .. } | EvexKind::GeneralToMask { .. } => {
                        self.kmov(&insn, form.kind, index, rip);
                    }
                    _ if self.addrs.simd && lane_form_inline(&form) => {
                        self.evex_vector(&insn, form, false, next, index, rip);
                    }
                    _ => return false,
                }
            }
            // bswap r32 / r64 (the 16-bit form is undefined and stays in the interpreter)
            0x1c8..=0x1cf if wide => self.bswap(opcode_register(&insn), osz),
            // group 5: /2 call near, /4 jmp near (r/m64), /6 push r/m64
            0xff if plain && !insn.p66 && matches!(insn.reg & 7, 2 | 4 | 6) => {
                let slot = self.stack_slot() as u8;
                if insn.reg & 7 == 2 {
                    self.legacy_shadow_stack_guard(k, rip);
                }
                match Self::rm_src(&insn, slot) {
                    Src::Reg(reg, _) => self.read_reg(reg, false, slot),
                    _ => {
                        self.operand(&insn, next);
                        self.mem_load(slot, false, k, rip, false);
                    }
                }
                match insn.reg & 7 {
                    2 => {
                        // The target is read before the push, so `call [rsp + n]` sees the old rsp.
                        self.c.local_set(SCRATCH);
                        self.rip_to(next);
                        self.c.local_set(VALUE);
                        self.push_return_address(k, rip, true);
                        self.chain_to_local(SCRATCH, retired);
                        self.inlined += 1;
                        return true;
                    }
                    4 => {
                        self.c.local_set(SCRATCH);
                        self.chain_to_local(SCRATCH, retired);
                        self.inlined += 1;
                        return true;
                    }
                    _ => {
                        self.c.local_set(VALUE);
                        self.push_value(next, k, rip);
                    }
                }
            }
            // lfence, mfence, sfence: nothing to order
            0x1ae if !is_mem && insn.rep == 0 && matches!(insn.reg & 7, 5..=7) => {}
            // cdqe / cwde
            0x98 if wide => {
                if osz == 8 {
                    self.read_reg(GUEST_RAX, false, 4);
                    self.c.op(op::I64_EXTEND32_S);
                } else {
                    self.read_reg(GUEST_RAX, false, 2);
                    self.c
                        .op(op::I64_EXTEND16_S)
                        .i64_const(LOW_DWORD)
                        .op(op::I64_AND);
                }
                self.c.local_set(VALUE);
                self.write_reg(GUEST_RAX, false, 8, VALUE);
            }
            // cqo / cdq: rdx (edx, zero-extended) gets the sign of rax (eax)
            0x99 if wide => {
                self.read_reg(GUEST_RAX, false, osz);
                if osz == 8 {
                    self.c.i64_const(SIGN_FILL_SHIFT).op(op::I64_SHR_S);
                } else {
                    self.c
                        .op(op::I64_EXTEND32_S)
                        .i64_const(SIGN_FILL_SHIFT)
                        .op(op::I64_SHR_S)
                        .i64_const(LOW_DWORD)
                        .op(op::I64_AND);
                }
                self.c.local_set(VALUE);
                self.write_reg(GUEST_RDX, false, 8, VALUE);
            }
            // lea; `ea` would add a segment base, which lea must not
            0x8d if wide && is_mem => {
                // a 32-bit one adds no base (`ea`)
                if has_segment_base(&insn) && !self.legacy32 {
                    return false;
                }
                self.ea(&insn, next);
                self.c.local_get(ADDR);
                if osz == 4 {
                    self.c.i64_const(LOW_DWORD).op(op::I64_AND);
                }
                self.c.local_set(VALUE);
                self.write_reg(insn.reg, false, 8, VALUE);
            }
            // movsxd r64, r/m32
            0x63 if osz == 8 && !insn.addr32 && !insn.lock && !insn.p66 && (!is_mem || plain) => {
                if is_mem {
                    self.operand(&insn, next);
                    self.mem_load(4, true, k, rip, false);
                } else {
                    self.read_reg(insn.rm, false, 4);
                    self.c.op(op::I64_EXTEND32_S);
                }
                self.c.local_set(VALUE);
                self.write_reg(insn.reg, false, 8, VALUE);
            }
            // movzx (0f b6, b7) / movsx (0f be, bf) from a byte (even opcode) or word source; a
            // 16-bit destination (66) keeps bits 63:16
            0x1b6 | 0x1b7 | 0x1be | 0x1bf if (wide || word) && (!is_mem || plain) => {
                let source_size: u8 = if insn.op & 1 == 0 { 1 } else { 2 };
                let signed = insn.op >= 0x1b8;
                if is_mem {
                    self.operand(&insn, next);
                    self.mem_load(source_size, signed, k, rip, false);
                } else {
                    let (reg, high) = if source_size == 1 {
                        Self::named_register(&insn, insn.rm, 1)
                    } else {
                        (insn.rm, false)
                    };
                    self.read_reg(reg, high, source_size);
                    if signed && let Some(extend) = sign_extend_opcode(source_size) {
                        self.c.op(extend);
                    }
                }
                if osz == 4 {
                    self.c.i64_const(LOW_DWORD).op(op::I64_AND);
                }
                self.c.local_set(VALUE);
                self.write_reg(insn.reg, false, osz, VALUE);
            }
            // push r64. The register is read before rsp is stored, so `push rsp` pushes the old
            // value.
            0x50..=0x57 if !insn.p66 => {
                self.read_reg(opcode_register(&insn), false, 8);
                self.c.local_set(VALUE);
                self.push_value(next, k, rip);
            }
            // push imm32 / imm8, sign-extended to 64 bits by the decoder.
            0x68 | 0x6a if !insn.p66 && !insn.lock => {
                self.c.i64_const(insn.imm).local_set(VALUE);
                self.push_value(next, k, rip);
            }
            // pop r64. The register is written last so `pop rsp` ends up with the popped value.
            0x58..=0x5f if !insn.p66 => {
                self.pop_value(k, rip);
                self.write_reg(opcode_register(&insn), false, 8, VALUE);
            }
            // nop, prefetchw (0f 0d), and the 0f 18..1f hint/nop group. 0x90 with REX.B is xchg
            // r8, rax, and `f3 90` is pause, which an SVM guest can intercept.
            0x90 | 0x10d | 0x118..=0x11f => {
                if insn.op == 0x90 && (insn.rex & GUEST_REX_B != 0 || insn.rep != 0)
                    || is_rdssp(&insn)
                {
                    return false;
                }
            }
            0x70..=0x7f | 0x180..=0x18f if self.plan.targets[k as usize].is_some() => {
                self.condition((insn.op & 15) as u8);
                self.c.begin_if(BLOCK_VOID);
                self.internal_branch(k as usize);
                self.end();
                self.inlined += 1;
                return true;
            }
            0x70..=0x7f | 0x180..=0x18f => {
                let target = next.wrapping_add(insn.imm as u64);
                if self.last {
                    self.jcc((insn.op & 15) as u8, target, next, retired);
                } else {
                    // A side exit; the not-taken path goes on in this block, with the flags (and
                    // the fused locals) as they were.
                    self.condition((insn.op & 15) as u8);
                    self.c.begin_if(BLOCK_VOID);
                    self.count_exit(ExitSource::Branch, next, target);
                    self.chain_to(target, retired);
                    self.end();
                }
                self.inlined += 1;
                return true;
            }
            // jrcxz rel8, or jecxz with 67: the jcc shape on rcx (ecx) being zero. It is not in
            // `keeps_pending_record`, so a deferred flag record was flushed above and both exits
            // find it in `Cpu`.
            JRCXZ => {
                let target = next.wrapping_add(insn.imm as u64);
                let count_size = if insn.addr32 { 4 } else { 8 };
                self.read_reg(GUEST_RCX, false, count_size);
                self.c.op(op::I64_EQZ);
                self.c.begin_if(BLOCK_VOID);
                if self.plan.targets[k as usize].is_some() {
                    self.internal_branch(k as usize);
                } else {
                    self.count_exit(ExitSource::Branch, next, target);
                    self.chain_to(target, retired);
                }
                self.end();
                if self.last {
                    self.count_exit(ExitSource::FallThrough, next, next);
                    self.chain_to(next, retired);
                }
                self.inlined += 1;
                return true;
            }
            0xe9 | 0xeb if self.plan.targets[k as usize].is_some() => {
                // Into the region: nothing at all when the target is next in the list.
                self.internal_branch(k as usize);
                self.inlined += 1;
                return true;
            }
            0xe9 | 0xeb => {
                let target = next.wrapping_add(insn.imm as u64);
                self.count_exit(ExitSource::Jump, next, target);
                self.chain_to(target, retired);
                self.inlined += 1;
                return true;
            }
            // call rel32. The block ends here, so no `smc_check` is needed after the push.
            0xe8 if !(self.legacy32 && insn.p66) => {
                self.legacy_shadow_stack_guard(k, rip);
                self.rip_to(next);
                self.c.local_set(VALUE);
                // `call` to the next instruction (getting rip) leaves the shadow stack alone.
                self.push_return_address(k, rip, insn.imm != 0);
                let target = next.wrapping_add(insn.imm as u64);
                self.count_exit(ExitSource::Call, next, target);
                self.chain_to(target, retired);
                self.inlined += 1;
                return true;
            }
            0xc3 if !(self.legacy32 && insn.p66) => {
                self.legacy_shadow_stack_guard(k, rip);
                self.pop_return_address(k, rip, 0);
                self.chain_to_local(VALUE, retired);
                self.inlined += 1;
                return true;
            }
            // ret imm16 (stdcall) in 32-bit code
            0xc2 if self.legacy32 && !insn.p66 => {
                self.legacy_shadow_stack_guard(k, rip);
                self.pop_return_address(k, rip, insn.imm as u16 as i64);
                self.chain_to_local(VALUE, retired);
                self.inlined += 1;
                return true;
            }
            // movs, cmps, stos, lods and scas without rep in 32-bit code, and in 64-bit code
            // without FS or GS (`legacy_string`)
            0xa4..=0xa7 | 0xaa..=0xaf
                if (self.legacy32 && insn.rep == 0 && !insn.lock && insn.addr32)
                    || inline_long_string(&insn) =>
            {
                store = self.legacy_string(&insn, k, rip);
            }
            // mov al/eax, [moffs] and mov [moffs], al/eax in 32-bit code: an absolute offset in
            // the immediate (the decoder's moffs is 8 bytes in 64-bit code, left to the
            // interpreter)
            0xa0..=0xa3 if self.legacy32 && !insn.lock && insn.addr32 => {
                let size = if insn.op & 1 == 0 { 1 } else { osz };
                self.c.i64_const(insn.imm as u32 as i64).local_set(ADDR);
                self.legacy_segment(&insn);
                if insn.op < 0xa2 {
                    self.mem_load(size, false, k, rip, false);
                    self.c.local_set(VALUE);
                    self.write_reg(GUEST_RAX, false, size, VALUE);
                } else {
                    self.read_reg(GUEST_RAX, false, size);
                    self.c.local_set(VALUE);
                    self.final_store(size, VALUE, next, k, rip);
                }
            }
            // MMX moves, lane arithmetic, punpckl* and pshufw (`MmxForm`)
            _ if plain && mmx_form(&insn).is_some_and(|form| self.mmx_form_inline(form)) => {
                let form = mmx_form(&insn).unwrap();
                self.mmx(&insn, form, next, index, rip);
            }
            // movss/movsd, movlps/movlpd, movhps/movhpd and movq xmm, xmm/m64 (`partial_move`)
            _ if plain && partial_move(&insn).is_some() => {
                let form = partial_move(&insn).unwrap();
                self.partial_move(&insn, form, next, index, rip);
            }
            // The legacy SSE forms of the lane engine (`vector::legacy_form`): arithmetic, packs,
            // unpacks, shuffles, blends and shifts the paths above do not take
            _ if plain
                && self.addrs.simd
                && legacy_form(&insn).is_some_and(|form| lane_form_inline(&form)) =>
            {
                let form = legacy_form(&insn).unwrap();
                self.evex_vector(&insn, form, false, next, index, rip);
            }
            // The SHA extensions, pshufd, palignr, pshufb, the SSE2 integer instructions that
            // `vector_alu` leaves, pshuflw/pshufhw, pblendw, movhlps/movlhps: see `whole_vector`
            _ if plain && whole_vector(&insn).is_some() => {
                let form = whole_vector(&insn).unwrap();
                self.whole_vector(&insn, form, next, k, rip);
            }
            _ => return false,
        }
        if store {
            self.smc_check(k, next);
        }
        self.inlined += 1;
        true
    }

    /// A `WholeVector` instruction (the SHA extensions, pshufd, palignr, pshufb) through
    /// `helper_whole_vector`, with the source loaded from its register or, 16-byte aligned, from
    /// memory. The SSE gate failing (checked at the block's first SSE instruction), a misaligned
    /// operand or a TLB miss runs the instruction in the interpreter instead, which raises the
    /// fault or does the slow access. Neither path touches the flags.
    fn whole_vector(&mut self, insn: &Insn, form: WholeVector, next: u64, k: u32, rip: u64) {
        let is_register = insn.md == MODRM_MOD_REGISTER;
        // Pushes the fast path's i32 condition, each part `and`ed onto the ones before.
        let mut conditions = 0;
        if !self.sse_gated {
            self.sse_gated = true;
            self.mmx_gated = true;
            self.c
                .local_get(CPU)
                .mem(op::I64_LOAD, CR0)
                .i64_const((CR0_EM | CR0_TS) as i64)
                .op(op::I64_AND)
                .op(op::I64_EQZ);
            self.c
                .local_get(CPU)
                .mem(op::I64_LOAD, CR4)
                .i64_const(CR4_OSFXSR as i64)
                .op(op::I64_AND)
                .i64_const(0)
                .op(op::I64_NE)
                .op(op::I32_AND);
            conditions += 1;
        }
        if !is_register {
            self.ea(insn, next);
            self.c
                .local_get(ADDR)
                .i64_const(VECTOR_ALIGNMENT - 1)
                .op(op::I64_AND)
                .op(op::I64_EQZ);
            // An aligned 16-byte access never crosses a page, so the probe's one entry covers it.
            self.probe_condition(XMM_SIZE, false);
            self.c.op(op::I32_AND);
            if conditions > 0 {
                self.c.op(op::I32_AND);
            }
            conditions += 1;
        }
        if conditions > 0 {
            self.c.begin_if(BLOCK_VOID);
        }
        // `helper_whole_vector` writes only xmm `reg` and reads `Cpu` (current, the cache being
        // write-through), so the instruction keeps the cache by forgetting that lane
        self.uses_vector_cache = true;
        self.c
            .local_get(CPU)
            .i64_const(form.packed(insn.reg) as i64);
        if is_register && self.addrs.simd {
            self.push_register_lane(insn.rm, 0);
            self.c
                .local_tee(VECTOR_FIRST)
                .extract_lane(simd::I64X2_EXTRACT_LANE, 0)
                .local_get(VECTOR_FIRST)
                .extract_lane(simd::I64X2_EXTRACT_LANE, 1);
        } else {
            for half in [0, XMM_HALF] {
                if is_register {
                    self.c
                        .local_get(CPU)
                        .mem(op::I64_LOAD, XMM + XMM_SIZE * insn.rm as u32 + half);
                } else {
                    self.host_address();
                    self.c.mem(op::I64_LOAD, half);
                }
            }
        }
        self.c
            .call_import(import::WHOLE_VECTOR, &self.addrs.calls)
            .op(op::DROP);
        self.forget_lane(vector_lane_offset(insn.reg, 0) as u32);
        if conditions > 0 {
            // Not `helper`: that pays for the instructions before this one at translation time,
            // which a path that is only sometimes taken cannot do.
            self.c.op(op::ELSE);
            self.helper_in_branch(k as usize, rip);
            self.end();
        }
    }

    /// `rips[k]` is the guest rip of instruction `k`; `end_rip` is the rip after the last one.
    pub fn compile(&mut self, rips: &[u64], end_rip: u64) {
        let count = self.insns.len();
        self.entry_rip = rips[0];
        self.c.count_from(None, "block entry");
        self.rips = rips.to_vec();
        self.c
            .local_get(CPU)
            .mem(op::I32_LOAD, TLB_ACTIVE_BASE)
            .local_set(TLB_BASE);
        self.c
            .local_get(CPU)
            .mem(op::I64_LOAD, RIP)
            .i64_const(PAGE_MASK_NEG)
            .op(op::I64_AND)
            .local_set(PAGE_BASE);
        // Without chaining (the lockstep verifier) every block runs once per call; a straddler
        // has no loop to speak of.
        if self.addrs.chain != 0
            && self.link_cells != 0
            && jumps_to(self.insns, rips, self.entry_rip)
        {
            // Of type i64 like the function: every way out of the loop leaves the block, so
            // its end is never reached, and the function's result type checks after it.
            self.c.begin_loop(BLOCK_I64);
            self.self_loop = Some(self.c.depth());
        }
        self.plan = RegionPlan::of(self.insns, rips);
        self.open_region_blocks();
        for index in 0..count {
            let rip = rips[index];
            let next = blocks::next_rip(self.insns, rips, index);
            if self.plan.joins[index] {
                self.enter_join(index);
            }
            self.c.count_from(Some(index), "");
            self.last = index + 1 == count;
            let terminal = ends_block(&self.insns[index]);
            let clobbering_before = self.vector_clobbering_calls;
            if self.lower_inline(index, rip, next) {
                self.after_instruction(index, clobbering_before);
                let side_exit = !self.last && is_conditional_branch(&self.insns[index]);
                if is_inline_terminator(&self.insns[index]) && !side_exit {
                    if self.last {
                        self.finish();
                        return;
                    }
                    // The rest of the region is reached by its internal branches.
                    continue;
                }
                if terminal && !is_inline_terminator(&self.insns[index]) {
                    // An inline instruction the run loop must see the effect of (popf): back to
                    // it, not on to the next block. (A jcc is terminal too, but one that is not
                    // the block's last is a side exit, after which the block goes on.)
                    self.flush_flags();
                    self.store_rip(next);
                    self.exit_ok(index as u32 + 1);
                    if self.last {
                        self.finish();
                        return;
                    }
                }
                continue;
            }
            self.helper(index, rip, terminal);
            self.after_instruction(index, clobbering_before);
            if terminal && self.last {
                self.finish();
                return;
            }
        }
        self.count_exit(ExitSource::FallThrough, end_rip, end_rip);
        self.chain_to(end_rip, count as u32);
        self.finish();
    }
}

/// Whether `insn`, lowered inline, can leave a pending flag record (`Gen::pending_record`) where
/// it is: it either replaces the record by deferring its own (add, sub, logic ops, cmp, test,
/// inc, dec, neg into a register), or leaves the flags alone and neither reads the record from
/// `Cpu` nor writes `RES`, `RHS` or `CARRY`, which hold its values. Anything else stores the
/// record first; so does anything not lowered inline (`Gen::helper`).
///
/// A flag writer with a memory destination must store the old record first: it computes its
/// result into `RES` (and `RHS`) before the store, and if the store faults the exception frame
/// must get the flags from before the instruction.
fn keeps_pending_record(insn: &Insn) -> bool {
    let register_destination = insn.md == MODRM_MOD_REGISTER;
    match insn.op {
        0x00..=0x3f if insn.op & 7 < 6 => {
            let alu_op = ((insn.op >> 3) & 7) as u8;
            let writes_memory = insn.op & 7 < 2 && !register_destination && alu_op != ALU_CMP;
            !matches!(alu_op, ALU_ADC | ALU_SBB) && !writes_memory
        }
        0x80 | 0x81 | 0x83 => {
            let alu_op = insn.reg & 7;
            !matches!(alu_op, ALU_ADC | ALU_SBB) && (register_destination || alu_op == ALU_CMP)
        }
        0x84 | 0x85 | 0xa8 | 0xa9 => true,
        // test, not (no flags), neg
        0xf6 | 0xf7 => match insn.reg & 7 {
            0 | 2 => true,
            3 => register_destination,
            _ => false,
        },
        // inc, dec; call, jmp and push r/m
        0xfe | 0xff => match insn.reg & 7 {
            0 | 1 => register_destination,
            2 | 4 | 6 => insn.op == 0xff,
            _ => false,
        },
        // mov, lea, movsxd, cbw/cdq family, push, pop, nops, fences, setcc, cmovcc, movzx/movsx,
        // the jumps, call and ret, bswap, shlx/shrx/sarx
        0x88..=0x8b
        | 0xc6
        | 0xc7
        | 0xb0..=0xbf
        | 0x8d
        | 0x63
        | 0x98
        | 0x99
        | 0x50..=0x5f
        | 0x68
        | 0x6a
        | 0x90
        | 0x10d
        | 0x118..=0x11f
        | 0x1ae
        | 0x190..=0x19f
        | 0x140..=0x14f
        | 0x1b6
        | 0x1b7
        | 0x1be
        | 0x1bf
        | 0x70..=0x7f
        | 0x180..=0x18f
        | 0xe8
        | 0xe9
        | 0xeb
        | 0xc3
        | 0x1c8..=0x1cf => true,
        // shlx, shrx and sarx leave the flags alone; bextr writes `Cpu::eflags` and `RES` itself,
        // so a record pending before it must be flushed first
        VEX_BMI_SHIFT_OR_BEXTR => insn.p66 || insn.rep != 0,
        VEX_BMI_MULX => insn.rep == PREFIX_F2,
        // they write `Cpu::eflags` and set `lazy_op` to `Eflags` directly
        KORTEST | KTEST => false,
        // ucomis/comis (EVEX ones too) do as well, and the scalar conversions use the integer
        // locals a pending record may refer to
        _ if scalar_float_form(insn).is_some() => false,
        // the vector moves and integer instructions, legacy, VEX and EVEX, movd/movq and kmov
        0x110 | 0x111 | 0x128 | 0x129 | MOVNTPS | MOVNTDQ | MOVNTDQA | 0x16f | 0x17f
        | MOVD_TO_VECTOR | MOVD_FROM_VECTOR => true,
        PSHIFT_QUADWORD_IMMEDIATE | MOVQ_STORE => true,
        0x1d4 | 0x1d7 | 0x1da | 0x1db | 0x1de | 0x1df | 0x1eb | 0x1ef | 0x174..=0x176 => true,
        0x1f8..=0x1fe => true,
        // the lane engine's legacy SSE forms and the floating-point ones, which leave the flags
        // alone like the rest
        _ => {
            insn.evex
                || (insn.vex && evex_form(insn).is_some())
                || legacy_form(insn).is_some()
                || float_form(insn).is_some()
        }
    }
}

/// The wasm SIMD instruction that is `operation` on lanes of `1 << lane_log2` bytes by itself,
/// `first op second`, where there is one (`Gen::lane_alu` builds the others).
fn single_lane_op(operation: VectorOp, lane_log2: u32) -> Option<u32> {
    use simd::*;
    let by_width = match operation {
        VectorOp::And => return Some(V128_AND),
        VectorOp::Or => return Some(V128_OR),
        VectorOp::Xor => return Some(V128_XOR),
        VectorOp::CompareEqual => [
            Some(I8X16_EQ),
            Some(I16X8_EQ),
            Some(I32X4_EQ),
            Some(I64X2_EQ),
        ],
        VectorOp::CompareGreater => [
            Some(I8X16_GT_S),
            Some(I16X8_GT_S),
            Some(I32X4_GT_S),
            Some(I64X2_GT_S),
        ],
        VectorOp::MinUnsigned => [
            Some(I8X16_MIN_U),
            Some(I16X8_MIN_U),
            Some(I32X4_MIN_U),
            None,
        ],
        VectorOp::MaxUnsigned => [
            Some(I8X16_MAX_U),
            Some(I16X8_MAX_U),
            Some(I32X4_MAX_U),
            None,
        ],
        VectorOp::MinSigned => [
            Some(I8X16_MIN_S),
            Some(I16X8_MIN_S),
            Some(I32X4_MIN_S),
            None,
        ],
        VectorOp::MaxSigned => [
            Some(I8X16_MAX_S),
            Some(I16X8_MAX_S),
            Some(I32X4_MAX_S),
            None,
        ],
        VectorOp::Add => [
            Some(I8X16_ADD),
            Some(I16X8_ADD),
            Some(I32X4_ADD),
            Some(I64X2_ADD),
        ],
        VectorOp::Subtract => [
            Some(I8X16_SUB),
            Some(I16X8_SUB),
            Some(I32X4_SUB),
            Some(I64X2_SUB),
        ],
        VectorOp::AddSaturateSigned => [Some(I8X16_ADD_SAT_S), Some(I16X8_ADD_SAT_S), None, None],
        VectorOp::AddSaturateUnsigned => [Some(I8X16_ADD_SAT_U), Some(I16X8_ADD_SAT_U), None, None],
        VectorOp::SubtractSaturateSigned => {
            [Some(I8X16_SUB_SAT_S), Some(I16X8_SUB_SAT_S), None, None]
        }
        VectorOp::SubtractSaturateUnsigned => {
            [Some(I8X16_SUB_SAT_U), Some(I16X8_SUB_SAT_U), None, None]
        }
        VectorOp::Average => [Some(I8X16_AVGR_U), Some(I16X8_AVGR_U), None, None],
        VectorOp::MultiplyLow => [None, Some(I16X8_MUL), Some(I32X4_MUL), None],
        VectorOp::MultiplyAddWords => [None, None, Some(I32X4_DOT_I16X8_S), None],
        // the lane width is the source's: words to bytes, dwords to words
        VectorOp::PackSigned => [
            None,
            Some(I8X16_NARROW_I16X8_S),
            Some(I16X8_NARROW_I32X4_S),
            None,
        ],
        VectorOp::PackUnsigned => [
            None,
            Some(I8X16_NARROW_I16X8_U),
            Some(I16X8_NARROW_I32X4_U),
            None,
        ],
        _ => return None,
    };
    by_width.get(lane_log2 as usize).copied().flatten()
}

/// The i16x8/i32x4/i64x2 shift by an immediate for `vector::ElementShift` on elements of
/// `1 << element_log2` bytes.
fn shift_opcode(shift: ElementShift, element_log2: u32) -> Option<u32> {
    use simd::*;
    let by_width = match shift {
        ElementShift::Left => [None, Some(I16X8_SHL), Some(I32X4_SHL), Some(I64X2_SHL)],
        ElementShift::RightLogical => [
            None,
            Some(I16X8_SHR_U),
            Some(I32X4_SHR_U),
            Some(I64X2_SHR_U),
        ],
        ElementShift::RightArithmetic => [
            None,
            Some(I16X8_SHR_S),
            Some(I32X4_SHR_S),
            Some(I64X2_SHR_S),
        ],
    };
    by_width.get(element_log2 as usize).copied().flatten()
}

/// pabsb/w/d: wasm's abs wraps, so `-0x80` stays as it does on x86.
fn absolute_opcode(lane_log2: u32) -> Option<u32> {
    [simd::I8X16_ABS, simd::I16X8_ABS, simd::I32X4_ABS]
        .get(lane_log2 as usize)
        .copied()
}

/// Whether `Gen::float_vector` lowers `form`: everything but the FMAs, which need one rounding of
/// the exact product and sum. Wasm has no fused multiply-add but relaxed SIMD's, whose result
/// the engine may round once or twice, so they stay in the interpreter.
fn float_form_inline(form: &FloatForm) -> bool {
    !matches!(form.op, FloatOp::Fused { .. })
}

/// Whether `Gen::evex_vector` lowers `form` (with wasm SIMD): every lane-wise operation, shift and
/// absolute value at a width wasm has an instruction (or a short sequence) for, which is every one
/// the classifiers produce; anything else is left to the interpreter rather than miscompiled.
fn lane_form_inline(form: &EvexForm) -> bool {
    match form.kind {
        EvexKind::Alu { op, lane_log2 } => {
            single_lane_op(op, lane_log2).is_some()
                || op == VectorOp::AndNot
                || (matches!(
                    op,
                    VectorOp::MultiplyHighSigned | VectorOp::MultiplyHighUnsigned
                ) && lane_log2 == 1)
                || (matches!(
                    op,
                    VectorOp::MultiplyEvenSigned | VectorOp::MultiplyEvenUnsigned
                ) && lane_log2 == 3)
                || op == VectorOp::ShuffleBytes
        }
        EvexKind::Shift {
            shift,
            element_log2,
            ..
        } => shift_opcode(shift, element_log2).is_some(),
        EvexKind::Absolute { lane_log2 } => absolute_opcode(lane_log2).is_some(),
        _ => true,
    }
}

/// Whether a jcc or a direct jmp among `insns` (at page offsets `rips`) targets page offset
/// `target`.
fn jumps_to(insns: &[Insn], rips: &[u64], target: u64) -> bool {
    insns.iter().enumerate().any(|(index, insn)| {
        let next = blocks::next_rip(insns, rips, index);
        (is_conditional_branch(insn) || matches!(insn.op, 0xe9 | 0xeb))
            && next.wrapping_add(insn.imm as u64) == target
    })
}

impl CompiledBlock {
    pub fn function(&self) -> Function<'_> {
        Function {
            type_index: BLOCK_TYPE,
            code: &self.code,
            hints: &self.hints,
            i32_locals: I32_LOCALS,
            i64_locals: I64_LOCALS,
            v128_locals: self.v128_locals,
        }
    }
}

/// Generates the function for one block. `insns` must outlive the code, which points into it, and
/// so must the `link_cells_for(insns)` cells at `link_cells` (0: the exits are not linked).
pub(crate) fn compile_block(
    addrs: &Addrs,
    insns: &[Insn],
    rips: &[u64],
    end_rip: u64,
    link_cells: u32,
) -> CompiledBlock {
    let mut generator = Gen::new(addrs, insns, link_cells, link_cells_for(insns));
    #[cfg(jit_profile)]
    {
        generator.c.recorder.profile = Some(super::profile::BlockProfile::for_block(insns, rips));
    }
    generator.compile(rips, end_rip);
    CompiledBlock {
        #[cfg(jit_profile)]
        profile: generator
            .c
            .recorder
            .finish(&generator.c.bytes, super::wasm_encode::measure_operator),
        code: generator.c.bytes,
        hints: generator.c.hints,
        inlined: generator.inlined,
        flag_records_skipped: generator.flag_records_skipped,
        v128_locals: if generator.vector_locals {
            V128_LOCALS
        } else {
            0
        },
    }
}

/// Inside the chain stub's `if` for a jump cache entry whose physical address is not that of
/// `stub_rip`: falls out of the `if` (and on to the slot and validity checks) only when the entry
/// is the straddling block of this address and the page after `stub_rip`'s is still mapped
/// executable to the physical page that block was decoded from, as `Jit::lookup_straddler` checks;
/// otherwise branches to the stub's miss path (`br 1`). Without this, every run of a straddler
/// (a hot loop that crosses a page) returned to the run loop. Reuses `tlb_entry` and `stub_phys`,
/// which nothing after it reads.
fn straddler_check(
    c: &mut Code,
    tables: &ChainTables,
    cache_entry: u32,
    tlb_entry: u32,
    stub_rip: u32,
    stub_phys: u32,
) {
    const MISS: u32 = 1;
    let next_page = stub_phys;
    c.local_get(cache_entry)
        .mem(op::I64_LOAD, tables.entry_phys)
        .local_get(stub_phys)
        .i64_const(STRADDLER_TAG as i64)
        .op(op::I64_OR)
        .op(op::I64_NE)
        .br_if(MISS);
    c.local_get(stub_rip)
        .i64_const(PAGE_MASK_NEG)
        .op(op::I64_AND)
        .i64_const(PAGE_SIZE as i64)
        .op(op::I64_ADD)
        .local_set(next_page);
    c.local_get(next_page)
        .i64_const(PAGE_SHIFT)
        .op(op::I64_SHR_U)
        .i64_const(TLB_ENTRIES_PER_MODE as i64 - 1)
        .op(op::I64_AND)
        .op(op::I32_WRAP_I64)
        .i32_const(TLB_ENTRY_SHIFT)
        .op(op::I32_SHL)
        .local_get(CPU)
        .mem(op::I32_LOAD, TLB_ACTIVE_BASE)
        .op(op::I32_ADD)
        .local_set(tlb_entry);
    c.local_get(tlb_entry)
        .mem(op::I64_LOAD, TLB_TAG_EXEC)
        .local_get(next_page)
        .op(op::I64_NE)
        .br_if(MISS);
    // the second page's physical page number against the one kept above the block index
    c.local_get(next_page)
        .local_get(tlb_entry)
        .mem(op::I64_LOAD, TLB_ADDEND_EXEC)
        .op(op::I64_ADD)
        .local_get(CPU)
        .mem(op::I64_LOAD, RAM_BASE)
        .op(op::I64_SUB)
        .i64_const(PAGE_SHIFT)
        .op(op::I64_SHR_U)
        .local_get(cache_entry)
        .mem(op::I64_LOAD, tables.entry_block)
        .i64_const(SLOT_BLOCK_BITS as i64)
        .op(op::I64_SHR_U)
        .op(op::I64_NE)
        .br_if(MISS);
}

/// Where the chain stub finds what it looks blocks up in: the jump cache and the validity table
/// (`wasm.rs`), as addresses and the layout of one cache entry.
pub(crate) struct ChainTables {
    pub jump_cache: u32,
    pub valid: u32,
    /// `Addrs::jump_targets`.
    pub jump_targets: u32,
    /// log2 of the size of one jump cache entry, and the offsets of its fields.
    pub entry_shift: u32,
    pub entry_phys: u32,
    pub entry_block: u32,
    pub entry_slot: u32,
    /// log2 of the number of entries.
    pub index_bits: u32,
}

/// The module of the chain stub, a `block`-typed function every block tail-calls to continue at
/// `Cpu::rip`, the equivalent of `arch_x64::chain_stub`. It is entered with `icount` already
/// charged for the successor's first instruction (which `Cpu::run` would have charged) and
/// `Cpu::rip` set, and tail-calls the successor when all of these hold, else leaves for the run
/// loop, which then takes the normal path (event servicing, interrupts, page walk, translation):
///
/// - `icount` has not reached `Cpu::next_event`, so the device tick and interrupt check the loop
///   does at block boundaries are not starved;
/// - `block_exit_requested` is clear: a store of the block just left hit a page holding
///   translated code, and the successor may be stale;
/// - the exec TLB half the blocks run in has the page, so the physical address is known without
///   a walk and permissions were already checked;
/// - the jump cache has a block for exactly this rip and physical address (the key `Jit::lookup`
///   uses), and it was not invalidated since.
///
/// The miss path gives back the successor's pre-charge, as `native.rs` documents for
/// `Cpu::step_block`, and reports one retired instruction.
///
/// With `link` the stub is the `LINK_TYPE` variant a linkable exit calls (`Gen::linked_exit`):
/// its second parameter is the exit's link cell, which a hit fills with the block it enters.
/// `Gen::count_transition` for any function whose parameter 0 is the `Cpu`.
fn count_transition(c: &mut Code, kind: Transition) {
    if let Some(offset) = transitions::counter_offset(kind) {
        c.local_get(CPU)
            .local_get(CPU)
            .mem(op::I64_LOAD, offset)
            .i64_const(1)
            .op(op::I64_ADD)
            .mem(op::I64_STORE, offset);
    }
}

pub(crate) fn compile_chain_stub(tables: &ChainTables, link: bool) -> Vec<u8> {
    // parameters: 0 cpu, then the link cell for the linking variant; locals after them: i32 tlb
    // entry, jump cache entry, block slot; i64 rip, phys
    const LINK_CELL: u32 = 1;
    let first_local = if link { 2 } else { 1 };
    let tlb_entry = first_local;
    let cache_entry = first_local + 1;
    let block_slot = first_local + 2;
    let stub_rip = first_local + 3;
    let stub_phys = first_local + 4;
    const JUMP_HASH_FOLD_SHIFT: i64 = 16;
    let mut c = Code::default();
    c.begin_block();
    // the event budget
    c.local_get(CPU)
        .mem(op::I64_LOAD, ICOUNT)
        .local_get(CPU)
        .mem(op::I64_LOAD, NEXT_EVENT)
        .op(op::I64_GE_U)
        .br_if(0);
    c.local_get(CPU)
        .mem(op::I32_LOAD8_U, BLOCK_EXIT_REQUESTED)
        .br_if(0);
    c.local_get(CPU).mem(op::I64_LOAD, RIP).local_set(stub_rip);
    // the exec TLB entry of rip's page
    c.local_get(stub_rip)
        .i64_const(PAGE_SHIFT)
        .op(op::I64_SHR_U)
        .i64_const(TLB_ENTRIES_PER_MODE as i64 - 1)
        .op(op::I64_AND)
        .op(op::I32_WRAP_I64)
        .i32_const(TLB_ENTRY_SHIFT)
        .op(op::I32_SHL)
        .local_get(CPU)
        .mem(op::I32_LOAD, TLB_ACTIVE_BASE)
        .op(op::I32_ADD)
        .local_set(tlb_entry);
    c.local_get(tlb_entry)
        .mem(op::I64_LOAD, TLB_TAG_EXEC)
        .local_get(stub_rip)
        .i64_const(PAGE_MASK_NEG)
        .op(op::I64_AND)
        .op(op::I64_NE)
        .br_if(0);
    // phys = rip + addend - ram_base, with the vCPU's code tag ORed in (`Cpu::chain_phys_bias`)
    c.local_get(stub_rip)
        .local_get(tlb_entry)
        .mem(op::I64_LOAD, TLB_ADDEND_EXEC)
        .op(op::I64_ADD)
        .local_get(CPU)
        .mem(op::I64_LOAD, CHAIN_PHYS_BIAS)
        .op(op::I64_SUB)
        .local_set(stub_phys);
    // the jump cache entry: index = (rip ^ (rip >> 16)) & mask, as `jump_cache_hash`
    c.local_get(stub_rip)
        .local_get(stub_rip)
        .i64_const(JUMP_HASH_FOLD_SHIFT)
        .op(op::I64_SHR_U)
        .op(op::I64_XOR)
        .i64_const((1 << tables.index_bits) - 1)
        .op(op::I64_AND)
        .op(op::I32_WRAP_I64)
        .i32_const(tables.entry_shift as i32)
        .op(op::I32_SHL)
        .i32_const(tables.jump_cache as i32)
        .op(op::I32_ADD)
        .local_set(cache_entry);
    c.local_get(cache_entry)
        .mem(op::I64_LOAD, 0)
        .local_get(stub_rip)
        .op(op::I64_NE)
        .br_if(0);
    c.local_get(cache_entry)
        .mem(op::I64_LOAD, tables.entry_phys)
        .local_get(stub_phys)
        .op(op::I64_NE)
        .begin_if(BLOCK_VOID);
    straddler_check(&mut c, tables, cache_entry, tlb_entry, stub_rip, stub_phys);
    c.op(op::END);
    c.local_get(cache_entry)
        .mem(op::I32_LOAD, tables.entry_slot)
        .local_tee(block_slot)
        .op(op::I32_EQZ)
        .br_if(0);
    // the block may have been invalidated since the entry was made (a straddler's index has its
    // second page above it)
    c.local_get(cache_entry)
        .mem(op::I32_LOAD, tables.entry_block)
        .i32_const(SLOT_BLOCK_MASK as i32)
        .op(op::I32_AND)
        .i32_const(tables.valid as i32)
        .op(op::I32_ADD)
        .mem(op::I32_LOAD8_U, 0)
        .op(op::I32_EQZ)
        .br_if(0);
    // A straddler is never linked: a linked exit skips the second page's check.
    if link {
        c.local_get(cache_entry)
            .mem(op::I64_LOAD, tables.entry_phys)
            .i64_const(0)
            .op(op::I64_GE_S)
            .begin_if(BLOCK_VOID);
        c.local_get(LINK_CELL)
            .local_get(cache_entry)
            .mem(op::I32_LOAD, tables.entry_block)
            .mem(op::I32_STORE, LINK_CELL_BLOCK);
        c.local_get(LINK_CELL)
            .local_get(block_slot)
            .mem(op::I32_STORE, LINK_CELL_SLOT);
        c.op(op::END);
    }
    if !link && tables.jump_targets != 0 {
        // The next exit to here finds it by itself. A straddler too: whatever changes its second
        // page's mapping changes the stamp.
        jump_target_entry(&mut c, tables.jump_targets, stub_rip, tlb_entry);
        c.local_get(tlb_entry)
            .local_get(stub_rip)
            .mem(op::I64_STORE, JUMP_TARGET_RIP);
        c.local_get(tlb_entry)
            .local_get(CPU)
            .mem(op::I64_LOAD, JUMP_STAMP)
            .local_get(block_slot)
            .op(op::I64_EXTEND_I32_U)
            .op(op::I64_OR)
            .mem(op::I64_STORE, JUMP_TARGET_WORD);
    }
    count_transition(&mut c, Transition::StubHit);
    c.local_get(CPU)
        .local_get(block_slot)
        .return_call_indirect(BLOCK_TYPE);
    c.op(op::END);
    // miss: give back the pre-charge and return to the run loop (rip is already stored)
    count_transition(&mut c, Transition::StubMiss);
    c.local_get(CPU)
        .local_get(CPU)
        .mem(op::I64_LOAD, ICOUNT)
        .i64_const(1)
        .op(op::I64_SUB)
        .mem(op::I64_STORE, ICOUNT);
    c.i64_const(1 << EXIT_COUNT_SHIFT)
        .op(op::RETURN)
        .op(op::END);
    table_module_of_type(if link { LINK_TYPE } else { BLOCK_TYPE }, &c.bytes, 3, 2)
}

/// The dispatcher: a `LINK_TYPE` function `(cpu, slot)` that tail-calls the block in table slot
/// `slot`. A linked exit calls it with the slot from its link cell (`Gen::linked_exit`), because
/// block modules do not import the table (`wasm_encode::module_of_functions`); it costs that
/// exit one more tail call.
pub(crate) fn compile_dispatch() -> Vec<u8> {
    const SLOT: u32 = 1;
    let mut c = Code::default();
    c.local_get(CPU)
        .local_get(SLOT)
        .return_call_indirect(BLOCK_TYPE)
        .op(op::END);
    table_module_of_type(LINK_TYPE, &c.bytes, 0, 0)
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
        );
        // `mem_store` had the block's exit checked where it can be asked for.
        false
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
        let bits = 8 * size as i64;
        // The value on the stack, zero-extended, to the extension the multiply needs.
        let extend = |c: &mut Code| {
            match (signed, size) {
                (false, _) => c,
                (true, 1) => c.op(op::I64_EXTEND8_S),
                (true, _) => c.op(op::I64_EXTEND16_S),
            };
        };
        match multiply.factor {
            Src::Reg(reg, high) => self.read_reg(reg, high, size),
            _ => {
                self.operand(insn, next);
                self.mem_load(size, false, index, rip, false);
            }
        }
        extend(&mut self.c);
        match multiply.other {
            Src::Reg(reg, high) => {
                self.read_reg(reg, high, size);
                extend(&mut self.c);
            }
            Src::Imm(value) => {
                self.c.i64_const(value as i64);
            }
            Src::Mem => unreachable!("only the first factor is in memory"),
        }
        self.c.op(op::I64_MUL).local_set(RES);
        match (multiply.product, size) {
            (Product::Low(reg), _) => self.write_reg(reg, false, size, RES),
            // AX is written as one word: AL and AH of the product are where they belong.
            (Product::Accumulator, 1) => self.write_reg(GUEST_RAX, false, 2, RES),
            (Product::Accumulator, _) => {
                self.write_reg(GUEST_RAX, false, 2, RES);
                self.c
                    .local_get(RES)
                    .i64_const(bits)
                    .op(op::I64_SHR_U)
                    .local_set(VALUE);
                self.write_reg(GUEST_RDX, false, 2, VALUE);
            }
        }
        self.flags = None;
        if flags_dead_after(self.insns, index as usize) {
            return;
        }
        // CF = OF = 3 when the product is not its own low half extended.
        self.c.local_get(RES).local_get(RES);
        if signed {
            extend(&mut self.c);
        } else {
            self.mask_to(size);
        }
        self.c
            .op(op::I64_NE)
            .op(op::I64_EXTEND_I32_U)
            .i64_const(CF_AND_OF)
            .op(op::I64_MUL)
            .local_set(SCRATCH_B);
        self.store_lazy(LazyFlagsOp::SzpCfOf, size, SCRATCH_B);
    }
}

#[cfg(test)]
mod tests {
    use crate::jit::diff_evex::warmed;
    use crate::jit::diff_float::{Operands, fill};
    use crate::jit::diff_tests::{HOT_RAM, difference_in, run_serialized};

    const HLT: u8 = 0xf4;
    const MXCSR_PRECISION_STICKY: u32 = 0x1fa0;
    const SEEDS: u64 = 4;

    /// Runs `code` (then hlt), after a load and a store that fill the TLB for `rbx`'s page, on
    /// every seed's operands and fails on any difference from the interpreter.
    fn assert_sequence_matches(code: &[u8]) {
        assert_matches(&warmed(&[code, &[HLT]].concat()));
    }

    fn assert_matches(code: &[u8]) {
        for seed in 0..SEEDS {
            let result = run_serialized(code, |harness| {
                fill(
                    harness,
                    Operands::Ordinary,
                    false,
                    seed,
                    MXCSR_PRECISION_STICKY,
                )
            });
            if let Some(difference) = difference_in(&result, HOT_RAM) {
                panic!("seed {seed}: {difference}");
            }
        }
    }

    /// A VEX.128 write zeroes the upper lanes behind the cache (`zero_vector_lanes`): a later
    /// 256-bit read of the register must not see the lane an earlier 256-bit write cached.
    #[test]
    fn a_vex_128_write_forgets_the_upper_lanes_it_zeroes() {
        assert_sequence_matches(&[
            0xc5, 0xf5, 0xfe, 0xc2, // vpaddd ymm0, ymm1, ymm2
            0xc5, 0xf1, 0xfe, 0xc2, // vpaddd xmm0, xmm1, xmm2
            0xc5, 0xfd, 0xfe, 0xd8, // vpaddd ymm3, ymm0, ymm0
        ]);
    }

    /// A VEX.128 register move zeroes the upper lanes behind the cache (`vector_move`).
    #[test]
    fn a_vex_128_move_forgets_the_upper_lanes_it_zeroes() {
        assert_sequence_matches(&[
            0xc5, 0xf5, 0xfe, 0xc2, // vpaddd ymm0, ymm1, ymm2
            0xc5, 0xf9, 0x6f, 0xc1, // vmovdqa xmm0, xmm1
            0xc5, 0xfd, 0xfe, 0xd8, // vpaddd ymm3, ymm0, ymm0
        ]);
    }

    /// movss between registers writes the low dword of the destination with a plain store
    /// (`partial_move`), which must forget the lane a cached paddd left.
    #[test]
    fn a_register_movss_forgets_its_destination() {
        assert_sequence_matches(&[
            0x66, 0x0f, 0xfe, 0xd3, // paddd xmm2, xmm3
            0xf3, 0x0f, 0x11, 0xca, // movss xmm2, xmm1
            0x66, 0x0f, 0xfe, 0xe2, // paddd xmm4, xmm2
        ]);
    }

    /// A whole-vector instruction whose operand misses the TLB (the block's first memory
    /// access, with nothing warming it) runs in the interpreter, which writes its destination;
    /// the cache must be reloaded on that path (`whole_vector`).
    #[test]
    fn a_whole_vector_instruction_through_the_interpreter_reloads_the_cache() {
        assert_matches(&[
            0x66, 0x0f, 0xfe, 0xca, // paddd xmm1, xmm2
            0x0f, 0x38, 0xc8, 0x0b, // sha1nexte xmm1, [rbx]
            0x66, 0x0f, 0xfe, 0xd9, // paddd xmm3, xmm1
            HLT,
        ]);
    }

    /// psrldq by 16 or more clears the register with plain stores (`vector_shift`), which must
    /// forget the lane a cached paddd left.
    #[test]
    fn a_clearing_byte_shift_forgets_its_register() {
        assert_sequence_matches(&[
            0x66, 0x0f, 0xfe, 0xca, // paddd xmm1, xmm2
            0x66, 0x0f, 0x73, 0xd9, 0x10, // psrldq xmm1, 16
            0x66, 0x0f, 0xfe, 0xd9, // paddd xmm3, xmm1
        ]);
    }
}
