//! x86-64 block generator. Mirrors `emit.rs` (read its module docs for the exit protocol and the
//! lazy flags); the guest flags map straight onto host flags, so a conditional jump, setcc or
//! cmovcc right after an inlined add/sub/logic/inc/dec/neg tests them directly (`Gen::live`).
//! Anything that clobbers host flags (TLB probes, helper calls) ends that window; then the
//! condition comes from the lazy flags via `helper_cond`.
//!
//! Instructions without an inline lowering call `helper_exec` (the interpreter). Every way out of a
//! block jumps to a shared stub in `arch_x64::prologue`: `exit_ok` with rax = `retired <<
//! EXIT_COUNT_SHIFT`, `exit_fail` with rax = the helper status and rcx = index of the instruction
//! that stopped the block, or, for a control transfer to a known guest address, `chain` (see
//! `Gen::chain_exit`), which continues straight into the successor block when it exists.
//!
//! Register roles. `CPU` and `TLB_BASE` live for the whole block. `ACC` and `OPERAND` hold the two
//! operands of an ALU-style instruction (rcx doubles as the shift count), `ADDR` the guest address
//! of the memory operand, `VALUE` what a mov-style instruction moves. Any helper call clobbers all
//! of those and the scratch registers, so what must survive a load's slow path waits in a frame
//! slot (`CARRY_IN_SLOT`, `KEPT_SLOT`).
//!
//! Guest rax, rcx, rdx, rbx, rsp, rsi and rdi live in host registers (`PINNED`) for as long as
//! generated code runs, as on aarch64 (`docs/plans/06-jit.md`, "Pinned guest registers"); the
//! other nine live in `Cpu::gpr`. Block code reads and writes guest registers only through `read_reg`/`write_reg`
//! (`ld_gpr`/`st_gpr` for whole registers), which pick the host register or the slot, and
//! reaches Rust only through `call`, which spills the pinned registers to `Cpu` and reloads them
//! afterwards unless the helper is one `call_pure` may take. Byte and word writes (al, ax, ah,
//! ...) merge without touching host flags either way (a narrow store into the slot, a narrow
//! `mov` into the host register), which is what lets flags stay live across them.

#[cfg(freestanding)]
use crate::prelude::*;
use core::mem::{offset_of, size_of};

use super::arch::{HOST_BIAS, LINK_WORD_OFFSET};
use super::blocks::{self, RegionPlan, emptied};
use super::helpers::*;
use super::lower::{
    self, ALU_ADC, ALU_ADD, ALU_AND, ALU_CMP, ALU_OR, ALU_SBB, ALU_SUB, ALU_TEST, ALU_XOR, Alu,
    Dst, Lower, Lowering, NarrowMultiply, Product, Src, has_segment_base,
};
use super::native::{
    CompiledBlock, LinkEntry, LinkSite, RETURN_LANDING_OFFSET, RETURN_RING_ENTRIES, ResolveTarget,
};
use super::probe_groups::{self, AddressKey, GuestAddress};
use super::recorder::Role;
use super::reloc::RelocTarget;
use super::stack_run::{self, StackRun, StackStep, stack_step};
use super::transitions::{self, ExitSource, Transition};
use super::vector::{
    CompareRelation, ConvertForm, ConvertOp, CryptoForm, CryptoOp, DOUBLE_INFINITY_DOUBLED,
    DOUBLE_MIN_NORMAL_DOUBLED, ElementShift, ExtendForm, FloatForm, FloatMoveMaskForm, FloatOp,
    FusedOrder, InsertExtractForm, MXCSR_HOST_EXACT, MXCSR_HOST_EXACT_BITS, MXCSR_PRECISION_FLAG,
    MXCSR_PRECISION_MASK, MaskCompareForm, MaskPredicate, SHUFFLE_SECOND, SHUFFLE_ZERO,
    SINGLE_INFINITY_DOUBLED, SINGLE_MIN_NORMAL_DOUBLED, ScalarFloatForm, ScalarFloatOp, Shuffle,
    ShuffleOperand, ShuffleSource, TernaryLogicForm, VariableShiftForm, convert_form, crypto_form,
    evex_broadcast_form, extend_form, float_broadcast_form, float_form, float_move_mask_form,
    insert_extract_form, lane_extract_form, legacy_form, mask_compare_form, scalar_float_form,
    ternary_logic_form, variable_shift_form,
};
use super::x64::*;
use crate::cpu::cet::Cet;
use crate::cpu::decode::{CodeMode, Insn, NO_REG, VEX_OP_FLAG};
use crate::cpu::flags::{
    AC, ARITH, CF, DF, IF, LazyFlagsOp, OF, PF, RF, SF, SZP_CF_OF_SRC_CF_BIT, SZP_CF_OF_SRC_OF_BIT,
    VM, ZF,
};
use crate::cpu::sys::{CR8_MASK, CR8_TPR_SHIFT};
use crate::cpu::xsave::{XCR0_AVX, XCR0_AVX512, XCR0_SSE};
use crate::cpu::{
    CR0_EM, CR0_TS, CR4_OSFXSR, CR4_OSXSAVE, Cpu, FSW_ERROR_SUMMARY, SEG_GS, Seg,
    TLB_ENTRIES_PER_MODE, TLB_EXEC_OFFSET, TLB_TAG_SHADOW_STACK, TlbEntry,
};

#[cfg(all(test, host_mmu))]
pub(crate) mod direct_check;
mod host_float;
mod lane_operations;
mod lanes;
mod sha256;

use lane_operations::Source;
#[cfg(test)]
use lanes::LaneWrite;
use lanes::{LaneState, VectorCache};
pub(crate) use lanes::{PRESERVES_VECTOR_CACHE, VECTOR_CACHE_FIRST, VECTOR_CACHE_SLOTS};

// Offsets into `Cpu` baked into generated code. They come from `offset_of!`, so they always match
// the compiled layout; what has to stay true is the shape of the `#[repr(C)]` `Cpu` and `TlbEntry`:
// `gpr` is indexed by guest register number, `rip`/`icount`/`prepaid_icount`/`lazy_dst`/`lazy_src`
// are u64, `block_exit_requested` is a bool (tested as a byte), and `lazy_size` immediately follows
// the one-byte `lazy_op` (written together by `store_lazy`).
const GPR: i32 = offset_of!(Cpu, gpr) as i32;
const GPR_SIZE: i32 = size_of::<u64>() as i32;
const RIP: i32 = offset_of!(Cpu, rip) as i32;
/// `Cpu::pmu.unretired`: the iterations of a repeated string instruction count in `icount`
/// without retiring an instruction each.
const PMU_UNRETIRED: i32 =
    (offset_of!(Cpu, pmu) + offset_of!(crate::cpu::pmu::Pmu, unretired)) as i32;
const BLOCK_EXIT_REQUESTED: i32 = offset_of!(Cpu, block_exit_requested) as i32;
/// The opcodes of a link slot: a `jmp rel32` or `js rel32` (`Gen::link_slot`) to the very next
/// instruction, until `Jit` points it at a successor block. The jump is always there and only its
/// 32-bit displacement is rewritten, in one aligned atomic store (`ExecMem::write_word`), because
/// another vCPU may be executing the slot while it changes.
pub(crate) const LINK_JMP: [u8; 1] = [0xe9];
const LINK_JS: [u8; 2] = [0x0f, 0x80 | S];
const LINK_WORD_ALIGN: u64 = 4;
const RETURN_RING: i32 = offset_of!(Cpu, return_ring) as i32;
const PREPAID_ICOUNT: i32 = offset_of!(Cpu, prepaid_icount) as i32;
const REGION_SKIPPED: i32 = offset_of!(Cpu, region_skipped) as i32;
const SLOW_ACCESS_INSN: i32 = offset_of!(Cpu, slow_access_insn) as i32;
const LAZY_OP: i32 = offset_of!(Cpu, lazy_op) as i32;
const LAZY_SIZE_SHIFT: u32 = 8;
const LAZY_DST: i32 = offset_of!(Cpu, lazy_dst) as i32;
const LAZY_SRC: i32 = offset_of!(Cpu, lazy_src) as i32;
const LAZY_SRC2: i32 = offset_of!(Cpu, lazy_src2) as i32;
const CR0: i32 = offset_of!(Cpu, cr0) as i32;
const CR4: i32 = offset_of!(Cpu, cr4) as i32;
const XMM: i32 = offset_of!(Cpu, xmm) as i32;
const ST: i32 = offset_of!(Cpu, st) as i32;
const FSW: i32 = offset_of!(Cpu, fsw) as i32;
const FTW: i32 = offset_of!(Cpu, ftw) as i32;
const OPMASK: i32 = offset_of!(Cpu, opmask) as i32;
const OPMASK_SIZE: i32 = size_of::<u64>() as i32;
const XCR0: i32 = offset_of!(Cpu, xcr0) as i32;
const MXCSR: i32 = offset_of!(Cpu, mxcsr) as i32;
const HOST_FLOAT_ARMED: i32 = offset_of!(Cpu, host_float_armed) as i32;
/// MXCSR's six exception flags (IE, DE, ZE, OE, UE, PE); each one's mask bit is seven above it.
const MXCSR_EXCEPTION_FLAGS: u32 = 0x3f;
const MXCSR_MASK_SHIFT: u8 = 7;
/// MXCSR's control bits that change a result: DAZ (6), the rounding control (14:13) and FTZ
/// (15). All clear is Rust's default, which the host keeps (`docs/plans/31-host-fpu.md`).
const MXCSR_HOST_CONTROL: u32 = 1 << 6 | 3 << 13 | 1 << 15;
/// MXCSR's underflow mask (UM, bit 11), `MXCSR_MASK_SHIFT` above UE.
const MXCSR_UNDERFLOW_MASK: u32 = 1 << (4 + MXCSR_MASK_SHIFT as u32);
/// What `Cpu::evex_gate` requires of XCR0: the SSE, AVX and AVX-512 state components.
const XCR0_EVEX_STATE: u64 = XCR0_SSE | XCR0_AVX | XCR0_AVX512;
const XCR0_VEX_STATE: u64 = XCR0_SSE | XCR0_AVX;
/// Multiplying an element zero-extended to 64 bits by `BROADCAST_MULTIPLIER[log2]` copies it
/// into every element of a quadword (byte, word, dword; a quadword needs nothing).
const BROADCAST_MULTIPLIER: [u64; 3] = [
    0x0101_0101_0101_0101,
    0x0001_0001_0001_0001,
    0x0000_0001_0000_0001,
];
/// An opmask register number is the low three bits of its ModRM field.
const OPMASK_REGISTER_MASK: u8 = 7;
/// 128-bit lanes of a 512-bit vector register.
const VECTOR_LANES: u32 = 4;
/// Condition codes 0xa (p) and 0xb (np) are the parity pair: `cc >> 1`.
const CONDITION_PARITY: u8 = 5;
/// The vpcmp immediate's predicates (SDM table of VPCMP).
const VPCMP_EQUAL: u8 = 0;
const VPCMP_LESS: u8 = 1;
const VPCMP_LESS_EQUAL: u8 = 2;
const VPCMP_FALSE: u8 = 3;
const VPCMP_NOT_EQUAL: u8 = 4;
const VPCMP_NOT_LESS: u8 = 5;
const VPCMP_NOT_LESS_EQUAL: u8 = 6;
const VPCMP_TRUE: u8 = 7;
/// Host xmm registers for the write mask of a masked write and the old destination it merges
/// with; xmm2 is also `HOST_XMM_ZERO`, which a masked write never needs.
const HOST_XMM_SELECT: u8 = 2;
const HOST_XMM_OLD: u8 = 3;
pub(crate) const XMM_SIZE: i32 = size_of::<u128>() as i32;
const XMM_HALF: i32 = XMM_SIZE / 2;
/// Legacy-SSE 128-bit memory operands of movaps/movdqa and friends must be aligned to this.
const VECTOR_ALIGNMENT: i32 = XMM_SIZE;
/// Host xmm registers of an inline vector instruction: the guest destination (also the result)
/// and the source operand. Both are caller-saved on every host ABI.
const HOST_XMM_DST: u8 = 0;
const HOST_XMM_SRC: u8 = 1;
/// Holds zero while a vector is compared against it (`vptestmb`) or stored over upper lanes.
const HOST_XMM_ZERO: u8 = 2;
/// Where `Gen::float_vector` gathers the elements its domain checks refuse (all ones).
const FLOAT_REFUSED: u8 = 5;
/// Scratch of the float domain checks (`Gen::at_least_mask`).
const FLOAT_TEMPORARY: u8 = 3;

/// The imm8 of vinserti128 and vextracti128 that picks bits 255:128.
const UPPER_LANE: u8 = 1;
/// pabsb, pabsw, pabsd by element size.
const PABS_OPCODES: [u8; 3] = [OPCODE38_PABSB, OPCODE38_PABSW, OPCODE38_PABSD];

/// The SSE extensions past SSE2 (which every x86-64 has) that the lane engine's lowerings use,
/// read once per `Jit` with cpuid (`arch_x64::addrs`; executing cpuid per block would be a VM
/// exit each time under a hypervisor). A form whose host instruction is missing is not lowered
/// (`Gen::lane_form_supported`) and runs in the interpreter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HostVectorFeatures {
    pub ssse3: bool,
    pub sse41: bool,
    pub sse42: bool,
    /// FMA3 with the OS keeping the AVX state (its VEX encoding is #UD otherwise).
    pub fma: bool,
    /// AVX2 with the OS keeping the AVX state: the VEX forms with their three operands, and
    /// VEX.256 where a guest ymm or zmm ends in a general register or a memory slot
    /// (`Gen::wide`).
    pub avx2: bool,
    /// AVX-512F, BW and VL with the OS keeping the opmask and zmm state: masked commits use a
    /// host opmask register (`Gen::commit_vector_lane_from`).
    pub avx512: bool,
    /// AES-NI and PCLMULQDQ: `Gen::crypto` runs the guest's, whatever its encoding, on 128-bit lanes.
    pub aes: bool,
    pub pclmulqdq: bool,
    /// SHA-NI: `Gen::whole_vector` runs the guest's SHA-1 and SHA-256 instructions as the
    /// host's own.
    pub sha: bool,
    /// BMI1 and BMI2, which need no state of the OS: the guest's as they are, and rorx in the TLB
    /// probe.
    pub bmi: bool,
    pub lzcnt: bool,
}

impl HostVectorFeatures {
    #[cfg(test)]
    pub const SSE2_ONLY: Self = HostVectorFeatures {
        ssse3: false,
        sse41: false,
        sse42: false,
        fma: false,
        avx2: false,
        avx512: false,
        aes: false,
        pclmulqdq: false,
        sha: false,
        bmi: false,
        lzcnt: false,
    };

    pub fn detect() -> Self {
        // CPUID.01H:ECX (SDM Vol. 2A, CPUID, "Feature Information Returned in the ECX Register").
        const CPUID_FEATURES: u32 = 1;
        const ECX_SSSE3: u32 = 1 << 9;
        const ECX_SSE41: u32 = 1 << 19;
        const ECX_SSE42: u32 = 1 << 20;
        const ECX_FMA: u32 = 1 << 12;
        const ECX_OSXSAVE: u32 = 1 << 27;
        const ECX_PCLMULQDQ: u32 = 1 << 1;
        const ECX_AES: u32 = 1 << 25;
        // CPUID.00H:EAX, the highest basic leaf.
        const CPUID_HIGHEST_LEAF: u32 = 0;
        // CPUID.(EAX=07H, ECX=0):EBX, the structured extended features.
        const CPUID_EXTENDED_FEATURES: u32 = 7;
        const EBX_BMI1: u32 = 1 << 3;
        const EBX_AVX2: u32 = 1 << 5;
        const EBX_BMI2: u32 = 1 << 8;
        const EBX_AVX512F: u32 = 1 << 16;
        const EBX_AVX512BW: u32 = 1 << 30;
        const EBX_AVX512VL: u32 = 1 << 31;
        const EBX_AVX512: u32 = EBX_AVX512F | EBX_AVX512BW | EBX_AVX512VL;
        const EBX_SHA: u32 = 1 << 29;
        let ecx = core::arch::x86_64::__cpuid(CPUID_FEATURES).ecx;
        // SAFETY: CR4.OSXSAVE is set (CPUID.01H:ECX.OSXSAVE), so xgetbv exists and XCR0 is
        // readable at any privilege.
        let xcr0 = (ecx & ECX_OSXSAVE != 0).then(|| unsafe { core::arch::x86_64::_xgetbv(0) });
        let enabled = |state: u64| xcr0.is_some_and(|xcr0| xcr0 & state == state);
        let avx_state = enabled(XCR0_SSE | XCR0_AVX);
        // Leaf 7 exists on every CPU with AVX2 or AVX-512, but not on every x86-64: check the
        // highest leaf first.
        let extended =
            if core::arch::x86_64::__cpuid(CPUID_HIGHEST_LEAF).eax >= CPUID_EXTENDED_FEATURES {
                core::arch::x86_64::__cpuid_count(CPUID_EXTENDED_FEATURES, 0).ebx
            } else {
                0
            };
        const CPUID_HIGHEST_EXTENDED_LEAF: u32 = 0x8000_0000;
        const CPUID_EXTENDED_PROCESSOR: u32 = 0x8000_0001;
        const ECX_LZCNT: u32 = 1 << 5;
        let lzcnt = core::arch::x86_64::__cpuid(CPUID_HIGHEST_EXTENDED_LEAF).eax
            >= CPUID_EXTENDED_PROCESSOR
            && core::arch::x86_64::__cpuid(CPUID_EXTENDED_PROCESSOR).ecx & ECX_LZCNT != 0;
        let detected = HostVectorFeatures {
            ssse3: ecx & ECX_SSSE3 != 0,
            sse41: ecx & ECX_SSE41 != 0,
            sse42: ecx & ECX_SSE42 != 0,
            fma: ecx & ECX_FMA != 0 && avx_state,
            avx2: extended & EBX_AVX2 != 0 && avx_state,
            avx512: extended & EBX_AVX512 == EBX_AVX512
                && enabled(XCR0_SSE | XCR0_AVX | XCR0_AVX512),
            aes: ecx & ECX_AES != 0,
            pclmulqdq: ecx & ECX_PCLMULQDQ != 0,
            sha: extended & EBX_SHA != 0,
            bmi: extended & (EBX_BMI1 | EBX_BMI2) == EBX_BMI1 | EBX_BMI2,
            lzcnt,
        };
        #[cfg(test)]
        let detected = detected.capped_for_tests();
        detected
    }

    /// In tests, `UEMULATOR_TEST_HOST_VECTOR` caps what the generator may use, so one host runs
    /// the differential corpus through each lowering: `sse` (no VEX at all: the 128-bit SSE
    /// paths, no FMA, no BMI or lzcnt; AES-NI and PCLMULQDQ stay, being legacy SSE), `avx2` (no
    /// AVX-512),
    /// `noaes` (no AES-NI, PCLMULQDQ or SHA-NI in any form: the interpreter or
    /// `helper_whole_vector` runs them), or unset for
    /// everything the host has. Running the `jit::` tests once per level on an x86-64 host with
    /// AVX-512 covers every lowering.
    #[cfg(test)]
    fn capped_for_tests(self) -> Self {
        match std::env::var("UEMULATOR_TEST_HOST_VECTOR").as_deref() {
            Ok("sse") => HostVectorFeatures {
                fma: false,
                avx2: false,
                avx512: false,
                bmi: false,
                lzcnt: false,
                ..self
            },
            Ok("noaes") => HostVectorFeatures {
                aes: false,
                pclmulqdq: false,
                sha: false,
                ..self
            },
            Ok("avx2") => HostVectorFeatures {
                avx512: false,
                ..self
            },
            _ => self,
        }
    }

    fn has(self, isa: VectorIsa) -> bool {
        match isa {
            VectorIsa::Sse2 => true,
            VectorIsa::Ssse3 => self.ssse3,
            VectorIsa::Sse41 => self.sse41,
            VectorIsa::Sse42 => self.sse42,
            VectorIsa::Fma => self.fma,
        }
    }
}

/// What a BMI instruction that writes flags sets them to (`Gen::bmi_flags`).
#[derive(Clone, Copy)]
enum BmiFlags {
    /// Those of a logic operation.
    Logic,
    /// Those of the result, and the host's CF.
    Carry,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum VectorIsa {
    Sse2,
    Ssse3,
    Sse41,
    Sse42,
    Fma,
}

/// A host instruction `d = d op s` on two xmm registers: `66 0f xx` (SSE2) or `66 0f 38 xx`
/// (the later extensions).
#[derive(Clone, Copy, Debug, PartialEq)]
enum HostVectorInstruction {
    Sse2(u8),
    Map38(VectorIsa, u8),
}

impl HostVectorInstruction {
    fn isa(self) -> VectorIsa {
        match self {
            HostVectorInstruction::Sse2(_) => VectorIsa::Sse2,
            HostVectorInstruction::Map38(isa, _) => isa,
        }
    }
}

/// The host instruction of each packed conversion; the shape only picks its prefix.
fn convert_instruction(op: ConvertOp) -> (FloatShape, u8) {
    match op {
        ConvertOp::IntToSingle => (FloatShape::PackedSingle, OPCODE_CONVERT_DWORDS_SINGLES),
        ConvertOp::SingleToInt { truncate: false } => {
            (FloatShape::PackedDouble, OPCODE_CONVERT_DWORDS_SINGLES)
        }
        ConvertOp::SingleToInt { truncate: true } => {
            (FloatShape::ScalarSingle, OPCODE_CONVERT_DWORDS_SINGLES)
        }
        ConvertOp::IntToDouble => (FloatShape::ScalarSingle, OPCODE_CONVERT_DWORDS_DOUBLES),
        ConvertOp::SingleToDouble => (FloatShape::PackedSingle, OPCODE_FLOAT_CONVERT_PRECISION),
        ConvertOp::DoubleToSingle => (FloatShape::PackedDouble, OPCODE_FLOAT_CONVERT_PRECISION),
        ConvertOp::DoubleToInt { truncate: true } => {
            (FloatShape::PackedDouble, OPCODE_CONVERT_DWORDS_DOUBLES)
        }
        ConvertOp::DoubleToInt { truncate: false } => {
            (FloatShape::ScalarDouble, OPCODE_CONVERT_DWORDS_DOUBLES)
        }
    }
}

/// The legacy predicate (0 to 7, SDM Table 3-1) of cmpps/cmppd for each relation
/// (`CompareRelation::from_predicate`); with NaNs refused the unordered and signaling variants
/// agree with these.
fn legacy_float_predicate(relation: CompareRelation) -> u8 {
    match relation {
        CompareRelation::Equal => 0,
        CompareRelation::Less => 1,
        CompareRelation::LessOrEqual => 2,
        CompareRelation::Never => 3,
        CompareRelation::NotEqual => 4,
        CompareRelation::GreaterOrEqual => 5,
        CompareRelation::Greater => 6,
        CompareRelation::Always => 7,
    }
}

/// The smallest normal and infinity of singles (`double` false) or doubles without the sign
/// (see the `*_DOUBLED` constants), and the element's all-ones width.
fn float_bounds(double: bool) -> (u64, u64, u64) {
    let bits = if double { u64::BITS } else { u32::BITS };
    let width = u64::MAX >> (u64::BITS - bits);
    if double {
        (
            DOUBLE_MIN_NORMAL_DOUBLED >> 1,
            DOUBLE_INFINITY_DOUBLED >> 1,
            width,
        )
    } else {
        (
            (SINGLE_MIN_NORMAL_DOUBLED >> 1) as u64,
            (SINGLE_INFINITY_DOUBLED >> 1) as u64,
            width,
        )
    }
}

/// Bytes of the two source lanes a `Shuffle` table indexes.
const SHUFFLE_SOURCE_BYTES: u8 = 2 * SHUFFLE_SECOND;

/// A `Shuffle` lane's pshufb table for the bytes it takes from the source lane `range` covers
/// (renumbered from 0); the rest become zero (`SHUFFLE_ZERO`, bit 7, is pshufb's zero too).
fn shuffle_table_only(
    table: [u8; XMM_SIZE as usize],
    range: core::ops::Range<u8>,
) -> [u8; XMM_SIZE as usize] {
    table.map(|index| {
        if range.contains(&index) {
            index - range.start
        } else {
            SHUFFLE_ZERO
        }
    })
}

/// A `Shuffle` lane's pshufb table when both its sources are the same lane: the second half's
/// indices folded onto the first.
fn shuffle_table_folded(table: [u8; XMM_SIZE as usize]) -> [u8; XMM_SIZE as usize] {
    table.map(|index| {
        if index < SHUFFLE_SOURCE_BYTES {
            index % SHUFFLE_SECOND
        } else {
            SHUFFLE_ZERO
        }
    })
}

/// The host instruction of a lane operation (`EvexKind::Alu`) on lanes of `1 << lane_log2`
/// bytes, or `None` where SSE has none (the quadword min/max and multiplies, the arithmetic
/// quadword shift of AVX-512), which then stays with the interpreter. Every one computes
/// `first op second` into the first, as the guest names them: pandn is `!first & second` on both.
fn lane_alu_instruction(op: VectorOp, lane_log2: u32) -> Option<HostVectorInstruction> {
    use HostVectorInstruction::{Map38, Sse2};
    use VectorIsa::{Sse41, Sse42, Ssse3};
    let by_lane = |instructions: [Option<HostVectorInstruction>; 4]| {
        instructions.get(lane_log2 as usize).copied().flatten()
    };
    match op {
        VectorOp::And => Some(Sse2(OPCODE_PAND)),
        VectorOp::AndNot => Some(Sse2(OPCODE_PANDN)),
        VectorOp::Or => Some(Sse2(OPCODE_POR)),
        VectorOp::Xor => Some(Sse2(OPCODE_PXOR)),
        VectorOp::CompareEqual => by_lane([
            Some(Sse2(OPCODE_PCMPEQB)),
            Some(Sse2(OPCODE_PCMPEQW)),
            Some(Sse2(OPCODE_PCMPEQD)),
            Some(Map38(Sse41, OPCODE38_PCMPEQQ)),
        ]),
        VectorOp::CompareGreater => by_lane([
            Some(Sse2(OPCODE_PCMPGTB)),
            Some(Sse2(OPCODE_PCMPGTW)),
            Some(Sse2(OPCODE_PCMPGTD)),
            Some(Map38(Sse42, OPCODE38_PCMPGTQ)),
        ]),
        VectorOp::MinUnsigned => by_lane([
            Some(Sse2(OPCODE_PMINUB)),
            Some(Map38(Sse41, OPCODE38_PMINUW)),
            Some(Map38(Sse41, OPCODE38_PMINUD)),
            None,
        ]),
        VectorOp::MaxUnsigned => by_lane([
            Some(Sse2(OPCODE_PMAXUB)),
            Some(Map38(Sse41, OPCODE38_PMAXUW)),
            Some(Map38(Sse41, OPCODE38_PMAXUD)),
            None,
        ]),
        VectorOp::MinSigned => by_lane([
            Some(Map38(Sse41, OPCODE38_PMINSB)),
            Some(Sse2(OPCODE_PMINSW)),
            Some(Map38(Sse41, OPCODE38_PMINSD)),
            None,
        ]),
        VectorOp::MaxSigned => by_lane([
            Some(Map38(Sse41, OPCODE38_PMAXSB)),
            Some(Sse2(OPCODE_PMAXSW)),
            Some(Map38(Sse41, OPCODE38_PMAXSD)),
            None,
        ]),
        VectorOp::Add => by_lane([
            Some(Sse2(OPCODE_PADDB)),
            Some(Sse2(OPCODE_PADDW)),
            Some(Sse2(OPCODE_PADDD)),
            Some(Sse2(OPCODE_PADDQ)),
        ]),
        VectorOp::Subtract => by_lane([
            Some(Sse2(OPCODE_PSUBB)),
            Some(Sse2(OPCODE_PSUBW)),
            Some(Sse2(OPCODE_PSUBD)),
            Some(Sse2(OPCODE_PSUBQ)),
        ]),
        VectorOp::AddSaturateSigned => by_lane([
            Some(Sse2(OPCODE_PADDSB)),
            Some(Sse2(OPCODE_PADDSW)),
            None,
            None,
        ]),
        VectorOp::AddSaturateUnsigned => by_lane([
            Some(Sse2(OPCODE_PADDUSB)),
            Some(Sse2(OPCODE_PADDUSW)),
            None,
            None,
        ]),
        VectorOp::SubtractSaturateSigned => by_lane([
            Some(Sse2(OPCODE_PSUBSB)),
            Some(Sse2(OPCODE_PSUBSW)),
            None,
            None,
        ]),
        VectorOp::SubtractSaturateUnsigned => by_lane([
            Some(Sse2(OPCODE_PSUBUSB)),
            Some(Sse2(OPCODE_PSUBUSW)),
            None,
            None,
        ]),
        VectorOp::Average => by_lane([
            Some(Sse2(OPCODE_PAVGB)),
            Some(Sse2(OPCODE_PAVGW)),
            None,
            None,
        ]),
        VectorOp::MultiplyLow => by_lane([
            None,
            Some(Sse2(OPCODE_PMULLW)),
            Some(Map38(Sse41, OPCODE38_PMULLD)),
            None,
        ]),
        VectorOp::MultiplyHighSigned => Some(Sse2(OPCODE_PMULHW)),
        VectorOp::MultiplyHighUnsigned => Some(Sse2(OPCODE_PMULHUW)),
        VectorOp::MultiplyEvenUnsigned => Some(Sse2(OPCODE_PMULUDQ)),
        VectorOp::MultiplyEvenSigned => Some(Map38(Sse41, OPCODE38_PMULDQ)),
        VectorOp::MultiplyAddWords => Some(Sse2(OPCODE_PMADDWD)),
        // The lane width is the source element's: words to bytes, dwords to words.
        VectorOp::PackSigned => by_lane([
            None,
            Some(Sse2(OPCODE_PACKSSWB)),
            Some(Sse2(OPCODE_PACKSSDW)),
            None,
        ]),
        VectorOp::PackUnsigned => by_lane([
            None,
            Some(Sse2(OPCODE_PACKUSWB)),
            Some(Map38(Sse41, OPCODE38_PACKUSDW)),
            None,
        ]),
        VectorOp::MoveMask => None,
        // The host's pshufb is the guest's, lane for lane.
        VectorOp::ShuffleBytes => Some(Map38(Ssse3, OPCODE38_PSHUFB)),
    }
}
// `Seg` is not `repr(C)`; `offset_of!` and `size_of` still report the real layout.
const SEG_BASE: i32 = (offset_of!(Cpu, seg) + offset_of!(Seg, base)) as i32;
const SEG_SIZE: i32 = size_of::<Seg>() as i32;
const GS_BASE: i32 = SEG_BASE + SEG_SIZE * SEG_GS as i32;
const KGSBASE: i32 = offset_of!(Cpu, kgsbase) as i32;
const CPL: i32 = offset_of!(Cpu, cpl) as i32;
/// `Cpu::tlb_holds_ac_translations`: inline `clac` hands over to the interpreter while it is set
/// (`Cpu::forget_ac_translations`).
const TASK_PRIORITY_ADDRESS: i32 = offset_of!(Cpu, task_priority_address) as i32;
const TLB_ACTIVE_BASE: i32 = offset_of!(Cpu, tlb_active_base) as i32;
const TLB_HOLDS_AC: i32 = offset_of!(Cpu, tlb_holds_ac_translations) as i32;
const SSP: i32 = (offset_of!(Cpu, cet) + offset_of!(Cet, ssp)) as i32;
/// Bytes a near call pushes on the shadow stack in 64-bit mode, the only mode compiled.
const SHADOW_STACK_ENTRY: i32 = 8;
const EFLAGS: i32 = offset_of!(Cpu, eflags) as i32;
const SEG_SELECTOR: i32 = (offset_of!(Cpu, seg) + offset_of!(Seg, sel)) as i32;
const MULTI: i32 = offset_of!(Cpu, multi) as i32;
const PKRU: i32 = offset_of!(Cpu, pkru) as i32;
const TSC_AUX: i32 = offset_of!(Cpu, tsc_aux) as i32;
/// `Svm::guest`, an `Option<Box<_>>`: zero exactly when no SVM guest runs, whose host could
/// intercept pause, rdtsc and pushf.
const SVM_GUEST: i32 = offset_of!(Cpu, svm.guest) as i32;
const _: () = assert!(size_of::<bool>() == 1);

const _: () = assert!(size_of::<LazyFlagsOp>() == 1);
const _: () = assert!(offset_of!(Cpu, lazy_size) == offset_of!(Cpu, lazy_op) + 1);

// `Cpu::translate` finds a page's data entry at `tlb_data_index(slot)`; the inline probe gets the
// user/supervisor half from `Cpu::tlb_active_base` and only adds the in-half index, scaled by the
// size of a `TlbEntry` (16 bytes). The exec entry is `TLB_EXEC_OFFSET` further.
//
// `TLB_TAG_READ` and `TLB_TAG_WRITE` name the comparison a probe makes on the one data tag:
// a read ignores the tag's rights bits, a store needs the tag to be the bare page.
const TLB_TAG_READ: i32 = 0;
const TLB_TAG_WRITE: i32 = 1;
const TLB_TAG: i32 = offset_of!(TlbEntry, tag) as i32;
const TLB_ADDEND: i32 = offset_of!(TlbEntry, addend) as i32;
const TLB_TAG_EXEC: i32 = (TLB_EXEC_OFFSET + offset_of!(TlbEntry, tag)) as i32;
const TLB_ADDEND_EXEC: i32 = (TLB_EXEC_OFFSET + offset_of!(TlbEntry, addend)) as i32;
const TLB_ENTRY_SHIFT: u8 = size_of::<TlbEntry>().trailing_zeros() as u8;
const _: () = assert!(size_of::<TlbEntry>().is_power_of_two());
/// The in-half byte offset of a slot's entry is `(la >> TLB_SLOT_SHIFT) & TLB_SLOT_BYTES_MASK`:
/// one shift and one mask instead of shifting the slot number back up.
const TLB_SLOT_SHIFT: u8 = PAGE_SHIFT - TLB_ENTRY_SHIFT;
const TLB_SLOT_BYTES_MASK: i32 = ((TLB_ENTRIES_PER_MODE - 1) << TLB_ENTRY_SHIFT) as i32;

const PAGE_SHIFT: u8 = 12;
/// Sign-extends to `!0xfff` in a 64-bit `and`.
const PAGE_MASK: i32 = !((1 << PAGE_SHIFT) - 1);
const PAGE_OFFSET_MASK: u64 = (1 << PAGE_SHIFT) - 1;

// Host register roles. RBX, RBP and R12..R15 are callee-saved on both ABIs and the prologue saves
// them (and the Win64 callee-saved RSI/RDI too); everything else is clobbered by any helper call.
pub(super) const CPU: u8 = RBX;
/// `Cpu::tlb_active_base`, loaded once at block entry. CPL only changes inside block-terminating
/// instructions, so it cannot go stale within a block.
pub(super) const TLB_BASE: u8 = RBP;
/// First ALU operand and result; also the destination of a loaded first operand.
const ACC: u8 = RAX;
/// Second ALU operand, the shift count, and the register that carries `lazy_src` to `store_lazy`.
const OPERAND: u8 = RCX;
/// Guest linear address of the memory operand being accessed.
const ADDR: u8 = RDX;
/// Scratch: the slot's byte offset during a probe, index/segment base in `ea`, 64-bit constants on
/// their way to `Cpu` (rip).
const SCRATCH_A: u8 = RSI;
/// The host address minus the guest address, after `tlb_probe`.
const ADDEND: u8 = SCRATCH_A;
/// Scratch: the page tag compared against the TLB entry, and the carry bit of shifts and imul.
const SCRATCH_C: u8 = R8;
/// The register `Gen::flush_flags` works in: no lowering keeps a value in it across a write to a
/// guest register, a call or an exit.
const RECORD_SCRATCH: u8 = SCRATCH_C;
/// Value being stored to memory or just loaded; moves between a guest register and memory. The
/// overflow bit of shifts.
const VALUE: u8 = R9;
/// Holds the helper address for `call`; helpers are too far away for a rel32 call. rax carries no
/// argument on either ABI.
const CALL_TARGET: u8 = RAX;
/// Guest registers that live in host registers while block code runs: (guest, host). The guest
/// registers are the ones block code reads and writes most: 70 to 88% of the references on the
/// gzip, cpu-int, rsa2048-sign and shell-builtins benchmark rows (r8 and rbp are next). r12-r15 are callee-saved on both
/// ABIs; the rest a callee may clobber (rdi not on Win64), so the most used come first. rdi is
/// also System V's first argument, which is why only the call stubs set `ARGS[0]`. The
/// trampoline loads them, the `exit_ok` stub (which `exit_fail` and the chain stub's miss path
/// go through) stores them, `pinned_call` stores and reloads them around a helper, and
/// `pure_call` keeps those a callee may clobber. `Gen::new` reserves them in the assembler, so in
/// tests a stray write of one panics.
pub(crate) const PINNED: [(u8, u8); 7] = [
    (GUEST_RAX, R12),
    (GUEST_RCX, R13),
    (GUEST_RDX, R14),
    (GUEST_RSP, R15),
    (GUEST_RBX, HOST_OF_GUEST_RBX),
    (GUEST_RSI, R10),
    (GUEST_RDI, RDI),
];
/// cmpxchg16b exchanges it with host rbx, which is `CPU`, so guest rbx has to be pinned.
const HOST_OF_GUEST_RBX: u8 = R11;

/// The host register guest register `reg` lives in, if it is pinned.
const fn pinned_host(reg: u8) -> Option<u8> {
    let mut at = 0;
    while at < PINNED.len() {
        if PINNED[at].0 == reg {
            return Some(PINNED[at].1);
        }
        at += 1;
    }
    None
}

const GUEST_RAX: u8 = 0;
const GUEST_RCX: u8 = 1;
const GUEST_RDX: u8 = 2;
const GUEST_RBX: u8 = 3;
const GUEST_RSP: u8 = 4;
const GUEST_RBP: u8 = 5;
const GUEST_RSI: u8 = 6;
const GUEST_RDI: u8 = 7;
/// `Insn::rex` bit B, which extends the register number encoded in the opcode.
const GUEST_REX_B: u8 = 1;
const REX_B_REG_SHIFT: u8 = 3;
const OPCODE_REG_MASK: u8 = 7;
const MODRM_MOD_REGISTER: u8 = 3;
/// Byte offset of bits 15:8 inside a guest register slot (little-endian host).
const HIGH_BYTE_OFFSET: i32 = 1;
const PUSH_POP_SIZE: i32 = 8;

/// Condition code 2 (B): CF.
const CONDITION_BELOW: u64 = 2;

const NOP: u8 = 0x90;
/// `mov rax, imm64`, the expected host page of a cross-page link (`cross_page_check`).
const MOVABS_RAX: [u8; 2] = [0x48, 0xb8];
const MOVABS_IMMEDIATE_OFFSET: u64 = MOVABS_RAX.len() as u64;
const CROSS_PAGE_WORD_ALIGN: u64 = 8;

/// Stack frame the prologue reserves below its saved registers. The eight pushes leave rsp at
/// 8 mod 16, so the frame must be 8 mod 16 for calls from blocks to see rsp 16-byte aligned (both
/// ABIs require it). It also has to hold the 32 bytes of Win64 shadow space at the bottom, with
/// the slow-path load result slot (`OUT`) above it. Shared with `arch_x64`.
pub(crate) const FRAME: i32 = VECTOR_CACHE_SAVE_SLOT + VECTOR_CACHE_SAVE_BYTES;
/// Offset from rsp of the 8-byte slot holding the guest address of the page the running block
/// belongs to (`rip & !0xfff`), where aarch64 keeps it in a register (`PAGE_BASE` in `emit.rs`;
/// every host register here has a role). The trampoline sets it from `Cpu::rip`, the chain stub
/// from its target, a cross-page link's check (`Gen::cross_page_check`) from the page it checked, and a
/// same-page link keeps it. Above `OUT`, in the
/// frame's spare bytes, which no callee touches.
pub(crate) const PAGE_BASE_SLOT: i32 = 40;
/// Where the trampoline keeps the jump cache of the vCPU running the block (the code and the chain
/// stub are shared by every vCPU, the cache is not).
pub(crate) const JUMP_CACHE_SLOT: i32 = 48;
/// The validity table (`Jit::valid`), passed the same way.
pub(crate) const VALID_SLOT: i32 = 56;
/// Where an outcome of `condition_to_register` waits across a memory access of the same
/// instruction, whose slow path clobbers every scratch register: the carry-in of adc/sbb and
/// the condition of a cmov with a memory source, and the carry of a locked inc/dec.
const CARRY_IN_SLOT: i32 = 64;
/// `Cpu::icount` less `Cpu::icount_limit` while block code runs: not negative means the deadline
/// has passed or the block was asked to leave, so one look at the sign answers both. Kept here
/// and not in `Cpu` for the short encoding. `Cpu::icount` is stale meanwhile; `arch_x64` stores
/// it before anything in Rust that can read guest time and works this out again after it
/// (`store_icount`, `load_icount`). A helper reached through `call_pure` sees neither.
pub(crate) const ICOUNT_SLOT: i32 = 72;
/// Where `Gen::lane_rearrange` keeps the 128-bit lanes of a result while it still reads lanes of
/// the destination (vpermq ymm1, ymm1): one per lane of a zmm. Only the host xmm registers below
/// xmm6 are free to clobber on every ABI (Win64 and UEFI preserve xmm6-15), too few to hold them.
const LANE_STAGING_SLOT: i32 = 80;
/// Where `Gen::refuse_new_host_flags` stores the host's MXCSR to read its flags. Only
/// `adc`/`sbb` use the slot otherwise, and each instruction is done with it before the next
/// begins.
const MXCSR_SCRATCH_SLOT: i32 = CARRY_IN_SLOT;
const LANE_STAGING_BYTES: i32 = XMM_SIZE * VECTOR_LANES as i32;
/// Where `Gen::broadcast_memory` repeats the element of an EVEX.b memory operand over a whole
/// zmm, so the code after it reads an ordinary vector operand. Apart from `LANE_STAGING_SLOT`,
/// which the same instruction may stage its results in.
const BROADCAST_SLOT: i32 = LANE_STAGING_SLOT + LANE_STAGING_BYTES;
const BROADCAST_BYTES: i32 = XMM_SIZE * VECTOR_LANES as i32;
/// The bit offset of a bt with a register offset and a memory operand, across its load.
const KEPT_SLOT: i32 = BROADCAST_SLOT + BROADCAST_BYTES;
/// `Translation`s' host addresses.
const TRANSLATION_SLOTS: i32 = KEPT_SLOT + 8;
/// Where a pinned guest register goes for a moment so that its bits 15:8 (ah, ch, dh) can be
/// read or written as a byte: r12-r15 have no high-byte form, and a shift would clobber the
/// host flags (`read_reg`, `write_reg`).
const HIGH_BYTE_SLOT: i32 = TRANSLATION_SLOTS + 8 * TRANSLATIONS as i32;
/// `rep_string`'s host destination pointer, for want of a free register.
const REP_DESTINATION_SLOT: i32 = HIGH_BYTE_SLOT + 8;
/// The guest register in host rdi while `rep_string` runs the host's string instruction.
const REP_SAVED_RDI_SLOT: i32 = REP_DESTINATION_SLOT + 8;
/// What a pending flag record names that is in no guest register (`FlagOperand::Saved`, `Carry`):
/// a quadword, and a byte that is 0 or 1. Written only where the record that names them replaces
/// the one before: an older one may still be stored from them on an earlier path.
const FLAG_VALUE_SLOT: i32 = REP_SAVED_RDI_SLOT + 8;
const FLAG_CARRY_SLOT: i32 = FLAG_VALUE_SLOT + 8;
/// Where a chain of adcx and adox keeps CF and OF (`FlagOperand::SplitCarries`): bytes that are 0
/// for a set flag and 1 for a clear one, so that `cmp byte [slot], 1` puts the flag in the host's
/// CF with one load of the size it was stored with (a `bt` would load a dword around it and wait
/// for the store).
const SPLIT_CARRY_SLOTS: [i32; 2] = [FLAG_CARRY_SLOT, FLAG_CARRY_SLOT + 1];
/// The two halves of a SHA-256 state on a host without SHA-NI (`Gen::sha256_rounds`).
const SHA256_STATE_SLOTS: [i32; 2] = [FLAG_CARRY_SLOT + 16, FLAG_CARRY_SLOT + 16 + XMM_SIZE];
/// Where the trampoline keeps the caller's xmm6-15 on hosts whose ABI preserves them
/// (`PRESERVES_VECTOR_CACHE`), which block code uses for `VectorCache`.
pub(crate) const VECTOR_CACHE_SAVE_SLOT: i32 = SHA256_STATE_SLOTS[1] + XMM_SIZE;
const VECTOR_CACHE_SAVE_BYTES: i32 = XMM_SIZE * VECTOR_CACHE_SLOTS as i32;
const _: () = assert!(FRAME % 16 == 8);
const _: () = assert!(
    PAGE_BASE_SLOT >= OUT + 8
        && VALID_SLOT + 8 <= CARRY_IN_SLOT
        && CARRY_IN_SLOT + 8 <= ICOUNT_SLOT
        && ICOUNT_SLOT + 8 <= LANE_STAGING_SLOT
);
/// Offset from rsp of the 8-byte slot `helper_load_via_out` writes its result to. Above the shadow space so the
/// callee cannot spill its register arguments over it.
const OUT: i32 = 32;

/// ModRM.reg of the shift group (c0/c1/d0..d3): rol, ror, rcl, rcr, shl, shr, sal (an alias of
/// shl), sar.
/// Shift counts of 8-, 16- and 32-bit operands are masked to five bits (SDM, SHL).
const NARROW_SHIFT_COUNT_MASK: u32 = 0x1f;
/// Width of the host shift a narrow operand is widened to.
const HOST_SHIFT_BITS: u8 = 32;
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
const PREFIX_F2: u8 = 2;
/// movd/movq xmm, r/m (66 0f 6e) and r/m, xmm (66 0f 7e).
const MOVD_TO_VECTOR: u16 = 0x16e;
const MOVD_FROM_VECTOR: u16 = 0x17e;
/// bt/bts/btr/btc r/m, r (0f a3, ab, b3, bb) and group 8 (0f ba /4../7) with an imm8 offset.
const BIT_TEST_REGISTER_OFFSET: [(u16, u8); 4] = [
    (0x1a3, BIT_TEST),
    (0x1ab, BIT_SET),
    (0x1b3, BIT_RESET),
    (0x1bb, BIT_COMPLEMENT),
];
const BIT_TEST_IMMEDIATE: u16 = 0x1ba;
/// Group 8's /4 is bt; /5, /6 and /7 are bts, btr and btc (/0../3 are #UD).
const GROUP8_FIRST_BIT_OP: u8 = 4;
/// Group 3 /6 and /7: div and idiv.
const GROUP3_DIV: u8 = 6;
const GROUP3_IDIV: u8 = 7;
/// VEX 0f 98 kortest and 0f 99 ktest (the opmask register tests).
const POPCNT: u16 = 0x1b8;
/// bsf and tzcnt, bsr and lzcnt.
const BIT_SCAN_FORWARD: u16 = 0x1bc;
const BIT_SCAN_REVERSE: u16 = 0x1bd;
const KORTEST: u16 = VEX_OP_FLAG | 0x198;
const KTEST: u16 = VEX_OP_FLAG | 0x199;
/// VEX 0f 77: vzeroupper (VEX.L 0) and vzeroall (VEX.L 1).
const VZERO: u16 = VEX_OP_FLAG | 0x177;
/// Vector registers vzeroupper and vzeroall clear in 64-bit mode.
const VZERO_REGISTERS: u8 = 16;
/// CR4.TSD: rdtsc above CPL 0 raises #GP.
const CR4_TSD: u64 = 1 << 2;
/// CR4.PKE: rdpkru and wrpkru exist.
const CR4_PKE: u64 = 1 << 22;
/// EFLAGS.IOPL (bits 13:12) and the flags pushf leaves out of its image.
const IOPL_SHIFT: u8 = 12;
const IOPL_MASK: i32 = 3;
const PUSHF_CLEARED: u64 = RF | VM;
/// Operand of cmpxchg16b, which must be aligned to it.
const CMPXCHG16B_BYTES: u8 = 16;
/// Condition code 7 (A, unsigned above).
const CONDITION_ABOVE: u8 = 7;
const BMI_GROUP_BLSR: u8 = 1;
const BMI_GROUP_BLSMSK: u8 = 2;
const BMI_GROUP_BLSI: u8 = 3;
const SHIFT_ROL: u8 = 0;
const SHIFT_ROR: u8 = 1;
const SHIFT_SHL: u8 = 4;
const SHIFT_SHR: u8 = 5;
const SHIFT_SAL_ALIAS: u8 = 6;
const SHIFT_SAR: u8 = 7;

/// `SzpCfOf` packs CF in bit 0 and OF in bit 1 of `lazy_src`; the shift code builds that word
/// with a scaled `lea`, which needs OF's position to be the scale.
const _: () = assert!(SZP_CF_OF_SRC_CF_BIT == 0 && SZP_CF_OF_SRC_OF_BIT == 1);
/// Extra bit above CF/OF in the word a shift or rotate by CL leaves in `OPERAND`: set when the
/// masked count was not zero, i.e. when the flags change. It is masked off before recording.
const SHIFT_APPLIED: i32 = 1 << 2;
const CF_OF_MASK: i32 = (1 << 2) - 1;
/// Value of CF = OF in the `SzpCfOf` word when `imul`'s product does not fit.
const IMUL_OVERFLOW_FLAGS: u8 = 3;

/// A TLB-miss path, emitted out of line after the block body.
enum SlowKind {
    /// A whole-instruction fallback (`exec_fallback`): the probe or a gate check failed, so the
    /// interpreter runs the instruction and raises the right fault. `prepaid_insns` is the
    /// generator's `prepaid_insns` where the fallback was registered: what `icount` already
    /// holds of this block on every path that reaches it.
    Exec { prepaid_insns: u32 },
    /// `Exec` for a near call or ret whose shadow-stack access missed the TLB or found another
    /// return address (`shadow_stack_push`/`shadow_stack_pop`), for the push of a call, and for a
    /// read-modify-write of memory, whose flags the inline path leaves elsewhere than the
    /// interpreter does: the interpreter runs the whole instruction, leaving `Cpu::rip` at the
    /// next one or the target, and the block ends. `resume` is unused.
    ExecAndLeave { prepaid_insns: u32 },
    /// Works out the CF of the record in `Cpu` and puts it where an inc or dec record has it
    /// (`Gen::keep_recorded_carry`).
    KeepCarry,
    Ld {
        dst: u8,
        size: u8,
        extension: Extension,
        stack: bool,
    },
    /// Nothing of the instruction is left after `resume`: if the store changed translated code,
    /// the block ends there, at `next_rip`.
    St {
        value: StoredValue,
        size: u8,
        stack: bool,
        /// A push: what rsp moves by once the store succeeded.
        rsp_step: i32,
        next_rip: u64,
    },
}

/// What a load does with the rest of the register it is narrower than.
#[derive(Clone, Copy, PartialEq)]
enum Extension {
    Zero,
    Sign,
    /// Nothing.
    Keep,
}

impl Extension {
    fn load(self, a: &mut Asm, dst: u8, address: Mem, size: u8) {
        match self {
            Extension::Keep => a.ld_narrow(dst, address, size),
            _ => a.ld_ext(dst, address, size, self == Extension::Sign),
        }
    }
}

/// What a store writes, the low bytes of it: nothing below looks at the rest, and a device never
/// sees it (`Devices::mmio_write` drops it).
#[derive(Clone, Copy)]
enum StoredValue {
    /// `VALUE` or the host register of a pinned guest register.
    Register(u8),
    /// Sign-extended to the access.
    Immediate(i32),
}

/// Where an access goes.
#[derive(Clone, Copy)]
enum OperandAddress {
    Guest(GuestAddress),
    /// The guest address is in `ADDR` (`Gen::ea`).
    Computed,
}

/// A guest linear address as x86 can add it up inside an access: a host register, `ADDR` or a
/// pinned guest register, plus a displacement.
#[derive(Clone, Copy, PartialEq)]
struct LinearAddress {
    register: u8,
    displacement: i32,
}

impl LinearAddress {
    /// The address `Gen::ea` leaves.
    const COMPUTED: LinearAddress = LinearAddress {
        register: ADDR,
        displacement: 0,
    };

    fn operand(self) -> Mem {
        mem(self.register, self.displacement)
    }
}

/// Host addresses a block holds, each in a frame slot (`TRANSLATION_SLOTS`).
const TRANSLATIONS: usize = 4;
type Translations = [Option<Translation>; TRANSLATIONS];

/// A page translation the block holds, checked by one probe for a range of guest addresses, so
/// that accesses inside it need no probe (`Gen::translated_operand`). At run time the slot has
/// the host address of `key + low`, right for the whole range, or zero, which every use tests: a
/// miss of the shared probe and everything out of line that calls Rust (which may fault pages
/// in, flush the TLB or make a code page read-only) leave zero, and the access then probes for
/// itself. Nothing else can change this vCPU's TLB inside a block: other vCPUs only do while
/// this one waits in a helper or between blocks (`Cpu::with_exclusive`). The aarch64
/// generator's are in registers (`emit::Translation`).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Translation {
    key: AddressKey,
    /// Displacements from `key` of the first and last byte checked.
    low: i64,
    high: i64,
    /// The probe was a store's. A load's does not see read-only pages, code pages and pages
    /// the dirty log watches, all of which a store must miss.
    writable: bool,
    /// What `key + low`, the guest address, was found to be a multiple of.
    alignment: i32,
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

/// A guest address a direct block has seen with bit 63 clear, so that an access near it needs no
/// check: anything `PROOF_REACH` away either way is still the guest's, unmapped
/// (`host_mmu::BIAS_GUARD`) or not canonical. **This is all that keeps the guest out of the
/// library's memory.** Fault recovery may go on in the block with a proof held, for the check was
/// passed; the way out of a failed check may not (`AddressCheck::shared`).
#[derive(Clone, Copy, PartialEq, Debug)]
struct AddressProof {
    key: AddressKey,
    /// What was tested is `key` plus this.
    anchor: i64,
    /// The test, as an index into `Gen::address_checks`.
    check: usize,
    /// What `key + anchor` is known to be a multiple of.
    alignment: i32,
}

const PROOFS: usize = 6;
type AddressProofs = [Option<AddressProof>; PROOFS];
const PROOF_REACH: i64 = 1 << 31;
#[cfg(host_mmu)]
const _: () = assert!(PROOF_REACH as u64 <= super::host_mmu::BIAS_GUARD);

impl AddressProof {
    fn covers(&self, address: GuestAddress, size: u32) -> bool {
        self.key == address.key
            && address
                .displacement
                .checked_sub(self.anchor)
                .is_some_and(|distance| {
                    distance >= -PROOF_REACH && distance + size as i64 <= PROOF_REACH
                })
    }
}

/// A test of bit 63 (`Gen::check_address`), for `Gen::emit_direct_ways`.
struct AddressCheck {
    /// Where it branches when the bit is set.
    entry: Label,
    /// The slow path of the access that made it.
    slow: Label,
    address: Mem,
    /// Later accesses rely on it. Then a failed check must leave the block for good: the slow path
    /// does kernel-half accesses that are fine for the guest, and comes back.
    shared: bool,
}

/// Where the block goes on when an access of a direct block faults, for `Gen::emit_direct_ways`.
struct DirectAccess {
    recovery: Label,
    slow: Label,
    address: Mem,
}

/// What has to be undone after a fault before the slow path, whose label comes last.
enum FaultUndo {
    /// `rep movs` and `rep stos` borrow host rdi, whose guest register is in the frame.
    RestoreRdi(Label, Label),
    /// `cmpxchg16b` borrows rbx, which is `CPU`, for guest rbx.
    ExchangeRbx(Label, Label),
}

/// The out-of-line half of an access through a translation: a probe of its own, for when the slot
/// is zero.
struct UnmergedAccess {
    entry: Label,
    /// Where the inline code has the host address of `key + low` in `ADDR`.
    resume: Label,
    address: GuestAddress,
    size: u8,
    kind: i32,
    /// `address` minus `key + low`.
    offset: i32,
    slow: Label,
    /// The slot whose shared probe missed, which must become zero.
    missed: Option<usize>,
    /// The alignment the inline code takes as known from an earlier access and does not check.
    /// That access may have been misaligned all the same: with MXCSR.MM the interpreter runs it
    /// and comes back into the block.
    assumed_alignment: i32,
}

/// A stack run lowered again instruction by instruction, for when its probe missed
/// (`Gen::stack_run`), with the generator's state at the run's start.
struct StackFallback {
    entry: Label,
    resume: Label,
    index: usize,
    /// Of each instruction, and the end of the last one.
    rips: Vec<u64>,
    pending_flags: Option<PendingFlags>,
    stored_flags: Option<(LazyFlagsOp, u8)>,
    prepaid_insns: u32,
    vector_cache: VectorCache,
    /// The deferred record where the fast path joins.
    pending_at_resume: Option<PendingFlags>,
    /// The translation slot whose probe the run made, which must become zero.
    missed: Option<usize>,
}

/// A probe that goes on to the slot's displaced entry (`TLB_DISPLACED_OFFSET`) when it misses, out
/// of line (`Gen::tlb_entry`).
struct DisplacedProbe {
    entry: Label,
    /// Right after the inline probe: `SCRATCH_A` leads to the entry that hit.
    hit: Label,
    miss: Label,
    address: LinearAddress,
    size: i32,
    stores: bool,
}

struct Slow {
    /// The deferred flag record where the path branches off, which it stores first.
    flags: Option<PendingFlags>,
    /// Taken from the inline TLB probe on a miss.
    slow: Label,
    /// Where the inline path continues after the access completes.
    resume: Label,
    kind: SlowKind,
    /// Block index of the accessing instruction, reported to `exit_fail` if the access faults.
    insn_index: u32,
    /// Guest rip of that instruction, stored to `Cpu::rip` before the helper runs because
    /// `helper_load_via_out`/`helper_store_x64` do not set it.
    rip: u64,
    /// The vector lanes where the path branches off, which it stores before its call.
    lanes: LaneState,
    /// What it loads again before it resumes.
    resume_lanes: LaneState,
    /// `Gen::prepaid_insns` where the path branches off.
    prepaid_insns: u32,
}

#[derive(Clone, Copy, PartialEq)]
enum BitScan {
    Bsf,
    Bsr,
    Tzcnt,
    Lzcnt,
}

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
    /// bts, btr or btc (`BIT_SET`..`BIT_COMPLEMENT`) with an immediate bit offset (masked to the
    /// width)
    BitTest(u8, u8),
}

/// A value a flag record names (`PendingFlags`).
#[derive(Clone, Copy, PartialEq, Debug)]
enum FlagOperand {
    /// What a guest register holds, pinned or not.
    Guest(u8),
    Imm(u64),
    /// A scratch register, for a record stored at once: nothing keeps one past its instruction.
    Scratch(u8),
    /// The quadword in `FLAG_VALUE_SLOT`: a value no guest register holds any more.
    Saved,
    /// 0 or 1, from the byte in `FLAG_CARRY_SLOT`.
    Carry,
    /// What `Cpu::lazy_src` holds already: the CF an inc or dec keeps, in its bit 0
    /// (`Gen::keep_recorded_carry`).
    KeptCarry,
    /// CF and OF of a shift by a constant, as `LazyFlagsOp::SzpCfOf` packs them: CF from
    /// `FLAG_CARRY_SLOT` and OF from the record's result (`Gen::shift_out_to_scratch`).
    ShiftOut {
        kind: ShiftKind,
        count: u8,
    },
    /// CF and OF of an imul, both the byte in `FLAG_CARRY_SLOT`.
    Overflow,
    /// The whole record of a chain of adcx and adox: the flags in `Cpu::eflags` (the record there
    /// is `Eflags`) but for CF and OF, which are in `SPLIT_CARRY_SLOTS`, complemented.
    SplitCarries,
}

/// The result of a flag record: a value, or a cmp's difference, which is worked out when the
/// record is stored.
#[derive(Clone, Copy, PartialEq, Debug)]
enum PendingResult {
    Value(FlagOperand),
    Sub(FlagOperand, FlagOperand),
}

/// The lazy flag record of a register-only instruction, kept out of `Cpu` while the values it
/// names stay where they are, as `emit.rs` does on aarch64: most records are replaced by a later
/// instruction before anything reads them, and each store cost three. Only the low `size` bytes
/// of the values count (`flags::compute` and `arch_x64::flags_stub` mask them), so a byte or
/// word result merged into its register is as good as the narrow value. The record of an adc or
/// sbb has its carry-in in `FLAG_CARRY_SLOT`. `Gen::flush_flags` stores it; see
/// `Gen::pending_flags` for when.
#[derive(Clone, Copy, PartialEq, Debug)]
struct PendingFlags {
    lazy_op: LazyFlagsOp,
    size: u8,
    result: PendingResult,
    source: FlagOperand,
}

impl PendingFlags {
    fn operands(&self) -> [FlagOperand; 3] {
        let (first, second) = match self.result {
            PendingResult::Value(value) => (value, value),
            PendingResult::Sub(first, second) => (first, second),
        };
        [first, second, self.source]
    }

    fn reads(&self, reg: u8) -> bool {
        self.operands().contains(&FlagOperand::Guest(reg))
    }

    /// The record with `FLAG_VALUE_SLOT` for guest register `reg`.
    fn with_saved(self, reg: u8) -> Self {
        let saved = |operand| {
            if operand == FlagOperand::Guest(reg) {
                FlagOperand::Saved
            } else {
                operand
            }
        };
        PendingFlags {
            result: match self.result {
                PendingResult::Value(value) => PendingResult::Value(saved(value)),
                PendingResult::Sub(first, second) => {
                    PendingResult::Sub(saved(first), saved(second))
                }
            },
            source: saved(self.source),
            ..self
        }
    }

    /// Whether a round of a loop can hand the record to the next (`Gen::vector_loop`): what it
    /// names is where the next round leaves it.
    fn outlives_round(&self) -> bool {
        !self.names_scratch() && self.source != FlagOperand::SplitCarries
    }

    fn names_scratch(&self) -> bool {
        self.operands()
            .iter()
            .any(|operand| matches!(operand, FlagOperand::Scratch(_)))
    }

    /// Whether the record is stored without a load: every register it names is pinned.
    fn names_pinned_only(&self) -> bool {
        self.operands().iter().all(|operand| match operand {
            FlagOperand::Guest(reg) => pinned_host(*reg).is_some(),
            FlagOperand::Saved => false,
            _ => true,
        })
    }

    /// Whether storing the record needs arithmetic that sets the host flags.
    fn flush_clobbers_host_flags(&self) -> bool {
        matches!(
            self.source,
            FlagOperand::SplitCarries
                | FlagOperand::ShiftOut {
                    kind: ShiftKind::Shl | ShiftKind::Shr,
                    ..
                }
        ) || match self.result {
            PendingResult::Value(_) => false,
            PendingResult::Sub(first, second) => !difference_by_lea(first, second),
        }
    }
}

/// Whether `first - second` takes `lea`, `not` and moves alone (`Gen::difference_to_scratch`),
/// which leave the host flags as they are.
fn difference_by_lea(first: FlagOperand, second: FlagOperand) -> bool {
    let pinned = |operand| matches!(operand, FlagOperand::Guest(reg) if pinned_host(reg).is_some());
    matches!(second, FlagOperand::Imm(_)) || pinned(first) && pinned(second)
}

/// The condition code of a jcc, setcc or cmovcc.
fn condition_code(insn: &Insn) -> Option<u8> {
    matches!(insn.op, 0x70..=0x7f | 0x140..=0x14f | 0x180..=0x18f | 0x190..=0x19f)
        .then_some(insn.op as u8 & 0xf)
}

/// The host flags the conditions read, by EFLAGS bit: what `Gen::live_flags` is made of.
const CONDITION_FLAGS: u64 = CF | PF | ZF | SF | OF;
/// Those that depend on the result alone.
const RESULT_FLAGS: u64 = PF | ZF | SF;

/// The EFLAGS bits condition code `cc` reads.
fn condition_reads(cc: u8) -> u64 {
    match cc >> 1 & 7 {
        0 => OF,
        1 => CF,
        2 => ZF,
        3 => CF | ZF,
        4 => SF,
        5 => PF,
        6 => SF | OF,
        _ => ZF | SF | OF,
    }
}

/// The instructions a deferred flag record (`Gen::pending_flags`) may stay pending across:
/// moves, lea, push and pop, the ALU group without adc, sbb or LOCK, test and jcc. Their
/// lowerings reach `Cpu`'s flag record only through `store_lazy`, `call`, `host_flags_from_record`
/// and `materialize_flags`, which store or replace it, write pinned registers only through
/// `write_reg`, and leave the block only through the exit functions, which store it. Adding an
/// opcode here means checking its lowering for the same.
fn keeps_pending_flags(insn: &Insn) -> bool {
    // adcx and adox carry the record on (`FlagOperand::SplitCarries`); shlx and its kin, rorx and
    // mulx leave the flags alone, and andn replaces them.
    let carry_chain = insn.op == ADCX_ADOX && (insn.p66 || insn.rep == PREFIX_F3);
    let moves = match insn.op {
        // The rest replace the record.
        VEX_BMI_SHIFT_OR_BEXTR | VEX_BMI_GROUP17 | VEX_BMI_ANDN => true,
        VEX_BMI_RORX | VEX_BMI_MULX => true,
        VEX_BMI_BZHI_PEXT_PDEP => insn.rep == 0,
        _ => false,
    };
    if carry_chain || moves || is_vector_operation(insn) {
        return true;
    }
    if insn.lock {
        return false;
    }
    if insn.rep != 0 {
        // popcnt, tzcnt and lzcnt replace the record.
        return matches!(insn.op, POPCNT | BIT_SCAN_FORWARD | BIT_SCAN_REVERSE)
            && insn.rep == PREFIX_F3;
    }
    let group_row = insn.reg & 7;
    match insn.op {
        0x00..=0x3f if insn.op & 7 < 6 => true,
        0x80 | 0x81 | 0x83 => true,
        0x84 | 0x85 | 0xa8 | 0xa9 => true,
        // test r/m, imm; not; neg; mul; imul; div; idiv
        0xf6 | 0xf7 => true,
        // inc, dec
        0xfe | 0xff => group_row <= 1,
        // Shifts and rotates (rcl and rcr are the interpreter's)
        0xc0 | 0xc1 | 0xd0..=0xd3 => !matches!(group_row, 2 | 3),
        // imul r, r/m and imul r, r/m, imm
        0x69 | 0x6b | 0x1af => true,
        0x88..=0x8b | 0x8d | 0xb0..=0xbf | 0x50..=0x5f | 0x63 | 0x90 => true,
        0xc6 | 0xc7 => group_row == 0,
        // cdqe, cqo, bswap
        0x98 | 0x99 | 0x1c8..=0x1cf => true,
        0x1b6 | 0x1b7 | 0x1be | 0x1bf => true,
        BIT_SCAN_FORWARD | BIT_SCAN_REVERSE => true,
        // bt, which may go on with the record; the forms that do not store it.
        0x1a3 | BIT_TEST_IMMEDIATE => true,
        // jcc, cmovcc, setcc
        0x70..=0x7f | 0x180..=0x18f | 0x140..=0x14f | 0x190..=0x19f => true,
        _ => false,
    }
}

/// The SSE, AVX and AVX-512 instructions that neither read nor write the arithmetic flags: all but
/// comis, ucomis, ptest, vtestps, vtestpd, the string compares, kortest and ktest. Their lowerings
/// keep no value in `RECORD_SCRATCH` across a write of a general register, and make one from a
/// branch that is not always taken only once the record that names it is stored.
fn is_vector_operation(insn: &Insn) -> bool {
    const MAP_AND_OPCODE: u16 = 0xfff;
    if insn.lock || insn.op <= 0xff {
        return false;
    }
    let opcode = insn.op & MAP_AND_OPCODE;
    match opcode {
        0x12e | 0x12f | 0x20e | 0x20f | 0x217 | 0x360..=0x363 => return false,
        _ if insn.evex => return true,
        0x198 | 0x199 if insn.vex => return false,
        // The BMI instructions: `keeps_pending_flags` has those that qualify.
        0x2f0..=0x2ff | 0x3f0 => return false,
        _ if insn.vex => return true,
        _ => {}
    }
    matches!(
        opcode,
        0x110..=0x117
            | 0x128..=0x12d
            | 0x150..=0x176
            | 0x17c..=0x17f
            | 0x1c2
            | 0x1c4..=0x1c6
            | 0x1d0..=0x1fe
            | 0x200..=0x241
            | 0x2c8..=0x2df
            | 0x308..=0x344
            | 0x3cc
            | 0x3df
    )
}

/// Whether a flag writer later in the block replaces the record of instruction `index` before
/// anything stores it on the path the block most likely runs: only then does deferring it
/// (`PendingFlags`) pay. Storing a deferred record costs as much as storing it at once, and a
/// cmp's costs more (its difference is worked out again), so a record that is stored anyway is
/// stored at once. It is stored anyway before an instruction that does not keep a pending
/// record, at the block's end and on the taken side of a conditional branch; a backward branch
/// is taken to the head of a loop, so its side exit is the hot path (mem-read's whole loop is
/// `cmp; jne` back to one block, which deferring made 12% slower). The exception is a branch
/// that `loops` to the block's start: the next round goes on with the record
/// (`Gen::vector_loop`), so what replaces it may come before `index`.
fn record_replaced_later(insns: &[Insn], index: usize, loops: impl Fn(usize) -> bool) -> bool {
    let last = insns.len() - 1;
    let next_round = insns.iter().enumerate().take(index + 1);
    for (at, insn) in insns.iter().enumerate().skip(index + 1).chain(next_round) {
        if !keeps_pending_flags(insn) {
            return false;
        }
        match insn.op {
            0x70..=0x7f | 0x180..=0x18f if at == last && at > index && loops(at) => {}
            0x70..=0x7f | 0x180..=0x18f if at == last || insn.imm < 0 => return false,
            0x70..=0x7f | 0x180..=0x18f => {}
            // cmovcc and setcc read the record, or the host flags, without storing it.
            0x140..=0x14f | 0x190..=0x19f => {}
            // The first of a chain wants all flags in `Cpu`, and so does bt, mostly.
            ADCX_ADOX | 0x1a3 | BIT_TEST_IMMEDIATE => return false,
            // The ALU group, test, neg, mul, imul, andn, inc and dec: every one replaces the record. adc,
            // sbb, inc and dec take the carry from it first.
            0x00..=0x3f
            | 0x80
            | 0x81
            | 0x83
            | 0x84
            | 0x85
            | 0xa8
            | 0xa9
            | 0x69
            | 0x6b
            | 0x1af
            | VEX_BMI_ANDN
            | VEX_BMI_GROUP17
            | VEX_BMI_BZHI_PEXT_PDEP
            | POPCNT
            | BIT_SCAN_FORWARD
            | BIT_SCAN_REVERSE
            | 0xfe
            | 0xff => return true,
            0xf6 | 0xf7 if !matches!(insn.reg & 7, 2 | GROUP3_DIV | GROUP3_IDIV) => return true,
            VEX_BMI_SHIFT_OR_BEXTR if insn.rep == 0 && !insn.p66 => return true,
            // A shift by a constant replaces it, a rotate or a shift by cl keeps some of it.
            0xc0 | 0xc1 | 0xd0..=0xd3 => {
                return insn.op < 0xd2 && insn.reg & 7 >= SHIFT_SHL;
            }
            _ => {}
        }
    }
    false
}

/// Where the carry-in of an instruction waits (`Gen::begin_carry_in`).
#[derive(Clone, Copy)]
enum CarryIn {
    /// In the host's CF, or a known record gives it back after a memory access.
    Remade,
    /// 0 or 1 in `VALUE`.
    Value,
    /// 0 or 1 in the byte at `CARRY_IN_SLOT`.
    Frame,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum ShiftKind {
    Shl,
    Shr,
    Sar,
}

/// Absolute addresses of the helpers and of the shared exit stubs, loaded into registers at the
/// call sites. Built once per `Jit` by `arch_x64::addrs`.
pub(crate) struct Addrs {
    pub exec: u64,
    pub ld: u64,
    pub st: u64,
    /// Variants of `ld`/`st` for push/pop/call/ret, which fault with #SS instead of #GP.
    pub ld_stack: u64,
    pub st_stack: u64,
    pub cond: u64,
    /// `helper_whole_vector(cpu, packed, source low, source high)`.
    pub whole_vector: u64,
    /// `helper_materialize_flags(cpu, unused)`.
    pub materialize_flags: u64,
    /// `helper_rdtsc(cpu, unused)` and `helper_pause(cpu, unused)`.
    pub rdtsc: u64,
    pub pause: u64,
    /// `helper_sti(cpu, ends_block)`.
    pub sti: u64,
    /// `helper_set_rotate_flags(cpu, packed CF/OF)`.
    pub rotate_flags: u64,
    /// What the host has beyond SSE2, for the lane engine.
    pub vector_features: HostVectorFeatures,
    pub exit_ok: u64,
    pub exit_fail: u64,
    /// The block-to-block transfer stub (see `arch_x64::chain_stub`), or 0 when chaining is off
    /// and every block returns to the run loop.
    pub chain: u64,
    /// `arch_x64::pure_call`: calls `CALL_TARGET` with only the pinned registers a callee may
    /// clobber kept, for a helper that cannot see guest registers (`Gen::call_pure`).
    pub pure_call: u64,
    /// `arch_x64::pinned_call`: calls `CALL_TARGET` with the pinned guest registers stored to
    /// `Cpu` around it (`Gen::call`).
    pub pinned_call: u64,
    /// `arch_x64::flags_stub` (`Gen::host_flags_from_record`).
    pub flags: u64,
    /// `arch_x64::arm_float_stub` (`Gen::arm_float`).
    pub arm_float: u64,
    /// `arch_x64::displaced_probe` for a load's probe and for a store's.
    pub displaced_probe: [u64; 2],
    /// The blocks run in the host MMU's VM, where a guest linear address is an address
    /// (`Gen::direct_operand`, `docs/plans/53-host-mmu-vm.md`).
    pub direct: bool,
    /// Where direct blocks find `OPMASK_EXPANSION`: the copy in their prologue. The VM does not map
    /// the library's statics.
    pub opmask_expansion: Option<u64>,
}

/// The taken side of a conditional branch before the last instruction, emitted out of line by
/// `emit_slows`, with the generator's state at the branch.
struct SideExit {
    label: Label,
    target: u64,
    /// The rip after the branch.
    next: u64,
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

/// What the generator knows at a join that it may keep when every way in knows it
/// (`Gen::enter_join`).
#[derive(Clone, Copy, Default)]
struct JoinState {
    live: bool,
    live_flags: u64,
    stored_flags: Option<(LazyFlagsOp, u8)>,
    pending_flags: Option<PendingFlags>,
    sse_gated: bool,
    mmx_gated: bool,
    evex_gated: bool,
    vex_gated: bool,
    float_armed: bool,
    vector_cache: VectorCache,
    translations: Translations,
    proofs: AddressProofs,
}

impl JoinState {
    /// Whether code generated from this state is right to enter in the state `other`, once
    /// `Gen::match_lanes` made the slots the same. Every field is named, so that one added later
    /// is decided on here too.
    fn fits(&self, other: &JoinState) -> bool {
        let &JoinState {
            // `Gen::vector_loop` starts without these. It has to: nothing looks at them here.
            live: _,
            live_flags: _,
            stored_flags: _,
            // `Gen::emit_slows` compares it.
            pending_flags: _,
            translations: _,
            proofs: _,
            sse_gated,
            mmx_gated,
            evex_gated,
            vex_gated,
            float_armed,
            vector_cache,
        } = self;
        sse_gated <= other.sse_gated
            && mmx_gated <= other.mmx_gated
            && evex_gated <= other.evex_gated
            && vex_gated <= other.vex_gated
            && float_armed <= other.float_armed
            && vector_cache.fits(&other.vector_cache)
    }

    fn meet(self, other: JoinState) -> JoinState {
        JoinState {
            live: self.live && other.live,
            live_flags: self.live_flags & other.live_flags,
            stored_flags: self
                .stored_flags
                .filter(|_| self.stored_flags == other.stored_flags),
            pending_flags: self
                .pending_flags
                .filter(|_| self.pending_flags == other.pending_flags),
            vector_cache: self.vector_cache.meet(other.vector_cache),
            translations: core::array::from_fn(|slot| {
                let (held, other) = (self.translations[slot]?, other.translations[slot]?);
                let met = Translation {
                    alignment: held.alignment.min(other.alignment),
                    expected_uses: held.expected_uses,
                    ..other
                };
                let same = Translation {
                    alignment: met.alignment,
                    ..held
                } == met;
                same.then_some(met)
            }),
            proofs: core::array::from_fn(|slot| {
                let (held, other) = (self.proofs[slot]?, other.proofs[slot]?);
                let alignment = held.alignment.min(other.alignment);
                let [held, other] = [held, other].map(|proof| AddressProof { alignment, ..proof });
                (held == other).then_some(held)
            }),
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
    plan: RegionPlan,
    slows: Vec<Slow>,
    rips: Vec<u64>,
    unmerged_accesses: Vec<UnmergedAccess>,
    stack_fallbacks: Vec<StackFallback>,
    displaced_probes: Vec<DisplacedProbe>,
    address_checks: Vec<AddressCheck>,
    direct_accesses: Vec<DirectAccess>,
    smc: Vec<(Label, u32, u64, Option<PendingFlags>, LaneState)>,
    side_exits: Vec<SideExit>,
    joins: Vec<Option<(Label, u32, bool, LaneState)>>,
    internal_branches: Vec<InternalBranch>,
    links: Vec<LinkSite>,
    return_landings: Vec<(Label, u64)>,
    flag_record_needed: Vec<bool>,
}

impl Scratch {
    /// Takes back the lists of a block that is installed.
    pub fn reclaim(&mut self, block: CompiledBlock) {
        self.asm.code = emptied(block.code);
        self.links = emptied(block.links);
        self.asm.relocs = emptied(block.relocs);
    }
}

pub(crate) struct Gen<'a> {
    pub a: Asm,
    addrs: &'a Addrs,
    /// Generated code embeds raw pointers into this slice (for `helper_exec`), so the caller must keep
    /// it alive as long as the block.
    insns: &'a [Insn],
    slows: Vec<Slow>,
    /// Where `load_dst` found a memory operand, for `store_dst`.
    rmw_operand: Option<Mem>,
    /// `slows.len()` when the instruction being lowered began, or nothing in a stack run
    /// (`save_record_operand`).
    slows_before_instruction: Option<usize>,
    /// Index of the instruction being lowered.
    lowering: usize,
    /// The page offset of each instruction.
    rips: Vec<u64>,
    translations: Translations,
    /// The slots that ever held one in this block.
    translations_used: [bool; TRANSLATIONS],
    unmerged_accesses: Vec<UnmergedAccess>,
    stack_fallbacks: Vec<StackFallback>,
    /// Lowering a `StackFallback`: the code it goes back to has its own idea of what the slots
    /// hold.
    keeps_translation_slots: bool,
    /// Guest registers written since the translations were last brought up to date, one bit each.
    guest_written: u16,
    /// Calls so far of helpers that may change the TLB or the guest registers, which is all but
    /// `call_pure`'s, and what it was when the instruction being lowered began.
    full_calls: u32,
    full_calls_before_instruction: u32,
    displaced_probes: Vec<DisplacedProbe>,
    proofs: AddressProofs,
    /// The entry of `proofs` that a new proof replaces when all are taken.
    oldest_proof: usize,
    address_checks: Vec<AddressCheck>,
    direct_accesses: Vec<DirectAccess>,
    fault_undos: Vec<FaultUndo>,
    /// The memory operand of the lane-engine instruction being lowered (`operand_source`).
    vector_operand: Mem,
    /// Out-of-line `(label, insn_index, next rip)` exits taken when a store requested a block exit.
    /// With the deferred flag record and the vector lanes where it branches off.
    smc: Vec<(Label, u32, u64, Option<PendingFlags>, LaneState)>,
    side_exits: Vec<SideExit>,
    /// The block's last instruction is a branch that `vector_loop` can keep something across, so
    /// its taken side is a `SideExit` too.
    ends_vector_loop: bool,
    /// In the second copy of a block's body (`vector_loop`): where it starts, and the state it
    /// was generated from.
    later_rounds: Option<(Label, JoinState)>,
    /// Where the first copy goes if it may not go on into the second, with the lanes to store.
    loop_miss: Option<(Label, LaneState, Option<PendingFlags>)>,
    /// The block's internal branches and joins (`blocks::RegionPlan`), set by `compile`.
    plan: RegionPlan,
    /// The label of each join, the `prepaid_insns` it starts with, whether it keeps the
    /// deferred flag record its ways in agree on, and the vector lanes it keeps, once
    /// `compile_body` reached it; twice the block's instructions, for `vector_loop`'s second copy.
    joins: Vec<Option<(Label, u32, bool, LaneState)>>,
    /// What to add to an instruction's index for `joins` and `internal_branches`: 0, or the
    /// number of instructions in the second copy.
    first_join: usize,
    /// Internal branches, emitted out of line by `emit_slows` (`Gen::internal_branch`).
    internal_branches: Vec<InternalBranch>,
    /// Host flags currently equal the guest flags (set by the last inlined flag-setting
    /// instruction). Every instruction that emits code which may clobber them must clear this;
    /// the memory access paths do it in `tlb_probe`.
    live: bool,
    /// With `live`, which guest flags the host's equal, among `CONDITION_FLAGS`: a shift by more
    /// than one leaves the host's OF undefined, an imul all but CF and OF.
    live_flags: u64,
    /// The operation and size of the record in `Cpu`, where the block itself stored it and nothing
    /// since could have changed it: a condition then needs no test of `lazy_op`. None while a
    /// record is pending or was left out, and after any instruction `keeps_pending_flags` does
    /// not list, which may leave a record by a path of its own (`helper_exec`).
    stored_flags: Option<(LazyFlagsOp, u8)>,
    /// An inline SSE instruction of this block already checks CR0.EM/TS and CR4.OSFXSR. Whatever
    /// changes them (mov to cr, clts, lmsw, vmrun...) ends a block, so the first check covers the
    /// rest.
    sse_gated: bool,
    /// The block already checked `VectorGate::Mmx`, alone or in the SSE gate.
    mmx_gated: bool,
    /// The block already checked the AVX-512 state gate (CR4.OSXSAVE, XCR0, CR0.TS).
    evex_gated: bool,
    /// The block already checked the AVX state gate (`VectorGate::Avx`), or the AVX-512 one,
    /// which implies it. Not implied by `sse_gated`: the SSE gate checks other bits.
    vex_gated: bool,
    /// Float instructions run on the host's own with the guest's MXCSR loaded
    /// (`emit_x64/host_float.rs`), instead of checking each one's operands and flags.
    pub host_float: bool,
    /// The host's MXCSR is the guest's from here on: `arm_float` came by.
    float_armed: bool,
    /// Out-of-line entries of `arm_float`, and where they come back.
    float_gates: Vec<(Label, Label)>,
    /// Compares whose slow path has to load the host flags the code after it takes for the
    /// guest's: where it goes, and where that comes back.
    flag_reloads: Vec<(Label, Label)>,
    /// Block index of the last instruction whose clock read was paid for in advance; see
    /// `Gen::helper` and the field of the same name in `emit.rs`.
    prepaid_insns: u32,
    /// Number of guest instructions lowered inline (not through `helper_exec`), for statistics.
    pub inlined: u32,
    /// Offset of the block's first instruction in its page; every `rip` here is such an offset
    /// (see `rip_to`).
    entry_rip: u64,
    /// The landings of the near calls this block wrote to the return ring, and the return
    /// address each continues at (`return_landing`).
    return_landings: Vec<(Label, u64)>,
    /// The block runs only while a shadow stack is in use, else only while none is
    /// (`Cpu::code_tag`).
    pub shadow_stack: bool,
    /// Patchable slots of exits to fixed addresses in the block's own page.
    pub links: Vec<LinkSite>,
    /// Where the targets of cross-page exits are mapped as the block is translated (see
    /// `emit.rs`).
    pub resolve: ResolveTarget<'a>,
    /// Other vCPUs run on threads of their own (`Cpu::ordered_memory`).
    pub ordered_memory: bool,
    /// Per instruction: must the lazy flags it sets be recorded (`helpers::flag_record_needed`).
    flag_record_needed: Vec<bool>,
    /// The instruction being lowered has a dead flag record, which `store_lazy_op` leaves out.
    skip_flag_record: bool,
    /// Flag records left out, for `JitStats`.
    pub flag_records_skipped: u32,
    vector_cache: VectorCache,
    #[cfg(test)]
    lane_writes: Vec<LaneWrite>,
    /// The instruction being lowered runs two 128-bit lanes at a time through VEX.256 host
    /// instructions (`Gen::begin_wide`): every vector instruction it emits must be VEX or
    /// EVEX, since a legacy SSE one with dirty upper halves costs a state transition (or a
    /// merge dependency) on Intel hosts.
    wide: bool,
    /// Some ymm upper half may be nonzero: `Gen::end_wide`, and every call out, emits a
    /// vzeroupper first, so Rust code using SSE never runs with dirty upper halves.
    uppers_dirty: bool,
    /// The guest's current flag record when it is not in `Cpu` yet (`PendingFlags`). Only an
    /// instruction `keeps_pending_flags` accepts runs with one; every other is preceded by a
    /// store. The values it names stay put until then: a write to one of those registers
    /// (`write_reg`) stores it first, and so do `call` (a helper may read `Cpu`), everything
    /// that reads the record from `Cpu` (before its first branch, so every path after it agrees
    /// that it is stored), and the block exits. Out-of-line paths (slow paths, side and SMC
    /// exits) carry the record as it was where they branch off and store it first.
    pending_flags: Option<PendingFlags>,
}

/// The register embedded in the low three opcode bits (push/pop/mov r, imm), extended by REX.B.
/// Whether this host has POPCNT (every x86-64 CPU since 2008 does, but the x86-64 baseline does
/// not promise it). A freestanding build (the UEFI app) without the target feature asks nothing
/// and leaves guest popcnt to the interpreter.
pub(crate) fn host_has_popcnt() -> bool {
    if cfg!(target_feature = "popcnt") {
        return true;
    }
    #[cfg(not(freestanding))]
    {
        std::arch::is_x86_feature_detected!("popcnt")
    }
    #[cfg(freestanding)]
    {
        false
    }
}

/// Whether this host has SSE4.2's `crc32`; as `host_has_popcnt`.
pub(crate) fn host_has_crc32() -> bool {
    if cfg!(target_feature = "sse4.2") {
        return true;
    }
    #[cfg(not(freestanding))]
    {
        std::arch::is_x86_feature_detected!("sse4.2")
    }
    #[cfg(freestanding)]
    {
        false
    }
}

/// The prefix, map and opcode of a legacy SSE instruction of the guest, for the host instruction
/// that is exactly that one.
fn legacy_encoding(insn: &Insn) -> VexOp {
    const MAP_SHIFT: u32 = 8;
    const MAP_0F38: u16 = 2;
    const MAP_0F3A: u16 = 3;
    VexOp {
        map: match insn.op >> MAP_SHIFT {
            MAP_0F38 => VexMap::Map0F38,
            MAP_0F3A => VexMap::Map0F3A,
            _ => VexMap::Map0F,
        },
        prefix: match (insn.p66, insn.rep) {
            (_, PREFIX_F3) => VexPrefix::RepeatF3,
            (_, PREFIX_F2) => VexPrefix::RepeatF2,
            (true, _) => VexPrefix::Operand,
            _ => VexPrefix::None,
        },
        w: false,
        opcode: insn.op as u8,
    }
}

fn opcode_register(insn: &Insn) -> u8 {
    (insn.op as u8 & OPCODE_REG_MASK) | ((insn.rex & GUEST_REX_B) << REX_B_REG_SHIFT)
}

/// The frame slot of translation `slot` (`Translation`).
fn translation_slot(slot: usize) -> Mem {
    mem(RSP, TRANSLATION_SLOTS + 8 * slot as i32)
}

/// Memory slot of a guest register that is not pinned, or of its bits 15:8 for ah/ch/dh/bh.
/// Block code goes through `read_reg`/`write_reg` instead; the slot of a pinned register is
/// stale while a block runs.
fn register_slot(reg: u8, high: bool) -> Mem {
    debug_assert!(pinned_host(reg).is_none());
    mem(
        CPU,
        GPR + GPR_SIZE * reg as i32 + if high { HIGH_BYTE_OFFSET } else { 0 },
    )
}

impl<'a> Gen<'a> {
    #[cfg(test)]
    pub fn new(base: u64, addrs: &'a Addrs, insns: &'a [Insn]) -> Self {
        Gen::reusing(base, addrs, insns, Scratch::default())
    }

    /// Gives the lists back for the next block.
    pub fn into_scratch(self) -> Scratch {
        Scratch {
            asm: self.a.restart(0),
            plan: self.plan,
            slows: emptied(self.slows),
            rips: emptied(self.rips),
            unmerged_accesses: emptied(self.unmerged_accesses),
            stack_fallbacks: emptied(self.stack_fallbacks),
            displaced_probes: emptied(self.displaced_probes),
            address_checks: emptied(self.address_checks),
            direct_accesses: emptied(self.direct_accesses),
            smc: emptied(self.smc),
            side_exits: emptied(self.side_exits),
            joins: emptied(self.joins),
            internal_branches: emptied(self.internal_branches),
            links: emptied(self.links),
            return_landings: emptied(self.return_landings),
            flag_record_needed: emptied(self.flag_record_needed),
        }
    }

    pub fn reusing(base: u64, addrs: &'a Addrs, insns: &'a [Insn], scratch: Scratch) -> Self {
        let mut a = scratch.asm.restart(base);
        // The guest registers' hosts, and the three every block relies on.
        let mut reserved = 1 << CPU | 1 << TLB_BASE | 1 << RSP;
        for (guest, host) in PINNED {
            reserved |= 1 << host;
            a.reserve_slot(CPU, GPR + GPR_SIZE * guest as i32);
        }
        a.reserve(reserved);
        Gen {
            a,
            addrs,
            insns,
            slows: scratch.slows,
            rmw_operand: None,
            slows_before_instruction: None,
            lowering: 0,
            rips: scratch.rips,
            translations: Default::default(),
            translations_used: [false; TRANSLATIONS],
            unmerged_accesses: scratch.unmerged_accesses,
            stack_fallbacks: scratch.stack_fallbacks,
            keeps_translation_slots: false,
            guest_written: 0,
            full_calls: 0,
            full_calls_before_instruction: 0,
            displaced_probes: scratch.displaced_probes,
            proofs: Default::default(),
            oldest_proof: 0,
            address_checks: scratch.address_checks,
            direct_accesses: scratch.direct_accesses,
            fault_undos: Vec::new(),
            vector_operand: mem(ADDR, 0),
            smc: scratch.smc,
            side_exits: scratch.side_exits,
            plan: scratch.plan,
            joins: scratch.joins,
            internal_branches: scratch.internal_branches,
            first_join: 0,
            ends_vector_loop: false,
            later_rounds: None,
            loop_miss: None,
            live: false,
            live_flags: 0,
            stored_flags: None,
            sse_gated: false,
            mmx_gated: false,
            evex_gated: false,
            vex_gated: false,
            host_float: false,
            float_armed: false,
            float_gates: Vec::new(),
            flag_reloads: Vec::new(),
            prepaid_insns: 0,
            inlined: 0,
            entry_rip: 0,
            return_landings: scratch.return_landings,
            shadow_stack: false,
            links: scratch.links,
            resolve: &|_| None,
            ordered_memory: false,
            flag_record_needed: flag_record_needed(insns, scratch.flag_record_needed),
            skip_flag_record: false,
            flag_records_skipped: 0,
            vector_cache: VectorCache::default(),
            #[cfg(test)]
            lane_writes: Vec::new(),
            wide: false,
            uppers_dirty: false,
            pending_flags: None,
        }
    }

    fn ld_gpr(&mut self, rd: u8, r: u8) {
        self.read_reg(rd, r, false, 8);
    }

    fn st_gpr(&mut self, r: u8, rs: u8) {
        self.write_reg(r, false, 8, rs);
    }

    /// Calls a Rust helper through the `pinned_call` stub, which stores the pinned guest
    /// registers to `Cpu` first and loads them back after it: the helper may read them (the
    /// interpreter), or change them (a slow-path access whose nested page fault is a #VMEXIT
    /// that replaces rsp and rax, `cpu/svm.rs`). The stub also sets `ARGS[0]` to `CPU`: that is
    /// rdi on System V, which holds a guest register until the stub has stored it.
    ///
    /// The vector lanes are stored before and loaded after it, so for a helper that writes vector
    /// registers `forget_vector_registers` has to come first.
    fn call(&mut self, addr: u64) {
        self.call_with(addr, true);
    }

    /// `call` for a helper that neither reads nor writes guest general registers
    /// (`helper_cond`, `helper_materialize_flags`, `helper_set_rotate_flags`,
    /// `helper_whole_vector`): through `arch_x64::pure_call`, which keeps only the pinned
    /// registers the ABI lets a callee clobber.
    fn call_pure(&mut self, addr: u64) {
        self.call_with(addr, false);
    }

    fn call_with(&mut self, addr: u64, spills: bool) {
        // An instruction `keeps_pending_flags` lists that calls Rust stores the record before it
        // sets up the arguments, which may be in `RECORD_SCRATCH`.
        #[cfg(test)]
        assert!(self.pending_flags.is_none());
        // The interpreter may leave any record; `rotate_flags` and `materialize_flags` do.
        self.stored_flags = None;
        if self.uppers_dirty {
            self.a.vzeroupper();
            self.uppers_dirty = false;
        }
        let lanes = self.vector_cache.lanes;
        self.write_back_lanes(&lanes);
        self.a
            .mov_imm64_relocated(CALL_TARGET, addr, RelocTarget::Address(addr));
        self.full_calls += spills as u32;
        self.a.call_abs(if spills {
            self.addrs.pinned_call
        } else {
            self.addrs.pure_call
        });
        // In tests every call wipes the `VectorCache` registers, as System V allows, so code
        // that keeps a lane there across a call fails at once on every host, not only when the
        // helper happens to use them.
        #[cfg(test)]
        for slot in 0..VECTOR_CACHE_SLOTS as u8 {
            let register = VECTOR_CACHE_FIRST + slot;
            self.a.xmm_op(OPCODE_PXOR, register, register);
        }
        self.reload_lanes(&lanes);
    }

    /// Stores a deferred flag record (`pending_flags`) into `Cpu`, as `store_lazy` would have.
    /// Touches no register but `RECORD_SCRATCH`, which no lowering keeps a value in across a
    /// point that may store the record, and the host flags only for the records
    /// `flush_clobbers_host_flags` names, after which they are no longer live.
    fn flush_flags(&mut self) {
        let Some(pending) = self.pending_flags.take() else {
            return;
        };
        if pending.flush_clobbers_host_flags() {
            self.live = false;
        }
        let outer = self.a.enter_role(Role::FlagRecord);
        if pending.source == FlagOperand::SplitCarries {
            self.store_split_carries();
            self.stored_flags = Some((LazyFlagsOp::Eflags, pending.size));
            self.a.leave_role(outer);
            return;
        }
        self.a.st_imm16(
            mem(CPU, LAZY_OP),
            (pending.lazy_op as u32 | (pending.size as u32) << LAZY_SIZE_SHIFT) as u16,
        );
        match pending.result {
            PendingResult::Value(value) => self.store_flag_operand(LAZY_DST, value, pending.size),
            PendingResult::Sub(first, second) => {
                self.difference_to_scratch(first, second, pending.size);
                self.a.st(mem(CPU, LAZY_DST), RECORD_SCRATCH, 8);
            }
        }
        match (pending.lazy_op, pending.source) {
            // `flags::compute` takes a logic record's flags from the result alone.
            (LazyFlagsOp::Logic, _) | (_, FlagOperand::KeptCarry) => {}
            (_, FlagOperand::ShiftOut { kind, count }) => {
                self.shift_out_to_scratch(pending, kind, count);
                self.a.st(mem(CPU, LAZY_SRC), RECORD_SCRATCH, 8);
            }
            (_, source) => self.store_flag_operand(LAZY_SRC, source, pending.size),
        }
        if matches!(pending.lazy_op, LazyFlagsOp::Adc | LazyFlagsOp::Sbb) {
            self.store_flag_operand(LAZY_SRC2, FlagOperand::Carry, pending.size);
        }
        self.stored_flags = Some((pending.lazy_op, pending.size));
        self.a.leave_role(outer);
    }

    /// Puts the flags of `FlagOperand::SplitCarries` back in `Cpu::eflags`. A slow path does this
    /// and leaves the slots, which the inline code goes on with.
    fn store_split_carries(&mut self) {
        const OF_BIT: u8 = OF.trailing_zeros() as u8;
        const _: () = assert!(CF == 1);
        let [carry, overflow] = SPLIT_CARRY_SLOTS;
        self.a.ld_ext(RECORD_SCRATCH, mem(RSP, overflow), 1, false);
        self.a.shift_ri(SHL, RECORD_SCRATCH, OF_BIT, false);
        self.a.alu_rm_sized(OR, RECORD_SCRATCH, mem(RSP, carry), 1);
        // The complements: set both and take away what was clear.
        self.a.alu_mi(OR, mem(CPU, EFLAGS), (CF | OF) as i32);
        self.a.alu_mr(XOR, mem(CPU, EFLAGS), RECORD_SCRATCH);
    }

    /// Stores `operand`, of which the low `size` bytes count, in the quadword at `Cpu` offset
    /// `offset`. Leaves the host flags alone.
    fn store_flag_operand(&mut self, offset: i32, operand: FlagOperand, size: u8) {
        let register = match operand {
            FlagOperand::Imm(value) => match Asm::immediate_for(value, size) {
                Some(value) => {
                    self.a.st_imm(mem(CPU, offset), value);
                    return;
                }
                None => {
                    self.a.mov_imm(RECORD_SCRATCH, value);
                    RECORD_SCRATCH
                }
            },
            FlagOperand::Guest(reg) => pinned_host(reg).unwrap_or_else(|| {
                self.ld_gpr(RECORD_SCRATCH, reg);
                RECORD_SCRATCH
            }),
            FlagOperand::Scratch(register) => register,
            FlagOperand::Saved => {
                self.a.ld(RECORD_SCRATCH, mem(RSP, FLAG_VALUE_SLOT));
                RECORD_SCRATCH
            }
            FlagOperand::Carry => {
                self.a
                    .ld_ext(RECORD_SCRATCH, mem(RSP, FLAG_CARRY_SLOT), 1, false);
                RECORD_SCRATCH
            }
            FlagOperand::Overflow => {
                // CF and OF: 3 times the byte.
                self.a
                    .ld_ext(RECORD_SCRATCH, mem(RSP, FLAG_CARRY_SLOT), 1, false);
                self.a.lea(
                    RECORD_SCRATCH,
                    mem_idx(RECORD_SCRATCH, RECORD_SCRATCH, 1, 0),
                );
                RECORD_SCRATCH
            }
            FlagOperand::KeptCarry | FlagOperand::ShiftOut { .. } | FlagOperand::SplitCarries => {
                unreachable!("stored by flush_flags")
            }
        };
        self.a.st(mem(CPU, offset), register, 8);
    }

    /// `RECORD_SCRATCH = first - second`, right in the low `size` bytes. Sets the host flags unless
    /// `difference_by_lea`.
    fn difference_to_scratch(&mut self, first: FlagOperand, second: FlagOperand, size: u8) {
        let pinned = match first {
            FlagOperand::Guest(reg) => pinned_host(reg),
            _ => None,
        };
        match (pinned, second) {
            (_, FlagOperand::Imm(value)) => {
                let host = pinned.unwrap_or_else(|| {
                    self.load_flag_operand(RECORD_SCRATCH, first);
                    RECORD_SCRATCH
                });
                let value = Asm::immediate_for(value, size).expect("a cmp's immediate has 32 bits");
                match value.checked_neg() {
                    Some(displacement) => self.a.lea(RECORD_SCRATCH, mem(host, displacement)),
                    None => {
                        const HALF: i32 = 1 << 30;
                        self.a.lea(RECORD_SCRATCH, mem(host, HALF));
                        self.a.lea(RECORD_SCRATCH, mem(RECORD_SCRATCH, HALF));
                    }
                }
            }
            // first + !second + 1
            (Some(host), _) if difference_by_lea(first, second) => {
                self.load_flag_operand(RECORD_SCRATCH, second);
                self.a.not_r(RECORD_SCRATCH, 8);
                self.a
                    .lea(RECORD_SCRATCH, mem_idx(host, RECORD_SCRATCH, 0, 1));
            }
            _ => {
                self.load_flag_operand(RECORD_SCRATCH, first);
                self.alu_with_flag_operand(SUB, RECORD_SCRATCH, second, 8);
            }
        }
    }

    /// The `lazy_src` word of a shift's `SzpCfOf` record: CF as the host left it, and OF as the
    /// interpreter defines it for every count, where the host does for 1 only. That is for shl
    /// the top bit of the result xor CF, for shr the top bit of the operand, which is bit `width -
    /// 1 - count` of the result, and 0 for sar.
    fn shift_out_to_scratch(&mut self, pending: PendingFlags, kind: ShiftKind, count: u8) {
        let bits = 8 * pending.size;
        let carry = mem(RSP, FLAG_CARRY_SLOT);
        if kind == ShiftKind::Sar {
            self.a.ld_ext(RECORD_SCRATCH, carry, 1, false);
            return;
        }
        let PendingResult::Value(result) = pending.result else {
            unreachable!("a shift has a result");
        };
        self.load_flag_operand(RECORD_SCRATCH, result);
        if pending.size < 4 {
            self.a
                .ext_rr(RECORD_SCRATCH, RECORD_SCRATCH, pending.size, false);
        }
        let is64 = pending.size == 8;
        if kind == ShiftKind::Shl {
            self.a.shift_ri(SHR, RECORD_SCRATCH, bits - 1, is64);
            self.a.alu_rm_sized(XOR, RECORD_SCRATCH, carry, 1);
        } else if bits - 1 != count {
            self.a.shift_ri(SHR, RECORD_SCRATCH, bits - 1 - count, is64);
        }
        const _: () = assert!(SZP_CF_OF_SRC_CF_BIT == 0 && SZP_CF_OF_SRC_OF_BIT == 1);
        self.a.alu_rr(ADD, RECORD_SCRATCH, RECORD_SCRATCH, false);
        self.a.alu_rm_sized(OR, RECORD_SCRATCH, carry, 1);
    }

    /// Loads all of `operand` into `rd`, leaving the host flags alone.
    fn load_flag_operand(&mut self, rd: u8, operand: FlagOperand) {
        match operand {
            FlagOperand::Guest(reg) => self.ld_gpr(rd, reg),
            FlagOperand::Imm(value) => self.a.mov_imm(rd, value),
            FlagOperand::Scratch(register) => self.a.mov_rr(rd, register, true),
            FlagOperand::Saved => self.a.ld(rd, mem(RSP, FLAG_VALUE_SLOT)),
            FlagOperand::Carry
            | FlagOperand::KeptCarry
            | FlagOperand::Overflow
            | FlagOperand::ShiftOut { .. }
            | FlagOperand::SplitCarries => {
                unreachable!("not an operand of an addition")
            }
        }
    }

    /// `op register, operand` at `size`, with `operand` where it is. A constant that is no
    /// immediate of the instruction goes through `ACC`.
    fn alu_with_flag_operand(&mut self, op: u8, register: u8, operand: FlagOperand, size: u8) {
        match operand {
            FlagOperand::Guest(reg) => match pinned_host(reg) {
                Some(host) => self.a.alu_rr_sized(op, register, host, size),
                None => self
                    .a
                    .alu_rm_sized(op, register, register_slot(reg, false), size),
            },
            FlagOperand::Imm(value) => match Asm::immediate_for(value, size) {
                Some(value) => self.a.alu_ri_sized(op, register, value, size),
                None => {
                    debug_assert_ne!(register, ACC);
                    self.a.mov_imm(ACC, value);
                    self.a.alu_rr_sized(op, register, ACC, size);
                }
            },
            FlagOperand::Scratch(other) => self.a.alu_rr_sized(op, register, other, size),
            FlagOperand::Saved => {
                self.a
                    .alu_rm_sized(op, register, mem(RSP, FLAG_VALUE_SLOT), size)
            }
            FlagOperand::Carry
            | FlagOperand::KeptCarry
            | FlagOperand::Overflow
            | FlagOperand::ShiftOut { .. }
            | FlagOperand::SplitCarries => {
                unreachable!("not an operand of an addition")
            }
        }
    }

    /// Guest register `reg` is about to be written: stores the deferred flag record if it names it,
    /// or that one operand of it.
    fn before_write(&mut self, reg: u8) {
        self.guest_written |= 1 << reg;
        if self.pending_flags.is_some_and(|pending| pending.reads(reg))
            && !self.save_record_operand(reg)
        {
            self.flush_flags();
        }
    }

    /// Puts what guest register `reg` holds in `FLAG_VALUE_SLOT` and has the deferred record name
    /// that: one store for a record that most likely nothing needs. False, with nothing emitted,
    /// where the whole record has to be stored. Clobbers what `flush_flags` may, but the host
    /// flags.
    ///
    /// Not once the instruction has a slow path: that stores the record as it was and comes
    /// back behind this store, to code that would then read the slot. For the same reason not in
    /// a stack run, whose instructions run in another way out of line.
    fn save_record_operand(&mut self, reg: u8) -> bool {
        let Some(pending) = self.pending_flags else {
            return false;
        };
        if self.slows_before_instruction != Some(self.slows.len())
            || pending.operands().contains(&FlagOperand::Saved)
            || !self.record_replaced_later(self.lowering)
        {
            return false;
        }
        let outer = self.a.enter_role(Role::FlagRecord);
        let value = self.guest_register(reg, RECORD_SCRATCH);
        self.a.st(mem(RSP, FLAG_VALUE_SLOT), value, 8);
        self.a.leave_role(outer);
        self.pending_flags = Some(pending.with_saved(reg));
        true
    }

    /// The host register guest register `reg` is pinned to, for an instruction that writes it
    /// in place: `write_reg` for a result that is made where it belongs. The host flags survive
    /// unless a record that names the register is stored first (`flush_clobbers_host_flags`).
    fn gpr_target(&mut self, reg: u8) -> Option<u8> {
        let host = pinned_host(reg)?;
        self.before_write(reg);
        Some(host)
    }

    /// Lets `emit` write the host register `gpr_target` gave.
    fn in_place(&mut self, emit: impl FnOnce(&mut Self)) {
        let outer = self.a.allow_pinned_writes(true);
        emit(self);
        self.a.allow_pinned_writes(outer);
    }

    /// Whether the host flags hold the guest's in every bit of `flags` (`CONDITION_FLAGS`).
    fn host_flags_hold(&self, flags: u64) -> bool {
        self.live && self.live_flags & flags == flags
    }

    /// Makes the host flags hold the guest's in `flags`, if that takes a few instructions and no
    /// branch: they already do, or the record is known while translating (pending, or stored by
    /// this block) and simple. Clobbers `SCRATCH_C` alone. A false return emitted nothing.
    fn want_host_flags(&mut self, flags: u64) -> bool {
        if self.host_flags_hold(flags) {
            return true;
        }
        let outer = self.a.enter_role(Role::FlagRead);
        let remade = self.remake_host_flags(flags, true);
        self.a.leave_role(outer);
        let Some(held) = remade else {
            return false;
        };
        debug_assert_eq!(held & flags, flags);
        self.live = true;
        self.live_flags = held;
        true
    }

    /// Whether `want_host_flags(flags)` would succeed if the host flags were lost first.
    fn can_remake_host_flags(&mut self, flags: u64) -> bool {
        self.remake_host_flags(flags, false).is_some()
    }

    /// The guest flags among `CONDITION_FLAGS` the host's hold after redoing the instruction the
    /// known record describes, or None when that would not cover `flags`. Emits only with `emit`.
    fn remake_host_flags(&mut self, flags: u64, emit: bool) -> Option<u64> {
        let scratch = SCRATCH_C;
        let (op, size, pending) = match (self.pending_flags, self.stored_flags) {
            (Some(pending), _) => (pending.lazy_op, pending.size, Some(pending)),
            (None, Some((op, size))) => (op, size, None),
            (None, None) => return None,
        };
        if pending.is_some_and(|pending| pending.source == FlagOperand::SplitCarries) {
            if flags != CF {
                return None;
            }
            if emit {
                self.split_carry_to_host(false);
            }
            return Some(CF);
        }
        if op == LazyFlagsOp::Eflags || op == LazyFlagsOp::HostCompare {
            return None;
        }
        if let Some(PendingFlags {
            result: PendingResult::Sub(first, second),
            ..
        }) = pending
        {
            if emit {
                let first = match first {
                    FlagOperand::Guest(reg) if pinned_host(reg).is_some() => {
                        pinned_host(reg).unwrap()
                    }
                    _ => {
                        self.load_flag_operand(scratch, first);
                        scratch
                    }
                };
                self.compare_with_flag_operand(first, second, size);
            }
            return Some(CONDITION_FLAGS);
        }
        let logic = op == LazyFlagsOp::Logic;
        if logic || flags & !RESULT_FLAGS == 0 {
            if emit {
                match pending.map(|pending| pending.result) {
                    Some(PendingResult::Value(FlagOperand::Guest(reg))) => match pinned_host(reg) {
                        Some(host) => self.a.test_rr_sized(host, host, size),
                        None => self.a.cmp_mi_sized(register_slot(reg, false), 0, size),
                    },
                    Some(_) => self.a.cmp_mi_sized(mem(RSP, FLAG_VALUE_SLOT), 0, size),
                    None => self.a.cmp_mi_sized(mem(CPU, LAZY_DST), 0, size),
                }
            }
            return Some(if logic { CONDITION_FLAGS } else { RESULT_FLAGS });
        }
        let carry_in_source = matches!(
            op,
            LazyFlagsOp::Inc | LazyFlagsOp::Dec | LazyFlagsOp::SzpCfOf
        );
        if carry_in_source {
            if flags != CF {
                return None;
            }
            if emit {
                match pending.map(|pending| pending.source) {
                    Some(FlagOperand::Imm(value)) => self.a.mov_imm(scratch, value),
                    Some(FlagOperand::KeptCarry) => {
                        self.a.ld_ext(scratch, mem(CPU, LAZY_SRC), 1, false)
                    }
                    Some(_) => self.a.ld_ext(scratch, mem(RSP, FLAG_CARRY_SLOT), 1, false),
                    None => self.a.ld_ext(scratch, mem(CPU, LAZY_SRC), 1, false),
                }
                self.a.bt_ri(scratch, 0, false);
            }
            return Some(CF);
        }
        // Back to the first operand and forth again.
        let (undo, redo) = match op {
            LazyFlagsOp::Add => (SUB, ADD),
            LazyFlagsOp::Sub => (ADD, SUB),
            _ => return None,
        };
        if emit {
            match pending {
                Some(PendingFlags {
                    result: PendingResult::Value(result),
                    source,
                    ..
                }) => {
                    self.load_flag_operand(scratch, result);
                    self.alu_with_flag_operand(undo, scratch, source, size);
                    self.alu_with_flag_operand(redo, scratch, source, size);
                }
                _ => {
                    self.a.ld(scratch, mem(CPU, LAZY_DST));
                    for op in [undo, redo] {
                        self.a.alu_rm_sized(op, scratch, mem(CPU, LAZY_SRC), size);
                    }
                }
            }
        }
        Some(CONDITION_FLAGS)
    }

    /// `cmp register, operand` at `size`.
    fn compare_with_flag_operand(&mut self, register: u8, operand: FlagOperand, size: u8) {
        self.alu_with_flag_operand(CMP, register, operand, size);
    }

    /// The record of the instruction just emitted, whose result is where it belongs: left out
    /// when a later instruction replaces it before anything looks (`dead`), else deferred or
    /// stored. Storing at once pays when the record names a scratch register, and when it is
    /// likely to be stored anyway and that would take a load or a subtraction later on.
    fn record_flags(&mut self, dead: bool, replaced: bool, record: PendingFlags) {
        self.stored_flags = None;
        if dead {
            self.flag_records_skipped += 1;
            self.pending_flags = None;
            return;
        }
        self.pending_flags = Some(record);
        if record.names_scratch()
            || !replaced && !record.names_pinned_only() && !record.flush_clobbers_host_flags()
        {
            self.flush_flags();
        }
    }

    /// The host flags are those of the instruction just emitted, in the bits of `flags`.
    fn host_flags_now_hold(&mut self, flags: u64) {
        self.live = true;
        self.live_flags = flags;
    }

    /// `x = s` for a 128-bit lane: movdqa, or VEX.128 vmovdqu inside a wide instruction (which
    /// also clears the upper half of `x`'s ymm: nothing keeps anything there).
    fn lane_copy(&mut self, x: u8, s: u8) {
        let outer = self.a.enter_role(Role::VectorMove);
        if self.wide {
            self.a.vex_rr(VEX_MOVDQU_LOAD, false, x, 0, s);
        } else {
            self.a.xmm_op(OPCODE_MOVDQA, x, s);
        }
        self.a.leave_role(outer);
    }

    /// `lane_copy` from memory.
    fn lane_load(&mut self, x: u8, m: Mem) {
        let outer = self.a.enter_role(Role::VectorMove);
        if self.wide {
            self.a.vex_rm(VEX_MOVDQU_LOAD, false, x, 0, m);
        } else {
            self.a.xmm_ld(x, m);
        }
        self.a.leave_role(outer);
    }

    /// `lane_copy` to memory.
    fn lane_store(&mut self, m: Mem, x: u8) {
        let outer = self.a.enter_role(Role::VectorMove);
        if self.wide {
            self.a.vex_rm(VEX_MOVDQU_STORE, false, x, 0, m);
        } else {
            self.a.xmm_st(m, x);
        }
        self.a.leave_role(outer);
    }

    /// Whether an instruction over `lanes` 128-bit lanes may run a pair of them at a time
    /// (`begin_wide`): an AVX2 host, at least a ymm, and a mask only where the host has
    /// AVX-512's opmask registers to commit it with (`commit_vector_lane_from`).
    fn widens(&self, insn: &Insn, lanes: u32) -> bool {
        let features = self.addrs.vector_features;
        features.avx2 && lanes >= 2 && (insn.evex_mask == 0 || features.avx512)
    }

    /// Starts lowering an instruction two lanes at a time through VEX.256 (`wide`). Only after
    /// anything that may jump to a slow path: `end_wide` must come before any jump out.
    fn begin_wide(&mut self) {
        debug_assert!(!self.wide);
        self.wide = true;
        self.uppers_dirty = true;
    }

    /// Ends `begin_wide` with a vzeroupper, before the legacy SSE code that follows.
    fn end_wide(&mut self) {
        debug_assert!(self.wide);
        self.wide = false;
        self.a.vzeroupper();
        self.uppers_dirty = false;
    }

    /// `d = d op s` for the `66 0f` SSE2 instruction `opcode` on a whole host register: legacy,
    /// or its VEX.256 form inside a wide instruction.
    fn vector_op(&mut self, opcode: u8, d: u8, s: u8) {
        if self.wide {
            self.a.vex_rr(VexOp::sse2(opcode), true, d, d, s);
        } else {
            self.a.xmm_op(opcode, d, s);
        }
    }

    /// `d = s` on a whole host register.
    fn vector_copy(&mut self, d: u8, s: u8) {
        if self.wide {
            self.a.vex_rr(VEX_MOVDQU_LOAD, true, d, 0, s);
        } else {
            self.a.xmm_op(OPCODE_MOVDQA, d, s);
        }
    }

    /// `vector_op` with a constant, `data` in each 128-bit lane, as the source.
    fn vector_op_literal(&mut self, opcode: u8, d: u8, data: [u8; XMM_SIZE as usize]) {
        if self.wide {
            let literal = self
                .a
                .literal32(core::array::from_fn(|byte| data[byte % data.len()]));
            self.a.vex_literal(VexOp::sse2(opcode), true, d, d, literal);
        } else {
            let literal = self.a.literal16(data);
            self.a.xmm_op_literal(opcode, d, literal);
        }
    }

    /// `vector_op38` with a constant, `data` in each 128-bit lane, as the source.
    fn vector_op38_literal(&mut self, opcode: u8, d: u8, data: [u8; XMM_SIZE as usize]) {
        if self.wide {
            let literal = self
                .a
                .literal32(core::array::from_fn(|byte| data[byte % data.len()]));
            self.a
                .vex_literal(VexOp::map38(opcode), true, d, d, literal);
        } else {
            let literal = self.a.literal16(data);
            self.a.xmm_op38_literal(opcode, d, literal);
        }
    }

    /// pmovmskb of a whole host register: 16 bits, or 32 inside a wide instruction.
    fn vector_move_mask(&mut self, r: u8, x: u8) {
        if self.wide {
            self.a.vex_rr(VEX_PMOVMSKB, true, r, 0, x);
        } else {
            self.a.pmovmskb(r, x);
        }
    }

    /// Host xmm (or, `wide`, ymm) `x` = lane `lane` (and the next) of guest vector register
    /// `register`.
    fn load_lanes(&mut self, x: u8, register: u8, lane: u32) {
        let offset = |lane: u32| vector_lane_offset(register, lane) as i32;
        if self.wide {
            self.load_lane_pair(x, offset(lane), offset(lane + 1));
        } else {
            self.load_lane(x, offset(lane));
        }
    }

    /// `load_lanes` from memory, where the lanes are contiguous.
    fn load_memory_lanes(&mut self, x: u8, m: Mem) {
        if self.wide {
            self.a.vex_rm(VEX_MOVDQU_LOAD, true, x, 0, m);
        } else {
            self.a.xmm_ld(x, m);
        }
    }

    /// Gives the slow paths added since `first_slow` the slots to reload: what the code after the
    /// instruction has in them.
    fn after_instruction(&mut self, first_slow: usize) {
        debug_assert!(!self.wide && !self.uppers_dirty);
        for slow in &mut self.slows[first_slow..] {
            if matches!(slow.kind, SlowKind::Exec { .. }) {
                slow.resume_lanes = self.vector_cache.lanes;
            }
        }
    }

    /// `dest = page base + rip`, where `rip` is the offset in the block's page that blocks carry
    /// around instead of guest addresses (wrapping: a jump to a lower page is negative). Blocks
    /// are position independent, see `PAGE_BASE_SLOT`. Leaves host flags alone.
    fn rip_to(&mut self, dest: u8, rip: u64) {
        self.a.ld(dest, mem(RSP, PAGE_BASE_SLOT));
        match i32::try_from(rip as i64) {
            Ok(0) => {}
            Ok(offset) => self.a.lea(dest, mem(dest, offset)),
            Err(_) => {
                // Rare (a target 2 GiB away), so it borrows a register rather than own one.
                let borrowed = if dest == ACC { OPERAND } else { ACC };
                self.a.st(mem(RSP, HIGH_BYTE_SLOT), borrowed, 8);
                self.a.mov_imm(borrowed, rip);
                self.a.lea(dest, mem_idx(dest, borrowed, 0, 0));
                self.a.ld(borrowed, mem(RSP, HIGH_BYTE_SLOT));
            }
        }
    }

    fn set_rip(&mut self, rip: u64) {
        self.rip_to(SCRATCH_A, rip);
        self.a.st(mem(CPU, RIP), SCRATCH_A, 8);
    }

    /// Leave the block normally having retired `retired` instructions.
    fn exit_ok(&mut self, retired: u32) {
        let outer = self.a.enter_role(Role::Exit);
        self.flush_flags();
        self.write_back_current_lanes();
        self.a.mov_imm(ACC, (retired as u64) << EXIT_COUNT_SHIFT);
        self.a.jmp_abs(self.addrs.exit_ok);
        self.a.leave_role(outer);
    }

    /// Ends the block by continuing at the guest address in `OPERAND` (rcx), with `retired`
    /// instructions done. With chaining that is a jump through the chain stub. Without it stores
    /// rip and returns to the run loop. Clobbers the host flags, so conditional exits call it only
    /// after the branch.
    fn chain_exit(&mut self, retired: u32) {
        let outer = self.a.enter_role(Role::Exit);
        self.count_transition(Transition::Indirect);
        self.flush_flags();
        if self.addrs.chain == 0 {
            self.a.st(mem(CPU, RIP), OPERAND, 8);
            self.exit_ok(retired);
            self.a.leave_role(outer);
            return;
        }
        self.write_back_current_lanes();
        self.count_transition(Transition::StubIndirect);
        self.forget_prepayment();
        self.pay_icount(retired);
        self.a.jmp_abs(self.addrs.chain);
        self.a.leave_role(outer);
    }

    /// Pays at a chained exit for the block's instructions except those paid ahead of a helper,
    /// plus the successor's first, which the run loop would have charged. Leaves the host's SF
    /// set if the guest may go on without the run loop (`ICOUNT_SLOT`), which a link tests
    /// (`link_slot`): only moves, `lea` and jumps between the two.
    fn pay_icount(&mut self, retired: u32) {
        let owed = retired - self.prepaid_insns;
        self.a.alu_mi(ADD, mem(RSP, ICOUNT_SLOT), owed as i32);
    }

    /// The next block's own accounting must not subtract this block's prepayment.
    fn forget_prepayment(&mut self) {
        if self.prepaid_insns > 0 {
            self.a.st_imm(mem(CPU, PREPAID_ICOUNT), 0);
        }
    }

    /// `write_back_lanes` of the lanes now: for an exit, whose path may be one of several.
    fn write_back_current_lanes(&mut self) {
        let lanes = self.vector_cache.lanes;
        self.write_back_lanes(&lanes);
    }

    /// One more of `kind` (`jit::transitions`), with the `jit-stats` feature; nothing without.
    /// Clobbers the host flags.
    fn count_transition(&mut self, kind: Transition) {
        if let Some(offset) = transitions::counter_offset(kind) {
            self.a.inc_m64(mem(CPU, offset as i32));
        }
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

    /// Ends the block by continuing at the fixed page offset `target`, with `retired` instructions
    /// done, through a link slot in front of the chain stub's sequence. Within the block's page
    /// it is the slot alone; for another page see `cross_page_check`.
    ///
    /// A flag record still pending is stored behind a first slot, for successors that overwrite
    /// the flags unread (`LinkSite::flags_unstored`).
    fn chain_to(&mut self, target: u64, retired: u32) {
        let outer = self.a.enter_role(Role::Exit);
        if self.addrs.chain == 0 {
            self.flush_flags();
            self.set_rip(target);
            self.exit_ok(retired);
            self.a.leave_role(outer);
            return;
        }
        self.write_back_current_lanes();
        self.forget_prepayment();
        if target >> PAGE_SHIFT == self.entry_rip >> PAGE_SHIFT {
            // A forward link within the page cannot close a cycle.
            let entry = if target > self.entry_rip {
                LinkEntry::Body
            } else {
                LinkEntry::Checked
            };
            self.pay_icount(retired);
            let mut flags_unstored = None;
            if let Some(pending) = self.pending_flags {
                self.link_slot(target, None, entry);
                flags_unstored = self.links.pop().map(|site| site.code_offset);
                self.a.count_from(None, "exit storing flags");
                self.flush_flags();
                if pending.flush_clobbers_host_flags() && entry == LinkEntry::Checked {
                    // The link goes by the SF of `pay_icount`.
                    self.a.alu_mi(CMP, mem(RSP, ICOUNT_SLOT), 0);
                }
            }
            self.link_slot(target, None, entry);
            if let Some(site) = self.links.last_mut() {
                site.flags_unstored = flags_unstored;
            }
            self.rip_to(OPERAND, target);
            self.count_transition(Transition::StubSamePage);
        } else {
            self.flush_flags();
            let page = SCRATCH_A;
            self.rip_to(page, target & !PAGE_OFFSET_MASK);
            self.cross_page_check(target, page, retired);
            self.a
                .lea(OPERAND, mem(page, (target & PAGE_OFFSET_MASK) as i32));
            self.count_transition(Transition::StubCrossPage);
        }
        self.a.jmp_abs(self.addrs.chain);
        self.a.leave_role(outer);
    }

    /// Pays for `retired` instructions and goes to `target`, in the guest page whose address is
    /// in `page`, by a link slot that is reached only while the exec TLB maps that page to the
    /// host page `resolve` found at translation; sets the page base for the successor there. Falls
    /// through otherwise. See `emit.rs` (`Gen::fixed_exit`) and `arch_a64::cross_page_check` for
    /// why. Inline here: x86 code is compact, and a call that does not return would unbalance
    /// the return predictor. Keeps `page`.
    fn cross_page_check(&mut self, target: u64, page: u8, retired: u32) {
        let resolved = (self.resolve)(target);
        let (entry, expected) = (ADDR, ACC);
        let (elsewhere, done) = (self.a.label(), self.a.label());
        self.a.mov_rr(entry, page, false);
        self.a.shift_ri(SHR, entry, TLB_SLOT_SHIFT, false);
        self.a.alu_ri(AND, entry, TLB_SLOT_BYTES_MASK, false);
        self.a
            .cmp_mr(mem_idx(TLB_BASE, entry, 0, TLB_TAG_EXEC), page);
        self.a.jcc(NE, elsewhere);
        // `mov rax, imm64` with the immediate 8-byte aligned, so `Jit::link_unresolved` can
        // replace it with one atomic store while another vCPU runs past it.
        while !(self.a.here() + MOVABS_IMMEDIATE_OFFSET).is_multiple_of(CROSS_PAGE_WORD_ALIGN) {
            self.a.code.push(NOP);
        }
        let word_offset = (self.a.here() - self.a.base()) as u32 + MOVABS_IMMEDIATE_OFFSET as u32;
        self.a.code.extend_from_slice(&MOVABS_RAX);
        self.a.code.extend_from_slice(
            &resolved
                .map_or(0, |resolved| resolved.host_page)
                .to_le_bytes(),
        );
        // The host page less the addend is the guest's page, if it is still that host page.
        self.a
            .alu_rm(SUB, expected, mem_idx(TLB_BASE, entry, 0, TLB_ADDEND_EXEC));
        self.a.alu_rr(CMP, expected, page, true);
        self.a.jcc(NE, elsewhere);
        self.a.st(mem(RSP, PAGE_BASE_SLOT), page, 8);
        self.pay_icount(retired);
        self.link_slot(
            target,
            resolved.map(|resolved| resolved.phys_page),
            LinkEntry::Checked,
        );
        if let Some(link) = self.links.last_mut() {
            link.word_offset = Some(word_offset);
        }
        self.a.jmp(done);
        self.a.bind(elsewhere);
        self.pay_icount(retired);
        self.a.bind(done);
    }

    /// Emits the jump that `Jit::translate` points at the block for `target_rip` once it
    /// exists; see `emit.rs`. What follows it goes to the chain stub, which therefore runs while
    /// the slot is unpatched (a jump to the next instruction). It comes right after `pay_icount`
    /// and is a `js`, not taken once the deadline has passed or the block was asked to leave:
    /// the stub then finds the same and returns to the run loop. An `entry` of `Body`, for a link
    /// that cannot close a cycle, is a `jmp` that asks nothing.
    /// The displacement is padded to a 4-byte boundary so one store replaces it.
    fn link_slot(&mut self, target_rip: u64, phys_page: Option<u64>, entry: LinkEntry) {
        let opcode = match entry {
            LinkEntry::Body => &LINK_JMP[..],
            _ => &LINK_JS[..],
        };
        while !(self.a.here() + opcode.len() as u64).is_multiple_of(LINK_WORD_ALIGN) {
            self.a.code.push(NOP);
        }
        self.a.code.extend_from_slice(opcode);
        self.links.push(LinkSite {
            // `Jit` finds the displacement one byte into the slot, as in the `jmp`.
            code_offset: (self.a.here() - self.a.base()) as u32 - LINK_WORD_OFFSET as u32,
            target_rip,
            word_offset: None,
            phys_page,
            entry,
            flags_unstored: None,
        });
        self.a
            .code
            .extend_from_slice(&[0; LINK_WORD_ALIGN as usize]);
    }

    /// The return-ring entry (`native::ReturnRings`) for the return address `offset` bytes from
    /// guest rsp: one per stack slot. Clobbers `ADDR` and `SCRATCH_A`, which the operand uses.
    fn return_entry(&mut self, offset: i32) -> Mem {
        const SLOTS: i32 = (RETURN_RING_ENTRIES as i32 - 1) * PUSH_POP_SIZE;
        const ENTRY_PER_SLOT_LOG2: u8 = 1;
        let rsp = self.guest_register(GUEST_RSP, ADDR);
        if offset == 0 {
            self.a.mov_rr(ADDR, rsp, false);
        } else {
            self.a.lea(ADDR, mem(rsp, offset));
        }
        self.a.alu_ri(AND, ADDR, SLOTS, false);
        self.a.ld(SCRATCH_A, mem(CPU, RETURN_RING));
        mem_idx(SCRATCH_A, ADDR, ENTRY_PER_SLOT_LOG2, 0)
    }

    /// Notes (`VALUE`, the return address just pushed; a landing that continues there) in the
    /// return ring for the near call just lowered, after its pushes and the write of rsp: a call
    /// that faulted, or that the interpreter ran again, never gets here. Keeps `OPERAND`.
    fn push_return(&mut self, next_rip: u64) {
        if self.addrs.chain == 0 {
            return;
        }
        let outer = self.a.enter_role(Role::Exit);
        let landing = self.a.label();
        self.return_landings.push((landing, next_rip));
        let entry = self.return_entry(0);
        self.a.st(entry, VALUE, 8);
        self.a.lea_label(ACC, landing);
        self.a.st(entry.plus(RETURN_LANDING_OFFSET), ACC, 8);
        self.a.leave_role(outer);
    }

    /// Ends the block at a near ret, `OPERAND` = the popped rip and rsp past it: enters the
    /// landing of that place's return-ring entry if it was made for this rip, else the chain
    /// stub. The landing goes by the flags of `pay_icount`.
    fn return_exit(&mut self, retired: u32) {
        if self.addrs.chain == 0 {
            self.chain_exit(retired);
            return;
        }
        let outer = self.a.enter_role(Role::Exit);
        self.flush_flags();
        self.write_back_current_lanes();
        self.count_transition(Transition::Indirect);
        self.forget_prepayment();
        let miss = self.a.label();
        let entry = self.return_entry(-PUSH_POP_SIZE);
        self.a.cmp_mr(entry, OPERAND);
        self.a.jcc(NE, miss);
        self.count_transition(Transition::ReturnStackHit);
        self.pay_icount(retired);
        self.a.jmp_mem(entry.plus(RETURN_LANDING_OFFSET));
        self.a.bind(miss);
        self.count_transition(Transition::StubIndirect);
        self.pay_icount(retired);
        self.a.jmp_abs(self.addrs.chain);
        self.a.leave_role(outer);
    }

    /// Where a ret that matched this block's call lands, `OPERAND` = `next_rip` as the ret popped
    /// it, the page base still the ret's block's and the flags `pay_icount`'s.
    ///
    /// A continuation in this block's page needs no look at the TLB: the call ran in that page at
    /// this linear address, at this privilege, and nothing has dropped the translation since, or
    /// the entry would be gone (`native::ReturnRings`). For another page (a call that ends its
    /// page) nothing says it was ever executable, and the chain stub finds out.
    fn return_landing(&mut self, next_rip: u64) {
        let outer = self.a.enter_role(Role::Exit);
        if next_rip >> PAGE_SHIFT == self.entry_rip >> PAGE_SHIFT {
            self.a.lea(
                SCRATCH_A,
                mem(OPERAND, -((next_rip & PAGE_OFFSET_MASK) as i32)),
            );
            self.a.st(mem(RSP, PAGE_BASE_SLOT), SCRATCH_A, 8);
            self.link_slot(next_rip, None, LinkEntry::Checked);
            self.count_transition(Transition::StubSamePage);
        }
        self.a.jmp_abs(self.addrs.chain);
        self.a.leave_role(outer);
    }

    /// Leave the block because the status in rax is non-zero; the epilogue wants the failing
    /// instruction's block index in rcx.
    fn fail_exit(&mut self, insn_index: u32) {
        let outer = self.a.enter_role(Role::Exit);
        self.flush_flags();
        self.write_back_current_lanes();
        self.a.mov_imm(OPERAND, insn_index as u64);
        self.a.jmp_abs(self.addrs.exit_fail);
        self.a.leave_role(outer);
    }

    /// Run instruction `insn_index` through the interpreter. `terminal` ends the block after it.
    fn helper(&mut self, insn_index: usize, rip: u64, terminal: bool) {
        let insn = &self.insns[insn_index] as *const Insn as u64;
        self.flush_flags();
        self.prepay(insn_index);
        self.forget_vector_registers();
        let outer = self.a.enter_role(Role::Interpreter);
        self.a
            .mov_imm64_relocated(ARGS[1], insn, RelocTarget::Insn(insn_index as u32));
        self.rip_to(ARGS[2], rip);
        self.call(self.addrs.exec);
        let ok = self.a.label();
        self.a.test_rr(ACC, ACC, true);
        self.a.jcc(E, ok);
        self.fail_exit(insn_index as u32);
        self.a.bind(ok);
        self.a.leave_role(outer);
        if terminal && chains_after(&self.insns[insn_index]) {
            // The instruction may have changed the privilege level, which picks the TLB half.
            let active_base = mem(CPU, TLB_ACTIVE_BASE);
            let direct = self.addrs.direct;
            self.a.write_pinned(|a| {
                if direct {
                    a.mov_imm(TLB_BASE, HOST_BIAS);
                    a.alu_rm(XOR, TLB_BASE, active_base);
                } else {
                    a.ld(TLB_BASE, active_base);
                }
            });
            self.a.ld(OPERAND, mem(CPU, RIP));
            self.chain_exit(insn_index as u32 + 1);
        } else if terminal {
            self.exit_ok(insn_index as u32 + 1);
        }
        self.live = false;
    }

    /// Adds the instructions before `insn_index` to `Cpu::icount` ahead of something that reads
    /// the clock in the middle of the block (an interpreter helper, rdtsc).
    fn prepay(&mut self, insn_index: usize) {
        let outer = self.a.enter_role(Role::Exit);
        // The run loop already counted one instruction for the block. The interpreter may read
        // guest time (rdtsc, port I/O, a device load), which derives from `icount`, so add the
        // ones before this now and tell `step_block` through `prepaid_icount` not to count them
        // again.
        if insn_index as u32 > self.prepaid_insns {
            // Pay only for the instructions executed since the last payment and record the
            // running total in `prepaid_icount`; see the same code in `emit.rs`.
            let owed = insn_index as u32 - self.prepaid_insns;
            self.a.alu_mi(ADD, mem(RSP, ICOUNT_SLOT), owed as i32);
            self.a.st_imm(mem(CPU, PREPAID_ICOUNT), insn_index as i32);
            self.prepaid_insns = insn_index as u32;
        }
        self.a.leave_role(outer);
    }

    /// `prepay` for an out-of-line path entered with `prepaid_insns` already paid: charges the
    /// instructions before `insn_index` at run time without changing the generator's
    /// `prepaid_insns`, which the inline code after the path still goes by. Returns what it
    /// charged, for the caller to hand back if the path rejoins the block.
    fn prepay_on_slow_path(&mut self, insn_index: u32, prepaid_insns: u32) -> u32 {
        let owed = insn_index - prepaid_insns;
        if owed > 0 {
            self.a.alu_mi(ADD, mem(RSP, ICOUNT_SLOT), owed as i32);
            self.a.st_imm(mem(CPU, PREPAID_ICOUNT), insn_index as i32);
        }
        owed
    }

    /// Guest linear address of `insn`'s memory operand into `ADDR`. Only lea and moves here: the
    /// effective address must not disturb live host flags.
    fn ea(&mut self, insn: &Insn, next: u64) {
        let outer = self.a.enter_role(Role::Address);
        let disp = insn.disp as i32;
        if insn.rip_rel {
            self.rip_to(ADDR, next.wrapping_add(insn.disp as u64));
        } else if insn.index != NO_REG {
            // A pinned base or index is used where it is.
            let base = match (insn.base, pinned_host(insn.base)) {
                (NO_REG, _) => {
                    self.a.mov_imm(ADDR, 0);
                    ADDR
                }
                (_, Some(host)) => host,
                (base, None) => {
                    self.ld_gpr(ADDR, base);
                    ADDR
                }
            };
            let index = pinned_host(insn.index).unwrap_or_else(|| {
                self.ld_gpr(SCRATCH_A, insn.index);
                SCRATCH_A
            });
            self.a.lea(ADDR, mem_idx(base, index, insn.scale, disp));
        } else if insn.base != NO_REG {
            match pinned_host(insn.base) {
                Some(host) => self.a.lea(ADDR, mem(host, disp)),
                None => {
                    self.ld_gpr(ADDR, insn.base);
                    if disp != 0 {
                        self.a.lea(ADDR, mem(ADDR, disp));
                    }
                }
            }
        } else {
            self.a.mov_imm(ADDR, insn.disp as u64);
        }
        // In 64-bit mode only the FS and GS bases apply; other overrides are ignored.
        if has_segment_base(insn) {
            self.a
                .ld(SCRATCH_A, mem(CPU, SEG_BASE + SEG_SIZE * insn.seg as i32));
            self.a.lea(ADDR, mem_idx(ADDR, SCRATCH_A, 0, 0));
        }
        self.a.leave_role(outer);
    }

    /// lea without a segment override: the address straight into the destination, truncated to
    /// 32 bits when `size` is 4. Leaves the host flags alone, except as `flush_flags` does, and
    /// `ADDR` (`stack_run`).
    fn lea(&mut self, insn: &Insn, size: u8, next: u64) {
        let target = self.gpr_target(insn.reg);
        let result = target.unwrap_or(ACC);
        let disp = insn.disp as i32;
        if insn.rip_rel || insn.base == NO_REG && insn.index == NO_REG {
            if insn.rip_rel {
                self.rip_to(ACC, next.wrapping_add(insn.disp as u64));
            } else {
                self.a.mov_imm(ACC, insn.disp as u64);
            }
            self.a.write_pinned(|a| a.mov_rr(result, ACC, size == 8));
        } else {
            let base = if insn.base == NO_REG {
                self.a.mov_imm(ACC, 0);
                ACC
            } else {
                self.guest_register(insn.base, ACC)
            };
            let address = if insn.index == NO_REG {
                mem(base, disp)
            } else {
                mem_idx(
                    base,
                    self.guest_register(insn.index, SCRATCH_A),
                    insn.scale,
                    disp,
                )
            };
            self.a.write_pinned(|a| match size {
                8 => a.lea(result, address),
                _ => a.lea32(result, address),
            });
        }
        if target.is_none() {
            self.write_reg(insn.reg, false, size, result);
        }
    }

    /// `insn`'s memory operand. Emits nothing for most of them; an FS or GS base or a `67`
    /// prefix takes what `ea` does.
    fn operand_address(&mut self, insn: &Insn, next: u64) -> OperandAddress {
        match GuestAddress::of_operand(insn, next) {
            Some(address) => OperandAddress::Guest(address),
            None => {
                self.ea(insn, next);
                OperandAddress::Computed
            }
        }
    }

    /// `address` with whatever sum x86 can do in the access left to it. Only lea and moves, as in
    /// `ea`; clobbers `ADDR` and `SCRATCH_A`.
    fn linear_address(&mut self, address: GuestAddress) -> LinearAddress {
        let GuestAddress { key, displacement } = address;
        let foldable = i32::try_from(displacement).is_ok_and(|displacement| {
            displacement
                .checked_add(probe_groups::GROUP_BYTES as i32)
                .is_some()
        });
        let folded = if foldable { displacement as i32 } else { 0 };
        let register = match key {
            AddressKey::Page => {
                self.rip_to(ADDR, 0);
                ADDR
            }
            AddressKey::Registers {
                base: Some(base),
                index: None,
            } => self.address_in_register(base),
            AddressKey::Registers {
                base,
                index: Some((index, scale)),
            } => {
                let base = base.map(|base| self.address_in_register(base));
                let base = base.unwrap_or_else(|| {
                    self.a.mov_imm(ADDR, 0);
                    ADDR
                });
                let index = pinned_host(index).unwrap_or_else(|| {
                    self.ld_gpr(SCRATCH_A, index);
                    SCRATCH_A
                });
                self.a.lea(ADDR, mem_idx(base, index, scale, folded));
                if foldable {
                    return LinearAddress::COMPUTED;
                }
                ADDR
            }
            AddressKey::Registers {
                base: None,
                index: None,
            } => {
                self.a.mov_imm(ADDR, displacement as u64);
                return LinearAddress::COMPUTED;
            }
        };
        if !foldable {
            self.a.mov_imm(SCRATCH_A, displacement as u64);
            self.a.lea(ADDR, mem_idx(register, SCRATCH_A, 0, 0));
            return LinearAddress::COMPUTED;
        }
        LinearAddress {
            register,
            displacement: folded,
        }
    }

    /// The host register that holds guest register `reg`: its own, or `ADDR`, loaded with it.
    fn address_in_register(&mut self, reg: u8) -> u8 {
        self.guest_register(reg, ADDR)
    }

    /// The host register that holds guest register `reg`: its own, or `spare`, loaded with it.
    fn guest_register(&mut self, reg: u8, spare: u8) -> u8 {
        pinned_host(reg).unwrap_or_else(|| {
            self.ld_gpr(spare, reg);
            spare
        })
    }

    /// The address `offset` bytes from what guest `register` holds.
    fn register_address(register: u8, offset: i32) -> OperandAddress {
        OperandAddress::Guest(GuestAddress {
            key: AddressKey::Registers {
                base: Some(register),
                index: None,
            },
            displacement: offset as i64,
        })
    }

    /// Adds `step` to guest rsp, leaving host flags alone.
    fn move_rsp(&mut self, step: i32) {
        const _: () = assert!(pinned_host(GUEST_RSP).is_some());
        let rsp = self.gpr_target(GUEST_RSP).expect("rsp is pinned");
        self.a.write_pinned(|a| a.lea(rsp, mem(rsp, step)));
    }

    /// The host address of the `size` bytes at `address`, checked for `kind` (`TLB_TAG_READ` or
    /// `TLB_TAG_WRITE`): through a translation the block holds, or with a probe that makes one
    /// when later accesses can use it (`probe_groups::plan`), or with its own. Jumps to `slow` on
    /// a miss, with the guest address in `ADDR`. The operand goes by `ADDR` and `ADDEND` or by a
    /// pinned guest register; clobbers those two, `SCRATCH_C` and the host flags.
    fn probe_operand(&mut self, address: OperandAddress, size: u8, kind: i32, slow: Label) -> Mem {
        if self.addrs.direct {
            return self.direct_operand(address, size, slow, false);
        }
        let linear = match address {
            OperandAddress::Guest(address) => {
                if let Some((_, offset)) = self.translated_operand(address, size, kind, slow) {
                    return mem(ADDR, offset);
                }
                let outer = self.a.enter_role(Role::Address);
                let linear = self.linear_address(address);
                self.a.leave_role(outer);
                linear
            }
            OperandAddress::Computed => LinearAddress::COMPUTED,
        };
        self.tlb_probe(linear, size, kind, slow)
    }

    /// `probe_operand` for lowerings that need `SCRATCH_A` or every register they can get: the
    /// operand goes by `ADDR` alone. One off a multiple of `alignment` goes to `slow` as well,
    /// which must be an `exec_fallback` of the instruction: `ADDR` may hold anything there.
    fn host_operand(
        &mut self,
        insn: &Insn,
        next: u64,
        size: u8,
        kind: i32,
        alignment: i32,
        slow: Label,
    ) -> Mem {
        let operand_address = self.operand_address(insn, next);
        if self.addrs.direct {
            return self.direct_host_operand(insn, operand_address, size, alignment, slow);
        }
        if let OperandAddress::Guest(address) = operand_address {
            if let Some((translation, offset)) = self.translated_operand(address, size, kind, slow)
            {
                let known = self.translations[translation].map_or(1, |held| held.alignment);
                let whole = offset % alignment == 0;
                if !whole || known < alignment {
                    self.require_alignment(address, alignment, slow);
                    if whole && let Some(held) = &mut self.translations[translation] {
                        held.alignment = alignment;
                    }
                } else if let Some(access) = self.unmerged_accesses.last_mut() {
                    access.assumed_alignment = alignment;
                }
                return mem(ADDR, offset);
            }
            self.ea(insn, next);
        }
        if alignment > 1 {
            self.a.test_ri(ADDR, alignment - 1, false);
            self.a.jcc(NE, slow);
        }
        self.host_probe(size, kind, slow)
    }

    /// `probe_operand` in a direct block: the guest's bytes where the guest has them, after a check
    /// that the address is the guest's, if the block has not made one that covers it
    /// (`AddressProof`). Every instruction that uses the operand is a fault site: its fault goes to
    /// `slow`, with the guest address in `ADDR` if that is no fallback of the whole instruction.
    /// So nothing `slow` reads may have changed by the last access, unlike in a soft block, where
    /// all the branches to `slow` come first. With `keeps_scratch` the operand does not go by
    /// `SCRATCH_A`.
    fn direct_operand(
        &mut self,
        address: OperandAddress,
        size: u8,
        slow: Label,
        keeps_scratch: bool,
    ) -> Mem {
        // The slow path clobbers them, and the fast one may.
        self.live = false;
        let outer = self.a.enter_role(Role::Probe);
        let operand = match address {
            OperandAddress::Computed => {
                let operand = LinearAddress::COMPUTED.operand();
                self.check_address(ADDR, operand, slow);
                operand
            }
            OperandAddress::Guest(address) if self.relies_on_proof(address, size as u32) => {
                self.proven_operand(address, keeps_scratch)
            }
            OperandAddress::Guest(address) => self.prove_address(address, slow).operand(),
        };
        self.a.leave_role(outer);
        self.guarded(operand, slow)
    }

    /// `host_operand` in a direct block.
    fn direct_host_operand(
        &mut self,
        insn: &Insn,
        address: OperandAddress,
        size: u8,
        alignment: i32,
        slow: Label,
    ) -> Mem {
        let operand = self.direct_operand(address, size, slow, true);
        if alignment == 1 {
            return operand;
        }
        let OperandAddress::Guest(address) = address else {
            self.a.test_ri(ADDR, alignment - 1, false);
            self.a.jcc(NE, slow);
            return operand;
        };
        let proof = self
            .proofs
            .iter()
            .position(|proof| proof.is_some_and(|proof| proof.covers(address, size as u32)));
        let whole =
            |proof: AddressProof| (address.displacement - proof.anchor) % alignment as i64 == 0;
        let known = proof
            .and_then(|slot| self.proofs[slot])
            .is_some_and(|proof| whole(proof) && proof.alignment >= alignment);
        if !known {
            self.require_alignment(address, alignment, slow);
            // Under MXCSR.MM the interpreter does a misaligned access and comes back, unless it is a
            // move, so only a move's test says something about the accesses after it.
            const MOVES: [u16; 6] = [0x128, 0x129, 0x12b, 0x16f, 0x17f, 0x1e7];
            if MOVES.contains(&insn.op)
                && let Some(slot) = proof
                && let Some(proof) = &mut self.proofs[slot]
                && whole(*proof)
            {
                proof.alignment = alignment;
            }
        }
        operand
    }

    /// Whether a proof covers the `size` bytes at `address`. Its check then has to stay passed.
    fn relies_on_proof(&mut self, address: GuestAddress, size: u32) -> bool {
        let held = self.proofs.iter().flatten();
        let check = held
            .filter(|proof| proof.covers(address, size))
            .map(|proof| proof.check)
            .next();
        if let Some(check) = check {
            self.address_checks[check].shared = true;
        }
        check.is_some()
    }

    /// Checks `address` and remembers it for the accesses after this one.
    fn prove_address(&mut self, address: GuestAddress, slow: Label) -> LinearAddress {
        let linear = self.linear_address(address);
        // A lowering that went to `slow` before this point (the CR0 and CR4 bits of an SSE
        // instruction, say) comes back from there without the check.
        let passed_by_all = !self.a.is_target(slow);
        let check = self.check_address(linear.register, linear.operand(), slow);
        if !passed_by_all {
            return linear;
        }
        let slot = self
            .proofs
            .iter()
            .position(|proof| proof.is_none_or(|proof| proof.key == address.key))
            .unwrap_or_else(|| {
                self.oldest_proof = (self.oldest_proof + 1) % PROOFS;
                self.oldest_proof
            });
        self.proofs[slot] = Some(AddressProof {
            key: address.key,
            anchor: address
                .displacement
                .wrapping_sub(linear.displacement as i64),
            check,
            alignment: 1,
        });
        linear
    }

    /// Branches away if `register` has bit 63 set. `address`, near it, is the access's. Clobbers
    /// the host flags. Returns the check's index.
    fn check_address(&mut self, register: u8, address: Mem, slow: Label) -> usize {
        let entry = self.a.label();
        self.a.test_rr(register, register, true);
        self.a.jcc(S, entry);
        self.address_checks.push(AddressCheck {
            entry,
            slow,
            address,
            shared: false,
        });
        self.address_checks.len() - 1
    }

    /// `address`, which a proof covers, as an operand. Unlike `linear_address` it can have a
    /// scaled index.
    fn proven_operand(&mut self, address: GuestAddress, keeps_scratch: bool) -> Mem {
        if let AddressKey::Registers {
            base,
            index: Some((index, scale)),
        } = address.key
            && let Ok(displacement) = i32::try_from(address.displacement)
            && displacement
                .checked_add(probe_groups::GROUP_BYTES as i32)
                .is_some()
            && (!keeps_scratch || pinned_host(index).is_some())
        {
            let base = match base {
                Some(base) => self.address_in_register(base),
                None => {
                    self.a.mov_imm(ADDR, 0);
                    ADDR
                }
            };
            let index = self.guest_register(index, SCRATCH_A);
            return mem_idx(base, index, scale, displacement);
        }
        self.linear_address(address).operand()
    }

    /// `operand`, whose faults go to `slow`.
    fn guarded(&mut self, operand: Mem, slow: Label) -> Mem {
        let recovery = self.a.label();
        self.direct_accesses.push(DirectAccess {
            recovery,
            slow,
            address: operand,
        });
        operand.guarded(recovery)
    }

    /// In a direct block, reads the ends of `operand`, `bytes` long, for a lowering that writes
    /// guest state between its accesses: they are in at most two pages, so past this none of them
    /// faults. `first` too if something is written before the operand's first byte is read. Not
    /// even an eviction from the VM's page tables in between is seen: the walk that follows it
    /// finds what it found before. Clobbers the host flags.
    fn settle_operand(&mut self, operand: Mem, bytes: u32, first: bool) {
        if !operand.is_guarded() {
            return;
        }
        if first {
            self.a.cmp_m8_imm(operand, 0);
        }
        if bytes > XMM_SIZE as u32 {
            self.a.cmp_m8_imm(operand.plus(bytes as i32 - 1), 0);
        }
    }

    /// In a direct block, jumps to `slow` if the `bytes` at `operand` cross a page: two host stores
    /// there could leave the first done and the second faulting, which the guest's one store does
    /// not. Inside a page the first says it for all. Clobbers `SCRATCH_C` and the host flags.
    fn require_one_page(&mut self, operand: Mem, bytes: u32, slow: Label) {
        self.a.lea(SCRATCH_C, operand);
        self.a
            .alu_ri(AND, SCRATCH_C, PAGE_OFFSET_MASK as i32, false);
        self.a
            .alu_ri(CMP, SCRATCH_C, (1 << PAGE_SHIFT) - bytes as i32, false);
        self.a.jcc(CONDITION_ABOVE, slow);
    }

    /// The ways of a direct block's accesses to their slow path `slow`, which comes right after
    /// them. Failed checks that later accesses rely on are not among them
    /// (`emit_shared_check_exits`).
    fn emit_direct_ways(&mut self, slow: Label, needs_address: bool) {
        if !self.addrs.direct {
            return;
        }
        let mut accesses = core::mem::take(&mut self.direct_accesses);
        let mut ways = Vec::new();
        accesses.retain(|access| {
            if access.slow == slow {
                ways.push((access.recovery, access.address));
            }
            access.slow != slow
        });
        self.direct_accesses = accesses;
        for check in &self.address_checks {
            if check.slow == slow && !check.shared {
                ways.push((check.entry, check.address));
            }
        }
        let in_place = |address: &Mem| !needs_address || *address == mem(ADDR, 0);
        while let Some(&(_, address)) = ways.iter().find(|(_, address)| !in_place(address)) {
            ways.retain(|&(entry, other)| {
                if other == address {
                    self.a.bind(entry);
                }
                other != address
            });
            self.a.count_from(None, "fault recovery");
            self.a.lea(ADDR, address);
            if !ways.is_empty() {
                self.a.jmp(slow);
            }
        }
        for (entry, _) in ways {
            self.a.bind(entry);
        }
    }

    /// The ways out of the checks of `slow`'s accesses that later ones rely on: the interpreter
    /// runs instruction `insn_index`, and the block ends. The state is the one `slow` is entered
    /// in.
    fn emit_shared_check_exits(
        &mut self,
        slow: Label,
        insn_index: u32,
        rip: u64,
        prepaid_insns: u32,
        flags: Option<PendingFlags>,
        lanes: &LaneState,
    ) {
        for check in 0..self.address_checks.len() {
            let AddressCheck { entry, shared, .. } = self.address_checks[check];
            if self.address_checks[check].slow != slow || !shared {
                continue;
            }
            self.a.bind(entry);
            self.a.count_from(None, "kernel-half exit");
            self.pending_flags = flags;
            self.flush_flags();
            self.write_back_lanes(lanes);
            self.interpret_and_leave(insn_index, rip, prepaid_insns);
        }
    }

    /// The interpreter runs instruction `insn_index`, on an out-of-line path entered with
    /// `prepaid_insns` paid, and the block ends.
    fn interpret_and_leave(&mut self, insn_index: u32, rip: u64, prepaid_insns: u32) {
        // The exit reads `prepaid_icount` at run time, so the prepayment can stay.
        self.prepay_on_slow_path(insn_index, prepaid_insns);
        let insn = &self.insns[insn_index as usize] as *const Insn as u64;
        self.a
            .mov_imm64_relocated(ARGS[1], insn, RelocTarget::Insn(insn_index));
        self.rip_to(ARGS[2], rip);
        self.call(self.addrs.exec);
        let done = self.a.label();
        self.a.test_rr(ACC, ACC, true);
        self.a.jcc(E, done);
        self.fail_exit(insn_index);
        self.a.bind(done);
        self.exit_ok(insn_index + 1);
    }

    /// Jumps to `slow` unless `address` is a multiple of `alignment`, a power of two up to a zmm
    /// register's size. It has to be the guest address: the allocator aligns guest RAM to 16 bytes
    /// or less, so the host address has neither its low bits nor its offset in the page. Clobbers
    /// `SCRATCH_A`, `SCRATCH_C` and the host flags.
    fn require_alignment(&mut self, address: GuestAddress, alignment: i32, slow: Label) {
        let low_bits = alignment - 1;
        let displacement = address.displacement as i32 & low_bits;
        let (base, index) = match address.key {
            // The block's page is aligned to more than any operand.
            AddressKey::Page
            | AddressKey::Registers {
                base: None,
                index: None,
            } => {
                if displacement != 0 {
                    self.a.jmp(slow);
                }
                return;
            }
            AddressKey::Registers { base, index } => (base, index),
        };
        self.live = false;
        let outer = self.a.enter_role(Role::Address);
        let base = base.map(|base| self.guest_register(base, SCRATCH_C));
        let sum = match (base, index) {
            (Some(base), None) if displacement == 0 => base,
            (Some(base), None) => {
                self.a.lea(SCRATCH_C, mem(base, displacement));
                SCRATCH_C
            }
            (base, Some((index, scale))) => {
                let index = self.guest_register(index, SCRATCH_A);
                let base = base.unwrap_or_else(|| {
                    self.a.mov_imm(SCRATCH_C, 0);
                    SCRATCH_C
                });
                self.a
                    .lea(SCRATCH_C, mem_idx(base, index, scale, displacement));
                SCRATCH_C
            }
            (None, None) => unreachable!("decided above"),
        };
        self.a.test_ri(sum, low_bits, false);
        self.a.jcc(NE, slow);
        self.a.leave_role(outer);
    }

    /// An access through a translation held or made here: its slot, and the operand's offset from
    /// the host address in `ADDR`. `None`, with nothing emitted, if the access should probe for
    /// itself.
    fn translated_operand(
        &mut self,
        address: GuestAddress,
        size: u8,
        kind: i32,
        slow: Label,
    ) -> Option<(usize, i32)> {
        let stores = kind == TLB_TAG_WRITE;
        let held = self
            .translations
            .iter()
            .position(|held| held.is_some_and(|held| held.covers(address, size, stores)));
        let entry = self.a.label();
        let (slot, missed) = match held {
            Some(slot) => {
                self.live = false;
                let outer = self.a.enter_role(Role::Probe);
                self.a.ld(ADDR, translation_slot(slot));
                self.a.test_rr(ADDR, ADDR, true);
                self.a.jcc(E, entry);
                self.a.leave_role(outer);
                (slot, None)
            }
            None => {
                let (slot, translation) = self.plan_translation(address, size, stores)?;
                self.make_translation(slot, translation, entry);
                (slot, Some(slot))
            }
        };
        let resume = self.a.label();
        self.a.bind(resume);
        let translation = self.translations[slot].as_mut().expect("held or made");
        translation.expected_uses = translation
            .expected_uses
            .saturating_sub(probe_groups::CERTAIN);
        // Inside the range, so it is small.
        let offset = (address.displacement - translation.low) as i32;
        self.unmerged_accesses.push(UnmergedAccess {
            entry,
            resume,
            address,
            size,
            kind,
            offset,
            slow,
            missed,
            assumed_alignment: 1,
        });
        Some((slot, offset))
    }

    /// The translation the access should make for others to use, and in which slot.
    fn plan_translation(
        &self,
        address: GuestAddress,
        size: u8,
        stores: bool,
    ) -> Option<(usize, Translation)> {
        if self.keeps_translation_slots {
            return None;
        }
        let group = probe_groups::plan(
            self.insns,
            &self.rips,
            &self.plan,
            self.lowering,
            address,
            size,
            stores,
        );
        if !group.is_worthwhile() {
            return None;
        }
        // The one with the least left to do; a worse trade is not made.
        let uses = |slot: usize| self.translations[slot].map_or(0, |held| held.expected_uses);
        let slot = (0..TRANSLATIONS)
            .min_by_key(|&slot| (uses(slot), self.translations[slot].is_some()))?;
        let translation = Translation {
            key: address.key,
            low: group.low,
            high: group.high,
            writable: group.stores,
            alignment: 1,
            // The access that makes it takes one off again.
            expected_uses: group.reuse + probe_groups::CERTAIN,
        };
        (uses(slot) < group.reuse).then_some((slot, translation))
    }

    /// Probes for `translation` and leaves its host address in slot `slot` and in `ADDR`, or
    /// branches to `miss`, which must zero the slot.
    fn make_translation(&mut self, slot: usize, translation: Translation, miss: Label) {
        let outer = self.a.enter_role(Role::Probe);
        let start = self.linear_address(GuestAddress {
            key: translation.key,
            displacement: translation.low,
        });
        let bytes = translation.high - translation.low + 1;
        let entry = self.tlb_entry(
            start,
            bytes as i32,
            if translation.writable {
                TLB_TAG_WRITE
            } else {
                TLB_TAG_READ
            },
            miss,
        );
        self.a.ld(ADDEND, entry.plus(TLB_ADDEND));
        self.a
            .lea(ADDR, mem_idx(start.register, ADDEND, 0, start.displacement));
        self.a.st(translation_slot(slot), ADDR, 8);
        self.a.leave_role(outer);
        self.translations[slot] = Some(translation);
        self.translations_used[slot] = true;
    }

    /// Brings the translations up to date with what the instruction just lowered did: forgets
    /// those whose address it changed, except by a constant, and all if it called out.
    fn sync_translations(&mut self, insn: &Insn) {
        let written = core::mem::take(&mut self.guest_written);
        if self.full_calls != self.full_calls_before_instruction {
            self.translations = Default::default();
            self.proofs = Default::default();
            return;
        }
        let step = probe_groups::constant_step(insn);
        // What the instruction added to an address made from `key`, if that is a constant.
        let moved = |key: AddressKey| {
            let mut moved = Some(0i64);
            for register in 0..u16::BITS as u8 {
                if written >> register & 1 == 0 || !key.reads(register) {
                    continue;
                }
                moved = match step {
                    Some((stepped, step)) if stepped == register => Some(key.shift(register, step)),
                    _ => None,
                };
                if moved.is_none() {
                    break;
                }
            }
            moved
        };
        for held in &mut self.proofs {
            *held = held.and_then(|proof| {
                Some(AddressProof {
                    anchor: proof.anchor.checked_sub(moved(proof.key)?)?,
                    ..proof
                })
            });
        }
        for held in &mut self.translations {
            let Some(translation) = held else {
                continue;
            };
            let shifted = moved(translation.key).and_then(|moved| {
                Some((
                    translation.low.checked_sub(moved)?,
                    translation.high.checked_sub(moved)?,
                ))
            });
            match shifted {
                Some((low, high)) => (translation.low, translation.high) = (low, high),
                None => *held = None,
            }
        }
    }

    /// After a call on an out-of-line path that comes back into the block: the translations are
    /// gone (`Translation`). Leaves registers and host flags alone.
    fn zero_translations(&mut self) {
        for slot in 0..TRANSLATIONS {
            if self.translations_used[slot] {
                self.a.st_imm32_sign_extended(translation_slot(slot), 0);
            }
        }
    }

    /// Lowers a run of pushes, pops and register instructions among them (`stack_run`) with one
    /// TLB probe for all its slots, or none when a translation covers them: function prologues
    /// and epilogues, mostly. Past the probe nothing can fault or leave the block, so rsp is
    /// written once at the end, or before an instruction that may read it.
    ///
    /// A miss (another page, a run that crosses pages, MMIO, a fault, a page holding code) runs
    /// the instructions as they lower alone, out of line (`stack_fallback`): a fault in the
    /// middle is reported at its instruction with the earlier ones done, and a push into code
    /// leaves the block after it.
    fn stack_run(&mut self, index: usize, run: StackRun, rips: Vec<u64>) {
        /// The register instructions of a run and `flush_flags` use every other scratch register.
        const HOST: u8 = ADDR;
        // A direct run may begin again after some of its pops, which the record must not notice.
        if self.addrs.direct
            && let Some(pending) = self.pending_flags
            && self.insns[index..index + run.instructions].iter().any(
                |insn| matches!(stack_step(insn), Some(StackStep::Pop(to)) if pending.reads(to)),
            )
        {
            self.flush_flags();
        }
        let mut fallback = StackFallback {
            entry: self.a.label(),
            resume: self.a.label(),
            index,
            rips,
            pending_flags: self.pending_flags,
            stored_flags: self.stored_flags,
            prepaid_insns: self.prepaid_insns,
            vector_cache: self.vector_cache,
            pending_at_resume: None,
            missed: None,
        };
        let slows = self.slows.len();
        let leaves = stack_step(&self.insns[index]) == Some(StackStep::Leave);
        let address = GuestAddress {
            key: AddressKey::Registers {
                base: Some(if leaves { GUEST_RBP } else { GUEST_RSP }),
                index: None,
            },
            displacement: run.low,
        };
        let span = run.span as u8;
        self.lowering = index;
        if self.addrs.direct {
            self.direct_stack_run(index, run, address, fallback);
            return;
        }
        let outer = self.a.enter_role(Role::Probe);
        // Where `HOST` points, from the register the run starts from.
        let mut host_low = run.low;
        let held = self
            .translations
            .iter()
            .enumerate()
            .find_map(|(slot, held)| {
                held.filter(|held| held.covers(address, span, run.stores))
                    .map(|held| (slot, held))
            });
        if let Some((slot, held)) = held {
            host_low = held.low;
            self.a.ld(HOST, translation_slot(slot));
            self.a.test_rr(HOST, HOST, true);
            self.a.jcc(E, fallback.entry);
        } else if let Some((slot, translation)) = self.plan_translation(address, span, run.stores) {
            host_low = translation.low;
            fallback.missed = Some(slot);
            self.make_translation(slot, translation, fallback.entry);
        } else {
            let start = self.linear_address(address);
            let kind = if run.stores {
                TLB_TAG_WRITE
            } else {
                TLB_TAG_READ
            };
            let entry = self.tlb_entry(start, run.span as i32, kind, fallback.entry);
            self.a.ld(ADDEND, entry.plus(TLB_ADDEND));
            self.a
                .lea(HOST, mem_idx(start.register, ADDEND, 0, start.displacement));
        }
        self.a.leave_role(outer);
        let written = core::mem::take(&mut self.a.written);
        let slot = |offset: i64| mem(HOST, (offset - host_low) as i32);
        // What the steps so far moved rsp by, and how much of it rsp has seen.
        let (mut offset, mut applied) = (0i64, 0i64);
        for step in 0..run.instructions {
            let at = index + step;
            let insn = self.insns[at];
            if step > 0 {
                self.a.count_from(Some(at), "");
            }
            self.lowering = at;
            self.full_calls_before_instruction = self.full_calls;
            match stack_step(&insn).expect("a run holds only its own steps") {
                StackStep::PushRegister(register) => {
                    offset -= stack_run::SLOT;
                    let value = pinned_host(register).unwrap_or_else(|| {
                        self.ld_gpr(VALUE, register);
                        VALUE
                    });
                    self.a.st(slot(offset), value, 8);
                    self.guest_written = 1 << GUEST_RSP;
                    self.inlined += 1;
                }
                StackStep::PushImmediate(value) => {
                    offset -= stack_run::SLOT;
                    match i32::try_from(value) {
                        Ok(value) => self.a.st_imm32_sign_extended(slot(offset), value),
                        Err(_) => {
                            self.a.mov_imm(VALUE, value as u64);
                            self.a.st(slot(offset), VALUE, 8);
                        }
                    }
                    self.guest_written = 1 << GUEST_RSP;
                    self.inlined += 1;
                }
                StackStep::Pop(register) => {
                    match self.gpr_target(register) {
                        Some(target) => self.a.write_pinned(|a| a.ld(target, slot(offset))),
                        None => {
                            self.a.ld(VALUE, slot(offset));
                            self.st_gpr(register, VALUE);
                        }
                    }
                    offset += stack_run::SLOT;
                    self.guest_written |= 1 << GUEST_RSP;
                    self.inlined += 1;
                }
                StackStep::Leave => {
                    // rsp comes from rbp, which the load is about to replace.
                    let frame = self.guest_register(GUEST_RBP, ACC);
                    self.a.lea(ACC, mem(frame, PUSH_POP_SIZE));
                    self.st_gpr(GUEST_RSP, ACC);
                    self.a.ld(VALUE, slot(0));
                    self.st_gpr(GUEST_RBP, VALUE);
                    (offset, applied) = (stack_run::SLOT, stack_run::SLOT);
                    self.inlined += 1;
                }
                StackStep::Compute(_) => {
                    if stack_run::mentions(&insn, GUEST_RSP) && offset != applied {
                        self.move_rsp((offset - applied) as i32);
                        applied = offset;
                        // The steps that moved it told the translations.
                        self.guest_written = 0;
                    }
                    if !keeps_pending_flags(&insn) {
                        self.flush_flags();
                    }
                    let inline = self.try_inline(at, fallback.rips[step], fallback.rips[step + 1]);
                    debug_assert!(inline, "register instructions of a run always lower");
                }
            }
            self.sync_translations(&insn);
        }
        if offset != applied {
            self.move_rsp((offset - applied) as i32);
            self.guest_written = 0;
        }
        debug_assert_eq!(self.slows.len(), slows, "a run has no slow path");
        if cfg!(test) {
            assert_eq!(self.a.written >> HOST & 1, 0);
        }
        self.a.written |= written;
        self.a.bind(fallback.resume);
        // The last access alone, out of line, probes and clobbers them.
        self.live = false;
        fallback.pending_at_resume = self.pending_flags;
        self.stack_fallbacks.push(fallback);
    }

    /// The out-of-line half of `stack_run`: its instructions one by one, from the state the
    /// generator had at the probe, then back to where the fast path ends. Both ways the same
    /// instructions update the deferred flag record, so they agree there; one that only the
    /// fast path wrote to `Cpu` is written here too.
    fn stack_fallback(&mut self, fallback: StackFallback) {
        let (inlined, skipped, prepaid) =
            (self.inlined, self.flag_records_skipped, self.prepaid_insns);
        self.emit_displaced_probes(fallback.entry);
        self.emit_shared_check_exits(
            fallback.entry,
            fallback.index as u32,
            fallback.rips[0],
            fallback.prepaid_insns,
            fallback.pending_flags,
            &fallback.vector_cache.lanes,
        );
        self.emit_direct_ways(fallback.entry, false);
        self.a.bind(fallback.entry);
        self.a.count_from(None, "stack run fallback");
        if let Some(slot) = fallback.missed {
            self.a.st_imm32_sign_extended(translation_slot(slot), 0);
        }
        self.pending_flags = fallback.pending_flags;
        self.stored_flags = fallback.stored_flags;
        self.live = false;
        self.prepaid_insns = fallback.prepaid_insns;
        self.vector_cache = fallback.vector_cache;
        self.translations = Default::default();
        self.proofs = Default::default();
        self.keeps_translation_slots = true;
        for (step, range) in fallback.rips.windows(2).enumerate() {
            let index = fallback.index + step;
            self.lowering = index;
            if !keeps_pending_flags(&self.insns[index]) {
                self.flush_flags();
            }
            let first_slow = self.slows.len();
            let inline = self.try_inline(index, range[0], range[1]);
            debug_assert!(inline, "a run's instructions always lower alone");
            self.after_instruction(first_slow);
        }
        self.keeps_translation_slots = false;
        self.guest_written = 0;
        if fallback.pending_at_resume.is_none() {
            self.flush_flags();
        }
        #[cfg(test)]
        assert!(self.pending_flags.is_none() || self.pending_flags == fallback.pending_at_resume);
        self.pending_flags = None;
        // The next path writes its own lanes back; a call in it would store these again.
        self.vector_cache = VectorCache::default();
        self.a.jmp(fallback.resume);
        self.prepaid_insns = prepaid;
        self.inlined = inlined;
        self.flag_records_skipped = skipped;
    }

    /// `stack_run` in a direct block, at `address` from the register it starts from. The slots are
    /// accessed at guest rsp, which any of them may fault at, back to the start of the run
    /// (`stack_fallback`): what was done of it by then must bear doing again
    /// (`accepts_stack_run`).
    fn direct_stack_run(
        &mut self,
        index: usize,
        run: StackRun,
        address: GuestAddress,
        mut fallback: StackFallback,
    ) {
        let outer = self.a.enter_role(Role::Probe);
        let (span, slow) = (run.span as u32, fallback.entry);
        let low = if self.relies_on_proof(address, span) {
            self.linear_address(address)
        } else {
            self.prove_address(address, slow)
        };
        self.live = false;
        let recovery = self.guarded(low.operand(), slow);
        self.a.leave_role(outer);
        let slot = |offset: i64| {
            recovery.with_address(
                pinned_host(GUEST_RSP).expect("rsp is pinned"),
                offset as i32,
            )
        };
        let slows = self.slows.len();
        // What the steps so far moved rsp by, and how much of it rsp has seen.
        let (mut offset, mut applied) = (0i64, 0i64);
        for step in 0..run.instructions {
            let at = index + step;
            let insn = self.insns[at];
            if step > 0 {
                self.a.count_from(Some(at), "");
            }
            self.lowering = at;
            self.full_calls_before_instruction = self.full_calls;
            match stack_step(&insn).expect("a run holds only its own steps") {
                StackStep::PushRegister(register) => {
                    offset -= stack_run::SLOT;
                    let value = self.guest_register(register, VALUE);
                    self.a.st(slot(offset - applied), value, 8);
                    self.guest_written = 1 << GUEST_RSP;
                    self.inlined += 1;
                }
                StackStep::PushImmediate(value) => {
                    offset -= stack_run::SLOT;
                    match i32::try_from(value) {
                        Ok(value) => self.a.st_imm32_sign_extended(slot(offset - applied), value),
                        Err(_) => {
                            self.a.mov_imm(VALUE, value as u64);
                            self.a.st(slot(offset - applied), VALUE, 8);
                        }
                    }
                    self.guest_written = 1 << GUEST_RSP;
                    self.inlined += 1;
                }
                StackStep::Pop(register) => {
                    let from = slot(offset - applied);
                    match self.gpr_target(register) {
                        Some(target) => self.a.write_pinned(|a| a.ld(target, from)),
                        None => {
                            self.a.ld(VALUE, from);
                            self.st_gpr(register, VALUE);
                        }
                    }
                    offset += stack_run::SLOT;
                    self.guest_written |= 1 << GUEST_RSP;
                    self.inlined += 1;
                }
                StackStep::Leave => {
                    let frame = self.guest_register(GUEST_RBP, ACC);
                    self.a.ld(VALUE, recovery.with_address(frame, 0));
                    self.a.lea(ACC, mem(frame, PUSH_POP_SIZE));
                    self.st_gpr(GUEST_RSP, ACC);
                    self.st_gpr(GUEST_RBP, VALUE);
                    (offset, applied) = (stack_run::SLOT, stack_run::SLOT);
                    self.inlined += 1;
                }
                StackStep::Compute(_) => {
                    if stack_run::mentions(&insn, GUEST_RSP) && offset != applied {
                        self.move_rsp((offset - applied) as i32);
                        applied = offset;
                        // The steps that moved it told the proofs.
                        self.guest_written = 0;
                    }
                    if !keeps_pending_flags(&insn) {
                        self.flush_flags();
                    }
                    let inline = self.try_inline(at, fallback.rips[step], fallback.rips[step + 1]);
                    debug_assert!(inline, "register instructions of a run always lower");
                }
            }
            self.sync_translations(&insn);
        }
        if offset != applied {
            self.move_rsp((offset - applied) as i32);
            self.guest_written = 0;
        }
        debug_assert_eq!(self.slows.len(), slows, "a run has no slow path");
        self.a.bind(fallback.resume);
        self.live = false;
        fallback.pending_at_resume = self.pending_flags;
        self.stack_fallbacks.push(fallback);
    }

    /// Whether `stack_run` may lower `run`. In a direct block any of its accesses may fault after
    /// the others were done, and then the run begins again: that must not do anything else than the
    /// first time, so no step may use what an earlier one changed.
    fn accepts_stack_run(&self, index: usize, run: &StackRun) -> bool {
        !self.addrs.direct
            || self.insns[index..index + run.instructions]
                .iter()
                .all(|insn| match stack_step(insn) {
                    Some(StackStep::PushRegister(_) | StackStep::PushImmediate(_)) => true,
                    // Loaded once more. A push of the register could come before it.
                    Some(StackStep::Pop(_)) => !run.stores,
                    // This would move rsp in the middle.
                    Some(StackStep::Compute(None)) => !stack_run::mentions(insn, GUEST_RSP),
                    Some(StackStep::Compute(Some(_)) | StackStep::Leave) | None => {
                        run.instructions == 1
                    }
                })
    }

    fn emit_unmerged_accesses(&mut self) {
        let mut unmerged_accesses = core::mem::take(&mut self.unmerged_accesses);
        for access in unmerged_accesses.drain(..) {
            self.emit_displaced_probes(access.entry);
            self.a.bind(access.entry);
            self.a.count_from(None, "unmerged access");
            if let Some(slot) = access.missed {
                self.a.st_imm32_sign_extended(translation_slot(slot), 0);
            }
            let address = self.linear_address(access.address);
            let host = self.tlb_probe(address, access.size, access.kind, access.slow);
            self.a.lea(ADDR, host.plus(-access.offset));
            if access.assumed_alignment > 1 {
                self.require_alignment(access.address, access.assumed_alignment, access.slow);
            }
            self.a.jmp(access.resume);
        }
        self.unmerged_accesses = unmerged_accesses;
    }

    /// Inline mirror of the fast path in `Cpu::mem_read`/`mem_write`: on a hit in the slot's data
    /// entry, or out of line in its displaced one, falls through and returns the operand in host
    /// memory, which goes by `address.register` and `ADDEND`. Jumps to `slow` on a miss, with
    /// the guest address in `ADDR`. Clobbers host flags and `SCRATCH_C`. `kind` is
    /// `TLB_TAG_READ` or `TLB_TAG_WRITE`.
    fn tlb_probe(&mut self, address: LinearAddress, size: u8, kind: i32, slow: Label) -> Mem {
        let outer = self.a.enter_role(Role::Probe);
        let entry = self.tlb_entry(address, size as i32, kind, slow);
        self.a.ld(ADDEND, entry.plus(TLB_ADDEND));
        self.a.leave_role(outer);
        mem_idx(address.register, ADDEND, 0, address.displacement)
    }

    /// `tlb_probe` of the address in `ADDR` that makes it the host pointer, and returns the operand. For lowerings that
    /// need `SCRATCH_A` or every register they can get, and have an `exec_fallback` for `slow`:
    /// the guest address is gone afterwards, and with it the operand's offset in its page and its
    /// alignment, which the host pointer does not have (`require_alignment`).
    fn host_probe(&mut self, size: u8, kind: i32, slow: Label) -> Mem {
        if self.addrs.direct {
            return self.direct_operand(OperandAddress::Computed, size, slow, true);
        }
        let outer = self.a.enter_role(Role::Probe);
        let entry = self.tlb_entry(LinearAddress::COMPUTED, size as i32, kind, slow);
        self.a.alu_rm(ADD, ADDR, entry.plus(TLB_ADDEND));
        self.a.leave_role(outer);
        mem(ADDR, 0)
    }

    /// The TLB entry, data or displaced, that maps the `size` bytes at `address` for `kind`.
    /// For soft blocks only: a direct one finds host addresses in it that the VM does not have.
    fn tlb_entry(&mut self, address: LinearAddress, size: i32, kind: i32, slow: Label) -> Mem {
        let displaced = self.a.label();
        let entry = self.tlb_probe_tagged(address, size, kind, displaced, 0);
        let hit = self.a.label();
        self.a.bind(hit);
        self.displaced_probes.push(DisplacedProbe {
            entry: displaced,
            hit,
            miss: slow,
            address,
            size,
            stores: kind == TLB_TAG_WRITE,
        });
        entry
    }

    /// `tlb_probe` for a store whose tag is the page plus `tag_bits` (`TLB_TAG_SHADOW_STACK`),
    /// in the data entry only. Returns that entry, whose address goes by `SCRATCH_A`.
    fn tlb_probe_tagged(
        &mut self,
        address: LinearAddress,
        size: i32,
        kind: i32,
        slow: Label,
        tag_bits: u64,
    ) -> Mem {
        self.live = false;
        // The slot's bits are all in the low half: the 32-bit forms are shorter.
        const { assert!(TLB_SLOT_BYTES_MASK as u64 <= (u32::MAX >> TLB_SLOT_SHIFT) as u64) };
        if address.displacement == 0 && self.addrs.vector_features.bmi {
            // What it rotates into the top is above the slot's bits.
            self.a.bmi_rr(BMI_RORX, SCRATCH_A, 0, address.register);
            self.a.code.push(TLB_SLOT_SHIFT);
        } else {
            if address.displacement == 0 {
                self.a.mov_rr(SCRATCH_A, address.register, false);
            } else {
                self.a.lea(SCRATCH_A, address.operand());
            }
            self.a.shift_ri(SHR, SCRATCH_A, TLB_SLOT_SHIFT, false);
        }
        self.a.alu_ri(AND, SCRATCH_A, TLB_SLOT_BYTES_MASK, false);
        let entry = mem_idx(TLB_BASE, SCRATCH_A, 0, 0);
        // Compare the page of the access's last byte against the tag. The entry was picked by the
        // first byte's page, so an access that crosses a page can never match (the next page
        // maps to a different slot) and takes the slow path, which splits it. This replaces the
        // interpreter's separate `(la & 0xfff) + size <= 4096` check. An empty tag differs from
        // every address of its slot above the page offset (`TlbEntry::empty`).
        let last_byte = address.operand().plus(size - 1);
        self.a.lea(SCRATCH_C, last_byte);
        if kind == TLB_TAG_READ && tag_bits == 0 {
            // Any rights bits let a read through: equal above the page offset is a hit.
            self.a.alu_rm(XOR, SCRATCH_C, entry.plus(TLB_TAG));
            self.a.shift_ri(SHR, SCRATCH_C, PAGE_SHIFT, true);
        } else {
            debug_assert_eq!(
                kind, TLB_TAG_WRITE,
                "a tagged probe is a shadow-stack store's"
            );
            self.a.alu_ri(AND, SCRATCH_C, PAGE_MASK, true);
            if tag_bits != 0 {
                self.a.alu_ri(OR, SCRATCH_C, tag_bits as i32, true);
            }
            self.a.cmp_mr(entry.plus(TLB_TAG), SCRATCH_C);
        }
        self.a.jcc(NE, slow);
        entry
    }

    /// The ways to the displaced entries of the probes that miss to `slow`, which comes right
    /// after them. The probe left the slot in `SCRATCH_A` and a store's tag in `SCRATCH_C`.
    fn emit_displaced_probes(&mut self, slow: Label) {
        let mut probes = core::mem::take(&mut self.displaced_probes);
        let mut left = probes.iter().filter(|probe| probe.miss == slow).count();
        probes.retain(|probe| {
            if probe.miss != slow {
                return true;
            }
            left -= 1;
            self.a.bind(probe.entry);
            self.a.count_from(None, "displaced probe");
            if !probe.stores {
                let last_byte = probe.address.operand().plus(probe.size - 1);
                self.a.lea(SCRATCH_C, last_byte);
            }
            self.a
                .call_abs(self.addrs.displaced_probe[probe.stores as usize]);
            self.a.jcc(E, probe.hit);
            if probe.address != LinearAddress::COMPUTED {
                self.a.lea(ADDR, probe.address.operand());
            }
            if left > 0 {
                self.a.jmp(slow);
            }
            false
        });
        self.displaced_probes = probes;
    }

    /// Load `size` bytes at `address` into `dst`. A TLB miss runs the helper out of line, which
    /// clobbers every scratch register, and resumes after the load.
    fn mem_load(
        &mut self,
        address: OperandAddress,
        dst: u8,
        size: u8,
        signed: bool,
        insn_index: u32,
        rip: u64,
    ) {
        let extension = if signed {
            Extension::Sign
        } else {
            Extension::Zero
        };
        self.load_access(address, dst, size, extension, insn_index, rip, false);
    }

    /// Loads `source_size` bytes at `address`, extended to `size`, into guest register `reg`, which
    /// keeps its value if the load faults.
    #[allow(clippy::too_many_arguments)]
    fn load_to_gpr(
        &mut self,
        address: OperandAddress,
        reg: u8,
        size: u8,
        source_size: u8,
        signed: bool,
        insn_index: u32,
        rip: u64,
    ) {
        if size == source_size
            && size < 4
            && let Some(target) = self.gpr_target(reg)
        {
            let keep = Extension::Keep;
            self.load_access(address, target, size, keep, insn_index, rip, false);
            return;
        }
        let target = if size >= 4 {
            self.gpr_target(reg)
        } else {
            None
        };
        let result = target.unwrap_or(VALUE);
        self.mem_load(address, result, source_size, signed, insn_index, rip);
        if signed && size == 4 {
            self.a.write_pinned(|a| a.mov_rr(result, result, false));
        }
        if target.is_none() {
            self.write_reg(reg, false, size, result);
        }
    }

    /// `mem_load` of the quadword at guest rsp or rbp for an implicit stack access: only the slow
    /// path differs (#SS, not #GP).
    fn stack_load(&mut self, address: OperandAddress, dst: u8, insn_index: u32, rip: u64) {
        self.load_access(
            address,
            dst,
            PUSH_POP_SIZE as u8,
            Extension::Zero,
            insn_index,
            rip,
            true,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn load_access(
        &mut self,
        address: OperandAddress,
        dst: u8,
        size: u8,
        extension: Extension,
        insn_index: u32,
        rip: u64,
        stack: bool,
    ) {
        if cfg!(test) {
            let named = PINNED.iter().any(|&(guest, host)| {
                host == dst
                    && self
                        .pending_flags
                        .is_some_and(|pending| pending.reads(guest))
            });
            assert!(
                !named,
                "a load over a register the deferred flag record names"
            );
        }
        let kind = SlowKind::Ld {
            dst,
            size,
            extension,
            stack,
        };
        let (slow, resume) = self.slow_path(kind, insn_index, rip);
        let host = self.probe_operand(address, size, TLB_TAG_READ, slow);
        // `dst` may be a pinned register (`load_to_gpr`).
        self.a.write_pinned(|a| extension.load(a, dst, host, size));
        self.a.bind(resume);
    }

    /// Registers a slow path and returns its entry and where it comes back to (bind that where
    /// the inline code ends). Call it before the first branch to the entry and before the
    /// instruction writes a register: the write may store the deferred flag record, on the inline
    /// path only (`before_write`), and this is where the slow path learns that it must
    /// store it too.
    fn slow_path(&mut self, kind: SlowKind, insn_index: u32, rip: u64) -> (Label, Label) {
        let slow = self.a.label();
        let resume = self.a.label();
        self.slows.push(Slow {
            flags: self.pending_flags,
            lanes: self.vector_cache.lanes,
            resume_lanes: self.vector_cache.lanes,
            slow,
            resume,
            kind,
            insn_index,
            rip,
            prepaid_insns: self.prepaid_insns,
        });
        (slow, resume)
    }

    /// The low `size` bytes of guest register `reg` (bits 15:8 with `high`) for a store: its host
    /// register if it has one, or `VALUE` after a load.
    fn value_of(&mut self, reg: u8, high: bool, size: u8) -> StoredValue {
        match pinned_host(reg) {
            Some(host) if !high => StoredValue::Register(host),
            _ => {
                self.read_reg(VALUE, reg, high, size);
                StoredValue::Register(VALUE)
            }
        }
    }

    /// `value` for a store of `size` bytes: `VALUE` holds it if the store has no immediate for it.
    fn value_of_immediate(&mut self, value: u64, size: u8) -> StoredValue {
        match Asm::immediate_for(value, size) {
            Some(value) => StoredValue::Immediate(value),
            None => {
                self.a.mov_imm(VALUE, value);
                StoredValue::Register(VALUE)
            }
        }
    }

    /// Store the low `size` bytes of `value` at `address`, the last thing the instruction does.
    /// The write tag is invalidated for pages holding translated code, so stores to code always
    /// miss and reach `Cpu::code_written`; only that path looks at `block_exit_requested`.
    fn mem_store(
        &mut self,
        address: OperandAddress,
        value: StoredValue,
        size: u8,
        insn_index: u32,
        next: u64,
        rip: u64,
    ) {
        self.store_access(address, value, size, insn_index, next, rip, false);
    }

    /// Pushes the quadword `value`, the last thing the instruction does. rsp moves only once
    /// the store succeeded.
    fn push_value(&mut self, value: StoredValue, insn_index: u32, next: u64, rip: u64) {
        let slot = Self::register_address(GUEST_RSP, -PUSH_POP_SIZE);
        self.store_access(
            slot,
            value,
            PUSH_POP_SIZE as u8,
            insn_index,
            next,
            rip,
            true,
        );
    }

    /// Stores the return address in `VALUE` for a call, which moves rsp itself.
    fn store_return_address(&mut self, insn_index: u32, rip: u64) {
        let slow = self.exec_and_leave(insn_index, rip);
        let slot = Self::register_address(GUEST_RSP, -PUSH_POP_SIZE);
        let host = self.probe_operand(slot, PUSH_POP_SIZE as u8, TLB_TAG_WRITE, slow);
        self.a.st(host, VALUE, PUSH_POP_SIZE as u8);
    }

    #[allow(clippy::too_many_arguments)]
    fn store_access(
        &mut self,
        address: OperandAddress,
        value: StoredValue,
        size: u8,
        insn_index: u32,
        next_rip: u64,
        rip: u64,
        push: bool,
    ) {
        let rsp_step = if push { -PUSH_POP_SIZE } else { 0 };
        let kind = SlowKind::St {
            value,
            size,
            stack: push,
            rsp_step,
            next_rip,
        };
        let (slow, resume) = self.slow_path(kind, insn_index, rip);
        let host = self.probe_operand(address, size, TLB_TAG_WRITE, slow);
        match value {
            StoredValue::Register(value) => self.a.st(host, value, size),
            StoredValue::Immediate(value) => self.a.st_imm_sized(host, value, size),
        }
        if push {
            self.move_rsp(rsp_step);
        }
        self.a.bind(resume);
    }

    /// CET: in a block for code with a shadow stack (`shadow_stack`; otherwise nothing), pushes
    /// the return address in `VALUE` on it too. The shadow-stack TLB tag and the
    /// whole-instruction fallback are explained at `shadow_stack_push` in `emit.rs`. Emit after
    /// the ordinary push's store and before rsp is written.
    fn shadow_stack_push(&mut self, insn_index: u32, rip: u64) {
        if !self.shadow_stack {
            return;
        }
        let outer = self.a.enter_role(Role::ShadowStack);
        let fallback = self.exec_and_leave(insn_index, rip);
        self.shadow_stack_entry(fallback);
        self.a.st(mem(CPU, SSP), ADDR, 8);
        self.a.leave_role(outer);
        self.live = false;
    }

    /// Stores the return address in `VALUE` in the shadow-stack entry below SSP, and leaves SSP
    /// alone. The entry's address goes to `ADDR`.
    fn shadow_stack_entry(&mut self, fallback: Label) {
        self.a.ld(ADDR, mem(CPU, SSP));
        self.a.lea(ADDR, mem(ADDR, -SHADOW_STACK_ENTRY));
        let entry = self.tlb_probe_tagged(
            LinearAddress::COMPUTED,
            SHADOW_STACK_ENTRY,
            TLB_TAG_WRITE,
            fallback,
            TLB_TAG_SHADOW_STACK,
        );
        self.a.ld(ADDEND, entry.plus(TLB_ADDEND));
        self.a.st(mem_idx(ADDR, ADDEND, 0, 0), VALUE, 8);
    }

    /// Both pushes of a near call that read its target from memory, whose operand the return
    /// address may go over (`call [rsp - 8]`; see `push_past_operand` in `emit.rs`). The
    /// interpreter starts the call again when a probe misses, so both come before either store.
    /// Leaves rsp alone, keeps `OPERAND` and puts the return address in `VALUE`.
    fn push_past_operand(&mut self, return_rip: u64, insn_index: u32, rip: u64) {
        /// The host address of the ordinary slot, which no probe touches.
        const SLOT: u8 = ACC;
        let fallback = self.exec_and_leave(insn_index, rip);
        let slot = Self::register_address(GUEST_RSP, -PUSH_POP_SIZE);
        let host = self.probe_operand(slot, PUSH_POP_SIZE as u8, TLB_TAG_WRITE, fallback);
        if self.shadow_stack {
            let outer = self.a.enter_role(Role::ShadowStack);
            self.a.lea(SLOT, host);
            self.rip_to(VALUE, return_rip);
            self.shadow_stack_entry(fallback);
            self.a.st(mem(SLOT, 0), VALUE, PUSH_POP_SIZE as u8);
            self.a.st(mem(CPU, SSP), ADDR, 8);
            self.a.leave_role(outer);
        } else {
            self.rip_to(VALUE, return_rip);
            self.a.st(host, VALUE, PUSH_POP_SIZE as u8);
        }
        self.live = false;
    }

    /// The shadow-stack half of a near `ret` whose target is in `OPERAND`: pops the shadow
    /// stack's copy and compares, leaving a mismatch (#CP) to the interpreter like a TLB miss.
    /// Keeps `OPERAND`.
    fn shadow_stack_pop(&mut self, insn_index: u32, rip: u64) {
        if !self.shadow_stack {
            return;
        }
        let outer = self.a.enter_role(Role::ShadowStack);
        let fallback = self.exec_and_leave(insn_index, rip);
        self.a.ld(ADDR, mem(CPU, SSP));
        let entry = self.tlb_probe_tagged(
            LinearAddress::COMPUTED,
            8,
            TLB_TAG_WRITE,
            fallback,
            TLB_TAG_SHADOW_STACK,
        );
        self.a.ld(ADDEND, entry.plus(TLB_ADDEND));
        self.a.ld(SCRATCH_C, mem_idx(ADDR, ADDEND, 0, 0));
        self.a.alu_rr(CMP, SCRATCH_C, OPERAND, true);
        self.a.jcc(NE, fallback);
        self.a.lea(ADDR, mem(ADDR, SHADOW_STACK_ENTRY));
        self.a.st(mem(CPU, SSP), ADDR, 8);
        self.a.leave_role(outer);
        self.live = false;
    }

    /// Registers a `SlowKind::ExecAndLeave` fallback and returns its entry.
    fn exec_and_leave(&mut self, insn_index: u32, rip: u64) -> Label {
        let kind = SlowKind::ExecAndLeave {
            prepaid_insns: self.prepaid_insns,
        };
        self.slow_path(kind, insn_index, rip).0
    }

    /// After a helper that may have set `block_exit_requested`: if it did, leave the block.
    fn smc_check(&mut self, insn_index: u32, next: u64) {
        let outer = self.a.enter_role(Role::CodeCheck);
        let exit = self.a.label();
        self.a.cmp_m8_imm(mem(CPU, BLOCK_EXIT_REQUESTED), 0);
        self.a.jcc(NE, exit);
        self.smc.push((
            exit,
            insn_index,
            next,
            self.pending_flags,
            self.vector_cache.lanes,
        ));
        self.live = false;
        self.a.leave_role(outer);
    }

    /// Emit everything deferred out of line, then resolve labels. Must be the last thing emitted
    /// for a block.
    ///
    /// Slow paths call `helper_load_via_out`/`helper_store_x64`, which clobber every working
    /// register: only a load's `dst` is there when the inline code goes on.
    fn emit_slows(&mut self) {
        #[cfg(test)]
        self.check_lane_writes();
        // Each path below has the lanes of the place it branched off at.
        self.vector_cache = VectorCache::default();
        // Only `lea` and moves: the join may expect the host flags as the branch left them.
        let mut internal_branches = core::mem::take(&mut self.internal_branches);
        for branch in internal_branches.drain(..) {
            self.a.bind(branch.label);
            self.a.count_from(None, "internal branch");
            let (join, join_prepaid, keeps_record, join_lanes) =
                self.joins[branch.target].expect("a join after its branch");
            let lanes = branch.state.vector_cache.lanes.left_behind(&join_lanes);
            self.write_back_lanes(&lanes);
            if !keeps_record {
                self.pending_flags = branch.state.pending_flags;
                self.flush_flags();
            }
            self.pending_flags = None;
            let skipped = (branch.target - branch.index - 1) as i32;
            let adjustment = join_prepaid as i32 - branch.prepaid_insns as i32 - skipped;
            if adjustment != 0 {
                self.a.ld(SCRATCH_A, mem(RSP, ICOUNT_SLOT));
                self.a.lea(SCRATCH_A, mem(SCRATCH_A, adjustment));
                self.a.st(mem(RSP, ICOUNT_SLOT), SCRATCH_A, 8);
            }
            if join_prepaid != branch.prepaid_insns {
                self.a.st_imm(mem(CPU, PREPAID_ICOUNT), join_prepaid as i32);
            }
            if self.addrs.chain == 0 && skipped > 0 {
                self.a.ld(SCRATCH_A, mem(CPU, REGION_SKIPPED));
                self.a.lea(SCRATCH_A, mem(SCRATCH_A, skipped));
                self.a.st(mem(CPU, REGION_SKIPPED), SCRATCH_A, 8);
            }
            self.a.jmp(join);
        }
        self.internal_branches = internal_branches;
        let mut side_exits = core::mem::take(&mut self.side_exits);
        let prepaid_at_end = self.prepaid_insns;
        for exit in side_exits.drain(..) {
            self.a.bind(exit.label);
            self.a.count_from(None, "side exit");
            self.pending_flags = exit.flags;
            // Pay as the branch would have: helpers after it may have prepaid more.
            self.prepaid_insns = exit.prepaid;
            self.count_exit(ExitSource::Branch, exit.next, exit.target);
            if let Some((start, expected)) = self.later_rounds
                && let Some(state) = exit.loop_state
                && expected.fits(&state)
                && (expected.pending_flags.is_none() || expected.pending_flags == exit.flags)
            {
                if expected.pending_flags.is_none() {
                    self.flush_flags();
                }
                self.next_round(&exit, start, &expected.vector_cache.lanes);
                continue;
            }
            self.write_back_lanes(&exit.lanes);
            self.chain_to(exit.target, exit.retired);
        }
        self.side_exits = side_exits;
        self.prepaid_insns = prepaid_at_end;
        let mut smc = core::mem::take(&mut self.smc);
        for (label, insn_index, next, flags, lanes) in smc.drain(..) {
            self.a.bind(label);
            self.a.count_from(None, "code-check exit");
            self.pending_flags = flags;
            self.write_back_lanes(&lanes);
            self.set_rip(next);
            self.exit_ok(insn_index + 1);
        }
        self.smc = smc;
        // The block's own exits stored whatever was pending at its end.
        self.pending_flags = None;
        if let Some((miss, lanes, flags)) = self.loop_miss.take() {
            // The chain stub finds the deadline passed too and leaves.
            self.a.bind(miss);
            self.a.count_from(None, "loop entry miss");
            self.pending_flags = flags;
            self.flush_flags();
            self.write_back_lanes(&lanes);
            self.rip_to(OPERAND, self.entry_rip);
            self.a.jmp_abs(self.addrs.chain);
        }
        for (entry, resume) in core::mem::take(&mut self.float_gates) {
            self.a.bind(entry);
            self.a.call_abs(self.addrs.arm_float);
            self.a.jmp(resume);
        }
        for (entry, resume) in core::mem::take(&mut self.flag_reloads) {
            self.a.bind(entry);
            self.a.load_flags_byte(mem(CPU, EFLAGS));
            self.a.jmp(resume);
        }
        let mut return_landings = core::mem::take(&mut self.return_landings);
        for (landing, next_rip) in return_landings.drain(..) {
            self.a.bind(landing);
            self.a.count_from(None, "return landing");
            self.return_landing(next_rip);
        }
        self.return_landings = return_landings;
        let mut stack_fallbacks = core::mem::take(&mut self.stack_fallbacks);
        for fallback in stack_fallbacks.drain(..) {
            self.stack_fallback(fallback);
        }
        self.stack_fallbacks = stack_fallbacks;
        self.emit_unmerged_accesses();
        self.emit_fault_undos();
        let mut slows = core::mem::take(&mut self.slows);
        for slow in slows.drain(..) {
            self.emit_displaced_probes(slow.slow);
            if self.addrs.direct {
                self.emit_shared_check_exits(
                    slow.slow,
                    slow.insn_index,
                    slow.rip,
                    slow.prepaid_insns,
                    slow.flags,
                    &slow.lanes,
                );
                let needs_address = matches!(slow.kind, SlowKind::Ld { .. } | SlowKind::St { .. });
                self.emit_direct_ways(slow.slow, needs_address);
            }
            self.a.bind(slow.slow);
            self.a.count_from(None, "slow path");
            // Stored before anything can fault or read it; the inline code it resumes still
            // has it pending, which costs one more store at worst.
            self.pending_flags = slow.flags;
            self.flush_flags();
            self.write_back_lanes(&slow.lanes);
            if let SlowKind::KeepCarry = slow.kind {
                self.stored_flags = None;
                self.live = false;
                self.condition_to_register(CONDITION_BELOW as u8, VALUE);
                self.a.st(mem(CPU, LAZY_SRC), VALUE, 8);
                self.reload_lanes(&slow.resume_lanes);
                self.a.jmp(slow.resume);
                continue;
            }
            if let SlowKind::ExecAndLeave { prepaid_insns } = slow.kind {
                self.interpret_and_leave(slow.insn_index, slow.rip, prepaid_insns);
                continue;
            }
            if let SlowKind::Exec { prepaid_insns } = slow.kind {
                // Not `helper`: that pays for the instructions before this one for the rest of
                // the block, which a path that is only sometimes taken cannot do. The interpreter
                // may still read the clock (a device behind the operand, rdtsc in an SVM guest),
                // so the earlier instructions are paid for the call and handed back after it:
                // the code after `resume` must find `icount` and `prepaid_icount` as the fast
                // path leaves them. A failure leaves them paid; `exit_fail` reads
                // `prepaid_icount` and works out the retired count from the index, as for a
                // faulting memory access.
                let owed = self.prepay_on_slow_path(slow.insn_index, prepaid_insns);
                let insn = &self.insns[slow.insn_index as usize] as *const Insn as u64;
                self.a
                    .mov_imm64_relocated(ARGS[1], insn, RelocTarget::Insn(slow.insn_index));
                self.rip_to(ARGS[2], slow.rip);
                self.call(self.addrs.exec);
                self.zero_translations();
                self.reload_lanes(&slow.resume_lanes);
                self.a.test_rr(ACC, ACC, true);
                if owed == 0 {
                    self.a.jcc(E, slow.resume);
                } else {
                    let failed = self.a.label();
                    self.a.jcc(NE, failed);
                    self.a.alu_mi(SUB, mem(RSP, ICOUNT_SLOT), owed as i32);
                    self.a
                        .st_imm(mem(CPU, PREPAID_ICOUNT), prepaid_insns as i32);
                    self.a.jmp(slow.resume);
                    self.a.bind(failed);
                }
                self.fail_exit(slow.insn_index);
                continue;
            }
            self.set_rip(slow.rip);
            // Where in the block the access is, for the device clock (`Cpu::slow_access_insn`,
            // index + 1); the helper clears it.
            self.a
                .st_imm(mem(CPU, SLOW_ACCESS_INSN), slow.insn_index as i32 + 1);
            if ARGS[1] != ADDR {
                self.a.mov_rr(ARGS[1], ADDR, true);
            }
            let fail = self.a.label();
            match slow.kind {
                SlowKind::Exec { .. } | SlowKind::ExecAndLeave { .. } | SlowKind::KeepCarry => {
                    unreachable!("handled above")
                }
                SlowKind::Ld {
                    dst,
                    size,
                    extension,
                    stack,
                } => {
                    self.a.mov_imm(ARGS[2], size as u64);
                    if self.addrs.direct {
                        // The VM's address of the slot; the helper wants the host's. ACC is not
                        // an argument.
                        self.a.lea(ACC, mem(RSP, OUT));
                        self.a.mov_imm(ARGS[3], HOST_BIAS);
                        self.a.alu_rr(XOR, ARGS[3], ACC, true);
                    } else {
                        self.a.lea(ARGS[3], mem(RSP, OUT));
                    }
                    self.call(if stack {
                        self.addrs.ld_stack
                    } else {
                        self.addrs.ld
                    });
                    self.a.test_rr(ACC, ACC, true);
                    self.a.jcc(NE, fail);
                    self.a
                        .write_pinned(|a| extension.load(a, dst, mem(RSP, OUT), size));
                    self.zero_translations();
                }
                SlowKind::St {
                    value,
                    size,
                    stack,
                    rsp_step,
                    next_rip,
                } => {
                    self.a.mov_imm(ARGS[2], size as u64);
                    match value {
                        StoredValue::Register(value) if value == ARGS[3] => {}
                        StoredValue::Register(value) => self.a.mov_rr(ARGS[3], value, true),
                        StoredValue::Immediate(value) => {
                            self.a.mov_imm(ARGS[3], value as i64 as u64)
                        }
                    }
                    self.call(if stack {
                        self.addrs.st_stack
                    } else {
                        self.addrs.st
                    });
                    self.a.test_rr(ACC, ACC, true);
                    self.a.jcc(NE, fail);
                    if rsp_step != 0 {
                        self.move_rsp(rsp_step);
                    }
                    self.zero_translations();
                    self.reload_lanes(&slow.resume_lanes);
                    self.a.cmp_m8_imm(mem(CPU, BLOCK_EXIT_REQUESTED), 0);
                    self.a.jcc(E, slow.resume);
                    self.set_rip(next_rip);
                    self.exit_ok(slow.insn_index + 1);
                    self.a.bind(fail);
                    self.fail_exit(slow.insn_index);
                    continue;
                }
            }
            self.reload_lanes(&slow.resume_lanes);
            self.a.jmp(slow.resume);
            self.a.bind(fail);
            self.fail_exit(slow.insn_index);
        }
        debug_assert!(self.displaced_probes.is_empty());
        debug_assert!(self.direct_accesses.is_empty());
        self.slows = slows;
        self.a.count_end();
        self.a.finish();
    }

    fn emit_fault_undos(&mut self) {
        for undo in core::mem::take(&mut self.fault_undos) {
            let slow = match undo {
                FaultUndo::RestoreRdi(entry, slow) => {
                    self.a.bind(entry);
                    self.a
                        .write_pinned(|a| a.ld(RDI, mem(RSP, REP_SAVED_RDI_SLOT)));
                    slow
                }
                FaultUndo::ExchangeRbx(entry, slow) => {
                    self.a.bind(entry);
                    self.a.write_pinned(|a| a.xchg_rr(RBX, HOST_OF_GUEST_RBX));
                    slow
                }
            };
            self.a.jmp(slow);
        }
    }

    /// Record the flags of the instruction just emitted: result in `ACC`, second operand in
    /// `OPERAND` (the carry-in for `inc`/`dec`, CF and OF packed for shifts and `imul`).
    /// `lazy_op` and `lazy_size` are adjacent bytes, written with one 16-bit store. For logic ops
    /// the interpreter stores 0 in `lazy_src` while this stores the operand; that is equivalent
    /// because `flags::compute` derives a Logic result from the result alone, and `inc`/`dec`
    /// take their carry-in from `lazy_src`, which they set themselves (`diff_flags` checks every
    /// consumer). Does not touch host flags, and does not claim they are live: see
    /// `store_lazy_op`.
    fn store_lazy(&mut self, op: LazyFlagsOp, size: u8) {
        let outer = self.a.enter_role(Role::FlagRecord);
        // A deferred record of an earlier instruction is replaced as a whole.
        self.pending_flags = None;
        self.stored_flags = Some((op, size));
        self.a.st_imm16(
            mem(CPU, LAZY_OP),
            (op as u32 | (size as u32) << LAZY_SIZE_SHIFT) as u16,
        );
        self.a.st(mem(CPU, LAZY_DST), ACC, 8);
        self.a.st(mem(CPU, LAZY_SRC), OPERAND, 8);
        self.a.leave_role(outer);
    }

    /// `store_lazy` for an instruction whose result the host flags also mirror. `stored` says the
    /// instruction wrote memory after computing its flags: the probe of that store clobbered
    /// them, so they are no longer live.
    fn store_lazy_op(&mut self, op: LazyFlagsOp, size: u8, stored: bool) {
        if self.skip_flag_record {
            // A later instruction of the block overwrites these flags before anything can read
            // them; the host flags (`live`) still serve a jcc that follows. Whatever an earlier
            // instruction left pending is replaced by these, so nothing can read it either.
            self.flag_records_skipped += 1;
            self.pending_flags = None;
            self.stored_flags = None;
        } else {
            self.store_lazy(op, size);
        }
        self.live = !stored;
        self.live_flags = CONDITION_FLAGS;
    }

    /// An immediate as the operand of an operation of `size` bytes: truncated to the width,
    /// which only differs from the sign-extended decode for 8-byte operations.
    fn imm_for(size: u8, imm: i64) -> u64 {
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

    /// The ModRM.reg operand.
    fn reg_src(insn: &Insn, size: u8) -> Src {
        lower::reg_src(insn, size)
    }

    /// Loads the low `size` bytes of guest register `reg` (or its bits 15:8) into `rd`,
    /// zero-extended. No host flag is touched.
    fn read_reg(&mut self, rd: u8, reg: u8, high: bool, size: u8) {
        self.read_reg_extended(rd, reg, high, size, false);
    }

    /// `read_reg`, sign-extending when `signed`.
    fn read_reg_extended(&mut self, rd: u8, reg: u8, high: bool, size: u8, signed: bool) {
        let outer = self.a.enter_role(Role::Registers);
        match pinned_host(reg) {
            Some(host) if high => {
                self.a.st(mem(RSP, HIGH_BYTE_SLOT), host, 8);
                self.a
                    .ld_ext(rd, mem(RSP, HIGH_BYTE_SLOT + HIGH_BYTE_OFFSET), 1, signed);
            }
            Some(host) => self.a.ext_rr(rd, host, size, signed),
            None => self.a.ld_ext(rd, register_slot(reg, high), size, signed),
        }
        self.a.leave_role(outer);
    }

    /// Writes the low `size` bytes of `rs` to guest register `reg`: byte and word operands are
    /// merged into the register, wider ones replace all of it, so a 4-byte `rs` must already be
    /// zero-extended (a 32-bit write clears the upper half). No host flag is touched.
    fn write_reg(&mut self, reg: u8, high: bool, size: u8, rs: u8) {
        self.before_write(reg);
        let outer = self.a.enter_role(Role::Registers);
        match pinned_host(reg) {
            Some(host) if high => {
                self.a.st(mem(RSP, HIGH_BYTE_SLOT), host, 8);
                self.a
                    .st(mem(RSP, HIGH_BYTE_SLOT + HIGH_BYTE_OFFSET), rs, 1);
                self.a
                    .write_pinned(|a| a.ld(host, mem(RSP, HIGH_BYTE_SLOT)));
            }
            Some(host) if size < 4 => {
                self.a.write_pinned(|a| a.mov_rr_narrow(host, rs, size));
            }
            Some(host) => {
                if host != rs {
                    self.a.write_pinned(|a| a.mov_rr(host, rs, true));
                }
            }
            None => self.a.st(
                register_slot(reg, high),
                rs,
                if size >= 4 { 8 } else { size },
            ),
        }
        self.a.leave_role(outer);
    }

    /// `dst = src` at `size`; each is a guest register and whether its bits 15:8 are meant. No
    /// host flag is touched, except as `flush_flags` does.
    fn copy_reg(&mut self, dst: (u8, bool), src: (u8, bool), size: u8) {
        if size >= 4
            && let Some(host) = self.gpr_target(dst.0)
        {
            self.in_place(|generator| generator.read_reg(host, src.0, false, size));
            return;
        }
        // The low part or whole of a pinned register is written from where it is.
        if !src.1
            && size != 4
            && let Some(source) = pinned_host(src.0)
        {
            self.write_reg(dst.0, dst.1, size, source);
            return;
        }
        self.read_reg(VALUE, src.0, src.1, size);
        self.write_reg(dst.0, dst.1, size, VALUE);
    }

    /// `write_reg` of a constant, already truncated to `size` bytes.
    fn set_reg(&mut self, reg: u8, high: bool, size: u8, value: u64) {
        if size >= 4 {
            if let Some(host) = self.gpr_target(reg) {
                self.a.write_pinned(|a| a.mov_imm(host, value));
                return;
            }
            if let Ok(value) = i32::try_from(value as i64) {
                self.before_write(reg);
                self.a.st_imm(register_slot(reg, false), value);
                return;
            }
        }
        self.a.mov_imm(VALUE, value);
        self.write_reg(reg, high, size, VALUE);
    }

    /// The low `source_size` bytes of guest register `source` (or its bits 15:8), extended to
    /// `size` (4 or 8), into guest register `reg`.
    fn extend_reg(&mut self, reg: u8, size: u8, source: (u8, bool), source_size: u8, signed: bool) {
        let target = self.gpr_target(reg);
        let result = target.unwrap_or(VALUE);
        self.in_place(|generator| match pinned_host(source.0) {
            Some(host) if signed && size == 4 && !source.1 => {
                generator.a.sign_extend_rr32(result, host, source_size)
            }
            _ => {
                generator.read_reg_extended(result, source.0, source.1, source_size, signed);
                if signed && size == 4 {
                    generator.a.mov_rr(result, result, false);
                }
            }
        });
        if target.is_none() {
            self.write_reg(reg, false, size, result);
        }
    }

    /// Loads the destination of a read-modify-write into `rd`. One in memory is probed for the
    /// store, whose host address `store_dst` then finds in `rmw_operand`: until there, nothing
    /// may write `ADDR` or `SCRATCH_A` or call out.
    #[allow(clippy::too_many_arguments)]
    fn load_dst(
        &mut self,
        insn: &Insn,
        dst: Dst,
        rd: u8,
        size: u8,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        match dst {
            Dst::Reg(reg, high) => self.read_reg(rd, reg, high, size),
            Dst::Mem => {
                let address = self.operand_address(insn, next);
                self.load_for_store(address, rd, size, insn_index, rip);
            }
        }
    }

    /// The registers `rmw_operand` goes by, unless it goes by a guest register.
    const RMW_ADDRESS: u16 = 1 << ADDR | 1 << ADDEND;

    /// `load_dst` of the memory operand at `address`.
    fn load_for_store(
        &mut self,
        address: OperandAddress,
        rd: u8,
        size: u8,
        insn_index: u32,
        rip: u64,
    ) {
        let slow = self.exec_and_leave(insn_index, rip);
        let host = self.probe_operand(address, size, TLB_TAG_WRITE, slow);
        self.a.ld_ext(rd, host, size, false);
        self.rmw_operand = Some(host);
        self.a.written &= !Self::RMW_ADDRESS;
    }

    /// Writes `ACC` to the operand `dst` names, the one `load_dst` read. No host flag is touched.
    fn store_dst(&mut self, dst: Dst, size: u8) {
        match dst {
            Dst::Reg(reg, high) => self.write_reg(reg, high, size, ACC),
            Dst::Mem => {
                let host = self.rmw_operand.take().expect("`load_dst` came first");
                if cfg!(test) {
                    assert_eq!(self.a.written & Self::RMW_ADDRESS, 0);
                }
                self.a.st(host, ACC, size);
            }
        }
    }

    /// Emits `dst = dst <alu_op> src` at `size` (1, 2, 4 or 8) and records its flags. `alu_op`
    /// is a group-1 number or `ALU_TEST`; `ALU_CMP` and `ALU_TEST` discard the result.
    ///
    /// The host instruction runs at the operand's own width, so the host flags are the guest's,
    /// and on the guest register itself where that is pinned, with the other operand where it
    /// is. A memory operand is loaded first: its slow path calls a helper that clobbers the
    /// working registers.
    #[allow(clippy::too_many_arguments)]
    fn alu(
        &mut self,
        insn: &Insn,
        alu_op: u8,
        dst: Dst,
        src: Src,
        size: u8,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        // adc and sbb take the guest CF as their carry-in: taken from the host flags when they
        // are live, else from `helper_cond`, before the operands are loaded (which clobbers the
        // host flags). It waits in `VALUE`, which nothing else here uses, until the record of
        // the flags is written, or in `CARRY_IN_SLOT` when a memory source's slow path could
        // clobber the register.
        let carry_in = matches!(alu_op, ALU_ADC | ALU_SBB);
        let writes = alu_op != ALU_CMP && alu_op != ALU_TEST;
        let loads = matches!(dst, Dst::Mem) || matches!(src, Src::Mem);
        if self.addrs.direct && carry_in && writes && matches!(dst, Dst::Mem) {
            // The new carry goes to the frame before the store, which may fault: the record
            // before must not have its own there any more.
            self.flush_flags();
        }
        let carry = carry_in.then(|| self.begin_carry_in(loads));
        // The first operand, in `ACC` unless it is a whole guest register's low part.
        let (left, high) = match dst {
            Dst::Reg(reg, false) => (Some(reg), None),
            Dst::Reg(reg, true) => (None, Some(reg)),
            Dst::Mem => (None, None),
        };
        if let Dst::Mem = dst {
            if writes {
                self.load_dst(insn, dst, ACC, size, next, insn_index, rip);
            } else {
                let address = self.operand_address(insn, next);
                self.mem_load(address, ACC, size, false, insn_index, rip);
            }
        }
        let operand = match src {
            Src::Mem => {
                let address = self.operand_address(insn, next);
                self.mem_load(address, OPERAND, size, false, insn_index, rip);
                FlagOperand::Scratch(OPERAND)
            }
            Src::Reg(reg, true) => {
                self.read_reg(OPERAND, reg, true, size);
                FlagOperand::Scratch(OPERAND)
            }
            Src::Reg(reg, false) => FlagOperand::Guest(reg),
            Src::Imm(value) if Asm::immediate_for(value, size).is_some() => FlagOperand::Imm(value),
            Src::Imm(value) => {
                self.a.mov_imm(OPERAND, value);
                FlagOperand::Scratch(OPERAND)
            }
        };
        if let Some(reg) = high {
            self.read_reg(ACC, reg, true, size);
        }
        let dead = flags_dead_after(self.insns, insn_index as usize);
        let replaced = !dead && self.record_replaced_later(insn_index as usize);
        if let Some(carry) = carry {
            self.finish_carry_in(carry);
        }
        // Nothing past the operands' loads can fault, the store of a read-modify-write included,
        // so the record before is dead.
        self.pending_flags = None;
        if !writes {
            let left = left.map_or(FlagOperand::Scratch(ACC), FlagOperand::Guest);
            self.compare(alu_op == ALU_TEST, left, operand, size, dead, replaced);
            return;
        }
        let (host_op, lazy_op) = match alu_op {
            ALU_ADD => (ADD, LazyFlagsOp::Add),
            ALU_ADC => (ADC, LazyFlagsOp::Adc),
            ALU_SBB => (SBB, LazyFlagsOp::Sbb),
            ALU_OR => (OR, LazyFlagsOp::Logic),
            ALU_AND => (AND, LazyFlagsOp::Logic),
            ALU_SUB => (SUB, LazyFlagsOp::Sub),
            _ => (XOR, LazyFlagsOp::Logic),
        };
        if carry_in && !dead {
            self.a.setcc_m(B, mem(RSP, FLAG_CARRY_SLOT));
        }
        // What the record needs of an operand that is about to be overwritten or forgotten.
        let logic = lazy_op == LazyFlagsOp::Logic;
        let mut source = operand;
        if logic {
            source = FlagOperand::Imm(0);
        } else if !dead {
            let lost = match operand {
                FlagOperand::Guest(reg) if left == Some(reg) => Some(pinned_host(reg)),
                FlagOperand::Scratch(register) if replaced && left.is_some() => {
                    Some(Some(register))
                }
                _ => None,
            };
            if let Some(register) = lost {
                let register = register.unwrap_or_else(|| {
                    self.load_flag_operand(OPERAND, operand);
                    OPERAND
                });
                if replaced {
                    self.a.st(mem(RSP, FLAG_VALUE_SLOT), register, 8);
                    source = FlagOperand::Saved;
                } else {
                    if register != OPERAND {
                        self.a.mov_rr(OPERAND, register, true);
                    }
                    source = FlagOperand::Scratch(OPERAND);
                }
            }
        }
        let mut in_slot_zeroed = false;
        let result = match (left, left.and_then(|reg| self.gpr_target(reg))) {
            (Some(reg), Some(host)) => {
                self.in_place(|generator| {
                    generator.alu_with_flag_operand(host_op, host, operand, size)
                });
                FlagOperand::Guest(reg)
            }
            (Some(reg), None) if self.alu_in_slot(host_op, reg, operand, size) => {
                in_slot_zeroed = host_op == XOR && operand == FlagOperand::Guest(reg);
                FlagOperand::Guest(reg)
            }
            (Some(reg), None) => {
                self.read_reg(ACC, reg, false, size);
                self.alu_with_flag_operand(host_op, ACC, operand, size);
                self.write_reg(reg, false, size, ACC);
                if replaced {
                    FlagOperand::Guest(reg)
                } else {
                    FlagOperand::Scratch(ACC)
                }
            }
            (None, _) => {
                self.alu_with_flag_operand(host_op, ACC, operand, size);
                self.store_dst(dst, size);
                self.result_of_no_register(replaced && !matches!(source, FlagOperand::Scratch(_)))
            }
        };
        self.host_flags_now_hold(CONDITION_FLAGS);
        if in_slot_zeroed {
            self.live = false;
        }
        self.record_flags(
            dead,
            replaced,
            PendingFlags {
                lazy_op,
                size,
                result: PendingResult::Value(result),
                source,
            },
        );
    }

    /// `op slot, operand` for a guest register that has no host register: at 64 bits, where
    /// nothing is left of the old value to clear, and `xor r, r` at 32 too, as a store of zero
    /// that sets no host flag. False with nothing emitted for the rest.
    fn alu_in_slot(&mut self, op: u8, reg: u8, operand: FlagOperand, size: u8) -> bool {
        debug_assert!(pinned_host(reg).is_none());
        let slot = register_slot(reg, false);
        if op == XOR && operand == FlagOperand::Guest(reg) && size >= 4 {
            self.before_write(reg);
            self.a.st_imm(slot, 0);
            return true;
        }
        if size != 8 {
            return false;
        }
        match operand {
            FlagOperand::Imm(value) => {
                let value = Asm::immediate_for(value, size).expect("checked by the caller");
                self.before_write(reg);
                self.a.alu_mi(op, slot, value);
            }
            FlagOperand::Guest(other) => {
                self.before_write(reg);
                let register = self.guest_register(other, ACC);
                self.a.alu_mr(op, slot, register);
            }
            FlagOperand::Scratch(register) => {
                self.before_write(reg);
                self.a.alu_mr(op, slot, register);
            }
            _ => return false,
        }
        true
    }

    /// How a flag record names a result that is in `ACC` and in memory or a high byte: through
    /// the frame if the record is to be deferred.
    fn result_of_no_register(&mut self, deferred: bool) -> FlagOperand {
        if deferred {
            self.a.st(mem(RSP, FLAG_VALUE_SLOT), ACC, 8);
            FlagOperand::Saved
        } else {
            FlagOperand::Scratch(ACC)
        }
    }

    /// cmp (or test) of `left` and `right`, which stay as they are.
    fn compare(
        &mut self,
        test: bool,
        left: FlagOperand,
        right: FlagOperand,
        size: u8,
        dead: bool,
        replaced: bool,
    ) {
        let in_register = |operand| match operand {
            FlagOperand::Guest(reg) => pinned_host(reg),
            FlagOperand::Scratch(register) => Some(register),
            _ => None,
        };
        let lazy_op = if test {
            LazyFlagsOp::Logic
        } else {
            LazyFlagsOp::Sub
        };
        if test && left == right {
            // Flags of the register's own value, which the record can name.
            match (left, in_register(left)) {
                (_, Some(register)) => self.a.test_rr_sized(register, register, size),
                (FlagOperand::Guest(reg), _) => {
                    self.a.cmp_mi_sized(register_slot(reg, false), 0, size)
                }
                _ => unreachable!("a value in a register or a slot"),
            }
            self.host_flags_now_hold(CONDITION_FLAGS);
            self.record_flags(
                dead,
                replaced,
                PendingFlags {
                    lazy_op,
                    size,
                    result: PendingResult::Value(left),
                    source: FlagOperand::Imm(0),
                },
            );
            return;
        }
        // A cmp is deferred as its operands. A memory operand goes to the frame for that; with
        // both there is none (ah with bh, or a memory operand with ah).
        let scratches = [left, right]
            .iter()
            .filter(|operand| matches!(operand, FlagOperand::Scratch(_)))
            .count();
        if dead || !test && replaced && scratches < 2 {
            let register = in_register(left).unwrap_or_else(|| {
                self.load_flag_operand(ACC, left);
                ACC
            });
            let save = |generator: &mut Self, operand| match operand {
                FlagOperand::Scratch(register) if !dead => {
                    generator.a.st(mem(RSP, FLAG_VALUE_SLOT), register, 8);
                    FlagOperand::Saved
                }
                operand => operand,
            };
            let saved = (save(self, left), save(self, right));
            if test {
                self.test_with_flag_operand(register, right, size);
            } else {
                self.alu_with_flag_operand(CMP, register, right, size);
            }
            self.host_flags_now_hold(CONDITION_FLAGS);
            self.record_flags(
                dead,
                replaced,
                PendingFlags {
                    lazy_op,
                    size,
                    result: PendingResult::Sub(saved.0, saved.1),
                    source: saved.1,
                },
            );
            return;
        }
        // The record wants the result: a sub or and on a copy.
        if left != FlagOperand::Scratch(ACC) {
            self.load_flag_operand(ACC, left);
        }
        self.alu_with_flag_operand(if test { AND } else { SUB }, ACC, right, size);
        let result = if test && replaced {
            self.a.st(mem(RSP, FLAG_VALUE_SLOT), ACC, 8);
            FlagOperand::Saved
        } else {
            FlagOperand::Scratch(ACC)
        };
        self.host_flags_now_hold(CONDITION_FLAGS);
        self.record_flags(
            dead,
            replaced,
            PendingFlags {
                lazy_op,
                size,
                result: PendingResult::Value(result),
                source: right,
            },
        );
    }

    /// `test register, operand` at `size`.
    fn test_with_flag_operand(&mut self, register: u8, operand: FlagOperand, size: u8) {
        match operand {
            FlagOperand::Guest(reg) => match pinned_host(reg) {
                Some(host) => self.a.test_rr_sized(register, host, size),
                None => self
                    .a
                    .test_mr_sized(register_slot(reg, false), register, size),
            },
            FlagOperand::Imm(value) => {
                let value = Asm::immediate_for(value, size).expect("a test's immediate");
                self.a.test_ri_sized(register, value, size);
            }
            FlagOperand::Scratch(other) => self.a.test_rr_sized(register, other, size),
            _ => unreachable!("an operand of the instruction"),
        }
    }

    /// First half of making the guest's CF the host's for adc, sbb, inc or dec: before the
    /// instruction's memory access (`across_memory`), which clobbers the host flags and may
    /// clobber every scratch register. `finish_carry_in` does the rest.
    fn begin_carry_in(&mut self, across_memory: bool) -> CarryIn {
        if across_memory {
            if self.can_remake_host_flags(CF) {
                return CarryIn::Remade;
            }
        } else if self.want_host_flags(CF) {
            return CarryIn::Remade;
        }
        self.condition_to_register(CONDITION_BELOW as u8, VALUE);
        if !across_memory {
            return CarryIn::Value;
        }
        self.a.st(mem(RSP, CARRY_IN_SLOT), VALUE, 1);
        CarryIn::Frame
    }

    /// Host CF = the guest's. Clobbers `VALUE` and `SCRATCH_C`.
    fn finish_carry_in(&mut self, carry: CarryIn) {
        match carry {
            CarryIn::Remade => {
                let remade = self.want_host_flags(CF);
                debug_assert!(remade);
                return;
            }
            CarryIn::Value => {}
            CarryIn::Frame => self.a.ld_ext(VALUE, mem(RSP, CARRY_IN_SLOT), 1, false),
        }
        self.a.bt_ri(VALUE, 0, false);
    }

    /// Puts 1 or 0 into `rd` according to guest condition code `cc`: from the host flags when
    /// they are live, otherwise from `helper_cond` over the lazy flags (which leaves the host
    /// flags dead). `rd` must not be a register the helper call uses for arguments.
    fn condition_to_register(&mut self, cc: u8, rd: u8) {
        let outer = self.a.enter_role(Role::FlagRead);
        if !self.want_host_flags(condition_reads(cc)) {
            self.flush_flags();
        }
        if self.host_flags_hold(condition_reads(cc)) {
            // A `mov`, never an `xor`, so the flags survive until the setcc reads them.
            self.a.mov_imm(rd, 0);
            self.a.setcc(cc & 15, rd);
        } else {
            let done = self.a.label();
            let generic = self.a.label();
            if cc >> 1 == CONDITION_BELOW as u8 >> 1 {
                let not_simple = self.a.label();
                self.carry_from_simple_record(rd, not_simple);
                if cc & 1 != 0 {
                    self.a.alu_ri(XOR, rd, 1, false);
                }
                self.a.jmp(done);
                self.a.bind(not_simple);
            }
            if cc >> 1 != CONDITION_PARITY {
                self.rebuild_host_flags(cc, generic);
                self.a.mov_imm(rd, 0);
                self.a.setcc(cc & 15, rd);
                self.a.jmp(done);
            }
            self.a.bind(generic);
            self.a.mov_imm(ARGS[1], cc as u64);
            self.call_pure(self.addrs.cond);
            self.a.mov_rr(rd, ACC, true);
            self.a.bind(done);
            self.live = false;
        }
        self.a.leave_role(outer);
    }

    /// `inc`/`dec` of a register or memory operand. x86 leaves CF alone, on the host too, so the
    /// host flags are the guest's if CF was before; the record carries that CF as its second
    /// operand.
    #[allow(clippy::too_many_arguments)]
    fn inc_dec(
        &mut self,
        insn: &Insn,
        decrement: bool,
        dst: Dst,
        size: u8,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let step = |generator: &mut Self, register| {
            if decrement {
                generator.a.dec_r(register, size);
            } else {
                generator.a.inc_r(register, size);
            }
        };
        let lazy_op = if decrement {
            LazyFlagsOp::Dec
        } else {
            LazyFlagsOp::Inc
        };
        let memory = matches!(dst, Dst::Mem);
        let dead = flags_dead_after(self.insns, insn_index as usize);
        let replaced = !dead && self.record_replaced_later(insn_index as usize);
        // The carry of the record before, where that is a constant or already in the frame.
        let mut known_carry = match (self.pending_flags, self.stored_flags) {
            (Some(pending), _) => match pending.lazy_op {
                LazyFlagsOp::Logic => Some(FlagOperand::Imm(0)),
                LazyFlagsOp::Inc | LazyFlagsOp::Dec => Some(pending.source),
                LazyFlagsOp::SzpCfOf if !matches!(pending.source, FlagOperand::Imm(_)) => {
                    Some(FlagOperand::Carry)
                }
                _ => None,
            },
            (None, Some((LazyFlagsOp::Logic, _))) => Some(FlagOperand::Imm(0)),
            (None, Some((LazyFlagsOp::Inc | LazyFlagsOp::Dec | LazyFlagsOp::SzpCfOf, _))) => {
                Some(FlagOperand::KeptCarry)
            }
            _ => None,
        };
        // A memory access clobbers the host flags.
        let carry_held = !memory && self.host_flags_hold(CF);
        let mut carry = None;
        if !dead && known_carry.is_none() && !carry_held {
            if memory || self.can_remake_host_flags(CF) {
                carry = Some(self.begin_carry_in(memory));
            } else {
                known_carry = Some(self.keep_recorded_carry(insn_index, rip));
            }
        }
        // The guest register's low part, if that is the operand.
        let register = match dst {
            Dst::Reg(reg, false) => Some(reg),
            _ => None,
        };
        let mut host = None;
        if let Some(reg) = register {
            self.pending_flags = None;
            host = self.gpr_target(reg);
        }
        let slot = register
            .filter(|_| host.is_none() && size == 8)
            .map(|reg| register_slot(reg, false));
        if host.is_none() && slot.is_none() {
            self.load_dst(insn, dst, ACC, size, next, insn_index, rip);
        }
        if let Some(carry) = carry {
            self.finish_carry_in(carry);
        }
        self.pending_flags = None;
        if let Some(slot) = slot {
            self.before_write(register.unwrap());
            self.a.inc_dec_m(slot, decrement);
        } else {
            self.in_place(|generator| step(generator, host.unwrap_or(ACC)));
            if host.is_none() {
                self.store_dst(dst, size);
            }
        }
        let source = known_carry.unwrap_or(FlagOperand::Carry);
        if !dead && known_carry.is_none() {
            self.a.setcc_m(B, mem(RSP, FLAG_CARRY_SLOT));
        }
        let result = match register {
            Some(reg) if host.is_some() || slot.is_some() || replaced => FlagOperand::Guest(reg),
            Some(_) => FlagOperand::Scratch(ACC),
            None => self.result_of_no_register(replaced),
        };
        self.host_flags_now_hold(if carry_held || carry.is_some() {
            CONDITION_FLAGS
        } else {
            CONDITION_FLAGS & !CF
        });
        self.record_flags(
            dead,
            replaced,
            PendingFlags {
                lazy_op,
                size,
                result: PendingResult::Value(result),
                source,
            },
        );
    }

    /// The CF of a record in `Cpu` that is not known while translating, left where an inc or dec
    /// wants it: `lazy_src`. In a loop that is the record of the same instruction, one round
    /// before, and nothing has to move. Another kind of record has its CF worked out here; that
    /// spoils it, which nothing sees: the inc or dec about to be emitted cannot fault and
    /// replaces the rest.
    fn keep_recorded_carry(&mut self, insn_index: u32, rip: u64) -> FlagOperand {
        /// Whether `cmp byte [lazy_op], Inc` finds it less, as signed bytes.
        const fn is_below_inc(op: LazyFlagsOp) -> bool {
            (op as u8 as i8) < LazyFlagsOp::Inc as i8
        }
        const _: () = assert!(
            !is_below_inc(LazyFlagsOp::Inc)
                && !is_below_inc(LazyFlagsOp::Dec)
                && !is_below_inc(LazyFlagsOp::SzpCfOf)
                && is_below_inc(LazyFlagsOp::Eflags)
                && is_below_inc(LazyFlagsOp::Add)
                && is_below_inc(LazyFlagsOp::Adc)
                && is_below_inc(LazyFlagsOp::Sub)
                && is_below_inc(LazyFlagsOp::Sbb)
                && is_below_inc(LazyFlagsOp::Logic)
                && is_below_inc(LazyFlagsOp::HostCompare)
        );
        self.flush_flags();
        let outer = self.a.enter_role(Role::FlagRead);
        let (other, kept) = self.slow_path(SlowKind::KeepCarry, insn_index, rip);
        self.a.cmp_m8_imm(mem(CPU, LAZY_OP), LazyFlagsOp::Inc as u8);
        self.a.jcc(L, other);
        self.live = false;
        self.a.bind(kept);
        self.a.leave_role(outer);
        FlagOperand::KeptCarry
    }

    /// `neg`: flags are those of `0 - operand`, recorded as a subtraction whose second operand
    /// is the original value.
    fn neg(&mut self, insn: &Insn, dst: Dst, size: u8, next: u64, insn_index: u32, rip: u64) {
        let dead = flags_dead_after(self.insns, insn_index as usize);
        let replaced = !dead && self.record_replaced_later(insn_index as usize);
        if let Dst::Reg(reg, false) = dst
            && let Some(host) = pinned_host(reg)
        {
            self.pending_flags = None;
            self.guest_written |= 1 << reg;
            if !dead {
                self.a.st(mem(RSP, FLAG_VALUE_SLOT), host, 8);
            }
            self.a.write_pinned(|a| a.neg_r(host, size));
            self.host_flags_now_hold(CONDITION_FLAGS);
            self.record_flags(
                dead,
                replaced,
                PendingFlags {
                    lazy_op: LazyFlagsOp::Sub,
                    size,
                    result: PendingResult::Value(FlagOperand::Guest(reg)),
                    source: FlagOperand::Saved,
                },
            );
            return;
        }
        self.load_dst(insn, dst, ACC, size, next, insn_index, rip);
        self.a.mov_rr(OPERAND, ACC, true);
        self.a.neg_r(ACC, size);
        if matches!(dst, Dst::Reg(..)) {
            // Else writing the register would store it first, over the host flags.
            self.pending_flags = None;
        }
        self.store_dst(dst, size);
        self.store_lazy_op(LazyFlagsOp::Sub, size, false);
    }

    /// `xchg first, second` at 32 or 64 bits.
    fn exchange_registers(&mut self, first: u8, second: u8, size: u8) {
        let wide = size == 8;
        let mut hosts = [first, second].map(|reg| (reg, self.gpr_target(reg)));
        if hosts[0].1.is_none() {
            hosts.swap(0, 1);
        }
        match hosts {
            [(_, Some(first)), (_, Some(second))] => {
                self.a
                    .write_pinned(|a| a.xchg_rr_sized(first, second, wide));
            }
            [(_, Some(host)), (other, None)] => {
                self.a.mov_rr(ACC, host, wide);
                self.a
                    .write_pinned(|a| a.ld_ext(host, register_slot(other, false), size, false));
                self.write_reg(other, false, size, ACC);
            }
            _ => {
                // A 4-byte read zero-extends and a 4-byte write fills the whole slot.
                self.read_reg(ACC, first, false, size);
                self.read_reg(OPERAND, second, false, size);
                self.write_reg(first, false, size, OPERAND);
                self.write_reg(second, false, size, ACC);
            }
        }
    }

    /// `not`: no flags change, and neither do the host flags unless the operand is in memory.
    fn not(&mut self, insn: &Insn, dst: Dst, size: u8, next: u64, insn_index: u32, rip: u64) {
        if let Dst::Reg(reg, false) = dst
            && let Some(host) = self.gpr_target(reg)
        {
            self.a.write_pinned(|a| a.not_r(host, size));
            return;
        }
        self.load_dst(insn, dst, ACC, size, next, insn_index, rip);
        self.a.not_r(ACC, size);
        self.store_dst(dst, size);
    }

    /// Builds the `SzpCfOf` word for a shift that has just run on `ACC`, in `OPERAND`, plus
    /// `extra` (a bit above CF/OF, or 0). The host CF after a shift by a count that is not zero
    /// modulo the width is the last bit shifted out, which is what `Cpu::shift_rotate` computes
    /// too. The host OF is not used: it is only defined for a count of 1, while the interpreter
    /// computes it for every count: shl = MSB of the result xor CF, shr = MSB of the original,
    /// sar = 0. For shr the caller has put a copy of the operand from before the shift in
    /// `VALUE` (the overflow register).
    fn shift_flags_word(&mut self, kind: ShiftKind, is64: bool, top_bit: u8, extra: i32) {
        let (carry, overflow) = (SCRATCH_C, VALUE);
        // setcc leaves the rest of the register alone, so clear it with a zero-extending move.
        self.a.setcc(B, carry);
        self.a.ext_rr(carry, carry, 1, false);
        match kind {
            ShiftKind::Shl => {
                self.a.mov_rr(overflow, ACC, true);
                self.a.shift_ri(SHR, overflow, top_bit, is64);
                self.a.alu_rr(XOR, overflow, carry, false);
            }
            ShiftKind::Shr => self.a.shift_ri(SHR, overflow, top_bit, is64),
            ShiftKind::Sar => {
                self.a.lea(OPERAND, mem(carry, extra));
                return;
            }
        }
        self.a.lea(
            OPERAND,
            mem_idx(carry, overflow, SZP_CF_OF_SRC_OF_BIT as u8, extra),
        );
    }

    /// `shl`/`shr`/`sar` of an 8-, 16-, 32- or 64-bit operand by an immediate (`count` is Some:
    /// already masked and non-zero) or by CL. A narrow operand runs as a 32-bit shift so the host
    /// CF is still the last bit out: `shl` first moves the operand to the top of the register
    /// (and back afterwards), `sar` sign-extends it, `shr` needs nothing as loads zero-extend.
    /// Counts of 17..31 then give the interpreter's answer (0 or the sign, CF 0) by themselves. The flags are recorded as `LazyFlagsOp::SzpCfOf` with CF
    /// and OF worked out by `shift_flags_word`. A CL count of zero changes neither flags nor
    /// value, which is a branch around the flag work; the destination is still written, as the
    /// interpreter does (a 32-bit destination zero-extends, which the zero-extending load did).
    #[allow(clippy::too_many_arguments)]
    fn shift(
        &mut self,
        insn: &Insn,
        kind: ShiftKind,
        dst: Dst,
        count: Option<u32>,
        size: u8,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let is64 = size == 8;
        let host_op = match kind {
            ShiftKind::Shl => SHL,
            ShiftKind::Shr => SHR,
            ShiftKind::Sar => SAR,
        };
        let dead = flags_dead_after(self.insns, insn_index as usize);
        if let Dst::Reg(reg, false) = dst {
            if let Some(count) = count {
                self.shift_register(kind, host_op, reg, count as u8, size, insn_index, dead);
                return;
            }
            if size >= 4 {
                if dead {
                    self.pending_flags = None;
                    self.stored_flags = None;
                    self.shift_register_by_cl(host_op, reg, size);
                } else {
                    self.shift_register_by_cl_recording(kind, host_op, reg, size);
                }
                return;
            }
        }
        if count.is_none() {
            // A count of zero keeps the record before.
            self.flush_flags();
        }
        let (carry, overflow) = (SCRATCH_C, VALUE);
        let narrow = size < 4;
        let operand_bits = 8 * size;
        let top_align = HOST_SHIFT_BITS - operand_bits.min(HOST_SHIFT_BITS);
        // The bit the overflow flag reads: the top of the (aligned) result for shl, the top of
        // the original operand for shr.
        let overflow_bit = match (narrow, kind) {
            (true, ShiftKind::Shl) => HOST_SHIFT_BITS - 1,
            _ => operand_bits - 1,
        };
        self.load_dst(insn, dst, ACC, size, next, insn_index, rip);
        if narrow && kind == ShiftKind::Sar {
            self.a.ext_rr(ACC, ACC, size, true);
        }
        if narrow && kind == ShiftKind::Shl {
            self.a.shift_ri(SHL, ACC, top_align, false);
        }
        match count {
            Some(count) => {
                if kind == ShiftKind::Shr {
                    self.a.mov_rr(overflow, ACC, true);
                }
                self.a.shift_ri(host_op, ACC, count as u8, is64);
                self.shift_flags_word(kind, is64, overflow_bit, 0);
            }
            None => {
                self.ld_gpr(OPERAND, GUEST_RCX);
                self.a.mov_rr(carry, OPERAND, false);
                self.a.alu_ri(AND, carry, if is64 { 63 } else { 31 }, false);
                let zero_count = self.a.label();
                let merge = self.a.label();
                self.a.jcc(E, zero_count);
                if kind == ShiftKind::Shr {
                    self.a.mov_rr(overflow, ACC, true);
                }
                self.a.shift_cl(host_op, ACC, is64);
                self.shift_flags_word(kind, is64, overflow_bit, SHIFT_APPLIED);
                self.a.jmp(merge);
                self.a.bind(zero_count);
                self.a.alu_rr(XOR, OPERAND, OPERAND, false);
                self.a.bind(merge);
            }
        }
        if narrow && kind == ShiftKind::Shl {
            self.a.shift_ri(SHR, ACC, top_align, false);
        }
        self.store_dst(dst, size);
        if count.is_none() {
            let unchanged = self.a.label();
            self.a.test_ri(OPERAND, SHIFT_APPLIED, false);
            self.a.jcc(E, unchanged);
            self.a.alu_ri(AND, OPERAND, CF_OF_MASK, false);
            self.store_lazy(LazyFlagsOp::SzpCfOf, size);
            self.a.bind(unchanged);
            self.stored_flags = None;
        } else {
            self.store_lazy(LazyFlagsOp::SzpCfOf, size);
        }
        // Not mirrored by the host flags (a zero count leaves the old ones in place, which is
        // also the right state for the CL form, but the code above clobbered them).
        self.live = false;
    }

    /// A shift of the low `size` bytes of guest register `reg` by the constant `count`, in place.
    #[allow(clippy::too_many_arguments)]
    fn shift_register(
        &mut self,
        kind: ShiftKind,
        host_op: u8,
        reg: u8,
        count: u8,
        size: u8,
        insn_index: u32,
        dead: bool,
    ) {
        self.pending_flags = None;
        let host = self.gpr_target(reg);
        let in_slot = host.is_none() && size == 8;
        if in_slot {
            self.before_write(reg);
            self.a.shift_mi(host_op, register_slot(reg, false), count);
        } else {
            if host.is_none() {
                self.read_reg(ACC, reg, false, size);
            }
            self.a
                .write_pinned(|a| a.shift_ri_sized(host_op, host.unwrap_or(ACC), count, size));
        }
        if !dead {
            self.a.setcc_m(B, mem(RSP, FLAG_CARRY_SLOT));
        }
        if host.is_none() && !in_slot {
            self.write_reg(reg, false, size, ACC);
        }
        // The host defines OF for a count of 1 only, where it is what the interpreter computes.
        self.host_flags_now_hold(if count == 1 {
            CONDITION_FLAGS
        } else {
            CONDITION_FLAGS & !OF
        });
        let replaced = !dead && self.record_replaced_later(insn_index as usize);
        self.record_flags(
            dead,
            replaced,
            PendingFlags {
                lazy_op: LazyFlagsOp::SzpCfOf,
                size,
                result: PendingResult::Value(FlagOperand::Guest(reg)),
                source: FlagOperand::ShiftOut { kind, count },
            },
        );
    }

    /// A shift or rotate of guest register `reg` by the guest's cl, at 32 or 64 bits and without
    /// flags: a count of zero, too, zero-extends a 32-bit register.
    fn shift_register_by_cl(&mut self, host_op: u8, reg: u8, size: u8) {
        self.ld_gpr(OPERAND, GUEST_RCX);
        match self.gpr_target(reg) {
            Some(host) => self
                .a
                .write_pinned(|a| a.shift_cl(host_op, host, size == 8)),
            None => {
                self.read_reg(ACC, reg, false, size);
                self.a.shift_cl(host_op, ACC, size == 8);
                self.write_reg(reg, false, size, ACC);
            }
        }
        self.live = false;
    }

    /// `shift_register_by_cl` with the flags: a `SzpCfOf` record, unless the count is zero, which
    /// keeps the record before. Even then a 32-bit shift zero-extends, so the shift comes first.
    /// OF is what `shift_out_to_scratch` describes.
    fn shift_register_by_cl_recording(&mut self, kind: ShiftKind, host_op: u8, reg: u8, size: u8) {
        self.flush_flags();
        let is64 = size == 8;
        let bits = 8 * size;
        let (carry, overflow) = (SCRATCH_C, VALUE);
        self.ld_gpr(OPERAND, GUEST_RCX);
        let target = self.gpr_target(reg);
        let result = target.unwrap_or(ACC);
        if target.is_none() {
            self.read_reg(ACC, reg, false, size);
        }
        if kind == ShiftKind::Shr {
            self.a.mov_rr(overflow, result, is64);
        }
        self.a.mov_imm(carry, 0);
        self.a.write_pinned(|a| a.shift_cl(host_op, result, is64));
        self.a.setcc(B, carry);
        if target.is_none() {
            self.write_reg(reg, false, size, ACC);
        }
        let outer = self.a.enter_role(Role::FlagRecord);
        let unchanged = self.a.label();
        self.a.test_ri_sized(OPERAND, bits as i32 - 1, 1);
        self.a.jcc(E, unchanged);
        if kind != ShiftKind::Sar {
            if kind == ShiftKind::Shl {
                self.a.mov_rr(overflow, result, is64);
            }
            self.a.shift_ri(SHR, overflow, bits - 1, is64);
            if kind == ShiftKind::Shl {
                self.a.alu_rr(XOR, overflow, carry, false);
            }
            const _: () = assert!(SZP_CF_OF_SRC_CF_BIT == 0 && SZP_CF_OF_SRC_OF_BIT == 1);
            self.a.lea(carry, mem_idx(carry, overflow, 1, 0));
        }
        self.a.st(mem(CPU, LAZY_SRC), carry, 8);
        self.a.st(mem(CPU, LAZY_DST), result, 8);
        self.a.st_imm16(
            mem(CPU, LAZY_OP),
            (LazyFlagsOp::SzpCfOf as u32 | (size as u32) << LAZY_SIZE_SHIFT) as u16,
        );
        self.a.bind(unchanged);
        self.a.leave_role(outer);
        self.stored_flags = None;
        self.live = false;
    }

    /// `rol`/`ror` of a 32- or 64-bit operand by an immediate (`count` is Some: masked, not zero)
    /// or by CL, with the host's own rotate. Rotates replace CF and OF and keep SF/ZF/PF/AF,
    /// which only the lazy record of whatever came before can supply, so CF and OF go packed
    /// (CF in bit 0, OF in bit 1) to `helper_set_rotate_flags`, which merges them into the guest
    /// flags. They are worked out from the result rather than taken from the host: the host's OF
    /// is undefined for counts other than 1, while `Cpu::shift_rotate` defines it for every count.
    /// The packed word rides in `OPERAND` through the destination store, as for `shift`, with
    /// `SHIFT_APPLIED` telling a CL count that is zero after masking, which changes no flag and no
    /// value (the destination is still written: a 32-bit register zero-extends). Without
    /// `merge_flags` (`flags_dead_after`) the helper is not called, as on aarch64.
    #[allow(clippy::too_many_arguments)]
    fn rotate(
        &mut self,
        insn: &Insn,
        left: bool,
        dst: Dst,
        count: Option<u32>,
        size: u8,
        next: u64,
        insn_index: u32,
        rip: u64,
        merge_flags: bool,
    ) {
        let is64 = size == 8;
        let bits = 8 * size;
        let host_op = if left { ROL } else { ROR };
        if let Dst::Reg(reg, false) = dst
            && !merge_flags
        {
            match count {
                Some(count) => {
                    // The host masks a narrow count to five bits and rotates by it modulo the
                    // width, as the guest does.
                    self.pending_flags = None;
                    self.live = false;
                    if let Some(host) = self.gpr_target(reg) {
                        self.a
                            .write_pinned(|a| a.shift_ri_sized(host_op, host, count as u8, size));
                    } else {
                        self.read_reg(ACC, reg, false, size);
                        self.a.shift_ri_sized(host_op, ACC, count as u8, size);
                        self.write_reg(reg, false, size, ACC);
                    }
                    self.stored_flags = None;
                    return;
                }
                None if size >= 4 => {
                    self.pending_flags = None;
                    self.stored_flags = None;
                    self.shift_register_by_cl(host_op, reg, size);
                    return;
                }
                None => {}
            }
        }
        // The flags a rotate keeps are in the record before.
        self.flush_flags();
        let (carry, overflow) = (SCRATCH_C, VALUE);
        // A byte or word is copied into every byte or word of the doubleword, which the host
        // then rotates as 32 bits: by any count up to 31 (the masked narrow count) that leaves
        // the narrow rotation by count modulo the width in the low bits, all that the store and
        // the flag bits read.
        let rotation_bits = bits.max(u32::BITS as u8);
        self.load_dst(insn, dst, ACC, size, next, insn_index, rip);
        if size < 4 {
            self.a.ext_rr(ACC, ACC, size, false);
            let mut copied = bits;
            while copied < rotation_bits {
                self.a.mov_rr(carry, ACC, false);
                self.a.shift_ri(SHL, carry, copied, false);
                self.a.alu_rr(OR, ACC, carry, false);
                copied *= 2;
            }
        }
        let zero_count = self.a.label();
        let merge = self.a.label();
        match count {
            // A 16-bit rotation by 8 either way swaps the two bytes: bswap swaps them in both
            // copies of the word, and the shift brings the upper copy down.
            Some(BYTE_SWAP_ROTATE_COUNT) if size == 2 => {
                self.a.bswap_r(ACC, false);
                self.a.shift_ri(SHR, ACC, 16, false);
            }
            Some(count) => self.a.shift_ri(host_op, ACC, count as u8, is64),
            None => {
                self.ld_gpr(OPERAND, GUEST_RCX);
                self.a.test_ri(OPERAND, rotation_bits as i32 - 1, false);
                self.a.jcc(E, zero_count);
                self.a.shift_cl(host_op, ACC, is64);
            }
        }
        // left: CF = the new low bit, OF = new msb ^ CF; right: CF = the new msb, OF = new msb ^
        // the bit below it
        let (carry_bit, other_bit) = if left {
            (0, bits - 1)
        } else {
            (bits - 1, bits - 2)
        };
        for (register, bit) in [(carry, carry_bit), (overflow, other_bit)] {
            self.a.mov_rr(register, ACC, true);
            if bit != 0 {
                self.a.shift_ri(SHR, register, bit, true);
            }
            self.a.alu_ri(AND, register, 1, false);
        }
        self.a.alu_rr(XOR, overflow, carry, false);
        const _: () = assert!(CF_OF_MASK == 3 && SHIFT_APPLIED == 4);
        self.a
            .lea(OPERAND, mem_idx(carry, overflow, 1, SHIFT_APPLIED));
        if count.is_none() {
            self.a.jmp(merge);
            self.a.bind(zero_count);
            self.a.alu_rr(XOR, OPERAND, OPERAND, false);
            self.a.bind(merge);
        }
        self.store_dst(dst, size);
        if merge_flags {
            let unchanged = self.a.label();
            if count.is_none() {
                self.a.test_ri(OPERAND, SHIFT_APPLIED, false);
                self.a.jcc(E, unchanged);
            }
            let helper = self.a.label();
            self.merge_rotate_flags_inline(helper, unchanged);
            self.a.bind(helper);
            self.a.mov_rr(ARGS[1], OPERAND, false);
            self.a.alu_ri(AND, ARGS[1], CF_OF_MASK, false);
            self.call_pure(self.addrs.rotate_flags);
            self.a.bind(unchanged);
        }
        self.stored_flags = None;
        self.live = false;
    }

    /// Loads the r/m operand of a VEX BMI instruction into `ACC`, zero-extended. The memory
    /// operand comes first: its slow path calls a helper that clobbers every scratch register.
    fn bmi_source(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        self.bmi_source_to(ACC, insn, next, insn_index, rip);
    }

    /// `bmi_source` into `result`, `ACC` or what `gpr_target` gave.
    fn bmi_source_to(&mut self, result: u8, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        if insn.md == MODRM_MOD_REGISTER {
            if pinned_host(insn.rm) != Some(result) {
                self.in_place(|generator| {
                    generator.read_reg(result, insn.rm, false, insn.opsize);
                });
            }
        } else {
            let address = self.operand_address(insn, next);
            self.mem_load(address, result, insn.opsize, false, insn_index, rip);
        }
    }

    /// The r/m operand of a BMI instruction where the host's own can take it: the guest register
    /// where it is, or a memory operand in `ACC`.
    fn bmi_operand(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) -> Source {
        if insn.md == MODRM_MOD_REGISTER {
            return match pinned_host(insn.rm) {
                Some(host) => Source::Register(host),
                None => Source::Memory(register_slot(insn.rm, false)),
            };
        }
        self.bmi_source(insn, next, insn_index, rip);
        Source::Register(ACC)
    }

    /// The host BMI instruction `op` at `size`: ModRM.reg `d`, vvvv `v`.
    fn bmi_on_host(&mut self, op: VexOp, size: u8, d: u8, v: u8, source: Source) {
        let op = VexOp { w: size == 8, ..op };
        self.a.write_pinned(|a| match source {
            Source::Register(s) => a.bmi_rr(op, d, v, s),
            Source::Memory(m) => a.bmi_rm(op, d, v, m),
        });
    }

    /// An instruction of BMI1 or BMI2 as itself: `destination` = `op` of the r/m operand and guest
    /// register `other`, if it has one. With `flags`, those the host leaves right and the record
    /// has: the result's with `carry`. False with nothing emitted where the host lacks it.
    #[allow(clippy::too_many_arguments)]
    fn bmi_natively(
        &mut self,
        insn: &Insn,
        op: VexOp,
        destination: u8,
        other: Option<u8>,
        flags: Option<BmiFlags>,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        if !self.addrs.vector_features.bmi {
            return false;
        }
        let source = self.bmi_operand(insn, next, insn_index, rip);
        let other = other.map_or(0, |reg| self.guest_register(reg, OPERAND));
        if flags.is_some() {
            // Nothing can fault any more, and these replace the record.
            self.pending_flags = None;
            self.stored_flags = None;
        }
        let target = self.gpr_target(destination);
        self.bmi_on_host(op, insn.opsize, target.unwrap_or(ACC), other, source);
        if target.is_none() {
            self.st_gpr(destination, ACC);
        }
        self.bmi_flags(destination, insn.opsize, flags, insn_index);
        true
    }

    /// The flags of a BMI instruction the host just ran, whose result is in guest register `result`.
    /// The host leaves PF and AF undefined, which the record defines.
    fn bmi_flags(&mut self, result: u8, size: u8, flags: Option<BmiFlags>, insn_index: u32) {
        let Some(flags) = flags else {
            return;
        };
        let index = insn_index as usize;
        let dead = flags_dead_after(self.insns, index);
        let replaced = !dead && self.record_replaced_later(index);
        self.host_flags_now_hold(CF | ZF | SF | OF);
        let (lazy_op, source) = match flags {
            BmiFlags::Logic => (LazyFlagsOp::Logic, FlagOperand::Imm(0)),
            BmiFlags::Carry => {
                if !dead {
                    self.a.setcc_m(B, mem(RSP, FLAG_CARRY_SLOT));
                }
                (LazyFlagsOp::SzpCfOf, FlagOperand::Carry)
            }
        };
        self.record_flags(
            dead,
            replaced,
            PendingFlags {
                lazy_op,
                size,
                result: PendingResult::Value(FlagOperand::Guest(result)),
                source,
            },
        );
    }

    /// shlx/shrx/sarx: ModRM.reg = r/m shifted by the count in vvvv, modulo the width, which is
    /// what the host shift by CL does. No flags.
    fn bmi_shift(&mut self, insn: &Insn, host_op: u8, next: u64, insn_index: u32, rip: u64) {
        let host = match host_op {
            SHL => BMI_SHLX,
            SHR => BMI_SHRX,
            _ => BMI_SARX,
        };
        let count = Some(insn.vex_v);
        if self.bmi_natively(insn, host, insn.reg, count, None, next, insn_index, rip) {
            return;
        }
        // The count is read after the source, whose slow path clobbers `OPERAND`.
        let target = if insn.vex_v == insn.reg {
            None
        } else {
            self.gpr_target(insn.reg)
        };
        let result = target.unwrap_or(ACC);
        self.bmi_source_to(result, insn, next, insn_index, rip);
        self.ld_gpr(OPERAND, insn.vex_v);
        self.a
            .write_pinned(|a| a.shift_cl(host_op, result, insn.opsize == 8));
        if target.is_none() {
            self.st_gpr(insn.reg, ACC);
        }
        // The shift clobbered the host flags.
        self.live = false;
    }

    /// What `memory_rmw` does for `insn`, if it is one of the read-modify-writes it handles (at
    /// any prefix: the caller checks LOCK and the operand size).
    fn memory_rmw_op(insn: &Insn) -> Option<RmwOp> {
        let size = rmw_operand_size(insn);
        let alu = |alu_op: u8| matches!(alu_op, ALU_ADD | ALU_OR | ALU_AND | ALU_SUB | ALU_XOR);
        match insn.op {
            // add/or/and/sub/xor r/m8, r8 and r/m, r
            0x00 | 0x08 | 0x20 | 0x28 | 0x30 | 0x01 | 0x09 | 0x21 | 0x29 | 0x31 => {
                Some(RmwOp::Alu((insn.op >> 3) as u8, Self::reg_src(insn, size)))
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
                insn.imm as u8 & (8 * insn.opsize - 1),
            )),
            _ => None,
        }
    }

    /// One movs, stos, lods, cmps or scas without a rep prefix in 64-bit code
    /// (`helpers::inline_long_string`): [rsi] is read and [rdi] written or read through the TLB,
    /// then RSI/RDI move up by the element size. Under EFLAGS.DF (read at run time: `cld` and
    /// `std` do not end a block) the interpreter runs it. Every access happens before either
    /// register moves, so a fault leaves them as they were. cmps compares [rsi] with [rdi] and
    /// scas the accumulator with [rdi], as a sub whose result is dropped; it runs last, so the
    /// host flags mirror the guest's for a following jcc.
    fn long_string(&mut self, insn: &Insn, insn_index: u32, rip: u64) {
        const _: () = assert!(pinned_host(GUEST_RSI).is_some() && pinned_host(GUEST_RDI).is_some());
        let size = string_element_size(insn);
        let source = Self::register_address(GUEST_RSI, 0);
        let destination = Self::register_address(GUEST_RDI, 0);
        if matches!(insn.op, 0xa6 | 0xa7 | 0xae | 0xaf) {
            // The interpreter's flags are not where the inline code has them: that way ends the
            // block.
            let backwards = self.exec_and_leave(insn_index, rip);
            self.branch_if_backwards(backwards);
            let reads_source = matches!(insn.op, 0xa6 | 0xa7);
            if reads_source {
                // [rdi] first, as the interpreter reads them. It waits in the frame while the
                // second load's slow path clobbers the scratch registers.
                self.mem_load(destination, VALUE, size, false, insn_index, rip);
                self.a.st(mem(RSP, CARRY_IN_SLOT), VALUE, 8);
                self.mem_load(source, VALUE, size, false, insn_index, rip);
                self.a.mov_rr(ACC, VALUE, true);
                self.a.ld(OPERAND, mem(RSP, CARRY_IN_SLOT));
                self.step_register(GUEST_RSI, size);
            } else {
                self.mem_load(destination, OPERAND, size, false, insn_index, rip);
                self.read_reg(ACC, GUEST_RAX, false, size);
            }
            self.step_register(GUEST_RDI, size);
            self.a.alu_rr_sized(SUB, ACC, OPERAND, size);
            self.store_lazy_op(LazyFlagsOp::Sub, size, false);
            return;
        }
        let stores = matches!(insn.op, 0xaa | 0xab);
        // A load whose store then missed must not be made twice (a device), so the way out of
        // movs starts before both.
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.branch_if_backwards(slow);
        if matches!(insn.op, 0xac | 0xad) {
            self.mem_load(source, VALUE, size, false, insn_index, rip);
            self.write_reg(GUEST_RAX, false, size, VALUE);
            self.step_register(GUEST_RSI, size);
        } else {
            let value = if stores {
                self.guest_register(GUEST_RAX, VALUE)
            } else {
                let source = self.probe_operand(source, size, TLB_TAG_READ, slow);
                self.a.ld_ext(VALUE, source, size, false);
                VALUE
            };
            let destination = self.probe_operand(destination, size, TLB_TAG_WRITE, slow);
            self.a.st(destination, value, size);
            if !stores {
                self.step_register(GUEST_RSI, size);
            }
            self.step_register(GUEST_RDI, size);
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// To `backwards` if EFLAGS.DF is set.
    fn branch_if_backwards(&mut self, backwards: Label) {
        const DF_BYTE: i32 = DF.trailing_zeros() as i32 / 8;
        self.a
            .test_m8_imm(mem(CPU, EFLAGS + DF_BYTE), (DF >> (8 * DF_BYTE)) as u8);
        self.a.jcc(NE, backwards);
        self.live = false;
    }

    /// Moves guest register `reg`, a pinned one, up by `step`. Leaves the host flags alone.
    fn step_register(&mut self, reg: u8, step: u8) {
        let host = self.gpr_target(reg).expect("a pinned register");
        self.a.write_pinned(|a| a.lea(host, mem(host, step as i32)));
    }

    /// `rep movs` and `rep stos` (`helpers::inline_rep_string`) whose rcx elements all lie in
    /// the current destination page (and source page): through TLB hits, by the host's own
    /// `rep movs`/`rep stos`, which copies an overlap the way the guest's does. A write-tag hit
    /// means a RAM page with no translated code that the dirty log has seen (`Cpu::translate`).
    /// rcx = 0 does nothing; DF set, a TLB miss, or more elements than the page holds or
    /// `INLINE_REP_MAX_BYTES` allows go whole to `helper_exec`, so the interpreter's slices stay
    /// where they would be (`Gen::rep_string` on aarch64 says why).
    /// Each element is one iteration in `icount` and `pmu.unretired`, as `Cpu::string_iterations` counts.
    /// The host string instruction uses rsi, rcx and rax, all scratch here (`SCRATCH_A`,
    /// `OPERAND`, `ACC`), and rdi, whose guest register waits in the frame meanwhile; generated
    /// code runs with DF clear.
    fn rep_string(&mut self, insn: &Insn, insn_index: u32, rip: u64) {
        let size = string_element_size(insn);
        let shift = size.trailing_zeros() as u8;
        let copies = matches!(insn.op, 0xa4 | 0xa5);
        // The TLB probes use `SCRATCH_A`, `SCRATCH_C` and `ADDR`; the destination pointer waits
        // in the frame, the source pointer in `ADDR`.
        let (room, elements) = (ACC, VALUE);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        let done = self.a.label();
        self.read_reg(OPERAND, GUEST_RCX, false, 8);
        self.a.test_rr(OPERAND, OPERAND, true);
        self.a.jcc(E, done);
        self.a.ld(SCRATCH_C, mem(CPU, EFLAGS));
        self.a.test_ri(SCRATCH_C, DF as i32, true);
        self.a.jcc(NE, slow);
        // The room left in each page, in bytes, then in whole elements: rcx must fit.
        self.read_reg(ADDR, GUEST_RDI, false, 8);
        self.page_room(room);
        // In a direct block nothing here but the `rep` itself accesses the operands.
        self.host_probe(1, TLB_TAG_WRITE, slow);
        self.a.st(mem(RSP, REP_DESTINATION_SLOT), ADDR, 8);
        if copies {
            self.read_reg(ADDR, GUEST_RSI, false, 8);
            self.page_room(elements);
            self.host_probe(1, TLB_TAG_READ, slow);
            self.a.alu_rr(CMP, elements, room, true);
            self.a.cmov_rr(B, room, elements, true);
        }
        self.a.mov_imm(SCRATCH_C, INLINE_REP_MAX_BYTES);
        self.a.alu_rr(CMP, SCRATCH_C, room, true);
        self.a.cmov_rr(B, room, SCRATCH_C, true);
        if shift > 0 {
            self.a.shift_ri(SHR, room, shift, true);
        }
        self.a.alu_rr(CMP, room, OPERAND, true);
        self.a.jcc(B, slow);
        let count_elements = |a: &mut Asm, elements: u8| {
            a.alu_mr(ADD, mem(RSP, ICOUNT_SLOT), elements);
            a.alu_mr(ADD, mem(CPU, PMU_UNRETIRED), elements);
        };
        let direct = self.addrs.direct;
        if !direct {
            count_elements(&mut self.a, OPERAND);
        }
        self.a.mov_rr(elements, OPERAND, true);
        if copies {
            self.a.mov_rr(SCRATCH_A, ADDR, true);
        } else {
            self.read_reg(ACC, GUEST_RAX, false, 8);
        }
        self.a.st(mem(RSP, REP_SAVED_RDI_SLOT), RDI, 8);
        let undo = direct.then(|| self.a.label());
        if let Some(undo) = undo {
            self.fault_undos.push(FaultUndo::RestoreRdi(undo, slow));
        }
        self.a.write_pinned(|a| {
            a.ld(RDI, mem(RSP, REP_DESTINATION_SLOT));
            let start = a.code.len();
            a.rep_string(if copies { 0xa4 } else { 0xaa }, size);
            if let Some(undo) = undo {
                a.note_fault(start, mem(RDI, 0).guarded(undo));
            }
            a.ld(RDI, mem(RSP, REP_SAVED_RDI_SLOT));
        });
        if direct {
            count_elements(&mut self.a, elements);
        }
        if shift > 0 {
            self.a.shift_ri(SHL, elements, shift, true);
        }
        let advance = |generator: &mut Self, reg: u8| {
            generator.read_reg(SCRATCH_C, reg, false, 8);
            generator.a.alu_rr(ADD, SCRATCH_C, elements, true);
            generator.write_reg(reg, false, 8, SCRATCH_C);
        };
        advance(self, GUEST_RDI);
        if copies {
            advance(self, GUEST_RSI);
        }
        // The host's rep left rcx at zero.
        self.write_reg(GUEST_RCX, false, 8, OPERAND);
        self.a.bind(done);
        self.a.bind(resume);
        self.live = false;
    }

    /// The bytes from the guest address in `ADDR` to the end of its page, into `dst`.
    fn page_room(&mut self, dst: u8) {
        const PAGE_BYTES: u64 = 1 << PAGE_SHIFT;
        self.a.mov_rr(SCRATCH_C, ADDR, true);
        self.a.alu_ri(AND, SCRATCH_C, !PAGE_MASK, true);
        self.a.mov_imm(dst, PAGE_BYTES);
        self.a.alu_rr(SUB, dst, SCRATCH_C, true);
    }

    /// A read-modify-write of the 4- or 8-byte memory operand of `insn`, atomic: the host's own
    /// locked instruction on the host address the TLB gives (`lock xadd`, `lock cmpxchg`,
    /// `xchg`), or for the rest a `lock cmpxchg` loop that recomputes the new value until no
    /// other vCPU wrote the location in between. The loop is what leaves the new value in a
    /// register for the lazy flag record, which the host's `lock add` and friends would not. A
    /// misaligned operand (a split lock, which raises #DB under DEBUGCTL.BLD, as Linux sets it)
    /// and a TLB miss go to the interpreter, which does the locked access its own way.
    fn memory_rmw(&mut self, insn: &Insn, op: RmwOp, next: u64, insn_index: u32, rip: u64) {
        let size = rmw_operand_size(insn);
        let is64 = size == 8;
        let (named, named_high) = Self::named_register(insn, insn.reg, size);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        if matches!(op, RmwOp::BitTest(..)) {
            // Only CF changes, in `Cpu::eflags` (see `bit_test`).
            self.materialize_flags();
        }
        if matches!(op, RmwOp::Inc | RmwOp::Dec) {
            // The CF they keep; it may call a helper, so it comes first, and waits in the frame
            // while the access uses every scratch register.
            self.condition_to_register(CONDITION_BELOW as u8, OPERAND);
            self.a.st(mem(RSP, CARRY_IN_SLOT), OPERAND, 8);
        }
        self.ea(insn, next);
        if size > 1 {
            self.a.test_ri(ADDR, size as i32 - 1, true);
            self.a.jcc(NE, slow);
        }
        let host = self.host_probe(size, TLB_TAG_WRITE, slow);
        match op {
            RmwOp::Alu(_, Src::Imm(immediate)) => self.a.mov_imm(OPERAND, immediate),
            RmwOp::Alu(_, Src::Reg(reg, high)) => self.read_reg(OPERAND, reg, high, size),
            RmwOp::Xadd | RmwOp::Xchg | RmwOp::Cmpxchg => {
                self.read_reg(OPERAND, named, named_high, size)
            }
            _ => {}
        }
        match op {
            RmwOp::Xchg => {
                self.a.xchg_mr(host, OPERAND, size);
                self.write_reg(named, named_high, size, OPERAND);
            }
            RmwOp::Xadd => {
                // OPERAND becomes the old value; the sum is recomputed for the flag record,
                // whose second operand is the register's value.
                self.a.mov_rr(VALUE, OPERAND, true);
                self.a.lock_xadd_mr(host, OPERAND, size);
                self.write_reg(named, named_high, size, OPERAND);
                self.a.mov_rr(ACC, OPERAND, true);
                self.a.alu_rr_sized(ADD, ACC, VALUE, size);
                self.a.mov_rr(OPERAND, VALUE, true);
                self.store_lazy_op(LazyFlagsOp::Add, size, true);
            }
            RmwOp::Cmpxchg => {
                // rAX ends up holding the old value whether or not it matched; the flags are
                // those of `accumulator - old`.
                let accumulator = VALUE;
                self.read_reg(ACC, GUEST_RAX, false, size);
                self.a.mov_rr(accumulator, ACC, true);
                self.a.lock_cmpxchg_mr(host, OPERAND, size);
                let equal = self.a.label();
                self.a.jcc(E, equal);
                self.write_reg(GUEST_RAX, false, size, ACC);
                self.a.bind(equal);
                self.a.mov_rr(OPERAND, ACC, true);
                self.a.mov_rr(ACC, accumulator, true);
                self.a.alu_rr_sized(SUB, ACC, OPERAND, size);
                self.store_lazy_op(LazyFlagsOp::Sub, size, true);
            }
            RmwOp::Alu(..) | RmwOp::Inc | RmwOp::Dec | RmwOp::BitTest(..) => {
                // The old value into rAX, the new one into VALUE, then swapped in only if the
                // location still holds the old value.
                let retry = self.a.label();
                self.a.bind(retry);
                self.a.ld_ext(ACC, host, size, false);
                self.a.mov_rr(VALUE, ACC, true);
                match op {
                    RmwOp::Alu(alu_op, _) => self.a.alu_rr_sized(alu_op, VALUE, OPERAND, size),
                    RmwOp::Inc => self.a.alu_ri(ADD, VALUE, 1, is64),
                    RmwOp::Dec => self.a.alu_ri(SUB, VALUE, 1, is64),
                    RmwOp::BitTest(operation, bit) => self.a.bit_op_ri(operation, VALUE, bit, is64),
                    _ => unreachable!(),
                }
                self.a.lock_cmpxchg_mr(host, VALUE, size);
                self.a.jcc(NE, retry);
                match op {
                    RmwOp::Alu(alu_op, _) => {
                        self.a.mov_rr(ACC, VALUE, true);
                        let lazy = match alu_op {
                            ALU_ADD => LazyFlagsOp::Add,
                            ALU_SUB => LazyFlagsOp::Sub,
                            _ => LazyFlagsOp::Logic,
                        };
                        self.store_lazy_op(lazy, size, true);
                    }
                    RmwOp::Inc | RmwOp::Dec => {
                        self.a.mov_rr(ACC, VALUE, true);
                        if size < 4 {
                            // The 32-bit increment carried past a byte or word.
                            self.a.ext_rr(ACC, ACC, size, false);
                        }
                        self.a.ld(OPERAND, mem(RSP, CARRY_IN_SLOT));
                        let lazy = if matches!(op, RmwOp::Inc) {
                            LazyFlagsOp::Inc
                        } else {
                            LazyFlagsOp::Dec
                        };
                        self.store_lazy_op(lazy, size, true);
                    }
                    RmwOp::BitTest(_, bit) => {
                        let carry = SCRATCH_C;
                        self.a.bt_ri(ACC, bit, is64);
                        self.a.setcc(B, carry);
                        self.a.ext_rr(carry, carry, 1, false);
                        self.replace_carry(carry);
                    }
                    _ => unreachable!(),
                }
            }
        }
        self.a.bind(resume);
        // The interpreter fallback joins here with the host flags clobbered.
        self.live = false;
    }

    /// Replaces CF in `Cpu::eflags` (already materialized) with `carry`, 0 or 1.
    fn replace_carry(&mut self, carry: u8) {
        // CF is bit 0, so the 0/1 carry ORs straight in.
        const { assert!(CF == 1) };
        self.a.alu_mi(AND, mem(CPU, EFLAGS), !(CF as i32));
        self.a.alu_mr(OR, mem(CPU, EFLAGS), carry);
    }

    /// Branches to `slow` while an SVM guest runs (its host may intercept the instruction).
    fn exit_to_interpreter_in_svm_guest(&mut self, slow: Label) {
        self.a.ld(SCRATCH_A, mem(CPU, SVM_GUEST));
        self.a.test_rr(SCRATCH_A, SCRATCH_A, true);
        self.a.jcc(NE, slow);
    }

    /// pause: nothing with one vCPU; with more, `helper_pause` (which may ask the block to end,
    /// so it is followed by the self-modifying-code exit check). In an SVM guest the interpreter
    /// runs it: the intercept and its pause filter.
    fn pause(&mut self, insn_index: u32, next: u64, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.exit_to_interpreter_in_svm_guest(slow);
        self.a.cmp_m8_imm(mem(CPU, MULTI), 0);
        self.a.jcc(E, resume);
        self.call(self.addrs.pause);
        self.a.bind(resume);
        self.smc_check(insn_index, next);
        self.live = false;
    }

    /// rdtsc: edx:eax = the TSC, from `helper_rdtsc` after paying the block's instructions so
    /// far (the virtual clock is the instruction count); rdtscp (`with_aux`) also loads ecx
    /// from IA32_TSC_AUX. CR4.TSD above CPL 0 (#GP) and an SVM guest go to the interpreter.
    fn rdtsc(&mut self, index: usize, with_aux: bool, insn_index: u32, rip: u64) {
        self.prepay(index);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        let any_cpl = self.a.label();
        self.exit_to_interpreter_in_svm_guest(slow);
        self.a.ld(SCRATCH_A, mem(CPU, CR4));
        self.a.test_ri(SCRATCH_A, CR4_TSD as i32, true);
        self.a.jcc(E, any_cpl);
        self.a.cmp_m8_imm(mem(CPU, CPL), 0);
        self.a.jcc(NE, slow);
        self.a.bind(any_cpl);
        self.call(self.addrs.rdtsc);
        self.a.mov_rr(ADDR, ACC, true);
        self.a.shift_ri(SHR, ADDR, 32, true);
        self.a.mov_rr(ACC, ACC, false);
        self.st_gpr(GUEST_RAX, ACC);
        self.st_gpr(GUEST_RDX, ADDR);
        if with_aux {
            self.a.ld_ext(VALUE, mem(CPU, TSC_AUX), 4, false);
            self.st_gpr(GUEST_RCX, VALUE);
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// rdpkru: eax = PKRU, edx = 0. Without CR4.PKE (#UD) or with ecx not zero (#GP) the
    /// interpreter runs it.
    fn rdpkru(&mut self, insn_index: u32, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.a.ld(SCRATCH_A, mem(CPU, CR4));
        self.a.test_ri(SCRATCH_A, CR4_PKE as i32, true);
        self.a.jcc(E, slow);
        self.read_reg(SCRATCH_A, GUEST_RCX, false, 4);
        self.a.test_rr(SCRATCH_A, SCRATCH_A, false);
        self.a.jcc(NE, slow);
        self.a.ld_ext(VALUE, mem(CPU, PKRU), 4, false);
        self.st_gpr(GUEST_RAX, VALUE);
        self.a.mov_imm(VALUE, 0);
        self.st_gpr(GUEST_RDX, VALUE);
        self.a.bind(resume);
        self.live = false;
    }

    /// pushf: the flags with RF and VM clear, pushed as 8 bytes. The arithmetic flags are
    /// materialized first. An SVM guest goes to the interpreter (its host may intercept pushf).
    fn pushf(&mut self, insn_index: u32, next: u64, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.exit_to_interpreter_in_svm_guest(slow);
        self.materialize_flags();
        self.a.ld(VALUE, mem(CPU, EFLAGS));
        self.a.alu_ri(AND, VALUE, !(PUSHF_CLEARED as i32), true);
        self.push_value(StoredValue::Register(VALUE), insn_index, next, rip);
        self.a.bind(resume);
        self.live = false;
    }

    /// mov from CR0, CR2, CR3, CR4 or CR8 in 64-bit code. Above CPL 0 (#GP) and in an SVM guest (its
    /// host may intercept it) the interpreter runs it.
    fn read_control_register(&mut self, insn: &Insn, insn_index: u32, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.a.cmp_m8_imm(mem(CPU, CPL), 0);
        self.a.jcc(NE, slow);
        self.exit_to_interpreter_in_svm_guest(slow);
        if insn.reg == CR8 {
            self.a.ld(VALUE, mem(CPU, TASK_PRIORITY_ADDRESS));
            self.a.ld_ext(VALUE, mem(VALUE, 0), 1, false);
            self.a.shift_ri(SHR, VALUE, CR8_TPR_SHIFT as u8, false);
        } else {
            self.a
                .ld(VALUE, mem(CPU, control_register_offset(insn.reg) as i32));
        }
        self.st_gpr(insn.rm, VALUE);
        self.a.bind(resume);
        self.live = false;
    }

    /// mov to CR8 in 64-bit code that keeps or raises the task priority. Lowering it goes to the
    /// interpreter, which stops the block if that lets an interrupt through, and so do reserved
    /// bits (#GP), CPL above 0 and an SVM guest (an intercept or the virtual TPR).
    fn write_task_priority(&mut self, insn: &Insn, insn_index: u32, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.a.cmp_m8_imm(mem(CPU, CPL), 0);
        self.a.jcc(NE, slow);
        self.exit_to_interpreter_in_svm_guest(slow);
        self.ld_gpr(VALUE, insn.rm);
        self.a.alu_ri(CMP, VALUE, CR8_MASK as i32 + 1, true);
        self.a.jcc(AE, slow);
        self.a.shift_ri(SHL, VALUE, CR8_TPR_SHIFT as u8, false);
        self.a.ld(ADDR, mem(CPU, TASK_PRIORITY_ADDRESS));
        self.a.ld_ext(OPERAND, mem(ADDR, 0), 1, false);
        self.a.alu_rr(CMP, VALUE, OPERAND, false);
        self.a.jcc(B, slow);
        self.a.st(mem(ADDR, 0), VALUE, 1);
        self.a.bind(resume);
        self.live = false;
    }

    /// sti at CPL <= IOPL: nothing when IF is set, else `helper_sti`, which may ask the block to
    /// end here (the exit check follows). Above IOPL (#GP, or VME/PVI's virtual flag) the
    /// interpreter runs it.
    fn sti(&mut self, insn_index: u32, next: u64, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        let (flags, iopl, cpl) = (SCRATCH_A, VALUE, SCRATCH_C);
        self.a.ld(flags, mem(CPU, EFLAGS));
        self.a.mov_rr(iopl, flags, true);
        self.a.shift_ri(SHR, iopl, IOPL_SHIFT, true);
        self.a.alu_ri(AND, iopl, IOPL_MASK, true);
        self.a.ld_ext(cpl, mem(CPU, CPL), 1, false);
        self.a.alu_rr(CMP, cpl, iopl, true);
        self.a.jcc(CONDITION_ABOVE, slow);
        self.a.test_ri(flags, IF as i32, true);
        self.a.jcc(NE, resume);
        let last = insn_index as usize + 1 == self.insns.len();
        self.a
            .mov_imm(ARGS[1], if last { STI_ENDS_BLOCK } else { 0 });
        self.call(self.addrs.sti);
        self.a.bind(resume);
        self.smc_check(insn_index, next);
        self.live = false;
    }

    /// kortest (`or`) and ktest k1, k2 at 8, 16, 32 or 64 bits (66 and VEX.W pick the width):
    /// ZF and CF from the opmask registers, the other arithmetic flags clear, written straight
    /// into `Cpu::eflags` with `lazy_op` set to `Eflags`. Behind the AVX-512 state gate.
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
        let (first, second, zero, carry, flags) = (ACC, OPERAND, SCRATCH_C, ADDR, SCRATCH_A);
        let opmask = |reg: u8| {
            mem(
                CPU,
                OPMASK + OPMASK_SIZE * (reg & OPMASK_REGISTER_MASK) as i32,
            )
        };
        self.a.ld(first, opmask(insn.reg));
        self.a.ld(second, opmask(insn.rm));
        self.a.mov_imm(VALUE, full);
        if bits < 64 {
            self.a.alu_rr(AND, first, VALUE, true);
            self.a.alu_rr(AND, second, VALUE, true);
        }
        if or {
            // ZF: k1 | k2 is zero; CF: it is all ones
            self.a.alu_rr(OR, first, second, true);
            self.a.setcc(E, zero);
            self.a.alu_rr(CMP, first, VALUE, true);
            self.a.setcc(E, carry);
        } else {
            // ZF: k1 & k2 is zero; CF: !k1 & k2 is
            self.a.mov_rr(SCRATCH_A, first, true);
            self.a.alu_rr(AND, SCRATCH_A, second, true);
            self.a.setcc(E, zero);
            self.a.not_r(first, 8);
            self.a.alu_rr(AND, first, second, true);
            self.a.setcc(E, carry);
        }
        self.a.ext_rr(zero, zero, 1, false);
        self.a.ext_rr(carry, carry, 1, false);
        self.a.shift_ri(SHL, zero, ZF.trailing_zeros() as u8, false);
        self.a.ld(flags, mem(CPU, EFLAGS));
        self.a.alu_ri(AND, flags, !(ARITH as i32), true);
        self.a.alu_rr(OR, flags, zero, true);
        // CF is bit 0.
        const { assert!(CF == 1) };
        self.a.alu_rr(OR, flags, carry, true);
        self.a.st(mem(CPU, EFLAGS), flags, 8);
        self.a.mov_imm(VALUE, LazyFlagsOp::Eflags as u64);
        self.a.st(mem(CPU, LAZY_OP), VALUE, 1);
        self.a.bind(resume);
        self.live = false;
    }

    /// cmpxchg16b: rdx:rax against the 16 aligned bytes; equal, they become rcx:rbx and ZF is
    /// set, else rdx:rax takes them and ZF is clear (the only flag that changes, so the flags
    /// are materialized first). The host's own `lock cmpxchg16b` on the host address; a
    /// misaligned operand (#GP) and a TLB miss go to the interpreter, and so does an aligned one
    /// that is not in host memory, where the instruction would fault. The host instruction
    /// takes the new low half in rbx, which is `CPU`: it changes places with the pinned guest rbx
    /// meanwhile, and nothing between the two exchanges may use `CPU` or guest rbx.
    fn cmpxchg16b(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        const _: () = assert!(CPU == RBX);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        let (host, zero, flags) = (SCRATCH_A, SCRATCH_C, VALUE);
        self.materialize_flags();
        self.ea(insn, next);
        self.a.test_ri(ADDR, CMPXCHG16B_BYTES as i32 - 1, true);
        self.a.jcc(NE, slow);
        self.host_probe(CMPXCHG16B_BYTES, TLB_TAG_WRITE, slow);
        let mut operand = mem(host, 0);
        if self.addrs.direct {
            let undo = self.a.label();
            self.fault_undos.push(FaultUndo::ExchangeRbx(undo, slow));
            operand = operand.guarded(undo);
        }
        self.a.test_ri(ADDR, CMPXCHG16B_BYTES as i32 - 1, false);
        self.a.jcc(NE, slow);
        self.a.mov_rr(host, ADDR, true);
        self.ld_gpr(RAX, GUEST_RAX);
        self.ld_gpr(RDX, GUEST_RDX);
        self.ld_gpr(RCX, GUEST_RCX);
        self.a.write_pinned(|a| {
            a.xchg_rr(RBX, HOST_OF_GUEST_RBX);
            a.lock_cmpxchg16b(operand);
            a.xchg_rr(RBX, HOST_OF_GUEST_RBX);
        });
        self.a.setcc(E, zero);
        let equal = self.a.label();
        self.a.jcc(E, equal);
        self.st_gpr(GUEST_RAX, RAX);
        self.st_gpr(GUEST_RDX, RDX);
        self.a.bind(equal);
        self.a.ext_rr(zero, zero, 1, false);
        self.a.shift_ri(SHL, zero, ZF.trailing_zeros() as u8, false);
        self.a.ld(flags, mem(CPU, EFLAGS));
        self.a.alu_ri(AND, flags, !(ZF as i32), true);
        self.a.alu_rr(OR, flags, zero, true);
        self.a.st(mem(CPU, EFLAGS), flags, 8);
        self.a.bind(resume);
        self.live = false;
    }

    /// Registers an out-of-line fallback that runs the instruction in the interpreter and comes
    /// back to `resume` (bind it where the inline code ends). Nothing of the instruction may be
    /// committed before a branch to the entry: the interpreter starts it over.
    fn exec_fallback(&mut self, insn_index: u32, rip: u64) -> (Label, Label) {
        let kind = SlowKind::Exec {
            prepaid_insns: self.prepaid_insns,
        };
        self.slow_path(kind, insn_index, rip)
    }

    /// div and idiv r/m at 32 and 64 bits: rdx:rax (edx:eax) by r/m, quotient to rax and
    /// remainder to rdx; the guest flags stay as they are (the interpreter leaves them alone,
    /// which the architecture allows: they are undefined). The host's own division of that width
    /// does the work, but it must never raise #DE in the host. A div does not when its high half is
    /// below the divisor, which is then not zero either; an idiv does not when the high half is
    /// just the sign (compiled code puts `cdq` or `cqo` first) and the divisor is neither 0 nor
    /// -1. The rest goes to the interpreter, which divides or raises the guest's #DE.
    fn divide(&mut self, insn: &Insn, signed: bool, next: u64, insn_index: u32, rip: u64) {
        let size = insn.opsize;
        let is64 = size == 8;
        let scratch = SCRATCH_C;
        // The memory operand first: its slow path clobbers every scratch register.
        let divisor = if insn.md == MODRM_MOD_REGISTER {
            self.guest_register(insn.rm, OPERAND)
        } else {
            let address = self.operand_address(insn, next);
            self.mem_load(address, OPERAND, size, false, insn_index, rip);
            OPERAND
        };
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.ld_gpr(ACC, GUEST_RAX);
        self.ld_gpr(ADDR, GUEST_RDX);
        if signed {
            self.a.mov_rr(scratch, ACC, is64);
            self.a.shift_ri(SAR, scratch, 8 * size - 1, is64);
            self.a.alu_rr(CMP, scratch, ADDR, is64);
            self.a.jcc(NE, slow);
            // divisor + 1 is 1 or 0 for 0 and -1.
            self.a.lea(scratch, mem(divisor, 1));
            self.a.alu_ri(CMP, scratch, 1, is64);
            self.a.jcc(BE, slow);
            self.a.idiv_r(divisor, is64);
        } else {
            self.a.alu_rr(CMP, ADDR, divisor, is64);
            self.a.jcc(AE, slow);
            self.a.div_r(divisor, is64);
        }
        self.st_gpr(GUEST_RAX, ACC);
        self.st_gpr(GUEST_RDX, ADDR);
        self.a.bind(resume);
        self.live = false;
    }

    /// div and idiv r/m8 (ax by r/m8, quotient to al and remainder to ah) and r/m16 (dx:ax by
    /// r/m16, to ax and dx), merged into the registers' other bits by narrow stores; the flags
    /// stay, as in `divide`. The dividend has at most 32 bits, so the host's 64-bit division of
    /// the extended operands cannot raise #DE except for a zero divisor, which goes to the
    /// interpreter together with a quotient outside the operand width.
    fn divide_narrow(
        &mut self,
        insn: &Insn,
        size: u8,
        signed: bool,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (divisor, scratch) = (OPERAND, SCRATCH_C);
        let bits = 8 * size;
        // The memory operand first: its slow path clobbers every scratch register.
        if insn.md == MODRM_MOD_REGISTER {
            let (reg, high) = Self::named_register(insn, insn.rm, size);
            self.read_reg_extended(divisor, reg, high, size, signed);
        } else {
            let address = self.operand_address(insn, next);
            self.mem_load(address, ACC, size, signed, insn_index, rip);
            self.a.mov_rr(divisor, ACC, true);
        }
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        if size == 1 {
            self.read_reg_extended(ACC, GUEST_RAX, false, 2, signed);
        } else {
            // rax = the 32-bit dividend dx:ax, extended
            self.read_reg(ACC, GUEST_RAX, false, 2);
            self.read_reg(scratch, GUEST_RDX, false, 2);
            self.a.shift_ri(SHL, scratch, 16, false);
            self.a.alu_rr(OR, ACC, scratch, false);
            if signed {
                self.a.ext_rr(ACC, ACC, 4, true);
            }
        }
        self.a.test_rr(divisor, divisor, true);
        self.a.jcc(E, slow);
        if signed {
            self.a.cdq(true);
            self.a.idiv_r(divisor, true);
            self.a.ext_rr(scratch, ACC, size, true);
            self.a.alu_rr(CMP, scratch, ACC, true);
            self.a.jcc(NE, slow);
        } else {
            self.a.mov_imm(ADDR, 0);
            self.a.div_r(divisor, true);
            self.a.mov_rr(scratch, ACC, true);
            self.a.shift_ri(SHR, scratch, bits, true);
            self.a.test_rr(scratch, scratch, true);
            self.a.jcc(NE, slow);
        }
        // The host left the quotient in rax and the remainder in rdx.
        if size == 1 {
            self.write_reg(GUEST_RAX, false, 1, ACC);
            self.write_reg(GUEST_RAX, true, 1, ADDR);
        } else {
            self.write_reg(GUEST_RAX, false, 2, ACC);
            self.write_reg(GUEST_RDX, false, 2, ADDR);
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// bt, bts, btr and btc (`operation`, `BIT_TEST`..`BIT_COMPLEMENT`) at 16, 32 and 64 bits:
    /// CF takes the selected bit, which the last three then set, clear or flip; every other flag
    /// stays (the interpreter keeps them; the architecture leaves OF/SF/AF/PF undefined and ZF
    /// alone), so the flags are materialized first and CF is replaced in `Cpu::eflags` once the
    /// store has succeeded. With a register offset into memory the operand is the operand-size
    /// word at the address plus the sign-extended offset divided by the width, rounded down, as
    /// for a bit string. The host instruction then works on a register copy, which takes the
    /// offset modulo the width just as the guest's register form does; a 16-bit operation runs at
    /// 32 bits on the zero-extended word, so its offset is reduced modulo 16 first.
    fn bit_test(
        &mut self,
        insn: &Insn,
        operation: u8,
        immediate_offset: Option<u8>,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let size = insn.opsize;
        let is64 = size == 8;
        let bits = 8 * size as u32;
        let carry = SCRATCH_C;
        if operation == BIT_TEST
            && self.bit_test_after_logic(insn, immediate_offset, insn_index as usize)
        {
            return;
        }
        self.materialize_flags();
        let memory = insn.md != MODRM_MOD_REGISTER;
        if memory {
            let mut address = OperandAddress::Computed;
            if immediate_offset.is_some() {
                address = self.operand_address(insn, next);
            } else {
                self.ea(insn, next);
                // The offset waits in the frame: the load's slow path clobbers every scratch
                // register.
                self.read_reg(SCRATCH_A, insn.reg, false, size);
                if !is64 {
                    self.a.ext_rr(SCRATCH_A, SCRATCH_A, size, true);
                }
                self.a.st(mem(RSP, KEPT_SLOT), SCRATCH_A, 8);
                self.a
                    .shift_ri(SAR, SCRATCH_A, bits.trailing_zeros() as u8, true);
                self.a.lea(
                    ADDR,
                    mem_idx(ADDR, SCRATCH_A, size.trailing_zeros() as u8, 0),
                );
            }
            if operation == BIT_TEST {
                self.mem_load(address, ACC, size, false, insn_index, rip);
            } else {
                self.load_for_store(address, ACC, size, insn_index, rip);
            }
            match immediate_offset {
                Some(offset) => self.a.mov_imm(OPERAND, offset as u64),
                None => self.a.ld(OPERAND, mem(RSP, KEPT_SLOT)),
            }
        } else {
            self.read_reg(ACC, insn.rm, false, size);
            match immediate_offset {
                Some(offset) => self.a.mov_imm(OPERAND, offset as u64),
                None => self.read_reg(OPERAND, insn.reg, false, size),
            }
        }
        if size == 2 {
            self.a.alu_ri(AND, OPERAND, bits as i32 - 1, false);
        }
        self.a.bit_op_rr(operation, ACC, OPERAND, is64);
        self.a.setcc(B, carry);
        self.a.ext_rr(OPERAND, carry, 1, false);
        if operation != BIT_TEST {
            let destination = if memory {
                Dst::Mem
            } else {
                Dst::Reg(insn.rm, false)
            };
            self.store_dst(destination, size);
        }
        self.replace_carry(OPERAND);
        self.live = false;
        if self
            .insns
            .get(insn_index as usize + 1)
            .and_then(condition_code)
            .is_some_and(|cc| condition_reads(cc) == CF)
        {
            self.a.bt_ri(OPERAND, 0, false);
            self.host_flags_now_hold(CF);
        }
    }

    /// bt of a register of 32 or 64 bits where the record before is a logic operation's: that
    /// has CF = OF = AF = 0, so with the new CF it is a `SzpCfOf` record of the same result. False
    /// with nothing emitted elsewhere, where the flags bt keeps have to be worked out.
    fn bit_test_after_logic(&mut self, insn: &Insn, offset: Option<u8>, index: usize) -> bool {
        const _: () = assert!(SZP_CF_OF_SRC_CF_BIT == 0);
        let size = insn.opsize;
        if insn.md != MODRM_MOD_REGISTER || size < 4 {
            return false;
        }
        let pending = match (self.pending_flags, self.stored_flags) {
            (Some(pending), _) if pending.lazy_op == LazyFlagsOp::Logic => Some(pending),
            (None, Some((LazyFlagsOp::Logic, _))) => None,
            _ => return false,
        };
        if pending.is_some_and(|pending| matches!(pending.result, PendingResult::Sub(..))) {
            return false;
        }
        let tested = self.guest_register(insn.rm, ACC);
        match offset {
            Some(offset) => self.a.bt_ri(tested, offset, size == 8),
            None => {
                let offset = self.guest_register(insn.reg, OPERAND);
                self.a.bit_op_rr(BIT_TEST, tested, offset, size == 8);
            }
        }
        self.host_flags_now_hold(CF);
        let outer = self.a.enter_role(Role::FlagRecord);
        match (pending, self.stored_flags) {
            (Some(pending), _) => {
                self.a.setcc_m(B, mem(RSP, FLAG_CARRY_SLOT));
                let replaced = self.record_replaced_later(index);
                self.record_flags(
                    false,
                    replaced,
                    PendingFlags {
                        lazy_op: LazyFlagsOp::SzpCfOf,
                        source: FlagOperand::Carry,
                        ..pending
                    },
                );
            }
            (None, Some((_, size))) => {
                // The result is in `Cpu` already.
                self.a.setcc(B, ACC);
                self.a.ext_rr(ACC, ACC, 1, false);
                self.a.st(mem(CPU, LAZY_SRC), ACC, 8);
                self.a
                    .st_imm_sized(mem(CPU, LAZY_OP), LazyFlagsOp::SzpCfOf as i32, 1);
                self.stored_flags = Some((LazyFlagsOp::SzpCfOf, size));
            }
            _ => unreachable!("checked above"),
        }
        self.a.leave_role(outer);
        true
    }

    /// mulx: vvvv and ModRM.reg get the low and high halves of rdx times r/m, unsigned, guest
    /// flags untouched (the lazy record stays valid; only the host flags are lost). The host
    /// `mul`, by rdx in its own register, leaves the halves in rax and rdx (`ADDR`, free once the operand is loaded). The high
    /// half is stored last, so it wins when both name the same register, as on hardware.
    fn mulx(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        if self.addrs.vector_features.bmi {
            // The host's has rdx (`ADDR`) as its implicit operand too, and may write it: the
            // operand is loaded.
            let source = self.bmi_operand(insn, next, insn_index, rip);
            self.ld_gpr(ADDR, GUEST_RDX);
            let low = self.gpr_target(insn.vex_v);
            let high = self.gpr_target(insn.reg);
            let (low_result, high_result) = (low.unwrap_or(OPERAND), high.unwrap_or(ADDR));
            self.bmi_on_host(BMI_MULX, insn.opsize, high_result, low_result, source);
            if low.is_none() {
                self.st_gpr(insn.vex_v, OPERAND);
            }
            if high.is_none() {
                self.st_gpr(insn.reg, ADDR);
            }
            return;
        }
        self.bmi_source(insn, next, insn_index, rip);
        let multiplier = self.guest_register(GUEST_RDX, OPERAND);
        self.a.mul_r(multiplier, insn.opsize == 8);
        self.st_gpr(insn.vex_v, ACC);
        self.st_gpr(insn.reg, ADDR);
        self.live = false;
    }

    /// Makes `Cpu::eflags` hold the arithmetic flags (`helper_materialize_flags`), unless they
    /// already do (`lazy_op` is `Eflags`, 0, as after the previous adcx). Clobbers every
    /// caller-saved register and the host flags.
    fn materialize_flags(&mut self) {
        let outer = self.a.enter_role(Role::FlagRead);
        self.flush_flags();
        let done = self.a.label();
        self.a
            .cmp_m8_imm(mem(CPU, LAZY_OP), LazyFlagsOp::Eflags as u8);
        self.a.jcc(E, done);
        self.count_transition(Transition::Materialization);
        self.call_pure(self.addrs.materialize_flags);
        self.a.bind(done);
        self.live = false;
        self.a.leave_role(outer);
    }

    /// Puts the guest's CF, or OF with `overflow`, of a chain of adcx and adox in the host's CF.
    fn split_carry_to_host(&mut self, overflow: bool) {
        self.a
            .cmp_m8_imm(mem(RSP, SPLIT_CARRY_SLOTS[overflow as usize]), 1);
    }

    /// adcx (`overflow` false) and adox: ModRM.reg += r/m + CF (OF), and only that flag takes
    /// the carry out, which the host `adc` leaves in its CF either way. Bignum code interleaves
    /// long chains of the two, so the two stay in the frame from one to the next
    /// (`FlagOperand::SplitCarries`) and the flags are materialized once, before the first.
    fn add_carry_chain(
        &mut self,
        insn: &Insn,
        overflow: bool,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let size = if insn.opsize == 8 { 8 } else { 4 };
        let chained = self
            .pending_flags
            .is_some_and(|pending| pending.source == FlagOperand::SplitCarries);
        if !chained {
            self.materialize_flags();
            let outer = self.a.enter_role(Role::FlagRead);
            self.a.ld(RECORD_SCRATCH, mem(CPU, EFLAGS));
            for (slot, flag) in SPLIT_CARRY_SLOTS.into_iter().zip([CF, OF]) {
                self.a
                    .bt_ri(RECORD_SCRATCH, flag.trailing_zeros() as u8, false);
                self.a.setcc_m(AE, mem(RSP, slot));
            }
            self.a.leave_role(outer);
            self.pending_flags = Some(PendingFlags {
                lazy_op: LazyFlagsOp::Eflags,
                size,
                result: PendingResult::Value(FlagOperand::Imm(0)),
                source: FlagOperand::SplitCarries,
            });
        }
        let operand = if insn.md == MODRM_MOD_REGISTER {
            FlagOperand::Guest(insn.rm)
        } else {
            let address = self.operand_address(insn, next);
            self.mem_load(address, OPERAND, size, false, insn_index, rip);
            FlagOperand::Scratch(OPERAND)
        };
        let target = self.gpr_target(insn.reg);
        let result = target.unwrap_or(ACC);
        if target.is_none() {
            self.read_reg(ACC, insn.reg, false, size);
        }
        self.split_carry_to_host(overflow);
        // A 32-bit `adc` zero-extends the sum.
        self.in_place(|generator| {
            generator.alu_with_flag_operand(ADC, result, operand, size);
        });
        self.a
            .setcc_m(AE, mem(RSP, SPLIT_CARRY_SLOTS[overflow as usize]));
        if target.is_none() {
            self.write_reg(insn.reg, false, size, ACC);
        }
        self.live = false;
    }

    /// movd/movq xmm, r/m (`to_vector`: the low 32 or 64 bits, the rest of the 128 cleared and
    /// anything above left alone, as legacy SSE does) or r/m, xmm. A memory operand is one
    /// naturally sized access through the TLB probe; a miss (and the SSE gate failing) runs the
    /// instruction in the interpreter.
    fn movd(&mut self, insn: &Insn, to_vector: bool, next: u64, insn_index: u32, rip: u64) {
        let size: u8 = if insn.opsize == 8 { 8 } else { 4 };
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = XMM + XMM_SIZE * insn.reg as i32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let mut operand = mem(ADDR, 0);
        if memory {
            let tag = if to_vector {
                TLB_TAG_READ
            } else {
                TLB_TAG_WRITE
            };
            operand = self.host_operand(insn, next, size, tag, 1, slow);
        }
        if to_vector {
            if memory {
                self.a.ld_ext(VALUE, operand, size, false);
            } else {
                self.read_reg(VALUE, insn.rm, false, size);
            }
            let destination = self.lane_destination(xmm);
            self.a.movq_xmm_gpr(destination, VALUE);
        } else {
            let source = self.lane_source(xmm);
            if size == 8 {
                self.a.movq_gpr_xmm(VALUE, source);
            } else {
                self.a.movd_gpr_xmm(VALUE, source);
            }
            if memory {
                self.a.st(operand, VALUE, size);
            } else {
                self.write_reg(insn.rm, false, size, VALUE);
            }
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// bzhi: ModRM.reg = r/m with the bits from index (vvvv bits 7:0) up cleared; an index at or
    /// above the width leaves it whole and sets CF. SF/ZF/PF follow the result, OF and AF clear:
    /// `LazyFlagsOp::SzpCfOf` with CF in the packed word.
    fn bzhi(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        let (index, carry) = (Some(insn.vex_v), Some(BmiFlags::Carry));
        if self.bmi_natively(
            insn, BMI_BZHI, insn.reg, index, carry, next, insn_index, rip,
        ) {
            return;
        }
        let is64 = insn.opsize == 8;
        let (mask, all_ones) = (SCRATCH_C, VALUE);
        self.bmi_source(insn, next, insn_index, rip);
        self.ld_gpr(OPERAND, insn.vex_v);
        self.a.ext_rr(OPERAND, OPERAND, 1, false);
        // mask = (1 << index) - 1, or all ones when the index is out of range: the host shifts
        // only by index modulo 64 there, which the compare discards.
        self.a.mov_imm(mask, 1);
        self.a.shift_cl(SHL, mask, true);
        self.a.alu_ri(SUB, mask, 1, true);
        self.a.mov_imm(all_ones, u64::MAX);
        self.a.alu_ri(CMP, OPERAND, 8 * insn.opsize as i32, false);
        self.a.cmov_rr(AE, mask, all_ones, true);
        // CF, taken from the compare before `and` replaces the host flags.
        self.a.setcc(AE, OPERAND);
        self.a.ext_rr(OPERAND, OPERAND, 1, false);
        self.a.alu_rr(AND, ACC, mask, is64);
        self.pending_flags = None;
        self.st_gpr(insn.reg, ACC);
        self.store_lazy(LazyFlagsOp::SzpCfOf, insn.opsize);
        self.live = false;
    }

    /// rorx: ModRM.reg = r/m rotated right by imm8 modulo the width, no guest flags. The host
    /// `ror` stands in where it has no rorx; a 32-bit one zero-extends as x86 does.
    fn rorx(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        if self.addrs.vector_features.bmi {
            let source = self.bmi_operand(insn, next, insn_index, rip);
            let target = self.gpr_target(insn.reg);
            let count = insn.imm as u8 & (8 * insn.opsize - 1);
            self.bmi_on_host(BMI_RORX, insn.opsize, target.unwrap_or(ACC), 0, source);
            self.a.code.push(count);
            if target.is_none() {
                self.st_gpr(insn.reg, ACC);
            }
            return;
        }
        let target = self.gpr_target(insn.reg);
        let result = target.unwrap_or(ACC);
        self.bmi_source_to(result, insn, next, insn_index, rip);
        let count = insn.imm as u8 & (8 * insn.opsize - 1);
        self.a
            .write_pinned(|a| a.shift_ri(ROR, result, count, insn.opsize == 8));
        if target.is_none() {
            self.st_gpr(insn.reg, ACC);
        }
        // The rotate clobbered the host flags.
        self.live = false;
    }

    /// andn: ModRM.reg = r/m & !vvvv, flags from the result with CF and OF clear.
    fn andn(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        let (inverted, logic) = (Some(insn.vex_v), Some(BmiFlags::Logic));
        if self.bmi_natively(
            insn, BMI_ANDN, insn.reg, inverted, logic, next, insn_index, rip,
        ) {
            return;
        }
        let is64 = insn.opsize == 8;
        self.bmi_source_to(OPERAND, insn, next, insn_index, rip);
        let dead = flags_dead_after(self.insns, insn_index as usize);
        let replaced = !dead && self.record_replaced_later(insn_index as usize);
        self.ld_gpr(ACC, insn.vex_v);
        self.a.not_r(ACC, 8);
        self.a.alu_rr(AND, ACC, OPERAND, is64);
        // Nothing can fault any more, and this replaces the whole record.
        self.pending_flags = None;
        self.st_gpr(insn.reg, ACC);
        self.host_flags_now_hold(CONDITION_FLAGS);
        self.record_flags(
            dead,
            replaced,
            PendingFlags {
                lazy_op: LazyFlagsOp::Logic,
                size: insn.opsize,
                result: PendingResult::Value(if pinned_host(insn.reg).is_some() || replaced {
                    FlagOperand::Guest(insn.reg)
                } else {
                    FlagOperand::Scratch(ACC)
                }),
                source: FlagOperand::Imm(0),
            },
        );
    }

    /// blsr, blsmsk and blsi (`group` 1, 2 and 3): vvvv = r/m with its lowest set bit cleared,
    /// the mask up to and including it, or just it. Flags from the result; CF is set when the
    /// source is zero (blsr, blsmsk) or not zero (blsi).
    fn lowest_set_bit(&mut self, insn: &Insn, group: u8, next: u64, insn_index: u32, rip: u64) {
        if self.addrs.vector_features.bmi {
            // ModRM.reg is the group and vvvv the destination.
            let source = self.bmi_operand(insn, next, insn_index, rip);
            self.pending_flags = None;
            self.stored_flags = None;
            let target = self.gpr_target(insn.vex_v);
            let result = target.unwrap_or(ACC);
            self.bmi_on_host(BMI_GROUP17, insn.opsize, group, result, source);
            if target.is_none() {
                self.st_gpr(insn.vex_v, ACC);
            }
            self.bmi_flags(insn.vex_v, insn.opsize, Some(BmiFlags::Carry), insn_index);
            return;
        }
        let is64 = insn.opsize == 8;
        let scratch = SCRATCH_C;
        self.bmi_source(insn, next, insn_index, rip);
        self.a.test_rr(ACC, ACC, is64);
        self.a
            .setcc(if group == BMI_GROUP_BLSI { NE } else { E }, OPERAND);
        self.a.ext_rr(OPERAND, OPERAND, 1, false);
        if group == BMI_GROUP_BLSI {
            self.a.mov_rr(scratch, ACC, true);
            self.a.neg_r(scratch, insn.opsize);
        } else {
            self.a.lea(scratch, mem(ACC, -1));
        }
        self.a.alu_rr(
            if group == BMI_GROUP_BLSMSK { XOR } else { AND },
            ACC,
            scratch,
            is64,
        );
        self.pending_flags = None;
        self.st_gpr(insn.vex_v, ACC);
        self.store_lazy(LazyFlagsOp::SzpCfOf, insn.opsize);
        self.live = false;
    }

    /// bsf, bsr, tzcnt and lzcnt of a 32- or 64-bit operand, the same results and
    /// `LazyFlagsOp::SzpCfOf` records as the aarch64 `bit_scan`. The host `bsf`/`bsr` stand in
    /// for tzcnt/lzcnt too, so no host BMI is needed: a zero source (ZF) selects the width.
    fn bit_scan(&mut self, insn: &Insn, scan: BitScan, next: u64, insn_index: u32, rip: u64) {
        let is64 = insn.opsize == 8;
        let bits = 8 * insn.opsize as u64;
        let (index, other) = (SCRATCH_C, VALUE);
        if self.bit_scan_in_place(insn, scan, next, insn_index, rip) {
            return;
        }
        self.bmi_source(insn, next, insn_index, rip);
        // Every path below replaces the record, and can no longer fault.
        self.pending_flags = None;
        match scan {
            BitScan::Tzcnt => {
                self.a.bsf_rr(index, ACC, is64);
                // CF = source is zero, read before the host flags change; `mov_imm` of a
                // non-zero constant leaves them alone, and so does `cmov`.
                self.a.mov_imm(other, bits);
                self.a.cmov_rr(E, index, other, true);
                self.a.setcc(E, OPERAND);
                self.a.ext_rr(OPERAND, OPERAND, 1, false);
                self.a.mov_rr(ACC, index, true);
            }
            BitScan::Lzcnt => {
                self.a.bsr_rr(index, ACC, is64);
                // For a zero source use 2 * bits - 1, which xor (bits - 1) turns into `bits`; for
                // any other the xor turns the bit index into the leading-zero count.
                self.a.mov_imm(other, 2 * bits - 1);
                self.a.cmov_rr(E, index, other, true);
                self.a.setcc(E, OPERAND);
                self.a.ext_rr(OPERAND, OPERAND, 1, false);
                self.a.alu_ri(XOR, index, bits as i32 - 1, true);
                self.a.mov_rr(ACC, index, true);
            }
            BitScan::Bsf | BitScan::Bsr => {
                if scan == BitScan::Bsf {
                    self.a.bsf_rr(index, ACC, is64);
                } else {
                    self.a.bsr_rr(index, ACC, is64);
                }
                // A zero source leaves the whole destination register as it was.
                self.ld_gpr(other, insn.reg);
                self.a.cmov_rr(E, index, other, true);
                self.st_gpr(insn.reg, index);
                // SzpCfOf of the source (still in ACC) with CF = OF = 0
                self.a.mov_imm(OPERAND, 0);
                self.store_lazy(LazyFlagsOp::SzpCfOf, insn.opsize);
                self.live = false;
                return;
            }
        }
        self.st_gpr(insn.reg, ACC);
        self.store_lazy(LazyFlagsOp::SzpCfOf, insn.opsize);
        self.live = false;
    }

    /// `bit_scan` on the host's tzcnt or lzcnt, and its bsf or bsr into the guest register itself.
    /// False with nothing emitted for the forms that have none, or flags the record cannot name.
    fn bit_scan_in_place(
        &mut self,
        insn: &Insn,
        scan: BitScan,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) -> bool {
        let is64 = insn.opsize == 8;
        let index = insn_index as usize;
        let dead = flags_dead_after(self.insns, index);
        let features = self.addrs.vector_features;
        let native = match scan {
            BitScan::Tzcnt => features.bmi,
            BitScan::Lzcnt => features.lzcnt,
            BitScan::Bsf | BitScan::Bsr => pinned_host(insn.reg).is_some(),
        };
        // The flags of bsf and bsr are the source's.
        let source_named = insn.md == MODRM_MOD_REGISTER && insn.rm != insn.reg;
        let counts = matches!(scan, BitScan::Tzcnt | BitScan::Lzcnt);
        if !native || !counts && !dead && !source_named {
            return false;
        }
        let source = if insn.md == MODRM_MOD_REGISTER {
            self.guest_register(insn.rm, ACC)
        } else {
            self.bmi_source(insn, next, insn_index, rip);
            ACC
        };
        self.pending_flags = None;
        self.stored_flags = None;
        let replaced = !dead && self.record_replaced_later(index);
        let target = self.gpr_target(insn.reg);
        let (result, flag_source, held) = if counts {
            let result = target.unwrap_or(ACC);
            self.a.write_pinned(|a| match scan {
                BitScan::Tzcnt => a.tzcnt_rr(result, source, is64),
                _ => a.lzcnt_rr(result, source, is64),
            });
            if target.is_none() {
                self.st_gpr(insn.reg, ACC);
            }
            if !dead {
                self.a.setcc_m(B, mem(RSP, FLAG_CARRY_SLOT));
            }
            (insn.reg, FlagOperand::Carry, CF | ZF)
        } else {
            // A zero source leaves all of the destination as it was, which hosts do for certain
            // at 64 bits only.
            let target = target.expect("checked above");
            let scanned = if is64 { target } else { SCRATCH_C };
            self.a.write_pinned(|a| {
                match scan {
                    BitScan::Bsf => a.bsf_rr(scanned, source, is64),
                    _ => a.bsr_rr(scanned, source, is64),
                }
                if !is64 {
                    a.cmov_rr(NE, target, scanned, true);
                }
            });
            (insn.rm, FlagOperand::Imm(0), ZF)
        };
        self.host_flags_now_hold(held);
        self.record_flags(
            dead,
            replaced,
            PendingFlags {
                lazy_op: LazyFlagsOp::SzpCfOf,
                size: insn.opsize,
                result: PendingResult::Value(FlagOperand::Guest(result)),
                source: flag_source,
            },
        );
        true
    }

    /// crc32 on the host's own instruction: the source (a byte for f0, else the operand size)
    /// into `OPERAND`, the guest's CRC into `ACC`. The host `crc32` leaves the flags alone, so
    /// `live` stays as it is.
    fn crc32(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        let size = if insn.op == CRC32_BYTE {
            1
        } else {
            insn.opsize
        };
        if insn.md == MODRM_MOD_REGISTER {
            let (reg, high) = Self::named_register(insn, insn.rm, size);
            self.read_reg(OPERAND, reg, high, size);
        } else {
            let address = self.operand_address(insn, next);
            self.mem_load(address, OPERAND, size, false, insn_index, rip);
        }
        self.ld_gpr(ACC, insn.reg);
        self.a.crc32_rr(ACC, OPERAND, size);
        self.st_gpr(insn.reg, ACC);
    }

    /// popcnt on the host's POPCNT. As on aarch64 the flags (all clear but ZF, for a zero
    /// source) go straight into `Cpu::eflags`: no lazy record has them.
    fn popcnt(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        let (count, zero, flags) = (ACC, OPERAND, SCRATCH_A);
        let narrow = insn.opsize < 4;
        let source = if insn.md == MODRM_MOD_REGISTER && !narrow {
            self.guest_register(insn.rm, ACC)
        } else {
            self.bmi_source(insn, next, insn_index, rip);
            ACC
        };
        // Nothing reads the flags before this any more, on this path.
        self.pending_flags = None;
        self.stored_flags = None;
        let target = if narrow {
            None
        } else {
            self.gpr_target(insn.reg)
        };
        // A 16-bit source arrives zero-extended, so the 32-bit count is the 16-bit one.
        self.a.write_pinned(|a| {
            a.popcnt_rr(target.unwrap_or(count), source, insn.opsize == 8);
        });
        // The host's flags are the guest's.
        self.host_flags_now_hold(CONDITION_FLAGS);
        if target.is_none() {
            self.write_reg(insn.reg, false, insn.opsize, count);
        }
        if !flags_dead_after(self.insns, insn_index as usize) {
            self.a.setcc(E, zero);
            self.only_zero_flag(zero, flags);
        }
    }

    /// The flags of popcnt and bextr, with the host ZF of the result already in the low byte
    /// of `zero` (`setcc`): ZF from it, every other arithmetic flag clear. No lazy record makes a
    /// zero result with PF clear, so they go straight into `Cpu::eflags`.
    fn only_zero_flag(&mut self, zero: u8, flags: u8) {
        self.a.ext_rr(zero, zero, 1, false);
        self.a.shift_ri(SHL, zero, ZF.trailing_zeros() as u8, false);
        self.a.ld(flags, mem(CPU, EFLAGS));
        self.a.alu_ri(AND, flags, !(ARITH as i32), true);
        self.a.alu_rr(OR, flags, zero, true);
        self.a.st(mem(CPU, EFLAGS), flags, 8);
        self.a.mov_imm(VALUE, LazyFlagsOp::Eflags as u64);
        self.a.st(mem(CPU, LAZY_OP), VALUE, 1);
        self.live = false;
    }

    /// bextr: ModRM.reg = r/m shifted right by start (vvvv bits 7:0) with only its low length
    /// (vvvv bits 15:8) bits kept; a start at or above 64 gives zero (a 32-bit source is
    /// zero-extended, so 32..=63 shifts it out anyway) and a length of 64 or more keeps
    /// everything. Host shifts by CL (`OPERAND` is rcx) rather than the host's own bextr, which
    /// not every x86-64 host has. Only ZF can be set.
    fn bextr(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        let control = Some(insn.vex_v);
        if flags_dead_after(self.insns, insn_index as usize)
            && self.bmi_natively(
                insn, BMI_BEXTR, insn.reg, control, None, next, insn_index, rip,
            )
        {
            self.live = false;
            self.pending_flags = None;
            self.stored_flags = None;
            return;
        }
        let (control, mask) = (SCRATCH_C, SCRATCH_A);
        let (cleared, masked) = (self.a.label(), self.a.label());
        self.bmi_source(insn, next, insn_index, rip);
        self.ld_gpr(control, insn.vex_v);
        // Each control field is a byte: `ext_rr` of one byte takes it whole.
        self.a.ext_rr(OPERAND, control, 1, false);
        self.a.alu_ri(CMP, OPERAND, u64::BITS as i32, false);
        self.a.jcc(AE, cleared);
        self.a.shift_cl(SHR, ACC, true);
        self.a.mov_rr(OPERAND, control, false);
        self.a
            .shift_ri(SHR, OPERAND, BEXTR_LENGTH_SHIFT as u8, false);
        const _: () = assert!(BEXTR_FIELD_MASK == u8::MAX as u64);
        self.a.ext_rr(OPERAND, OPERAND, 1, false);
        self.a.alu_ri(CMP, OPERAND, u64::BITS as i32, false);
        self.a.jcc(AE, masked);
        self.a.mov_imm(mask, 1);
        self.a.shift_cl(SHL, mask, true);
        self.a.alu_ri(SUB, mask, 1, true);
        self.a.alu_rr(AND, ACC, mask, true);
        self.a.jmp(masked);
        self.a.bind(cleared);
        self.a.alu_rr(XOR, ACC, ACC, false);
        self.a.bind(masked);
        self.pending_flags = None;
        self.stored_flags = None;
        self.st_gpr(insn.reg, ACC);
        self.live = false;
        if !flags_dead_after(self.insns, insn_index as usize) {
            self.a.test_rr(ACC, ACC, true);
            self.a.setcc(E, ACC);
            self.only_zero_flag(ACC, mask);
        }
    }

    /// `shld`/`shrd r/m, r, imm8` at 32 and 64 bits with a count of 1 to the width minus 1, or by
    /// CL, as on aarch64. The host instruction gives the value and CF; OF (defined by the host for
    /// a count of 1 only) is the sign change, worked out from the original operand.
    #[allow(clippy::too_many_arguments)]
    fn double_shift(
        &mut self,
        insn: &Insn,
        left: bool,
        dst: Dst,
        count: Option<u32>,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let size = insn.opsize;
        let is64 = size == 8;
        let (source, original) = (SCRATCH_C, VALUE);
        self.load_dst(insn, dst, ACC, size, next, insn_index, rip);
        self.read_reg(source, insn.reg, false, size);
        self.a.mov_rr(original, ACC, true);
        let (zero_count, merge) = (self.a.label(), self.a.label());
        match count {
            Some(count) => self.a.double_shift_ri(left, ACC, source, count as u8, is64),
            None => {
                // `OPERAND` is the host rcx, so the guest count lands in CL. The flags word
                // below rides in it through the store, with `SHIFT_APPLIED` set unless the
                // masked count was zero (no flag changes then; the destination is still
                // written: a 32-bit register zero-extends).
                self.ld_gpr(OPERAND, GUEST_RCX);
                self.a.test_ri(OPERAND, 8 * size as i32 - 1, false);
                self.a.jcc(E, zero_count);
                self.a.double_shift_cl(left, ACC, source, is64);
            }
        }
        self.a.setcc(B, OPERAND);
        self.a.ext_rr(OPERAND, OPERAND, 1, false);
        self.a.alu_rr(XOR, original, ACC, true);
        self.a.shift_ri(SHR, original, 8 * size - 1, true);
        self.a.alu_ri(AND, original, 1, false);
        self.a
            .shift_ri(SHL, original, SZP_CF_OF_SRC_OF_BIT as u8, false);
        self.a.alu_rr(OR, OPERAND, original, false);
        if count.is_none() {
            self.a.alu_ri(OR, OPERAND, SHIFT_APPLIED, false);
            self.a.jmp(merge);
            self.a.bind(zero_count);
            self.a.alu_rr(XOR, OPERAND, OPERAND, false);
            self.a.bind(merge);
        }
        self.store_dst(dst, size);
        let unchanged = self.a.label();
        if count.is_none() {
            self.a.test_ri(OPERAND, SHIFT_APPLIED, false);
            self.a.jcc(E, unchanged);
            self.a.alu_ri(AND, OPERAND, CF_OF_MASK, false);
        }
        self.store_lazy(LazyFlagsOp::SzpCfOf, size);
        self.a.bind(unchanged);
        self.live = false;
    }

    /// One-operand `mul` and `imul` (`group3` /4 and /5) at 32 and 64 bits, as on aarch64: the
    /// host instruction produces rDX:rAX and the right CF = OF, so only the flag record and the
    /// two register stores are ours. The memory operand goes first: its slow path clobbers
    /// everything, and afterwards `ADDR` (rdx) is free for the high half.
    fn mul_wide(&mut self, insn: &Insn, signed: bool, next: u64, insn_index: u32, rip: u64) {
        let is64 = insn.opsize == 8;
        self.bmi_source(insn, next, insn_index, rip);
        let dead = flags_dead_after(self.insns, insn_index as usize);
        let replaced = !dead && self.record_replaced_later(insn_index as usize);
        // The product does not care which factor is in host rax.
        let factor = self.guest_register(GUEST_RAX, OPERAND);
        if signed {
            self.a.imul_r(factor, is64);
        } else {
            self.a.mul_r(factor, is64);
        }
        // Nothing can fault any more, and this replaces the whole record.
        self.pending_flags = None;
        if !dead {
            self.a.setcc_m(O, mem(RSP, FLAG_CARRY_SLOT));
        }
        self.st_gpr(GUEST_RAX, ACC);
        self.st_gpr(GUEST_RDX, ADDR);
        self.host_flags_now_hold(CF | OF);
        self.record_flags(
            dead,
            replaced,
            PendingFlags {
                lazy_op: LazyFlagsOp::SzpCfOf,
                size: insn.opsize,
                result: PendingResult::Value(FlagOperand::Guest(GUEST_RAX)),
                source: FlagOperand::Overflow,
            },
        );
    }

    /// `imul r, r/m` and the three-operand `imul r, r/m, imm`, at 32 and 64 bits. The host
    /// `imul` sets CF = OF when the full product does not fit, which is what the interpreter
    /// computes; SF/ZF/PF are undefined on the host, so they come from the truncated result
    /// (`LazyFlagsOp::SzpCfOf`).
    fn imul(&mut self, insn: &Insn, size: u8, next: u64, insn_index: u32, rip: u64) {
        // The memory source goes first: its slow path clobbers every scratch register.
        let is64 = size == 8;
        let source = match Self::rm_src(insn, size) {
            Src::Reg(reg, _) => pinned_host(reg).ok_or(reg),
            _ => {
                let address = self.operand_address(insn, next);
                self.mem_load(address, OPERAND, size, false, insn_index, rip);
                Ok(OPERAND)
            }
        };
        let dead = flags_dead_after(self.insns, insn_index as usize);
        let replaced = !dead && self.record_replaced_later(insn_index as usize);
        self.pending_flags = None;
        let target = self.gpr_target(insn.reg);
        let product = target.unwrap_or(ACC);
        if insn.op == 0x1af {
            if target.is_none() {
                self.read_reg(ACC, insn.reg, false, size);
            }
            match source {
                Ok(register) => self.a.write_pinned(|a| a.imul_rr(product, register, is64)),
                Err(reg) => self
                    .a
                    .write_pinned(|a| a.imul_rm(product, register_slot(reg, false), is64)),
            }
        } else {
            let source = source.unwrap_or_else(|reg| {
                self.read_reg(OPERAND, reg, false, size);
                OPERAND
            });
            self.a
                .write_pinned(|a| a.imul_rri(product, source, insn.imm as i32, is64));
        }
        if !dead {
            self.a.setcc_m(O, mem(RSP, FLAG_CARRY_SLOT));
        }
        if target.is_none() {
            self.write_reg(insn.reg, false, size, ACC);
        }
        self.host_flags_now_hold(CF | OF);
        self.record_flags(
            dead,
            replaced,
            PendingFlags {
                lazy_op: LazyFlagsOp::SzpCfOf,
                size,
                result: PendingResult::Value(if target.is_some() || replaced {
                    FlagOperand::Guest(insn.reg)
                } else {
                    FlagOperand::Scratch(ACC)
                }),
                source: FlagOperand::Overflow,
            },
        );
    }

    /// With no live host flags, sets them from the record the previous flag writer left in `Cpu`
    /// when it was a `sub` or `cmp`: `lazy_dst` is the result and `lazy_src` the subtrahend, so
    /// `(dst + src) << s` and `src << s`, with `s` aligning the operand width to 64 bits, compare
    /// exactly as the guest did. Any other record jumps to `generic`. A conditional branch that
    /// starts a block (the second of two on one compare) would otherwise call `helper_cond`.
    /// Only SF, ZF, CF and OF come out right: the operands are shifted up, so the low byte the
    /// parity flag reads is always zero, which is why the parity conditions use the helper
    /// (`CONDITION_PARITY`). Clobbers `ACC`, `OPERAND`, `SCRATCH_C` and `SCRATCH_A`.
    /// CF (0 or 1) into `rd` from a lazy record that holds it without arithmetic, else a jump to
    /// `not_simple` with only `ACC` and `rd` clobbered: a logic record (CF clear) or an inc, dec
    /// or `SzpCfOf` one (CF in bit 0 of `lazy_src`). An inc or dec keeps the carry of the record
    /// before it, so a counted loop such as AES-NI's `aesenc; dec; jnz`, whose vector work
    /// clobbers the host flags, would otherwise ask `helper_cond` for CF on every round.
    fn carry_from_simple_record(&mut self, rd: u8, not_simple: Label) {
        let outer = self.a.enter_role(Role::FlagRead);
        const _: () = assert!(
            LazyFlagsOp::Dec as u8 == LazyFlagsOp::Inc as u8 + 1
                && LazyFlagsOp::SzpCfOf as u8 == LazyFlagsOp::Inc as u8 + 2
        );
        const CARRY_IN_SOURCE_KINDS: i32 = 3;
        debug_assert_ne!(rd, ACC);
        let carry_in_source = self.a.label();
        let done = self.a.label();
        self.a.ld_ext(ACC, mem(CPU, LAZY_OP), 1, false);
        self.a.mov_imm(rd, 0);
        self.a.alu_ri(CMP, ACC, LazyFlagsOp::Logic as i32, false);
        self.a.jcc(E, done);
        self.a.alu_ri(SUB, ACC, LazyFlagsOp::Inc as i32, false);
        self.a.alu_ri(CMP, ACC, CARRY_IN_SOURCE_KINDS, false);
        self.a.jcc(B, carry_in_source);
        self.a.jmp(not_simple);
        self.a.bind(carry_in_source);
        self.a.ld(rd, mem(CPU, LAZY_SRC));
        self.a.alu_ri(AND, rd, 1, false);
        self.a.bind(done);
        self.a.leave_role(outer);
    }

    /// What `helper_set_rotate_flags` does with the CF/OF bits in `OPERAND` (`CF_OF_MASK`),
    /// inline for the records where it is a rewrite, then a jump to `done`; anything else jumps
    /// to `helper`. A logic or `SzpCfOf` record has AF clear and SF, ZF and PF from its result,
    /// so the merged flags are an `SzpCfOf` record of the same result and size with the new CF
    /// and OF; an `Eflags` record gets the two bits replaced. ChaCha's `xor; rol` and the
    /// SHA-2 rounds of compiled C are the first kind. Clobbers `ACC`, `SCRATCH_C`, `VALUE`.
    fn merge_rotate_flags_inline(&mut self, helper: Label, done: Label) {
        const _: () = assert!(
            LazyFlagsOp::Eflags as u8 == 0
                && SZP_CF_OF_SRC_CF_BIT == 0
                && SZP_CF_OF_SRC_OF_BIT == 1
                && CF_OF_MASK == 3
        );
        // OF's distance from its bit in `CF_OF_MASK`.
        const OVERFLOW_SHIFT: u8 = (OF.trailing_zeros() - SZP_CF_OF_SRC_OF_BIT) as u8;
        let rewrite = self.a.label();
        self.a.ld_ext(ACC, mem(CPU, LAZY_OP), 1, false);
        self.a.alu_ri(CMP, ACC, LazyFlagsOp::Logic as i32, false);
        self.a.jcc(E, rewrite);
        self.a.alu_ri(CMP, ACC, LazyFlagsOp::SzpCfOf as i32, false);
        self.a.jcc(E, rewrite);
        self.a.test_rr(ACC, ACC, false);
        self.a.jcc(NE, helper);
        self.a.mov_rr(SCRATCH_C, OPERAND, false);
        self.a.alu_ri(AND, SCRATCH_C, CF as i32, false);
        self.a.mov_rr(VALUE, OPERAND, false);
        self.a.alu_ri(AND, VALUE, 1 << SZP_CF_OF_SRC_OF_BIT, false);
        self.a.shift_ri(SHL, VALUE, OVERFLOW_SHIFT, false);
        self.a.alu_rr(OR, SCRATCH_C, VALUE, false);
        self.a.ld(ACC, mem(CPU, EFLAGS));
        self.a.alu_ri(AND, ACC, !(CF | OF) as i32, true);
        self.a.alu_rr(OR, ACC, SCRATCH_C, true);
        self.a.st(mem(CPU, EFLAGS), ACC, 8);
        self.a.jmp(done);
        self.a.bind(rewrite);
        // The size byte above the op stays.
        self.a.mov_imm(ACC, LazyFlagsOp::SzpCfOf as u64);
        self.a.st(mem(CPU, LAZY_OP), ACC, 1);
        self.a.mov_rr(SCRATCH_C, OPERAND, false);
        self.a.alu_ri(AND, SCRATCH_C, CF_OF_MASK, false);
        self.a.st(mem(CPU, LAZY_SRC), SCRATCH_C, 8);
        self.a.jmp(done);
    }

    /// Host flags that answer condition `cc` (not a parity one) from the lazy record, else a
    /// jump to `generic`: ZF and SF inline from the result of any record that has one
    /// (`rebuild_zero_and_sign`), everything else from `arch_x64::flags_stub`
    /// (`host_flags_from_record`). The inline test is worth its bytes next to the stub: a
    /// memory destination's self-modifying-code check kills the host flags, so `dec dword
    /// [mem]; jnz` and the like reach here constantly (aes-256-cbc 3.1 s to 2.45 s on an x86-64
    /// host against the stub alone).
    fn rebuild_host_flags(&mut self, cc: u8, generic: Label) {
        // e/ne (4, 5) and s/ns (8, 9), by `cc >> 1`.
        const CONDITION_ZERO_PAIR: u8 = 2;
        const CONDITION_SIGN_PAIR: u8 = 4;
        if matches!(cc >> 1, CONDITION_ZERO_PAIR | CONDITION_SIGN_PAIR) {
            let stub = self.a.label();
            let done = self.a.label();
            self.rebuild_zero_and_sign(stub);
            self.a.jmp(done);
            self.a.bind(stub);
            self.host_flags_from_record(generic);
            self.a.bind(done);
        } else {
            self.host_flags_from_record(generic);
        }
    }

    /// Host ZF and SF as the guest's from the lazy record's result, shifted up so the operand
    /// size's sign bit is bit 63, for every record that holds a result: those take ZF and SF from
    /// it alone (`flags::compute`'s `szp`). `Eflags` and `HostCompare`, which an aarch64 host's
    /// snapshot can leave here, hold none and jump to `generic`, the stub. A store's
    /// self-modifying-code check clobbers the host flags, so a `dec dword [mem]; jnz` loop
    /// reaches the branch with only the record. Clobbers `ACC`, `OPERAND` and `SCRATCH_C`.
    fn rebuild_zero_and_sign(&mut self, generic: Label) {
        // The low bits of the op are 0 for the records without a result and for no other, so one
        // test finds both.
        const RESULT_KIND_BITS: u8 = 0xf;
        const _: () = assert!(
            LazyFlagsOp::Eflags as u8 & RESULT_KIND_BITS == 0
                && LazyFlagsOp::HostCompare as u8 & RESULT_KIND_BITS == 0
                && LazyFlagsOp::SzpCfOf as u8 <= RESULT_KIND_BITS
        );
        let result = SCRATCH_C;
        self.a.ld_ext(ACC, mem(CPU, LAZY_OP), 2, false);
        self.a.test_ri(ACC, RESULT_KIND_BITS as i32, false);
        self.a.jcc(E, generic);
        self.a.shift_ri(SHR, ACC, LAZY_SIZE_SHIFT as u8, false);
        // The count the shift below takes from cl: 64 - 8 * size
        self.a.mov_imm(OPERAND, 8);
        self.a.alu_rr(SUB, OPERAND, ACC, false);
        self.a.shift_ri(SHL, OPERAND, 3, false);
        self.a.ld(result, mem(CPU, LAZY_DST));
        self.a.shift_cl(SHL, result, true);
        // A shift by zero (a quadword) leaves the flags alone, so test the result.
        self.a.test_rr(result, result, true);
    }

    /// With no live host flags, sets them from the lazy record in `Cpu` through
    /// `arch_x64::flags_stub`, or jumps to `generic` (`helper_cond`) for a record the stub does
    /// not handle. Only CF, ZF, SF and OF come out right for every record the stub handles (PF
    /// only for an `Eflags` one), which is why the parity conditions skip this and use the
    /// helper (`CONDITION_PARITY`). Clobbers `ACC`, `OPERAND`, `ADDR`, `SCRATCH_C` and
    /// `SCRATCH_A`; the stub saves no vector state and needs none, so it is not a `call`.
    fn host_flags_from_record(&mut self, generic: Label) {
        // Callers store a deferred record before their first branch (`pending_flags`).
        #[cfg(test)]
        assert!(self.pending_flags.is_none());
        self.a.call_abs(self.addrs.flags);
        self.a.jrcxz_to(generic);
    }

    /// Conditional branch ending the block. With `live` host flags the guest condition code is
    /// also the host one; otherwise `helper_cond` evaluates it from the lazy flags. Both exits
    /// run `chain_exit` after the branch, which clobbers the flags the branch has already used.
    /// Conditional branch. As the block's last instruction both outcomes exit; before it (blocks
    /// run on past conditional branches, `blocks::decode_block`) the taken side is a side exit
    /// emitted out of line and the not-taken side falls through into the rest of the block,
    /// with `live` as the branch left it.
    fn jcc(&mut self, cc: u8, target: u64, next: u64, retired: u32, last: bool) {
        let taken = self.a.label();
        // The last jcc's two exits are emitted one after the other, and the first one's store
        // would count for both; before the branch it serves both. Before a jcc that reads `Cpu`
        // it has to be there anyway.
        let reads = condition_reads(cc);
        if last
            && self
                .pending_flags
                .is_some_and(|pending| !pending.flush_clobbers_host_flags())
        {
            self.flush_flags();
        }
        if !self.want_host_flags(reads) {
            self.flush_flags();
        }
        if self.host_flags_hold(reads) {
            self.a.jcc(cc & 15, taken);
        } else {
            self.live = false;
            let outer = self.a.enter_role(Role::FlagRead);
            self.count_transition(Transition::LazyCondition);
            let resume = self.a.label();
            let generic = self.a.label();
            if cc >> 1 == CONDITION_BELOW as u8 >> 1 {
                let not_simple = self.a.label();
                self.carry_from_simple_record(SCRATCH_C, not_simple);
                self.a.test_rr(SCRATCH_C, SCRATCH_C, false);
                self.a.jcc(if cc & 1 == 0 { NE } else { E }, taken);
                self.a.jmp(resume);
                self.a.bind(not_simple);
            }
            let rebuild = cc >> 1 != CONDITION_PARITY;
            if rebuild {
                self.rebuild_host_flags(cc, generic);
                self.a.jcc(cc & 15, taken);
                self.a.jmp(resume);
            }
            self.a.bind(generic);
            self.a.mov_imm(ARGS[1], cc as u64);
            self.call_pure(self.addrs.cond);
            self.a.test_rr(ACC, ACC, true);
            self.a.jcc(NE, taken);
            self.a.bind(resume);
            self.a.leave_role(outer);
        }
        self.branch_exits(taken, target, next, retired, last);
    }

    /// `jrcxz`/`jecxz`: a jcc whose condition is the count register being zero. The test
    /// clobbers the host flags, so they stop mirroring the guest's (its lazy record is stored:
    /// `flag_record_needed` counts the branch as a reader).
    fn jrcxz(&mut self, insn: &Insn, target: u64, next: u64, retired: u32, last: bool) {
        let taken = self.a.label();
        self.ld_gpr(SCRATCH_C, GUEST_RCX);
        self.a.test_rr(SCRATCH_C, SCRATCH_C, !insn.addr32);
        self.a.jcc(E, taken);
        self.live = false;
        self.branch_exits(taken, target, next, retired, last);
    }

    /// The two ways out of a conditional branch whose taken side jumps to `taken`: a side exit
    /// when the block goes on past it, else exits to both successors.
    fn branch_exits(&mut self, taken: Label, target: u64, next: u64, retired: u32, last: bool) {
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
                next,
                retired,
                prepaid: self.prepaid_insns,
                flags: self.pending_flags,
                lanes: self.vector_cache.lanes,
                loop_state,
            });
            return;
        }
        let flags = self.pending_flags;
        self.count_exit(ExitSource::FallThrough, next, next);
        self.chain_to(next, retired);
        self.a.bind(taken);
        self.pending_flags = flags;
        self.a.count_from(None, "taken exit");
        self.count_exit(ExitSource::Branch, next, target);
        self.chain_to(target, retired);
    }

    /// A branch from instruction `index` to instruction `target` of the same region, which jumps
    /// to `label`: `emit_slows` binds it to code that makes the accounting what the target's
    /// join expects (`enter_join`) and jumps there.
    fn internal_branch(&mut self, label: Label, index: usize, target: usize) {
        self.internal_branches.push(InternalBranch {
            label,
            index: index + self.first_join,
            target: target + self.first_join,
            prepaid_insns: self.prepaid_insns,
            state: self.join_state(),
        });
    }

    /// What a join keeps when every way in agrees on it (`enter_join`).
    fn join_state(&self) -> JoinState {
        JoinState {
            live: self.live,
            live_flags: self.live_flags,
            stored_flags: self.stored_flags,
            pending_flags: self.pending_flags,
            sse_gated: self.sse_gated,
            mmx_gated: self.mmx_gated,
            evex_gated: self.evex_gated,
            vex_gated: self.vex_gated,
            float_armed: self.float_armed,
            vector_cache: self.vector_cache,
            translations: if self.full_calls == self.full_calls_before_instruction {
                self.translations
            } else {
                Default::default()
            },
            proofs: if self.full_calls == self.full_calls_before_instruction {
                self.proofs
            } else {
                Default::default()
            },
        }
    }

    /// Starts instruction `index`, a join of the region (`RegionPlan::joins`). It keeps what every
    /// way in agrees on (`JoinState`): live host flags, one deferred flag record (a formula over
    /// registers that hold, on each way in, the values it was made from), the gates checked and
    /// the vector cache's common slots. A record the ways in disagree on is stored on each. Live flags are worth keeping: the fall-through had them
    /// before regions, and a join that dropped them sent the next flag reader to
    /// `helper_cond` (the `branchy` loop of `jit::bench` ran 23% slower). The flags themselves
    /// are right on every way in: the guest's are the host's at each branch, and the branch's
    /// stub leaves the host's alone.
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
        let target = index + self.first_join;
        for branch in self.internal_branches.iter().filter(|b| b.target == target) {
            prepaid = prepaid.max(branch.prepaid_insns);
            state = Some(state.map_or(branch.state, |state| state.meet(branch.state)));
        }
        let mut state = state.unwrap_or_default();
        if falls_into && state.pending_flags.is_none() {
            self.flush_flags();
            state.live &= self.live;
        }
        if state.pending_flags.is_none() {
            // Each branch stores its own record in its stub, which may cost it the host flags,
            // and what is then in `Cpu` is not one record.
            for pending in self
                .internal_branches
                .iter()
                .filter(|branch| branch.target == target)
                .filter_map(|branch| branch.state.pending_flags)
            {
                state.live &= !pending.flush_clobbers_host_flags();
                state.stored_flags = None;
            }
            if self.stored_flags != state.stored_flags {
                state.stored_flags = None;
            }
        }
        if falls_into && prepaid > self.prepaid_insns {
            self.prepay(prepaid as usize);
            // Its `add` clobbered the host flags.
            state.live = false;
        }
        if falls_into {
            let lanes = self.vector_cache.lanes;
            self.write_back_lanes(&lanes.left_behind(&state.vector_cache.lanes));
        }
        let label = self.a.label();
        self.a.bind(label);
        self.joins[target] = Some((
            label,
            prepaid,
            state.pending_flags.is_some(),
            state.vector_cache.lanes,
        ));
        self.prepaid_insns = prepaid;
        self.pending_flags = state.pending_flags;
        self.live = state.live;
        self.live_flags = state.live_flags;
        self.stored_flags = state.stored_flags;
        self.take_checked_state(&state);
    }

    /// Goes on from what `state` says about vector registers, the checks they need, and guest
    /// addresses. The last is wrong for a way in that `state` was not made from (`Gen::enter_join`
    /// has them all, `vector_loop` does not).
    fn take_checked_state(&mut self, state: &JoinState) {
        self.sse_gated = state.sse_gated;
        self.mmx_gated = state.mmx_gated;
        self.evex_gated = state.evex_gated;
        self.vex_gated = state.vex_gated;
        self.float_armed = state.float_armed;
        self.vector_cache = state.vector_cache;
        // `JoinState::fits` does not compare it.
        self.vector_cache.lanes.sha256_state = [None; 2];
        self.translations = state.translations;
        self.proofs = state.proofs;
    }

    /// `record_replaced_later` in this block.
    fn record_replaced_later(&self, index: usize) -> bool {
        record_replaced_later(self.insns, index, |branch| {
            let next = blocks::next_rip(self.insns, &self.rips, branch);
            self.addrs.chain != 0
                && next.wrapping_add(self.insns[branch].imm as u64) == self.entry_rip
        })
    }

    /// Lower instruction `index` inline if it is a supported form. Returns false with nothing
    /// emitted otherwise (callers fall back to `helper_exec`), so every `return false` below must come
    /// before the first emit for that arm. Which forms are lowered mirrors `emit.rs`, which the
    /// translation statistics tests rely on.
    fn try_inline(&mut self, index: usize, rip: u64, next: u64) -> bool {
        // Outside 64-bit mode only the forms checked for it (docs/plans/42-legacy-jit.md).
        if !inlinable_in_mode(&self.insns[index]) {
            return false;
        }
        let insn: Insn = self.insns[index];
        self.skip_flag_record = !self.flag_record_needed[index];
        let insn_index = index as u32;
        let retired = insn_index + 1;
        let osz = insn.opsize;
        let is_mem = insn.md != MODRM_MOD_REGISTER;
        // A 67 prefix only changes how a memory operand's address is formed, so a register form
        // with one (compilers pad with it) is the same instruction.
        let register_form = insn.has_modrm && !is_mem;
        let addressing_ok = !insn.addr32 || register_form;
        // 32/64-bit operation without LOCK, 66 or an effective 67 prefix (`opsize` alone cannot
        // tell: REX.W overrides 66).
        let wide = addressing_ok && !insn.lock && !insn.p66 && (osz == 4 || osz == 8);
        // No LOCK prefix, nor a 67 one on a memory operand, so memory operands can use the
        // inline access path.
        let plain = addressing_ok && !insn.lock;
        // A 66 prefix alone: a 16-bit operation (REX.W would have made it 64-bit).
        let word = plain && insn.p66 && osz == 2;
        match insn.op {
            // rep movs and rep stos, forward and within a page
            0xa4 | 0xa5 | 0xaa | 0xab if inline_rep_string(&insn) => {
                self.rep_string(&insn, insn_index, rip);
            }
            // movs, stos, lods, cmps and scas without rep in 64-bit code without FS or GS
            0xa4..=0xa7 | 0xaa..=0xaf if inline_long_string(&insn) => {
                self.long_string(&insn, insn_index, rip);
            }
            // Memory read-modify-writes with LOCK (add/or/and/sub/xor, inc/dec, xadd, cmpxchg,
            // bts/btr/btc imm8), xchg with memory (always locked), and cmpxchg/xadd with memory
            // without one, at every operand size
            _ if insn.has_modrm
                && is_mem
                && !insn.addr32
                && Self::memory_rmw_op(&insn).is_some_and(|op| {
                    insn.lock || matches!(op, RmwOp::Xadd | RmwOp::Xchg | RmwOp::Cmpxchg)
                }) =>
            {
                let op = Self::memory_rmw_op(&insn).unwrap();
                self.memory_rmw(&insn, op, next, insn_index, rip);
            }
            // mov r/m, sreg: the selector, into a register at the operand size (zero-extended at
            // 32 and 64 bits, merged at 16) or 2 bytes of memory
            0x8c if insn.reg & 7 <= SEG_GS as u8 && plain => {
                let selector = SEG_SELECTOR + SEG_SIZE * (insn.reg & 7) as i32;
                self.a.ld_ext(VALUE, mem(CPU, selector), 2, false);
                if is_mem {
                    let address = self.operand_address(&insn, next);
                    self.mem_store(address, StoredValue::Register(VALUE), 2, insn_index, next, rip);
                } else {
                    self.write_reg(insn.rm, false, osz.max(2), VALUE);
                }
            }
            // cld / std: only DF changes; the string instructions read it from `Cpu::eflags`
            0xfc | 0xfd if !insn.lock => {
                self.a.ld(SCRATCH_A, mem(CPU, EFLAGS));
                if insn.op == 0xfc {
                    self.a.alu_ri(AND, SCRATCH_A, !(DF as i32), true);
                } else {
                    self.a.alu_ri(OR, SCRATCH_A, DF as i32, true);
                }
                self.a.st(mem(CPU, EFLAGS), SCRATCH_A, 8);
                self.live = false;
            }
            // pause (f3 90)
            0x90 if insn.rep == PREFIX_F3 && insn.rex & GUEST_REX_B == 0 && !insn.p66 => {
                self.pause(insn_index, next, rip);
            }
            // rdtsc, and rdtscp, which also reads IA32_TSC_AUX into ecx
            0x131 => self.rdtsc(index, false, insn_index, rip),
            0x101 if insn.modrm == MODRM_RDTSCP && !insn.lock => {
                self.rdtsc(index, true, insn_index, rip)
            }
            // rdpkru: eax = PKRU, edx = 0. Without CR4.PKE (#UD) or with ecx not zero (#GP) the
            // interpreter runs it.
            0x101 if insn.modrm == MODRM_RDPKRU && !insn.lock => self.rdpkru(insn_index, rip),
            // pushf (64-bit operand)
            0x9c if !insn.p66 => {
                self.pushf(insn_index, next, rip);
            }
            0xfb if !insn.lock => self.sti(insn_index, next, rip),
            // The VM does not map what `Cpu::task_priority_address` points to: the interpreter does
            // CR8 in a direct block.
            0x120 | 0x122 if self.addrs.direct && insn.reg == CR8 => return false,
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
                let from = if insn.vex_l { 0 } else { 1 };
                for register in 0..VZERO_REGISTERS {
                    self.zero_vector_lanes(register, from);
                }
                self.a.bind(resume);
                self.live = false;
            }
            // kortest and ktest k, k
            KORTEST | KTEST if insn.vex && insn.rep == 0 && !insn.vex_l && !is_mem => {
                self.opmask_test(&insn, insn.op == KORTEST, insn_index, rip);
            }
            // cmpxchg16b m128 (REX.W 0f c7 /1), with or without LOCK
            0x1c7 if is_mem && insn.reg & 7 == 1 && osz == 8 && !insn.addr32 => {
                self.cmpxchg16b(&insn, next, insn_index, rip);
            }
            // add/or/adc/sbb/and/sub/xor/cmp and test (`Lowering::Alu`), 8- and
            // 16-bit mul and imul (`Lowering::NarrowMultiply`)
            _ if Lowering::of(&insn).is_some() => {
                if lower::emit(self, &insn, next, insn_index, rip).is_none() {
                    return false;
                }
            }
            // group 3: /0 test r/m, imm; /2 not; /3 neg
            // shld/shrd r/m, r, imm8 or cl at 32 and 64 bits
            0x1a4 | 0x1ac | 0x1a5 | 0x1ad if wide && plain => {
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
                    insn_index,
                    rip,
                );
            }
            // group 3 /6 div and /7 idiv r/m at 32 and 64 bits
            0xf7 if wide && plain && matches!(insn.reg & 7, GROUP3_DIV | GROUP3_IDIV) => {
                self.divide(&insn, insn.reg & 7 == GROUP3_IDIV, next, insn_index, rip);
            }
            // group 3 /6 div and /7 idiv r/m8, and r/m16 (66, no REX.W)
            0xf6 | 0xf7
                if plain
                    && (insn.op == 0xf6 || osz == 2)
                    && matches!(insn.reg & 7, GROUP3_DIV | GROUP3_IDIV) =>
            {
                let size = if insn.op == 0xf6 { 1 } else { 2 };
                let signed = insn.reg & 7 == GROUP3_IDIV;
                self.divide_narrow(&insn, size, signed, next, insn_index, rip);
            }
            // bt/bts/btr/btc r/m, r and r/m, imm8 at 16, 32 and 64 bits
            0x1a3 | 0x1ab | 0x1b3 | 0x1bb if wide && plain || word => {
                let (_, operation) = *BIT_TEST_REGISTER_OFFSET
                    .iter()
                    .find(|&&(op, _)| op == insn.op)
                    .unwrap();
                self.bit_test(&insn, operation, None, next, insn_index, rip);
            }
            BIT_TEST_IMMEDIATE
                if (wide && plain || word) && insn.reg & 7 >= GROUP8_FIRST_BIT_OP =>
            {
                let operation = (insn.reg & 7) - GROUP8_FIRST_BIT_OP;
                let offset = insn.imm as u8 & (8 * osz - 1);
                self.bit_test(&insn, operation, Some(offset), next, insn_index, rip);
            }
            // leave: rsp = rbp, then pop rbp. The load comes first, so a faulting one changes
            // neither register.
            0xc9 if !insn.p66 && !insn.lock => {
                let address = Self::register_address(GUEST_RBP, 0);
                self.stack_load(address, VALUE, insn_index, rip);
                let frame = self.address_in_register(GUEST_RBP);
                self.a.lea(ADDR, mem(frame, PUSH_POP_SIZE));
                self.st_gpr(GUEST_RSP, ADDR);
                self.st_gpr(GUEST_RBP, VALUE);
            }
            // bswap r32 / r64 (the 16-bit form is undefined and stays in the interpreter)
            0x1c8..=0x1cf if wide => {
                let reg = opcode_register(&insn);
                match self.gpr_target(reg) {
                    Some(host) => self.a.write_pinned(|a| a.bswap_r(host, osz == 8)),
                    None => {
                        self.ld_gpr(VALUE, reg);
                        self.a.bswap_r(VALUE, osz == 8);
                        self.st_gpr(reg, VALUE);
                    }
                }
            }
            // xchg r8, r8 (86 register form), ah..bh included
            0x86 if !is_mem && !insn.lock => {
                let (first, first_high) = Self::named_register(&insn, insn.reg, 1);
                let (second, second_high) = Self::named_register(&insn, insn.rm, 1);
                self.read_reg(ACC, first, first_high, 1);
                self.read_reg(OPERAND, second, second_high, 1);
                self.write_reg(first, first_high, 1, OPERAND);
                self.write_reg(second, second_high, 1, ACC);
            }
            // xchg r, r (87 register form) and xchg rax, r (91..97, or 90 with REX.B; `f3 90` is
            // pause, left to the nop arm below) at 32 and 64 bits. The memory form is a locked
            // access and stays in the interpreter.
            0x87 | 0x90..=0x97
                if wide
                    && (insn.op != 0x87 || !is_mem)
                    && (insn.op != 0x90 || (insn.rex & GUEST_REX_B != 0 && insn.rep == 0)) =>
            {
                let (first, second) = if insn.op == 0x87 {
                    (insn.reg, insn.rm)
                } else {
                    (GUEST_RAX, opcode_register(&insn))
                };
                self.exchange_registers(first, second, osz);
            }
            // group 3 /4 mul and /5 imul r/m, one operand, at 32 and 64 bits
            0xf7 if wide && plain && matches!(insn.reg & 7, 4 | 5) => {
                self.mul_wide(&insn, insn.reg & 7 == 5, next, insn_index, rip);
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
                        insn_index,
                        rip,
                    ),
                    2 => self.not(&insn, dst, size, next, insn_index, rip),
                    _ => self.neg(&insn, dst, size, next, insn_index, rip),
                };
            }
            // group 4/5: /0 inc, /1 dec
            0xfe | 0xff if plain && insn.reg & 7 <= 1 => {
                let size = if insn.op == 0xfe { 1 } else { osz };
                self.inc_dec(
                    &insn,
                    insn.reg & 7 == 1,
                    Self::rm_dst(&insn, size),
                    size,
                    next,
                    insn_index,
                    rip,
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
                self.shift(
                    &insn,
                    kind,
                    Self::rm_dst(&insn, size),
                    count,
                    size,
                    next,
                    insn_index,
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
                    insn_index,
                    rip,
                    insn.md != 3 || !flags_dead_after(self.insns, insn_index as usize),
                );
            }
            // rol/ror r/m, imm8 | 1 | cl at 32 and 64 bits (a zero immediate count goes to the
            // interpreter)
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
                    insn_index,
                    rip,
                    insn.md != 3 || !flags_dead_after(self.insns, insn_index as usize),
                );
            }
            // shl/shr/sar r/m, imm8 | 1 | cl at 32 and 64 bits (/6 is the alias of /4). A zero
            // immediate count goes to the interpreter.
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
                    insn_index,
                    rip,
                );
            }
            // mov r/m8,r8 (88), r/m,r (89), r8,r/m8 (8a), r,r/m (8b)
            0x88..=0x8b if plain => {
                let size = if insn.op & 1 == 0 { 1 } else { osz };
                if insn.op < 0x8a {
                    let (src_reg, src_high) = Self::named_register(&insn, insn.reg, size);
                    match Self::rm_dst(&insn, size) {
                        Dst::Mem => {
                            let value = self.value_of(src_reg, src_high, size);
                            let address = self.operand_address(&insn, next);
                            self.mem_store(address, value, size, insn_index, next, rip);
                        }
                        Dst::Reg(reg, high) => self.copy_reg((reg, high), (src_reg, src_high), size),
                    }
                } else {
                    let dst = Self::named_register(&insn, insn.reg, size);
                    match Self::rm_src(&insn, size) {
                        Src::Reg(reg, high) => self.copy_reg(dst, (reg, high), size),
                        _ => {
                            let address = self.operand_address(&insn, next);
                            if dst.1 {
                                self.mem_load(address, VALUE, size, false, insn_index, rip);
                                self.write_reg(dst.0, true, size, VALUE);
                            } else {
                                self.load_to_gpr(address, dst.0, size, size, false, insn_index, rip);
                            }
                        }
                    }
                }
            }
            // group 11 /0: mov r/m8, imm8 (c6) and mov r/m, imm (c7)
            0xc6 | 0xc7 if plain && insn.reg & 7 == 0 => {
                let size = if insn.op == 0xc6 { 1 } else { osz };
                let v = Self::imm_for(size, insn.imm);
                match Self::rm_dst(&insn, size) {
                    Dst::Mem => {
                        let address = self.operand_address(&insn, next);
                        let value = self.value_of_immediate(v, size);
                        self.mem_store(address, value, size, insn_index, next, rip);
                    }
                    Dst::Reg(reg, high) => self.set_reg(reg, high, size, v),
                }
            }
            // mov r8, imm8 and mov r, imm32/imm64 (register in the opcode, extended by REX.B)
            0xb0..=0xbf if plain => {
                let size = if insn.op < 0xb8 { 1 } else { osz };
                let (reg, high) = Self::named_register(&insn, opcode_register(&insn), size);
                self.set_reg(reg, high, size, Self::imm_for(size, insn.imm));
            }
            // setcc r/m8. The condition goes into VALUE before the address is formed: for a
            // memory destination the store's probe would clobber the host flags.
            0x190..=0x19f if plain => {
                let cc = (insn.op & 15) as u8;
                let dst = Self::rm_dst(&insn, 1);
                if let Dst::Reg(reg, _) = dst {
                    // Before the condition is in the host flags, which storing may clobber.
                    self.before_write(reg);
                }
                if let Dst::Reg(reg, false) = dst
                    && self.want_host_flags(condition_reads(cc))
                {
                    match pinned_host(reg) {
                        Some(host) => self.a.write_pinned(|a| a.setcc(cc, host)),
                        None => self.a.setcc_m(cc, register_slot(reg, false)),
                    }
                    self.inlined += 1;
                    return true;
                }
                self.condition_to_register(cc, VALUE);
                match dst {
                    Dst::Reg(reg, high) => self.write_reg(reg, high, 1, VALUE),
                    Dst::Mem => {
                        let address = self.operand_address(&insn, next);
                        self.mem_store(address, StoredValue::Register(VALUE), 1, insn_index, next, rip);
                    }
                }
            }
            // cmovcc r, r/m at 16, 32 and 64 bits. The source is always read (it can fault) and
            // a 32-bit destination is zero-extended whether or not it moves, which the host cmov
            // does too; a 16-bit one runs as a 32-bit cmov of zero-extended words whose low word
            // is stored back, so bits 63:16 stay. With live flags and a register source the host
            // cmov reads them directly; otherwise the condition is evaluated first, into a
            // register that survives the source's memory access, and tested afterwards.
            0x140..=0x14f if wide || word => {
                let cc = (insn.op & 15) as u8;
                let source = Self::rm_src(&insn, osz);
                let reads = condition_reads(cc);
                // Before the condition is in the host flags, which storing may clobber.
                self.before_write(insn.reg);
                let ready = match source {
                    Src::Reg(..) => self.want_host_flags(reads),
                    // The load clobbers the host flags.
                    _ => self.can_remake_host_flags(reads),
                };
                match source {
                    Src::Reg(reg, _) if ready && osz >= 4 => {
                        let target = pinned_host(insn.reg);
                        if target.is_none() {
                            self.read_reg(ACC, insn.reg, false, osz);
                        }
                        let result = target.unwrap_or(ACC);
                        match pinned_host(reg) {
                            Some(host) => self
                                .a
                                .write_pinned(|a| a.cmov_rr(cc, result, host, osz == 8)),
                            None => self.a.write_pinned(|a| {
                                a.cmov_rm(cc, result, register_slot(reg, false), osz == 8)
                            }),
                        }
                        if target.is_some() {
                            self.inlined += 1;
                            return true;
                        }
                    }
                    _ if ready => {
                        match source {
                            Src::Reg(reg, _) => self.read_reg(VALUE, reg, false, osz),
                            _ => {
                                let address = self.operand_address(&insn, next);
                                self.mem_load(address, VALUE, osz, false, insn_index, rip);
                            }
                        }
                        self.want_host_flags(reads);
                        self.read_reg(ACC, insn.reg, false, osz);
                        self.a.cmov_rr(cc, ACC, VALUE, osz == 8);
                    }
                    _ => {
                        // The condition is worked out before the source's memory access, whose
                        // slow path clobbers every scratch register, so it waits in the frame
                        // then.
                        self.condition_to_register(cc, SCRATCH_C);
                        match source {
                            Src::Reg(reg, _) => self.read_reg(VALUE, reg, false, osz),
                            _ => {
                                self.a.st(mem(RSP, CARRY_IN_SLOT), SCRATCH_C, 8);
                                let address = self.operand_address(&insn, next);
                                self.mem_load(address, VALUE, osz, false, insn_index, rip);
                                self.a.ld(SCRATCH_C, mem(RSP, CARRY_IN_SLOT));
                            }
                        }
                        self.read_reg(ACC, insn.reg, false, osz);
                        self.a.test_rr(SCRATCH_C, SCRATCH_C, false);
                        self.a.cmov_rr(NE, ACC, VALUE, osz == 8);
                        self.live = false;
                    }
                }
                self.write_reg(insn.reg, false, osz, ACC);
            }
            // imul r, r/m (0f af) and imul r, r/m, imm32 / imm8 (69, 6b) at 32 and 64 bits
            0x1af | 0x69 | 0x6b if wide => self.imul(&insn, osz, next, insn_index, rip),
            // group 5: /2 call near, /4 jmp near (r/m64), /6 push r/m64
            0xff if plain && !insn.p66 && matches!(insn.reg & 7, 2 | 4 | 6) => {
                match Self::rm_src(&insn, 8) {
                    Src::Reg(reg, _) => self.read_reg(VALUE, reg, false, 8),
                    _ => {
                        let address = self.operand_address(&insn, next);
                        self.mem_load(address, VALUE, 8, false, insn_index, rip);
                    }
                }
                match insn.reg & 7 {
                    2 => {
                        // The target is read before the push, so `call [rsp + n]` sees the old
                        // rsp.
                        self.a.mov_rr(OPERAND, VALUE, true);
                        if insn.is_call_through_memory() {
                            self.push_past_operand(next, insn_index, rip);
                        } else {
                            self.rip_to(VALUE, next);
                            self.store_return_address(insn_index, rip);
                            self.shadow_stack_push(insn_index, rip);
                        }
                        self.move_rsp(-PUSH_POP_SIZE);
                        self.push_return(next);
                        self.chain_exit(retired);
                        self.inlined += 1;
                        return true;
                    }
                    4 => {
                        self.a.mov_rr(OPERAND, VALUE, true);
                        self.chain_exit(retired);
                        self.inlined += 1;
                        return true;
                    }
                    _ => {
                        self.push_value(StoredValue::Register(VALUE), insn_index, next, rip);
                    }
                }
            }
            // lfence, mfence, sfence. The host orders all but a store before a later load, which
            // only another vCPU's thread can tell: mfence is the host's own then.
            0x1ae if !is_mem && insn.rep == 0 && matches!(insn.reg & 7, 5..=7) => {
                if insn.reg & 7 == 6 && self.ordered_memory {
                    self.a.mfence();
                }
            }
            // cdqe / cwde: sign-extend eax (ax) into rax (eax). Loads and `mov`s only, so the
            // host flags survive.
            0x98 if wide => {
                self.extend_reg(GUEST_RAX, osz, (GUEST_RAX, false), osz / 2, true);
            }
            // cqo / cdq: rdx (edx, zero-extended) gets the sign of rax (eax). The host `cdq`
            // leaves the flags alone.
            0x99 if wide => {
                self.read_reg(ACC, GUEST_RAX, false, osz);
                // `cdq` writes edx, which clears the upper half.
                self.a.cdq(osz == 8);
                self.st_gpr(GUEST_RDX, ADDR);
            }
            // lea; `ea` would add a segment base, which lea must not
            0x8d if wide && is_mem => {
                if has_segment_base(&insn) {
                    return false;
                }
                self.lea(&insn, osz, next);
            }
            // movsxd r64, r/m32
            0x63 if osz == 8 && !insn.addr32 && !insn.lock && !insn.p66 && (!is_mem || plain) => {
                if is_mem {
                    let address = self.operand_address(&insn, next);
                    self.load_to_gpr(address, insn.reg, 8, 4, true, insn_index, rip);
                } else {
                    self.extend_reg(insn.reg, 8, (insn.rm, false), 4, true);
                }
            }
            // movzx (0f b6, b7) / movsx (0f be, bf) from a byte (even opcode) or word source; a
            // 16-bit destination (66) keeps bits 63:16
            0x1b6 | 0x1b7 | 0x1be | 0x1bf if (wide || word) && (!is_mem || plain) => {
                let source_size: u8 = if insn.op & 1 == 0 { 1 } else { 2 };
                let signed = insn.op >= 0x1b8;
                // An ah/ch/dh/bh source is bits 15:8.
                let source = Self::named_register(&insn, insn.rm, source_size);
                if is_mem {
                    let address = self.operand_address(&insn, next);
                    self.load_to_gpr(address, insn.reg, osz, source_size, signed, insn_index, rip);
                } else if osz == 2 {
                    self.read_reg_extended(VALUE, source.0, source.1, source_size, signed);
                    self.write_reg(insn.reg, false, osz, VALUE);
                } else {
                    self.extend_reg(insn.reg, osz, source, source_size, signed);
                }
            }
            // bsf/bsr (no prefix) and tzcnt/lzcnt (F3) at 32 and 64 bits
            BIT_SCAN_FORWARD | BIT_SCAN_REVERSE if wide && plain && matches!(insn.rep, 0 | 1) => {
                let scan = match (insn.op, insn.rep) {
                    (BIT_SCAN_FORWARD, 0) => BitScan::Bsf,
                    (BIT_SCAN_REVERSE, 0) => BitScan::Bsr,
                    (BIT_SCAN_FORWARD, _) => BitScan::Tzcnt,
                    _ => BitScan::Lzcnt,
                };
                self.bit_scan(&insn, scan, next, insn_index, rip);
            }
            // popcnt r, r/m at 32 and 64 bits (F3), on the host's own where it has one
            POPCNT if (wide || word) && insn.rep == PREFIX_F3 && host_has_popcnt() => {
                self.popcnt(&insn, next, insn_index, rip);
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
                    && (osz == 4 || osz == 8)
                    && (!is_mem || plain) =>
            {
                match (insn.op, insn.rep, insn.p66) {
                    (VEX_BMI_SHIFT_OR_BEXTR, 0, true) => {
                        self.bmi_shift(&insn, SHL, next, insn_index, rip)
                    }
                    (VEX_BMI_SHIFT_OR_BEXTR, PREFIX_F2, false) => {
                        self.bmi_shift(&insn, SHR, next, insn_index, rip)
                    }
                    (VEX_BMI_SHIFT_OR_BEXTR, PREFIX_F3, false) => {
                        self.bmi_shift(&insn, SAR, next, insn_index, rip)
                    }
                    (VEX_BMI_BZHI_PEXT_PDEP, 0, false) => self.bzhi(&insn, next, insn_index, rip),
                    (VEX_BMI_SHIFT_OR_BEXTR, 0, false) => {
                        self.bextr(&insn, next, insn_index, rip)
                    }
                    (VEX_BMI_ANDN, 0, false) => self.andn(&insn, next, insn_index, rip),
                    (VEX_BMI_MULX, PREFIX_F2, false) => self.mulx(&insn, next, insn_index, rip),
                    // A nonzero vvvv is #UD, which the interpreter raises.
                    (VEX_BMI_RORX, PREFIX_F2, false) if insn.vex_v == 0 => {
                        self.rorx(&insn, next, insn_index, rip)
                    }
                    (VEX_BMI_GROUP17, 0, false)
                        if matches!(
                            insn.reg & 7,
                            BMI_GROUP_BLSR | BMI_GROUP_BLSMSK | BMI_GROUP_BLSI
                        ) =>
                    {
                        self.lowest_set_bit(&insn, insn.reg & 7, next, insn_index, rip)
                    }
                    _ => return false,
                }
            }
            // adcx (66) and adox (F3) r, r/m at 32 and 64 bits. The 66 is part of the opcode, so
            // the operand size is 64 with REX.W and 32 otherwise.
            // crc32 r, r/m8 and r, r/m16/32/64 (F2), on the host's own
            CRC32_BYTE | CRC32
                if !insn.vex
                    && !insn.evex
                    && plain
                    && insn.rep == PREFIX_F2
                    && host_has_crc32() =>
            {
                self.crc32(&insn, next, insn_index, rip);
            }
            ADCX_ADOX
                if !insn.vex
                    && !insn.evex
                    && plain
                    && matches!((insn.p66, insn.rep), (true, 0) | (false, PREFIX_F3)) =>
            {
                self.add_carry_chain(&insn, insn.rep == PREFIX_F3, next, insn_index, rip);
            }
            // movd/movq between an xmm register and a general register or memory
            MOVD_TO_VECTOR | MOVD_FROM_VECTOR
                if plain && !insn.vex && !insn.evex && insn.p66 && insn.rep == 0 =>
            {
                self.movd(&insn, insn.op == MOVD_TO_VECTOR, next, insn_index, rip);
            }
            // push r64. The register is read before rsp moves, so `push rsp` pushes the old value.
            0x50..=0x57 if !insn.p66 => {
                let r = opcode_register(&insn);
                let value = self.value_of(r, false, PUSH_POP_SIZE as u8);
                self.push_value(value, insn_index, next, rip);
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
                let value = self.value_of_immediate(insn.imm as u64, PUSH_POP_SIZE as u8);
                self.push_value(value, insn_index, next, rip);
            }
            // pop r64. The register is written last so `pop rsp` ends up with the popped value.
            0x58..=0x5f if !insn.p66 => {
                let r = opcode_register(&insn);
                let slot = Self::register_address(GUEST_RSP, 0);
                // pop rsp keeps the popped value, not the raised pointer.
                let target = if r == GUEST_RSP {
                    None
                } else {
                    self.gpr_target(r)
                };
                self.stack_load(slot, target.unwrap_or(VALUE), insn_index, rip);
                self.move_rsp(PUSH_POP_SIZE);
                if target.is_none() {
                    self.st_gpr(r, VALUE);
                }
            }
            // nop, prefetchw (0f 0d), and the 0f 18..1f hint/nop group: nothing to emit. 0x90
            // with REX.B is xchg r8, rax.
            0x90 | 0x10d | 0x118..=0x11f => {
                // `f3 90` is pause: an SVM guest can intercept it, so it goes through `exec`
                if insn.op == 0x90 && (insn.rex & GUEST_REX_B != 0 || insn.rep != 0)
                    || is_rdssp(&insn)
                {
                    return false;
                }
            }
            // jcc rel8 / rel32
            0x70..=0x7f | 0x180..=0x18f => {
                let target = next.wrapping_add(insn.imm as u64);
                let last = index + 1 == self.insns.len() && !self.ends_vector_loop;
                self.jcc((insn.op & 15) as u8, target, next, retired, last);
                self.inlined += 1;
                return true;
            }
            // jrcxz rel8, or jecxz with 67
            JRCXZ => {
                let target = next.wrapping_add(insn.imm as u64);
                let last = index + 1 == self.insns.len() && !self.ends_vector_loop;
                self.jrcxz(&insn, target, next, retired, last);
                self.inlined += 1;
                return true;
            }
            // jmp rel32 / rel8
            0xe9 | 0xeb => {
                if let Some(target_index) = self.plan.targets[index] {
                    // Into the region: nothing at all when the target is next in the list.
                    if !self.plan.falls_to_target(index) {
                        let branch = self.a.label();
                        self.a.jmp(branch);
                        self.internal_branch(branch, index, target_index);
                    }
                    self.inlined += 1;
                    return true;
                }
                let target = next.wrapping_add(insn.imm as u64);
                self.count_exit(ExitSource::Jump, next, target);
                self.chain_to(target, retired);
                self.inlined += 1;
                return true;
            }
            // call rel32
            0xe8 => {
                self.rip_to(VALUE, next);
                self.store_return_address(insn_index, rip);
                // `call` to the next instruction (getting rip) leaves the shadow stack alone.
                if insn.imm != 0 {
                    self.shadow_stack_push(insn_index, rip);
                }
                self.move_rsp(-PUSH_POP_SIZE);
                if insn.imm != 0 {
                    self.push_return(next);
                }
                let target = next.wrapping_add(insn.imm as u64);
                self.count_exit(ExitSource::Call, next, target);
                self.chain_to(target, retired);
                self.inlined += 1;
                return true;
            }
            // ret
            0xc3 => {
                let slot = Self::register_address(GUEST_RSP, 0);
                self.stack_load(slot, OPERAND, insn_index, rip);
                self.shadow_stack_pop(insn_index, rip);
                self.move_rsp(PUSH_POP_SIZE);
                self.return_exit(retired);
                self.inlined += 1;
                return true;
            }
            // movups/movupd, movaps/movapd, movntps/movntpd, movntdq(a), movdqa/movdqu
            0x110 | 0x111 | 0x128 | 0x129 | MOVNTPS | MOVNTDQ | MOVNTDQA | 0x16f | 0x17f
                if plain && vector_move(&insn).is_some() =>
            {
                let form = vector_move(&insn).unwrap();
                self.vector_move(&insn, form, next, insn_index, rip);
            }
            // MMX moves, lane arithmetic, punpckl* and pshufw (`MmxForm`)
            _ if plain && mmx_form(&insn).is_some_and(|form| self.mmx_form_supported(form)) => {
                let form = mmx_form(&insn).unwrap();
                self.mmx(&insn, form, next, insn_index, rip);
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
                // pmovmskb has no memory form (the #UD stays with the interpreter)
                if plain
                    && vector_alu(&insn)
                        .is_some_and(|form| form.op != VectorOp::MoveMask || !is_mem) =>
            {
                let form = vector_alu(&insn).unwrap();
                self.vector_alu(&insn, form, next, insn_index, rip);
            }
            // psrlq/psllq/psrldq/pslldq xmm, imm8 (66 0f 73 /2 /6 /3 /7)
            PSHIFT_QUADWORD_IMMEDIATE if plain => {
                let Some((_, count)) = vector_shift(&insn) else {
                    return false;
                };
                self.vector_shift(&insn, count, insn_index, rip);
            }
            // movq xmm/m64, xmm (66 0f d6)
            MOVQ_STORE if plain && is_movq_store(&insn) => {
                self.movq_store(&insn, next, insn_index, rip);
            }
            // movss/movsd, movlps/movlpd, movhps/movhpd and movq xmm, xmm/m64 (`partial_move`)
            _ if plain && partial_move(&insn).is_some() => {
                let form = partial_move(&insn).unwrap();
                self.partial_move(&insn, form, next, insn_index, rip);
            }
            // movmskps/movmskpd (`float_move_mask`)
            _ if plain && float_move_mask_form(&insn).is_some() => {
                let form = float_move_mask_form(&insn).unwrap();
                self.float_move_mask(&insn, form, insn_index, rip);
            }
            // pinsrb/w/d/q, pextrb/w/d/q, insertps and extractps (`insert_extract`), where the
            // host has them (SSE4.1 but for words)
            _ if plain
                && insert_extract_form(&insn).is_some_and(|form| {
                    form.element_log2 == 1 || self.addrs.vector_features.sse41
                }) =>
            {
                let form = insert_extract_form(&insn).unwrap();
                self.insert_extract(&insn, form, next, insn_index, rip);
            }
            // pmovzx/pmovsx in every encoding (`extend`), on SSE4.1's
            _ if plain
                && self.addrs.vector_features.sse41
                && extend_form(&insn).is_some() =>
            {
                let form = extend_form(&insn).unwrap();
                self.extend(&insn, form, next, insn_index, rip);
            }
            // vpsllv/vpsrlv/vpsrav (`variable_shift`)
            _ if plain && variable_shift_form(&insn).is_some() => {
                let form = variable_shift_form(&insn).unwrap();
                self.variable_shift(&insn, form, next, insn_index, rip);
            }
            // EVEX integer and floating-point compares into an opmask (`mask_compare`); the
            // quadword ones need SSE4.2's pcmpgtq
            _ if plain
                && mask_compare_form(&insn).is_some_and(|form| {
                    form.element_log2 < 3 || self.addrs.vector_features.sse42
                }) =>
            {
                let form = mask_compare_form(&insn).unwrap();
                self.mask_compare(&insn, form, next, insn_index, rip);
            }
            // vpternlogd/q (`ternary_logic`)
            _ if plain && ternary_logic_form(&insn).is_some() => {
                let form = ternary_logic_form(&insn).unwrap();
                self.ternary_logic(&insn, form, next, insn_index, rip);
            }
            // Lane-engine and floating-point forms with an EVEX.b broadcast memory operand
            // (`broadcast_memory`)
            _ if plain
                && evex_broadcast_form(&insn)
                    .is_some_and(|form| self.lane_form_supported(&form.form)) =>
            {
                let form = evex_broadcast_form(&insn).unwrap();
                self.evex(
                    &insn,
                    form.form,
                    Some(form.element_log2),
                    next,
                    insn_index,
                    rip,
                );
            }
            _ if plain
                && float_broadcast_form(&insn)
                    .is_some_and(|form| self.float_form_supported(&form)) =>
            {
                let form = float_broadcast_form(&insn).unwrap();
                if self.host_float {
                    self.host_float_vector(&insn, form, true, next, insn_index, rip);
                } else {
                    self.float_vector(&insn, form, true, next, insn_index, rip);
                }
            }
            // ucomis/comis and the scalar conversions in every encoding (`scalar_float`)
            _ if plain && scalar_float_form(&insn).is_some() => {
                let form = scalar_float_form(&insn).unwrap();
                if self.host_float {
                    self.host_scalar_float(&insn, form, next, insn_index, rip);
                } else {
                    self.scalar_float(&insn, form, next, insn_index, rip);
                }
            }
            // Packed conversions between dwords, singles and doubles (`float_convert`), where
            // the host can check their operands
            _ if plain
                && convert_form(&insn).is_some_and(|form| self.convert_form_supported(&form)) =>
            {
                let form = convert_form(&insn).unwrap();
                if self.host_float {
                    self.host_float_convert(&insn, form, next, insn_index, rip);
                } else {
                    self.float_convert(&insn, form, next, insn_index, rip);
                }
            }
            // Floating-point sqrt/add/mul/sub/min/div/max in every encoding and the FMAs
            // (`float_vector`), where the host has the instructions
            _ if plain
                && float_form(&insn).is_some_and(|form| self.float_form_supported(&form)) =>
            {
                let form = float_form(&insn).unwrap();
                if self.host_float {
                    self.host_float_vector(&insn, form, false, next, insn_index, rip);
                } else {
                    self.float_vector(&insn, form, false, next, insn_index, rip);
                }
            }
            // The legacy SSE forms of the lane engine (`vector::legacy_form`): arithmetic, packs,
            // unpacks, shuffles, blends and shifts the paths above do not take, where the host
            // has the instructions (a pshufd without SSSE3 still finds `whole_vector`)
            _ if plain
                && legacy_form(&insn).is_some_and(|form| self.lane_form_supported(&form)) =>
            {
                let form = legacy_form(&insn).unwrap();
                self.evex(&insn, form, None, next, insn_index, rip);
            }
            // AES-NI and PCLMULQDQ in every encoding, where the host has them (`crypto`)
            _ if plain && crypto_form(&insn).is_some_and(|form| self.crypto_supported(form)) => {
                self.crypto(&insn, crypto_form(&insn).unwrap(), next, insn_index, rip);
            }
            // The SHA extensions, pshufd, palignr, pshufb, the SSE2 integer instructions that
            // `vector_alu` leaves, pshuflw/pshufhw, pblendw, movhlps/movlhps: see `whole_vector`
            _ if plain && whole_vector(&insn).is_some() => {
                let form = whole_vector(&insn).unwrap();
                self.whole_vector(&insn, form, next, insn_index, rip);
            }
            // vextracti128 and its kin between registers (`lane_extract_form`)
            _ if plain && lane_extract_form(&insn).is_some() => {
                let (insn, form) = lane_extract_form(&insn).unwrap();
                self.evex(&insn, form, None, next, insn_index, rip);
            }
            // AVX and AVX-512 data movement, integer logic, arithmetic and compares, byte compares
            // into an opmask register, vpmovmskb, broadcasts from a general register and kmov
            // (see `evex_form`)
            _ if insn.evex || insn.vex => {
                let Some(form) = evex_form(&insn) else {
                    return false;
                };
                if is_mem && !plain || !self.lane_form_supported(&form) {
                    return false;
                }
                self.evex(&insn, form, None, next, insn_index, rip);
            }
            _ => return false,
        }
        self.inlined += 1;
        true
    }

    /// swapgs, clac, stac or cli, inline at CPL 0. At any other CPL (or, for cli, CPL > IOPL,
    /// which CPL 0 never is) the out-of-line interpreter fallback raises #GP or #UD. None of the
    /// four can be intercepted by an SVM guest's host, so a nested guest runs them here too.
    /// clac also goes out of line while the TLB holds translations only AC allows, for the
    /// interpreter to empty them (`Cpu::forget_ac_translations`).
    fn ring0_system(&mut self, insn: &Insn, insn_index: u32, rip: u64) {
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        self.a.cmp_m8_imm(mem(CPU, CPL), 0);
        self.a.jcc(NE, slow);
        if insn.op == 0x101 && insn.modrm == MODRM_CLAC {
            self.a.cmp_m8_imm(mem(CPU, TLB_HOLDS_AC), 0);
            self.a.jcc(NE, slow);
        }
        if insn.op == 0x101 && insn.modrm == MODRM_SWAPGS {
            self.a.ld(SCRATCH_A, mem(CPU, GS_BASE));
            self.a.ld(SCRATCH_C, mem(CPU, KGSBASE));
            self.a.st(mem(CPU, GS_BASE), SCRATCH_C, 8);
            self.a.st(mem(CPU, KGSBASE), SCRATCH_A, 8);
        } else {
            // `!IF` and `!AC` fit a sign-extended imm32, so the and keeps the upper half.
            let (op, bits) = match (insn.op, insn.modrm) {
                (0xfa, _) => (AND, !IF as i32),
                (_, MODRM_CLAC) => (AND, !AC as i32),
                _ => (OR, AC as i32),
            };
            self.a.ld(SCRATCH_A, mem(CPU, EFLAGS));
            self.a.alu_ri(op, SCRATCH_A, bits, true);
            self.a.st(mem(CPU, EFLAGS), SCRATCH_A, 8);
        }
        self.a.bind(resume);
        // The compare (and the fallback's call) clobbered the host flags.
        self.live = false;
    }

    /// Starts an inline SSE instruction: registers its out-of-line interpreter fallback and, for
    /// the first one of the block, checks the SSE gate (#UD for CR0.EM or no CR4.OSFXSR, #NM for
    /// CR0.TS), jumping to the fallback so the interpreter raises the exception. Returns the
    /// fallback's entry and the label to bind where the inline code ends.
    fn sse_entry(&mut self, insn_index: u32, rip: u64) -> (Label, Label) {
        self.make_room(insn_index);
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        if !self.sse_gated {
            self.sse_gated = true;
            self.mmx_gated = true;
            self.test_control_bits(CR0, CR0_EM | CR0_TS);
            self.a.jcc(NE, slow);
            self.test_control_bits(CR4, CR4_OSFXSR);
            self.a.jcc(E, slow);
        }
        (slow, resume)
    }

    /// Host ZF = none of `bits`, which are in one byte, is set in the control register at `Cpu`
    /// offset `register`.
    fn test_control_bits(&mut self, register: i32, bits: u64) {
        let byte = bits.trailing_zeros() / u8::BITS;
        let bits = u8::try_from(bits >> (byte * u8::BITS)).expect("bits of one byte");
        self.a.test_m8_imm(mem(CPU, register + byte as i32), bits);
    }

    /// Starts an inline AVX or AVX-512 instruction: registers its out-of-line interpreter fallback
    /// and, for the first one of the block that needs `gate`, checks `Cpu::vex_gate` (`Avx`) or
    /// `Cpu::evex_gate` (`Avx512`): #UD without CR4.OSXSAVE or the state in XCR0, #NM under
    /// CR0.TS, jumping to the fallback so the interpreter raises the exception. A passed AVX-512
    /// check covers later AVX ones, not the reverse. Like the SSE gate it holds for the whole
    /// block. Legacy SSE forms of the lane engine (`VectorGate::Sse`) take the SSE gate instead.
    fn evex_entry(&mut self, gate: VectorGate, insn_index: u32, rip: u64) -> (Label, Label) {
        if gate == VectorGate::Sse {
            return self.sse_entry(insn_index, rip);
        }
        if gate != VectorGate::Mmx {
            self.make_room(insn_index);
        }
        let (slow, resume) = self.exec_fallback(insn_index, rip);
        if gate == VectorGate::Mmx {
            if !self.mmx_gated {
                self.mmx_gated = true;
                self.test_control_bits(CR0, CR0_EM | CR0_TS);
                self.a.jcc(NE, slow);
            }
            // A pending x87 exception is #MF. Not once a block: x87 instructions of the same block
            // can leave one.
            self.test_control_bits(FSW, FSW_ERROR_SUMMARY as u64);
            self.a.jcc(NE, slow);
            return (slow, resume);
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
            self.test_control_bits(CR4, CR4_OSXSAVE);
            self.a.jcc(E, slow);
            self.a.ld(SCRATCH_A, mem(CPU, XCR0));
            self.a.alu_ri(AND, SCRATCH_A, state as i32, true);
            self.a.alu_ri(CMP, SCRATCH_A, state as i32, true);
            self.a.jcc(NE, slow);
            self.test_control_bits(CR0, CR0_TS);
            self.a.jcc(NE, slow);
        }
        (slow, resume)
    }

    /// The host's memory operand, by `ADDR` or a pinned guest register, for that
    /// of an inline AVX-512 instruction, `bytes` long and inside one page; an `aligned`
    /// operand off a `bytes` boundary, a TLB miss or a page crossing jumps to `slow`, the
    /// interpreter. The compressed disp8 is scaled by the vector length, as in
    /// `Cpu::evex_address`.
    fn evex_memory(
        &mut self,
        insn: &Insn,
        bytes: u32,
        aligned: bool,
        write: bool,
        next: u64,
        slow: Label,
    ) -> Mem {
        let mut insn = *insn;
        if insn.evex_disp8 {
            insn.disp *= bytes as i64;
        }
        let tag = if write { TLB_TAG_WRITE } else { TLB_TAG_READ };
        let alignment = if aligned { bytes as i32 } else { 1 };
        let operand = self.host_operand(&insn, next, bytes as u8, tag, alignment, slow);
        if self.addrs.direct {
            return operand;
        }
        if operand != mem(ADDR, 0) {
            self.a.lea(ADDR, operand);
        }
        mem(ADDR, 0)
    }

    /// Per byte, `predicate` (the vpcmp immediate) of xmm0 against xmm1 into xmm0, all ones where
    /// it holds. SSE2 has only signed greater-than and equality, so the unsigned orders go
    /// through min/max and the rest through inversion; xmm3 is the scratch.
    fn compare_bytes(&mut self, signed: bool, predicate: u8) {
        let (a, b, temporary) = (HOST_XMM_DST, HOST_XMM_SRC, HOST_XMM_OLD);
        // a >= b / a <= b unsigned: min or max of the pair equals a
        let bounded = |this: &mut Self, opcode: u8| {
            this.vector_copy(temporary, a);
            this.vector_op(opcode, temporary, b);
            this.vector_op(OPCODE_PCMPEQB, temporary, a);
            this.vector_copy(a, temporary);
        };
        let greater_signed = |this: &mut Self| this.vector_op(OPCODE_PCMPGTB, a, b);
        let less_signed = |this: &mut Self| {
            this.vector_copy(temporary, b);
            this.vector_op(OPCODE_PCMPGTB, temporary, a);
            this.vector_copy(a, temporary);
        };
        let invert = |this: &mut Self| {
            this.vector_op(OPCODE_PCMPEQB, temporary, temporary);
            this.vector_op(OPCODE_PXOR, a, temporary);
        };
        match (predicate, signed) {
            (VPCMP_EQUAL, _) => self.vector_op(OPCODE_PCMPEQB, a, b),
            (VPCMP_NOT_EQUAL, _) => {
                self.vector_op(OPCODE_PCMPEQB, a, b);
                invert(self);
            }
            (VPCMP_FALSE, _) => self.vector_op(OPCODE_PXOR, a, a),
            (VPCMP_LESS, false) => {
                bounded(self, OPCODE_PMAXUB);
                invert(self);
            }
            (VPCMP_LESS_EQUAL, false) => bounded(self, OPCODE_PMINUB),
            (VPCMP_NOT_LESS, false) => bounded(self, OPCODE_PMAXUB),
            (VPCMP_NOT_LESS_EQUAL, false) => {
                bounded(self, OPCODE_PMINUB);
                invert(self);
            }
            (VPCMP_LESS, true) => less_signed(self),
            (VPCMP_LESS_EQUAL, true) => {
                greater_signed(self);
                invert(self);
            }
            (VPCMP_NOT_LESS, true) => {
                less_signed(self);
                invert(self);
            }
            (VPCMP_NOT_LESS_EQUAL, true) => greater_signed(self),
            _ => self.vector_op(OPCODE_PCMPEQB, a, a),
        }
    }

    /// Loads the write mask register of `insn` into `ACC` and the address of the expansion table
    /// for `element_log2` into `OPERAND` (not needed with AVX-512's opmask registers), for
    /// `commit_vector_lane`.
    fn begin_masked_write(&mut self, insn: &Insn, element_log2: u32) {
        self.a
            .ld(ACC, mem(CPU, OPMASK + OPMASK_SIZE * insn.evex_mask as i32));
        if !self.addrs.vector_features.avx512 {
            if let Some(tables) = self.addrs.opmask_expansion {
                let row = size_of_val(&OPMASK_EXPANSION[0]) as u64 * element_log2 as u64;
                self.a.lea_abs(OPERAND, tables + row);
                return;
            }
            let table = OPMASK_EXPANSION[element_log2 as usize].as_ptr() as u64;
            self.a
                .mov_imm64_relocated(OPERAND, table, RelocTarget::Address(table));
        }
    }

    /// Stores the lane in xmm0 to lane `lane` of vector register `register`, under the write mask
    /// when the instruction has one (`begin_masked_write` came first): elements whose mask bit is
    /// clear keep the old value, or become zero with EVEX.z. The mask bits of the lane become an
    /// all-ones-or-zero vector half by half through `OPMASK_EXPANSION`.
    fn commit_vector_lane(&mut self, insn: &Insn, element_log2: u32, register: u8, lane: u32) {
        self.commit_vector_lane_from(HOST_XMM_DST, insn, element_log2, register, lane);
    }

    /// `commit_vector_lane` of host xmm register `value` (any but `HOST_XMM_SELECT` and
    /// `HOST_XMM_OLD`, which the masked path uses), which a masked commit changes.
    fn commit_vector_lane_from(
        &mut self,
        value: u8,
        insn: &Insn,
        element_log2: u32,
        register: u8,
        lane: u32,
    ) {
        debug_assert!(value != HOST_XMM_SELECT && value != HOST_XMM_OLD);
        let offset = vector_lane_offset(register, lane) as i32;
        if insn.evex_mask == 0 {
            self.store_lane(value, offset);
            return;
        }
        let elements_per_lane = 16 >> element_log2;
        if self.addrs.vector_features.avx512 {
            // The lane's mask bits straight into a host opmask register, and one masked move:
            // vmovdqu8/16/32/64 reads only the low bits it has elements for. k1 is volatile on
            // every ABI and loaded right before its use, so nothing needs saving.
            const HOST_OPMASK: u8 = 1;
            let shift = lane * elements_per_lane;
            self.a.mov_rr(SCRATCH_A, ACC, true);
            if shift != 0 {
                self.a.shift_ri(SHR, SCRATCH_A, shift as u8, true);
            }
            self.a.kmovq_from_gpr(HOST_OPMASK, SCRATCH_A);
            if insn.evex_zeroing {
                self.a
                    .masked_move(element_log2, value, value, HOST_OPMASK, true);
                self.store_lane(value, offset);
            } else {
                self.load_lane(HOST_XMM_OLD, offset);
                self.a
                    .masked_move(element_log2, HOST_XMM_OLD, value, HOST_OPMASK, false);
                self.store_lane(HOST_XMM_OLD, offset);
            }
            return;
        }
        self.select_masked_elements(ACC, element_log2, lane);
        // value = new & select, then merged with the old & !select unless zeroing
        self.a.xmm_op(OPCODE_PAND, value, HOST_XMM_SELECT);
        if !insn.evex_zeroing {
            self.load_lane(HOST_XMM_OLD, offset);
            self.a.xmm_op(OPCODE_PANDN, HOST_XMM_SELECT, HOST_XMM_OLD);
            self.a.xmm_op(OPCODE_POR, value, HOST_XMM_SELECT);
        }
        self.store_lane(value, offset);
    }

    /// `HOST_XMM_SELECT` = all ones in the elements of lane `lane` whose bit in the write mask in
    /// `mask` is set, zero in the others (`begin_masked_write` came first). Clobbers `SCRATCH_A`,
    /// `VALUE` and `HOST_XMM_OLD`.
    fn select_masked_elements(&mut self, mask: u8, element_log2: u32, lane: u32) {
        let bits_per_half = 8 >> element_log2;
        let elements_per_lane = 16 >> element_log2;
        if self.addrs.vector_features.avx512 {
            const HOST_OPMASK: u8 = 1;
            let select = HOST_XMM_SELECT;
            self.a.mov_rr(SCRATCH_A, mask, true);
            if lane != 0 {
                let shift = (lane * elements_per_lane) as u8;
                self.a.shift_ri(SHR, SCRATCH_A, shift, true);
            }
            self.a.kmovq_from_gpr(HOST_OPMASK, SCRATCH_A);
            self.a.xmm_op(OPCODE_PCMPEQD, select, select);
            self.a
                .masked_move(element_log2, select, select, HOST_OPMASK, true);
            return;
        }
        for half in 0..2u32 {
            let shift = lane * elements_per_lane + half * bits_per_half;
            self.a.mov_rr(SCRATCH_A, mask, true);
            if shift != 0 {
                self.a.shift_ri(SHR, SCRATCH_A, shift as u8, true);
            }
            self.a
                .alu_ri(AND, SCRATCH_A, (1 << bits_per_half) - 1, false);
            self.a.ld(VALUE, mem_idx(OPERAND, SCRATCH_A, 3, 0));
            let target = if half == 0 {
                HOST_XMM_SELECT
            } else {
                HOST_XMM_OLD
            };
            self.a.movq_xmm_gpr(target, VALUE);
        }
        self.a
            .xmm_op(OPCODE_PUNPCKLQDQ, HOST_XMM_SELECT, HOST_XMM_OLD);
    }

    /// Whether this backend lowers `form`: the host has the instructions it needs (SSSE3 for
    /// the shuffles and pabs*, SSE4.1 or SSE4.2 for some lane operations) and SSE has the
    /// operation at all. Checked before anything is emitted, so a `false` leaves the instruction
    /// to the interpreter.
    fn lane_form_supported(&self, form: &EvexForm) -> bool {
        let features = self.addrs.vector_features;
        match form.kind {
            EvexKind::Alu { op, lane_log2 } => lane_alu_instruction(op, lane_log2)
                .is_some_and(|instruction| features.has(instruction.isa())),
            EvexKind::Shuffle(_) => features.has(VectorIsa::Ssse3),
            EvexKind::Absolute { lane_log2 } => {
                lane_log2 < PABS_OPCODES.len() as u32 && features.has(VectorIsa::Ssse3)
            }
            EvexKind::Shift {
                shift,
                element_log2,
                ..
            } => {
                // No byte shifts, and no arithmetic quadword one before AVX-512.
                matches!(element_log2, 1..=3)
                    && !(shift == ElementShift::RightArithmetic && element_log2 == 3)
            }
            _ => true,
        }
    }

    /// `out = first op second` lane by lane (`lane_alu_instruction`, which `lane_form_supported`
    /// vouched for).
    fn lane_alu(&mut self, op: VectorOp, lane_log2: u32, out: u8, first: u8, second: Source) {
        let op = match lane_alu_instruction(op, lane_log2) {
            Some(HostVectorInstruction::Sse2(opcode)) => VexOp::sse2(opcode),
            Some(HostVectorInstruction::Map38(_, opcode)) => VexOp::map38(opcode),
            None => unreachable!("{op:?} on lanes of log2 {lane_log2} is not lowered"),
        };
        self.vector_operation(op, None, out, first, second);
    }

    /// Whether some lane of `shuffle` reads a lane of the destination register that an earlier
    /// lane's commit would already have overwritten (vpermq ymm1, ymm1; vinserti128 ymm1, ymm2,
    /// xmm1), so the results must all be computed before any is written.
    fn reads_written_lane(
        &self,
        insn: &Insn,
        form: &EvexForm,
        shuffle: &Shuffle,
        lanes: u32,
    ) -> bool {
        let destination = form.destination(insn);
        let register = |source: ShuffleSource| match source.operand {
            ShuffleOperand::First => Some(form.first(insn)),
            ShuffleOperand::Second if insn.md == MODRM_MOD_REGISTER => Some(insn.rm),
            ShuffleOperand::Second => None,
        };
        (1..lanes as usize).any(|later| {
            shuffle.sources[later].iter().any(|&source| {
                register(source) == Some(destination) && (source.lane as usize) < later
            })
        })
    }

    /// Jumps to `slow` unless the single (`double` false, zero-extended) or double in general
    /// register `value` is a zero or a normal number, or also an infinity with `infinity`.
    /// Clobbers `SCRATCH_A` and `OPERAND`. Shifted so its sign falls off the top, the value
    /// orders the classes as unsigned integers: zero, denormals, normals, infinity, NaNs.
    fn refuse_unless_ordinary(&mut self, value: u8, double: bool, infinity: bool, slow: Label) {
        let (shift, min_normal, infinite) = if double {
            (1, DOUBLE_MIN_NORMAL_DOUBLED, DOUBLE_INFINITY_DOUBLED)
        } else {
            // 33: the single's sign goes past bit 63 too, and the constants move up with it.
            (
                33,
                (SINGLE_MIN_NORMAL_DOUBLED as u64) << u32::BITS,
                (SINGLE_INFINITY_DOUBLED as u64) << u32::BITS,
            )
        };
        self.a.mov_rr(SCRATCH_A, value, true);
        self.a.shift_ri(SHL, SCRATCH_A, shift, true);
        self.a.mov_imm(OPERAND, infinite);
        self.a.alu_rr(CMP, SCRATCH_A, OPERAND, true);
        self.a
            .jcc(if infinity { CONDITION_ABOVE } else { AE }, slow);
        // A denormal is 1 ..= min_normal - 1 apart from zero; minus one wraps zero to the top.
        self.a.alu_ri(SUB, SCRATCH_A, 1, true);
        self.a.mov_imm(OPERAND, min_normal - 1);
        self.a.alu_rr(CMP, SCRATCH_A, OPERAND, true);
        self.a.jcc(B, slow);
    }

    /// Jumps to `slow` unless MXCSR has every bit of `bits` as in `MXCSR_HOST_EXACT`.
    fn require_mxcsr(&mut self, bits: u32, slow: Label) {
        self.a.ld_ext(SCRATCH_A, mem(CPU, MXCSR), 4, false);
        self.a.alu_ri(AND, SCRATCH_A, bits as i32, false);
        self.a
            .alu_ri(CMP, SCRATCH_A, (MXCSR_HOST_EXACT & bits) as i32, false);
        self.a.jcc(NE, slow);
    }

    /// ucomis/comis, cvtsi2ss/sd, cvt(t)ss2si/sd2si, cvtss2sd and cvtsd2ss (`ScalarFloatForm`)
    /// on the host's own SSE2, inside the domain documented on `emit.rs`'s `scalar_float`, where
    /// they raise no MXCSR flag the guest could see and give the soft engine's bits: ordinary
    /// operands (cvtss2sd also infinite), integers the format holds exactly, conversions to
    /// integers that stay in range (with the precision flag sticky and masked; nearest-even
    /// too when rounding), and a cvtsd2ss result that is normal and above the smallest normal.
    /// Anything else runs in the interpreter, before anything is written. The host's scalar
    /// conversions into an xmm register keep the rest of it, which is loaded from the first
    /// operand beforehand, as the guest's keep (legacy) or copy (VEX, EVEX) it.
    fn scalar_float(
        &mut self,
        insn: &Insn,
        form: ScalarFloatForm,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const RESULT: u8 = HOST_XMM_DST;
        const SOURCE: u8 = HOST_XMM_SRC;
        const BELOW_OR_EQUAL: u8 = 6;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let memory = insn.md != MODRM_MOD_REGISTER;
        let double = form.double;
        let wide = form.integer_bytes == 8;
        if form.op == ScalarFloatOp::Narrow {
            self.require_mxcsr(MXCSR_HOST_EXACT_BITS, slow);
        }
        let mut operand = mem(ADDR, 0);
        if memory {
            operand = self.evex_memory(insn, form.memory_bytes(), false, false, next, slow);
        }
        // The source operand's bits into `VALUE`, zero-extended: a general register for
        // cvtsi2ss/sd, element 0 of a vector register, or memory.
        let source_bytes = form.memory_bytes() as u8;
        if memory {
            self.a.ld_ext(VALUE, operand, source_bytes, false);
        } else if form.op == ScalarFloatOp::FromInteger {
            self.read_reg(VALUE, insn.rm & GENERAL_REGISTER_MASK, false, source_bytes);
        } else {
            let source = self.lane_in_memory(vector_lane_offset(insn.rm, 0) as i32);
            self.a.ld_ext(VALUE, source, source_bytes, false);
        }
        let move_to_xmm = |this: &mut Self, x: u8, r: u8, double: bool| {
            if double {
                this.a.movq_xmm_gpr(x, r);
            } else {
                this.a.movd_xmm_gpr(x, r);
            }
        };
        match form.op {
            ScalarFloatOp::Compare { .. } => {
                // Both ordinary, so ordered: only ZF (equal) and CF (less) can be set, and
                // comis and ucomis differ only on NaNs.
                let first = self.lane_in_memory(vector_lane_offset(insn.reg, 0) as i32);
                self.a.ld_ext(SCRATCH_C, first, source_bytes, false);
                self.refuse_unless_ordinary(VALUE, double, false, slow);
                self.refuse_unless_ordinary(SCRATCH_C, double, false, slow);
                move_to_xmm(self, RESULT, SCRATCH_C, double);
                move_to_xmm(self, SOURCE, VALUE, double);
                // mov leaves the compare's flags alone; setcc writes only the low byte.
                self.a.mov_imm(SCRATCH_C, 0);
                self.a.mov_imm(VALUE, 0);
                self.a.float_op(
                    FloatShape::new(double, false),
                    OPCODE_FLOAT_COMPARE_UNORDERED,
                    RESULT,
                    SOURCE,
                );
                self.a.setcc(E, SCRATCH_C);
                self.a.setcc(B, VALUE);
                self.a
                    .shift_ri(SHL, SCRATCH_C, ZF.trailing_zeros() as u8, true);
                self.a.alu_rr(OR, VALUE, SCRATCH_C, true);
                self.a.ld(SCRATCH_C, mem(CPU, EFLAGS));
                self.a.alu_ri(AND, SCRATCH_C, !ARITH as i32, true);
                self.a.alu_rr(OR, SCRATCH_C, VALUE, true);
                self.a.st(mem(CPU, EFLAGS), SCRATCH_C, 8);
                // The flags are the ones in `Cpu::eflags`. The size byte above the op stays, as
                // `flags::compute` wants a real one for any record.
                self.a.mov_imm(VALUE, LazyFlagsOp::Eflags as u64);
                self.a.st(mem(CPU, LAZY_OP), VALUE, 1);
            }
            ScalarFloatOp::ToInteger { truncate } => {
                let opcode = if truncate {
                    OPCODE_CONVERT_TRUNCATE
                } else {
                    OPCODE_CONVERT_ROUND
                };
                // Under the default rounding without DAZ (FTZ does not apply), the host's
                // conversion is the guest's for every operand, the integer indefinite included;
                // its MXCSR flags say whether that raised anything the guest must see, as in
                // `float_vector`. A refusal takes the checked path below.
                let checked = self.a.label();
                let flags_refused = self.a.label();
                let converted = self.a.label();
                const RESULT: u8 = SCRATCH_C;
                // Both paths below write it, the first from `RECORD_SCRATCH`.
                self.before_write(insn.reg & GENERAL_REGISTER_MASK);
                self.a.ld_ext(SCRATCH_A, mem(CPU, MXCSR), 4, false);
                self.a.test_ri(SCRATCH_A, MXCSR_HOST_CONTROL as i32, false);
                self.a.jcc(NE, checked);
                move_to_xmm(self, SOURCE, VALUE, double);
                self.a
                    .float_convert(FloatShape::new(double, true), opcode, wide, RESULT, SOURCE);
                self.refuse_new_host_flags_with(flags_refused, OPERAND);
                self.write_reg(
                    insn.reg & GENERAL_REGISTER_MASK,
                    false,
                    form.integer_bytes as u8,
                    RESULT,
                );
                self.a.jmp(converted);
                self.a.bind(flags_refused);
                self.clear_host_flags();
                self.a.bind(checked);
                if truncate {
                    self.require_mxcsr(MXCSR_PRECISION_MASK | MXCSR_PRECISION_FLAG, slow);
                } else {
                    self.require_mxcsr(MXCSR_HOST_EXACT_BITS, slow);
                }
                self.refuse_unless_ordinary(VALUE, double, false, slow);
                // |x| below 2^(bits - 1), or 2^(bits - 2) when rounding can carry it up a unit.
                let limit_exponent = 8 * form.integer_bytes as u64 - if truncate { 1 } else { 2 };
                // The biased exponent and the fraction width of each format; the value's sign bit
                // is shifted out first (by 1 for a double, by 33 for a single in the low word).
                const DOUBLE_EXPONENT_BIAS: u64 = 1023;
                const DOUBLE_FRACTION_BITS: u32 = f64::MANTISSA_DIGITS - 1;
                const SINGLE_EXPONENT_BIAS: u64 = 127;
                const SINGLE_FRACTION_BITS: u32 = f32::MANTISSA_DIGITS - 1;
                const SINGLE_SHIFT: u8 = (u64::BITS - 31) as u8;
                let limit = if double {
                    (DOUBLE_EXPONENT_BIAS + limit_exponent) << DOUBLE_FRACTION_BITS << 1
                } else {
                    (SINGLE_EXPONENT_BIAS + limit_exponent)
                        << SINGLE_FRACTION_BITS
                        << SINGLE_SHIFT as u32
                };
                self.a.mov_rr(SCRATCH_A, VALUE, true);
                self.a
                    .shift_ri(SHL, SCRATCH_A, if double { 1 } else { SINGLE_SHIFT }, true);
                self.a.mov_imm(OPERAND, limit);
                self.a.alu_rr(CMP, SCRATCH_A, OPERAND, true);
                self.a.jcc(AE, slow);
                move_to_xmm(self, SOURCE, VALUE, double);
                // The 32-bit form zero-extends, as `write_reg` needs.
                self.a
                    .float_convert(FloatShape::new(double, true), opcode, wide, VALUE, SOURCE);
                self.write_reg(
                    insn.reg & GENERAL_REGISTER_MASK,
                    false,
                    form.integer_bytes as u8,
                    VALUE,
                );
                self.a.bind(converted);
            }
            ScalarFloatOp::FromInteger | ScalarFloatOp::Widen | ScalarFloatOp::Narrow => {
                // Element 0 is the result; the rest of the lane is vvvv's (legacy: the
                // destination's own), which the host's scalar conversions keep.
                let first = if form.legacy() { insn.reg } else { insn.vex_v };
                let result_shape =
                    FloatShape::new(form.op != ScalarFloatOp::Narrow && double, true);
                match form.op {
                    ScalarFloatOp::FromInteger => {
                        // Exact: |x| <= 2^24 (single) or 2^53 (double), sign-extended first.
                        let exact_bits = if double {
                            f64::MANTISSA_DIGITS
                        } else {
                            f32::MANTISSA_DIGITS
                        };
                        if !wide {
                            self.a.ext_rr(VALUE, VALUE, 4, true);
                        }
                        if wide || !double {
                            self.a.mov_imm(OPERAND, 1 << exact_bits);
                            self.a.mov_rr(SCRATCH_A, VALUE, true);
                            self.a.alu_rr(ADD, SCRATCH_A, OPERAND, true);
                            self.a.shift_ri(SHL, OPERAND, 1, true);
                            self.a.alu_rr(CMP, SCRATCH_A, OPERAND, true);
                            self.a.jcc(CONDITION_ABOVE, slow);
                        }
                        self.load_lane(RESULT, vector_lane_offset(first, 0) as i32);
                        self.a.float_convert(
                            result_shape,
                            OPCODE_CONVERT_FROM_INTEGER,
                            true,
                            RESULT,
                            VALUE,
                        );
                    }
                    ScalarFloatOp::Widen => {
                        self.refuse_unless_ordinary(VALUE, false, true, slow);
                        self.a.movd_xmm_gpr(SOURCE, VALUE);
                        self.load_lane(RESULT, vector_lane_offset(first, 0) as i32);
                        self.a.float_op(
                            FloatShape::ScalarSingle,
                            OPCODE_FLOAT_CONVERT_PRECISION,
                            RESULT,
                            SOURCE,
                        );
                    }
                    _ => {
                        self.refuse_unless_ordinary(VALUE, true, false, slow);
                        self.a.movq_xmm_gpr(SOURCE, VALUE);
                        self.load_lane(RESULT, vector_lane_offset(first, 0) as i32);
                        self.a.float_op(
                            FloatShape::ScalarDouble,
                            OPCODE_FLOAT_CONVERT_PRECISION,
                            RESULT,
                            SOURCE,
                        );
                        // The single must be normal, above the smallest normal and finite.
                        self.a.movd_gpr_xmm(VALUE, RESULT);
                        self.a.shift_ri(SHL, VALUE, 33, true);
                        self.a
                            .mov_imm(OPERAND, (SINGLE_MIN_NORMAL_DOUBLED as u64) << u32::BITS);
                        self.a.alu_rr(CMP, VALUE, OPERAND, true);
                        self.a.jcc(BELOW_OR_EQUAL, slow);
                        self.a
                            .mov_imm(OPERAND, (SINGLE_INFINITY_DOUBLED as u64) << u32::BITS);
                        self.a.alu_rr(CMP, VALUE, OPERAND, true);
                        self.a.jcc(AE, slow);
                    }
                }
                self.store_lane(RESULT, vector_lane_offset(insn.reg, 0) as i32);
                if !form.legacy() {
                    self.zero_vector_lanes(insn.reg, 1);
                }
            }
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// Whether this backend lowers `form` (`float_convert`): a double source's checks compare
    /// quadwords (pcmpgtq, SSE4.2).
    fn convert_form_supported(&self, form: &ConvertForm) -> bool {
        !matches!(
            form.op,
            ConvertOp::DoubleToSingle | ConvertOp::DoubleToInt { .. }
        ) || self.addrs.vector_features.has(VectorIsa::Sse42)
    }

    /// cvtdq2ps, cvt(t)ps2dq, cvtdq2pd, cvtps2pd, cvtpd2ps and cvt(t)pd2dq (`ConvertForm`) on the
    /// host's own SSE2, one 128-bit piece at a time, inside the domain documented on `emit.rs`'s
    /// `float_convert` (the MXCSR each needs, and per element: cvtdq2ps exact up to 2^24 and
    /// otherwise under `MXCSR_HOST_EXACT`, cvtps2pd neither denormal nor NaN, the conversions to
    /// dwords zero or normal and below 2^31, 2^30 for cvtpd2dq, which can round up past
    /// 2^31 - 1, and cvtpd2ps zero or in [2^-125, 2^127)). The narrowing forms convert two
    /// source lanes into the halves of one result lane (the host's conversion clears the high
    /// quadword, punpcklqdq joins them); the widening ones convert a quadword per result lane.
    /// Every result lane goes to `LANE_STAGING_SLOT` and every check is made before the first
    /// one is written, so a refusal runs the whole instruction in the interpreter.
    fn float_convert(
        &mut self,
        insn: &Insn,
        form: ConvertForm,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const SOURCE: u8 = HOST_XMM_DST;
        const SECOND_HALF: u8 = HOST_XMM_SRC;
        const RESULT: u8 = 2;
        const DWORD_ELEMENTS_LOG2: u32 = 2;
        const QWORD_BYTES: u32 = 8;
        const DOUBLE_EXPONENT_BIAS: u64 = 1023;
        const DOUBLE_FRACTION_BITS: u32 = f64::MANTISSA_DIGITS - 1;
        const fn double_power_of_two(exponent: i32) -> u64 {
            ((DOUBLE_EXPONENT_BIAS as i64 + exponent as i64) as u64) << DOUBLE_FRACTION_BITS
        }
        /// cvtdq2ps converts dwords up to this magnitude exactly.
        const SINGLE_EXACT_INTEGER: u64 = 1 << f32::MANTISSA_DIGITS;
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
        let mut operand = mem(ADDR, 0);
        if memory {
            let aligned = form.legacy() && form.source_bytes == XMM_SIZE as u32;
            operand = self.evex_memory(insn, form.source_bytes, aligned, false, next, slow);
        }
        let source_is_double = matches!(
            form.op,
            ConvertOp::DoubleToSingle | ConvertOp::DoubleToInt { .. }
        );
        // Each source element without its sign is refused when nonzero and below `low`, or at or
        // above `high`; cvtdq2ps instead checks the signed dword's range.
        let bounds = match form.op {
            ConvertOp::IntToDouble | ConvertOp::IntToSingle => None,
            // Infinity converts exactly: only NaNs are above it.
            ConvertOp::SingleToDouble => Some((
                f32::MIN_POSITIVE.to_bits() as u64,
                f32::INFINITY.to_bits() as u64 + 1,
            )),
            ConvertOp::SingleToInt { .. } => Some((
                f32::MIN_POSITIVE.to_bits() as u64,
                ((1u64 << 31) as f32).to_bits() as u64,
            )),
            ConvertOp::DoubleToInt { truncate } => Some((
                f64::MIN_POSITIVE.to_bits(),
                double_power_of_two(if truncate { 31 } else { 30 }),
            )),
            ConvertOp::DoubleToSingle => {
                Some((double_power_of_two(-125), double_power_of_two(127)))
            }
        };
        let width = if source_is_double {
            u64::MAX
        } else {
            u32::MAX as u64
        };
        let check = |this: &mut Self| match (form.op, bounds) {
            // Refused (rounded, so needing `MXCSR_HOST_EXACT`) outside -2^24 ..= 2^24: plus
            // 2^24, that is anything from 2^25 + 1 up as an unsigned dword.
            (ConvertOp::IntToSingle, _) => this.refuse_at_least_of(
                false,
                SOURCE,
                false,
                SINGLE_EXACT_INTEGER,
                2 * SINGLE_EXACT_INTEGER + 1,
            ),
            (_, Some((low, high))) => {
                // 1 ..= low - 1, which the offset moves to the top of the range.
                let below = low.wrapping_neg() & width;
                this.refuse_at_least(source_is_double, SOURCE, below, below + 1);
                this.refuse_at_least(source_is_double, SOURCE, 0, high);
            }
            _ => {}
        };
        if !memory && form.op.widens() {
            // Read by halves below.
            self.lane_in_memory(vector_lane_offset(insn.rm, 0) as i32);
            if form.source_bytes > XMM_SIZE as u32 {
                self.lane_in_memory(vector_lane_offset(insn.rm, 1) as i32);
            }
        }
        let source_piece = |index: u32, bytes: u32| {
            if memory {
                operand.plus((index * bytes) as i32)
            } else {
                let byte = index * bytes;
                let lane = byte / XMM_SIZE as u32;
                mem(
                    CPU,
                    vector_lane_offset(insn.rm, lane) as i32 + (byte % XMM_SIZE as u32) as i32,
                )
            }
        };
        let (shape, opcode) = convert_instruction(form.op);
        let staging = |lane: u32| mem(RSP, LANE_STAGING_SLOT + lane as i32 * XMM_SIZE);
        let result_lanes = form.destination_bytes.div_ceil(XMM_SIZE as u32);
        // The conversions between dwords and singles keep each element in its lane, so an AVX2
        // host runs a ymm or zmm of them two lanes at a time; the ones that change the width
        // move elements between lanes and stay 128-bit.
        let wide = !form.op.widens()
            && !form.op.narrows()
            && self.widens(insn, result_lanes)
            && form.source_bytes >= form.destination_bytes;
        if wide {
            self.begin_wide();
        }
        self.vector_op(OPCODE_PXOR, FLOAT_REFUSED, FLOAT_REFUSED);
        for lane in (0..result_lanes).step_by(if wide { 2 } else { 1 }) {
            if wide {
                if memory {
                    self.load_memory_lanes(SOURCE, source_piece(lane, XMM_SIZE as u32));
                } else {
                    self.load_lanes(SOURCE, insn.rm, lane);
                }
                check(self);
                self.a.vex_rr(shape.vex(opcode), true, RESULT, 0, SOURCE);
                self.a
                    .vex_rm(VEX_MOVDQU_STORE, true, RESULT, 0, staging(lane));
                continue;
            }
            if form.op.widens() {
                self.a.movq_xmm_mem(SOURCE, source_piece(lane, QWORD_BYTES));
                check(self);
                self.a.float_op(shape, opcode, RESULT, SOURCE);
            } else if form.op.narrows() {
                for half in 0..2 {
                    let index = lane * 2 + half;
                    if index * XMM_SIZE as u32 >= form.source_bytes {
                        break;
                    }
                    if memory {
                        self.a.xmm_ld(SOURCE, source_piece(index, XMM_SIZE as u32));
                    } else {
                        self.load_lane(SOURCE, vector_lane_offset(insn.rm, index) as i32);
                    }
                    check(self);
                    if half == 0 {
                        self.a.float_op(shape, opcode, RESULT, SOURCE);
                    } else {
                        self.a.float_op(shape, opcode, SECOND_HALF, SOURCE);
                        self.a.xmm_op(OPCODE_PUNPCKLQDQ, RESULT, SECOND_HALF);
                    }
                }
            } else {
                if memory {
                    self.a.xmm_ld(SOURCE, source_piece(lane, XMM_SIZE as u32));
                } else {
                    self.load_lane(SOURCE, vector_lane_offset(insn.rm, lane) as i32);
                }
                check(self);
                self.a.float_op(shape, opcode, RESULT, SOURCE);
            }
            self.a.xmm_st(staging(lane), RESULT);
        }
        self.vector_move_mask(VALUE, FLOAT_REFUSED);
        if wide {
            self.end_wide();
        }
        self.a.test_rr(VALUE, VALUE, false);
        if form.op == ConvertOp::IntToSingle {
            // Large integers round: allowed under `MXCSR_HOST_EXACT` only.
            let exact = self.a.label();
            self.a.jcc(E, exact);
            self.require_mxcsr(MXCSR_HOST_EXACT_BITS, slow);
            self.a.bind(exact);
        } else {
            self.a.jcc(NE, slow);
        }
        for lane in 0..result_lanes {
            self.a.xmm_ld(HOST_XMM_DST, staging(lane));
            self.commit_vector_lane(insn, DWORD_ELEMENTS_LOG2, insn.reg, lane);
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, result_lanes);
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// Whether this backend lowers `form` (`float_vector`): the doubles' domain checks compare
    /// quadwords (pcmpgtq, SSE4.2), and the FMAs need the host's FMA3. Never emulated with a
    /// multiply and an add, which rounds twice.
    fn float_form_supported(&self, form: &FloatForm) -> bool {
        let features = self.addrs.vector_features;
        (!form.double || features.has(VectorIsa::Sse42))
            && (!matches!(form.op, FloatOp::Fused { .. }) || features.has(VectorIsa::Fma))
    }

    /// Sets the elements of `REFUSED` (xmm5) where element `source` without its sign, plus
    /// `offset` (wrapping), is at least `bound` as an unsigned integer of the element's width,
    /// with xmm3 as scratch. SSE has only signed compares, so the sum is biased by the sign bit
    /// first, which maps unsigned order onto signed order; a check without an offset whose bound
    /// is within the positive range compares directly. Every constant is a `literal16`.
    fn refuse_at_least(&mut self, double: bool, source: u8, offset: u64, bound: u64) {
        self.refuse_at_least_of(double, source, true, offset, bound);
    }

    /// `refuse_at_least` of the element itself, sign included, when not `magnitude`: an integer
    /// plus `offset` compared as unsigned, which checks a signed range in one compare.
    fn refuse_at_least_of(
        &mut self,
        double: bool,
        source: u8,
        magnitude: bool,
        offset: u64,
        bound: u64,
    ) {
        self.at_least_mask(double, source, magnitude, offset, bound);
        self.vector_op(OPCODE_POR, FLOAT_REFUSED, FLOAT_TEMPORARY);
    }

    /// The elements `refuse_at_least_of` refuses, as all ones in `FLOAT_TEMPORARY` (xmm3), the
    /// rest zero.
    fn at_least_mask(
        &mut self,
        double: bool,
        source: u8,
        magnitude: bool,
        offset: u64,
        bound: u64,
    ) {
        const TEMPORARY: u8 = FLOAT_TEMPORARY;
        let bits = if double { u64::BITS } else { u32::BITS };
        let width = u64::MAX >> (u64::BITS - bits);
        let sign = 1u64 << (bits - 1);
        let splat = |value: u64| -> [u8; XMM_SIZE as usize] {
            if double {
                let half = value.to_le_bytes();
                core::array::from_fn(|byte| half[byte % half.len()])
            } else {
                let word = (value as u32).to_le_bytes();
                core::array::from_fn(|byte| word[byte % word.len()])
            }
        };
        let (add, compare_greater) = if double {
            (OPCODE_PADDQ, None)
        } else {
            (OPCODE_PADDD, Some(OPCODE_PCMPGTD))
        };
        self.vector_copy(TEMPORARY, source);
        if magnitude {
            self.vector_op_literal(OPCODE_PAND, TEMPORARY, splat(sign - 1));
        }
        let threshold = if magnitude && offset == 0 && bound <= sign {
            bound - 1
        } else {
            self.vector_op_literal(add, TEMPORARY, splat(offset & width));
            self.vector_op_literal(OPCODE_PXOR, TEMPORARY, splat(sign));
            // `bound` is never zero, so this does not wrap past the most negative value.
            ((bound ^ sign) & width).wrapping_sub(1) & width
        };
        match compare_greater {
            Some(opcode) => self.vector_op_literal(opcode, TEMPORARY, splat(threshold)),
            None => self.vector_op38_literal(OPCODE38_PCMPGTQ, TEMPORARY, splat(threshold)),
        }
    }

    /// The `refuse_at_least` check of a rounding result at or below the smallest normal, less
    /// the zeros that are exact by construction, as in `emit.rs`'s `accept_exact_zeros` (which
    /// says why): a zero sum, difference or square root, a product with a zero factor, a
    /// quotient with a zero dividend. xmm3 and xmm4 are scratch; an FMA, whose xmm4 is its
    /// destination, keeps every zero refused and touches neither.
    fn refuse_tiny_result(&mut self, double: bool, op: FloatOp, result: u8, first: u8, second: u8) {
        const ACCEPTED: u8 = 4;
        let (min_normal, _, width) = float_bounds(double);
        let low = min_normal.wrapping_add(1).wrapping_neg() & width;
        let zero_sources: &[u8] = match op {
            FloatOp::Add | FloatOp::Subtract | FloatOp::SquareRoot => &[result],
            FloatOp::Multiply => &[first, second],
            FloatOp::Divide => &[first],
            _ => {
                self.refuse_at_least(double, result, low, low);
                return;
            }
        };
        for (index, &source) in zero_sources.iter().enumerate() {
            if index == 0 {
                self.zero_elements(double, ACCEPTED, source);
            } else {
                self.zero_elements(double, FLOAT_TEMPORARY, source);
                self.vector_op(OPCODE_POR, ACCEPTED, FLOAT_TEMPORARY);
            }
        }
        self.at_least_mask(double, result, true, low, low);
        // pandn: ACCEPTED = !ACCEPTED & tiny
        self.vector_op(OPCODE_PANDN, ACCEPTED, FLOAT_TEMPORARY);
        self.vector_op(OPCODE_POR, FLOAT_REFUSED, ACCEPTED);
    }

    /// All ones in `target` where the single or double element of `source` is a zero of
    /// either sign. The double compare is SSE4.1's, which a double `FloatForm` already needs.
    fn zero_elements(&mut self, double: bool, target: u8, source: u8) {
        const ZEROS: [u8; XMM_SIZE as usize] = [0; XMM_SIZE as usize];
        let magnitude: [u8; XMM_SIZE as usize] = if double {
            core::array::from_fn(|byte| (i64::MAX as u64).to_le_bytes()[byte % 8])
        } else {
            core::array::from_fn(|byte| (i32::MAX as u32).to_le_bytes()[byte % 4])
        };
        self.vector_copy(target, source);
        self.vector_op_literal(OPCODE_PAND, target, magnitude);
        if double {
            self.vector_op38_literal(OPCODE38_PCMPEQQ, target, ZEROS);
        } else {
            self.vector_op_literal(OPCODE_PCMPEQD, target, ZEROS);
        }
    }

    /// Sets the elements of `REFUSED` where the single or double element of `operand` is
    /// denormal, and with `nan` also where it is a NaN (infinity passes).
    fn refuse_float_operand(&mut self, double: bool, operand: u8, nan: bool) {
        let (min_normal, infinity, width) = float_bounds(double);
        let negative = |value: u64| value.wrapping_neg() & width;
        // Denormal: 1 to `min_normal - 1`, which the offset moves to the top of the range.
        self.refuse_at_least(
            double,
            operand,
            negative(min_normal),
            negative(min_normal) + 1,
        );
        if nan {
            self.refuse_at_least(double, operand, 0, infinity + 1);
        }
    }

    /// sqrt/add/mul/sub/min/div/max ps/pd/ss/sd and the FMAs (`FloatForm`) on the host's own
    /// SSE and FMA3, inside the host-exact domain of `docs/plans/31-host-fpu.md`, as in
    /// `emit.rs`'s `float_vector`: operands zero or normal (min and max also refuse NaNs), and
    /// for the rounding operations results normal and above the smallest normal, under the
    /// MXCSR of `MXCSR_HOST_EXACT`. The host's MXCSR is Rust's (nearest, all masked, no DAZ or
    /// FTZ) and stays untouched: inside the domain it gives the guest's bits. min and max are
    /// the host's own, whose `first < second ? first : second` is the guest's.
    ///
    /// Every lane is computed into `LANE_STAGING_SLOT` and checked before any is written, so a
    /// refusal leaves nothing done and the interpreter runs the whole instruction. A scalar
    /// form checks element 0 alone, and the host's scalar instruction keeps the rest of the
    /// first operand as the guest's does (an FMA's rest is the destination's, merged with
    /// movss/movsd).
    ///
    /// With `broadcast` (`vector::float_broadcast_form`) the memory operand is one element,
    /// which `broadcast_memory` repeats over a whole vector first.
    fn float_vector(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        broadcast: bool,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let rounds = form.op.rounds();
        let host_flags = Self::checks_host_flags(form.op);
        if rounds && !host_flags {
            self.require_host_exact_mxcsr(slow);
        }
        let memory = insn.md != MODRM_MOD_REGISTER;
        let memory_bytes = if broadcast {
            form.bytes
        } else {
            form.memory_bytes()
        };
        if memory && broadcast {
            self.vector_operand =
                self.broadcast_memory(insn, form.element_log2(), form.bytes, next, slow);
        } else if memory {
            let aligned = form.aligned_memory();
            self.vector_operand = self.evex_memory(insn, memory_bytes, aligned, false, next, slow);
        }
        let staging = |lane: u32| mem(RSP, LANE_STAGING_SLOT + lane as i32 * XMM_SIZE);
        if host_flags {
            // Under the default rounding, without DAZ or FTZ, the host instruction gives the
            // guest's bits for every operand: no domain checks, just the flags it raised.
            let checked_path = self.a.label();
            let flags_slow = self.a.label();
            let computed = self.a.label();
            self.a.ld_ext(SCRATCH_A, mem(CPU, MXCSR), 4, false);
            self.a.test_ri(SCRATCH_A, MXCSR_HOST_CONTROL as i32, false);
            self.a.jcc(NE, checked_path);
            // With underflow unmasked the guest raises it for every tiny result, exact or not;
            // the host (all masked) flags only an inexact one, so no host flag would show an
            // exact denormal. Unmasked underflow takes the checked path.
            self.a
                .test_ri(SCRATCH_A, MXCSR_UNDERFLOW_MASK as i32, false);
            self.a.jcc(E, checked_path);
            let entry_cache = self.vector_cache;
            self.float_vector_lanes(insn, form, memory, memory_bytes, false, slow);
            self.refuse_new_host_flags(flags_slow);
            self.a.jmp(computed);
            let computed_cache = self.vector_cache;
            self.vector_cache = entry_cache;
            // A flag the guest lacks (or one left from earlier host work: they are sticky) sends
            // the instruction down the checked path, which decides as it would have without this
            // one. The host flags are cleared first, or every later instruction would refuse too.
            // The fast path only read cache slots, at most two per lane, fewer than the cache
            // holds, and `make_room` left as many clean, so it took none from a lane the checked
            // path reads: every slot that path finds in `entry_cache` still holds its lane.
            const _: () = assert!(2 * VECTOR_LANES as usize <= VECTOR_CACHE_SLOTS);
            self.a.bind(flags_slow);
            self.clear_host_flags();
            self.a.bind(checked_path);
            if rounds {
                self.require_host_exact_mxcsr(slow);
            }
            self.float_vector_lanes(insn, form, memory, memory_bytes, true, slow);
            debug_assert!(self.vector_cache.lanes == computed_cache.lanes);
            self.a.bind(computed);
        } else {
            self.float_vector_lanes(insn, form, memory, memory_bytes, true, slow);
        }
        let lanes = form.bytes / XMM_SIZE as u32;
        if insn.evex_mask != 0 {
            self.begin_masked_write(insn, form.element_log2());
        }
        for lane in 0..lanes {
            self.a.xmm_ld(HOST_XMM_DST, staging(lane));
            self.commit_vector_lane(insn, form.element_log2(), insn.reg, lane);
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, lanes);
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// The operations `float_vector` runs without domain checks when the guest's MXCSR rounds
    /// to nearest without DAZ or FTZ: the host's instruction is then the guest's, bit for bit,
    /// NaNs and denormals included, and its MXCSR flags say what it raised. Compares stay
    /// checked (the guest's predicate is mapped onto the eight legacy ones, which differ from it
    /// on NaNs) and so do FMAs (computed in the 231 order, whose NaN choice differs).
    fn checks_host_flags(op: FloatOp) -> bool {
        matches!(
            op,
            FloatOp::Add
                | FloatOp::Subtract
                | FloatOp::Multiply
                | FloatOp::Divide
                | FloatOp::SquareRoot
                | FloatOp::Minimum
                | FloatOp::Maximum
        )
    }

    /// Jumps to `slow` unless MXCSR is `MXCSR_HOST_EXACT` in the bits that matter to the
    /// domain-checked rounding forms (`MXCSR_HOST_EXACT_BITS`).
    fn require_host_exact_mxcsr(&mut self, slow: Label) {
        self.a.ld_ext(SCRATCH_A, mem(CPU, MXCSR), 4, false);
        self.a
            .alu_ri(AND, SCRATCH_A, MXCSR_HOST_EXACT_BITS as i32, false);
        self.a
            .alu_ri(CMP, SCRATCH_A, MXCSR_HOST_EXACT as i32, false);
        self.a.jcc(NE, slow);
    }

    /// Clears the host's MXCSR exception flags (sticky, so one a refused instruction raised
    /// would otherwise refuse every later one too). Clobbers `SCRATCH_A`.
    fn clear_host_flags(&mut self) {
        self.a.stmxcsr(mem(RSP, MXCSR_SCRATCH_SLOT));
        self.a
            .ld_ext(SCRATCH_A, mem(RSP, MXCSR_SCRATCH_SLOT), 4, false);
        self.a
            .alu_ri(AND, SCRATCH_A, !MXCSR_EXCEPTION_FLAGS as i32, false);
        self.a.st(mem(RSP, MXCSR_SCRATCH_SLOT), SCRATCH_A, 4);
        self.a.ldmxcsr(mem(RSP, MXCSR_SCRATCH_SLOT));
    }

    /// Jumps to `refused` unless every exception flag in the host's MXCSR is one the guest's has
    /// set already and masked, so the instruction just run changed no guest MXCSR bit and
    /// raised no #XM; also when the host's own control is not Rust's default (a host thread with
    /// FTZ or another rounding would have computed different bits). Host flags are sticky and
    /// may be left from anything run earlier: one the guest lacks only costs a refusal, whose
    /// path clears them. Clobbers `SCRATCH_A` and `VALUE`.
    fn refuse_new_host_flags(&mut self, refused: Label) {
        self.refuse_new_host_flags_with(refused, VALUE);
    }

    /// `refuse_new_host_flags` with `allowed` in place of `VALUE`.
    fn refuse_new_host_flags_with(&mut self, refused: Label, allowed: u8) {
        self.a.stmxcsr(mem(RSP, MXCSR_SCRATCH_SLOT));
        self.a.ld_ext(SCRATCH_A, mem(CPU, MXCSR), 4, false);
        // Allowed: a flag already set whose mask bit (seven above it) is set too.
        self.a.mov_rr(allowed, SCRATCH_A, false);
        self.a.shift_ri(SHR, allowed, MXCSR_MASK_SHIFT, false);
        self.a.alu_rr(AND, allowed, SCRATCH_A, false);
        self.a
            .alu_ri(OR, allowed, !MXCSR_EXCEPTION_FLAGS as i32, false);
        self.a.alu_ri(XOR, allowed, -1, false);
        self.a.alu_ri(OR, allowed, MXCSR_HOST_CONTROL as i32, false);
        self.a
            .ld_ext(SCRATCH_A, mem(RSP, MXCSR_SCRATCH_SLOT), 4, false);
        self.a.test_rr(SCRATCH_A, allowed, false);
        self.a.jcc(NE, refused);
    }

    /// The lanes of `float_vector` into `LANE_STAGING_SLOT`, with the domain checks when
    /// `checked` (refusing to `slow`), without them otherwise (the caller checks the host's MXCSR
    /// flags instead). Both make the same vector cache calls in the same order, so either path
    /// leaves the cache as the other does.
    #[allow(clippy::too_many_arguments)]
    fn float_vector_lanes(
        &mut self,
        insn: &Insn,
        form: FloatForm,
        memory: bool,
        memory_bytes: u32,
        checked: bool,
        slow: Label,
    ) {
        const FIRST: u8 = HOST_XMM_DST;
        const SECOND: u8 = HOST_XMM_SRC;
        const RESULT: u8 = 2;
        const DESTINATION: u8 = 4;
        let rounds = form.op.rounds();
        let double = form.double;
        let (_, infinity, _) = float_bounds(double);
        let check_operand =
            |this: &mut Self, operand: u8| this.refuse_float_operand(double, operand, !rounds);
        let lanes = form.bytes / XMM_SIZE as u32;
        // Packed forms of a ymm or zmm run two lanes at a time through VEX.256 on an AVX2
        // host, with every operand in ymm0, ymm1 or ymm4 and the checks on whole ymm registers.
        let wide =
            !form.scalar && self.widens(insn, lanes) && (!memory || memory_bytes >= form.bytes);
        if wide {
            self.begin_wide();
        }
        if checked {
            self.vector_op(OPCODE_PXOR, FLOAT_REFUSED, FLOAT_REFUSED);
        }
        let shape = FloatShape::new(double, form.scalar);
        let unary = form.op == FloatOp::SquareRoot;
        let fused = matches!(form.op, FloatOp::Fused { .. });
        let lane_of = |register: u8, lane: u32| vector_lane_offset(register, lane) as i32;
        let staging = |lane: u32| mem(RSP, LANE_STAGING_SLOT + lane as i32 * XMM_SIZE);
        let operand_memory = self.vector_operand;
        for lane in (0..lanes).step_by(if wide { 2 } else { 1 }) {
            // Register operands are read where they are, in their cache slots, and never
            // written; the three of a lane stay in their slots (`lane_source`).
            let first = if wide && !unary {
                self.load_lanes(FIRST, form.first(insn), lane);
                FIRST
            } else if !unary || form.scalar {
                self.lane_source(lane_of(form.first(insn), lane))
            } else {
                FIRST
            };
            let destination = if fused {
                let held = if wide {
                    self.load_lanes(DESTINATION, insn.reg, lane);
                    DESTINATION
                } else {
                    self.lane_source(lane_of(insn.reg, lane))
                };
                check_operand(self, held);
                held
            } else {
                DESTINATION
            };
            let second = if wide {
                if memory {
                    self.load_memory_lanes(SECOND, operand_memory.plus(lane as i32 * XMM_SIZE));
                } else {
                    self.load_lanes(SECOND, insn.rm, lane);
                }
                SECOND
            } else if !memory {
                self.lane_source(lane_of(insn.rm, lane))
            } else {
                if form.scalar && double {
                    self.a.movq_xmm_mem(SECOND, operand_memory);
                } else if form.scalar {
                    self.a.movd_xmm_mem(SECOND, operand_memory);
                } else {
                    self.a
                        .xmm_ld(SECOND, operand_memory.plus(lane as i32 * XMM_SIZE));
                }
                SECOND
            };
            if checked {
                if !unary {
                    check_operand(self, first);
                }
                check_operand(self, second);
            }
            let opcode = match form.op {
                FloatOp::Add => OPCODE_FLOAT_ADD,
                FloatOp::Subtract => OPCODE_FLOAT_SUBTRACT,
                FloatOp::Multiply => OPCODE_FLOAT_MULTIPLY,
                FloatOp::Divide => OPCODE_FLOAT_DIVIDE,
                FloatOp::SquareRoot => OPCODE_FLOAT_SQRT,
                FloatOp::Minimum => OPCODE_FLOAT_MINIMUM,
                FloatOp::Maximum => OPCODE_FLOAT_MAXIMUM,
                FloatOp::Compare(relation) => {
                    let predicate = legacy_float_predicate(relation);
                    if wide {
                        self.a.vex_rri(
                            shape.vex(OPCODE_FLOAT_COMPARE),
                            true,
                            RESULT,
                            first,
                            second,
                            predicate,
                        );
                    } else {
                        self.a.xmm_op(OPCODE_MOVDQA, RESULT, first);
                        self.a.float_compare(shape, RESULT, second, predicate);
                    }
                    0
                }
                FloatOp::Fused {
                    order,
                    negate_product,
                    negate_addend,
                } => {
                    // The host's 231 form, `result = ±(multiplicand * multiplier) ± result`,
                    // with the addend copied into the result first.
                    let (multiplicand, multiplier, addend) = match order {
                        FusedOrder::First => (destination, second, first),
                        FusedOrder::Second => (first, destination, second),
                        FusedOrder::Third => (first, second, destination),
                    };
                    let mut opcode = OPCODE38_FMADD231_PACKED;
                    if negate_product {
                        opcode |= FMA_NEGATE_PRODUCT;
                    }
                    if negate_addend {
                        opcode |= FMA_NEGATE_ADDEND;
                    }
                    if form.scalar {
                        opcode |= FMA_SCALAR;
                    }
                    self.vector_copy(RESULT, addend);
                    self.a
                        .fma231(opcode, double, wide, RESULT, multiplicand, multiplier);
                    0
                }
            };
            if !fused && !matches!(form.op, FloatOp::Compare(_)) && wide {
                // vvvv is the first operand, unused (zero, encoded 1111) by the square root.
                let first = if unary { 0 } else { first };
                self.a
                    .vex_rr(shape.vex(opcode), true, RESULT, first, second);
            } else if !fused && !matches!(form.op, FloatOp::Compare(_)) {
                // A packed square root writes all of the result; the rest compute on the
                // first operand, which a scalar one keeps above element 0.
                if !unary || form.scalar {
                    self.a.xmm_op(OPCODE_MOVDQA, RESULT, first);
                }
                self.a.float_op(shape, opcode, RESULT, second);
            }
            if rounds && checked {
                // Refused: zero, denormal or the smallest normal (at most `min_normal`, moved to
                // the top by the offset) unless an exact zero, infinite or NaN (at least
                // `infinity`).
                self.refuse_tiny_result(double, form.op, RESULT, first, second);
                self.refuse_at_least(double, RESULT, 0, infinity);
            }
            let result = if fused && form.scalar {
                // Merged into a copy: `destination` is its cache slot.
                self.a.xmm_op(OPCODE_MOVDQA, DESTINATION, destination);
                self.a.float_op(
                    FloatShape::new(double, true),
                    OPCODE_FLOAT_MOVE_LOW,
                    DESTINATION,
                    RESULT,
                );
                DESTINATION
            } else {
                RESULT
            };
            if wide {
                self.a
                    .vex_rm(VEX_MOVDQU_STORE, true, result, 0, staging(lane));
            } else {
                self.a.xmm_st(staging(lane), result);
            }
        }
        if !checked {
            if wide {
                self.end_wide();
            }
            return;
        }
        self.vector_move_mask(VALUE, FLOAT_REFUSED);
        if wide {
            self.end_wide();
        }
        if form.scalar {
            let element_bytes = 1 << form.element_log2();
            self.a.test_ri(VALUE, (1 << element_bytes) - 1, false);
        } else {
            self.a.test_rr(VALUE, VALUE, false);
        }
        self.a.jcc(NE, slow);
    }

    /// An inline AVX or AVX-512 instruction, or a legacy SSE one of the lane engine (`EvexForm`),
    /// as on aarch64: one 128-bit lane at a time through host xmm0 and xmm1, loaded from and
    /// stored to `Cpu` per lane. Anything but the plain forms and a clean fast path (a legacy
    /// memory operand off a 16-byte boundary included) runs in the interpreter, and so does a
    /// form `lane_form_supported` refuses, which the caller checks first. A masked load reads the whole
    /// vector inside the page the TLB vouches for, which cannot fault, so the elements the mask
    /// drops are read and discarded. With `broadcast` (`vector::evex_broadcast_form`) the memory
    /// operand is one element of `1 << broadcast` bytes, which `broadcast_memory` repeats over a
    /// whole vector first.
    fn evex(
        &mut self,
        insn: &Insn,
        mut form: EvexForm,
        broadcast: Option<u32>,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        // From here on the operand is a whole vector, wherever the code below reads it.
        let element_bytes = form.memory_bytes;
        if broadcast.is_some() {
            form.memory_bytes = form.bytes;
        }
        let operand_memory = |this: &mut Self| match broadcast {
            Some(element_log2) => this.broadcast_memory(insn, element_log2, form.bytes, next, slow),
            None => this.evex_memory(
                insn,
                element_bytes,
                form.aligned_memory(),
                false,
                next,
                slow,
            ),
        };
        let lanes = form.bytes / XMM_SIZE as u32;
        let lane_offset = |register: u8, lane: u32| vector_lane_offset(register, lane) as i32;
        let lane_in_memory =
            |operand: Mem, lane: u32| operand.plus((lane * XMM_SIZE as u32) as i32);
        let writes_vector = matches!(
            form.kind,
            EvexKind::Alu { .. }
                | EvexKind::Move { .. }
                | EvexKind::BroadcastGeneral
                | EvexKind::Shuffle(_)
                | EvexKind::Shift { .. }
                | EvexKind::Absolute { .. }
        );
        let memory_store = matches!(form.kind, EvexKind::Move { load: false, .. })
            && insn.md != MODRM_MOD_REGISTER;
        if writes_vector && !memory_store && insn.evex_mask != 0 {
            self.begin_masked_write(insn, form.element_log2);
        }
        match form.kind {
            EvexKind::Shuffle(_) | EvexKind::Shift { .. } | EvexKind::Absolute { .. } => {
                if insn.md != MODRM_MOD_REGISTER {
                    self.vector_operand = operand_memory(self);
                    self.settle_operand(self.vector_operand, form.memory_bytes, lanes > 1);
                }
                self.lane_rearrange(insn, &form, lanes);
                if !form.keeps_upper_lanes() {
                    self.zero_vector_lanes(form.destination(insn), lanes);
                }
            }
            EvexKind::MaskToGeneral { bits } => {
                // A zero-extending load of the width's bytes is the masking.
                self.a.ld_ext(
                    VALUE,
                    mem(
                        CPU,
                        OPMASK + OPMASK_SIZE * (insn.rm & OPMASK_REGISTER_MASK) as i32,
                    ),
                    (bits / u8::BITS) as u8,
                    false,
                );
                self.write_reg(
                    insn.reg,
                    false,
                    if bits == u64::BITS { 8 } else { 4 },
                    VALUE,
                );
            }
            EvexKind::GeneralToMask { bits } => {
                self.read_reg(
                    VALUE,
                    insn.rm & GENERAL_REGISTER_MASK,
                    false,
                    (bits / u8::BITS) as u8,
                );
                self.a.st(
                    mem(
                        CPU,
                        OPMASK + OPMASK_SIZE * (insn.reg & OPMASK_REGISTER_MASK) as i32,
                    ),
                    VALUE,
                    8,
                );
            }
            EvexKind::BroadcastGeneral => {
                // SSE2 only: the element repeated across a quadword by a multiply, then both
                // halves of xmm1, copied for each lane (a masked commit changes its register).
                let element_bytes = 1u8 << form.element_log2;
                self.read_reg(VALUE, insn.rm & GENERAL_REGISTER_MASK, false, element_bytes);
                if let Some(&multiplier) = BROADCAST_MULTIPLIER.get(form.element_log2 as usize) {
                    self.a.mov_imm(SCRATCH_A, multiplier);
                    self.a.imul_rr(VALUE, SCRATCH_A, true);
                }
                self.a.movq_xmm_gpr(HOST_XMM_SRC, VALUE);
                self.a.xmm_op(OPCODE_PUNPCKLQDQ, HOST_XMM_SRC, HOST_XMM_SRC);
                for lane in 0..lanes {
                    let out = self.lane_result(insn, insn.reg, lane);
                    self.a.xmm_op(OPCODE_MOVDQA, out, HOST_XMM_SRC);
                    self.commit_lane_result(insn, form.element_log2, insn.reg, lane);
                }
                self.zero_vector_lanes(insn.reg, lanes);
            }
            EvexKind::MoveMaskBytes => {
                for lane in 0..lanes {
                    let source = self.lane_source(lane_offset(insn.rm, lane));
                    self.a.pmovmskb(VALUE, source);
                    if lane == 0 {
                        self.a.mov_rr(ACC, VALUE, false);
                    } else {
                        self.a
                            .shift_ri(SHL, VALUE, (LANE_BYTE_MASK_BITS * lane) as u8, false);
                        self.a.alu_rr(OR, ACC, VALUE, false);
                    }
                }
                self.write_reg(insn.reg, false, 4, ACC);
            }
            EvexKind::Move { load, aligned } => {
                if insn.md == MODRM_MOD_REGISTER {
                    let (from, to) = if load {
                        (insn.rm, insn.reg)
                    } else {
                        (insn.reg, insn.rm)
                    };
                    for lane in 0..lanes {
                        let source = self.lane_source(lane_offset(from, lane));
                        let out = self.lane_result(insn, to, lane);
                        self.lane_copy(out, source);
                        self.commit_lane_result(insn, form.element_log2, to, lane);
                    }
                    self.zero_vector_lanes(to, lanes);
                } else if load {
                    let operand = self.evex_memory(insn, form.bytes, aligned, false, next, slow);
                    self.settle_operand(operand, form.bytes, false);
                    for lane in 0..lanes {
                        let out = self.lane_result(insn, insn.reg, lane);
                        self.a.xmm_ld(out, lane_in_memory(operand, lane));
                        self.commit_lane_result(insn, form.element_log2, insn.reg, lane);
                    }
                    self.zero_vector_lanes(insn.reg, lanes);
                } else {
                    let operand = self.evex_memory(insn, form.bytes, aligned, true, next, slow);
                    if self.addrs.direct && lanes > 1 {
                        self.require_one_page(operand, form.bytes, slow);
                    }
                    for lane in 0..lanes {
                        let source = self.lane_source(lane_offset(insn.reg, lane));
                        self.a.xmm_st(lane_in_memory(operand, lane), source);
                    }
                }
            }
            EvexKind::Alu { op, lane_log2 } => {
                if insn.md != MODRM_MOD_REGISTER {
                    self.vector_operand = operand_memory(self);
                    self.settle_operand(self.vector_operand, form.memory_bytes, false);
                }
                for lane in 0..lanes {
                    // First is vvvv (ModRM.reg for legacy SSE), second r/m, as the guest names
                    // them.
                    let [first, second] =
                        [ShuffleOperand::First, ShuffleOperand::Second].map(|operand| {
                            let source = ShuffleSource {
                                operand,
                                lane: lane as u8,
                            };
                            self.operand_source(insn, &form, source)
                        });
                    let Source::Register(first) = first else {
                        unreachable!("only r/m is in memory")
                    };
                    let out = self.lane_result(insn, insn.reg, lane);
                    self.lane_alu(op, lane_log2, out, first, second);
                    self.commit_lane_result(insn, form.element_log2, insn.reg, lane);
                }
                if !form.keeps_upper_lanes() {
                    self.zero_vector_lanes(insn.reg, lanes);
                }
            }
            EvexKind::CompareEqualBytes
            | EvexKind::TestBytes
            | EvexKind::TestNotBytes
            | EvexKind::CompareBytes { .. } => {
                let memory = insn.md != MODRM_MOD_REGISTER;
                if memory {
                    self.vector_operand = operand_memory(self);
                }
                // Two lanes at a time on an AVX2 host, through ymm0 and ymm1, where a memory
                // operand is a whole vector.
                let wide = self.widens(insn, lanes) && (!memory || form.memory_bytes >= form.bytes);
                if wide {
                    self.begin_wide();
                }
                let step = if wide { 2 } else { 1 };
                if matches!(form.kind, EvexKind::TestBytes | EvexKind::TestNotBytes) {
                    self.vector_op(OPCODE_PXOR, HOST_XMM_ZERO, HOST_XMM_ZERO);
                }
                for lane in (0..lanes).step_by(step) {
                    self.load_lanes(HOST_XMM_DST, form.first(insn), lane);
                    if memory {
                        let operand = lane_in_memory(self.vector_operand, lane);
                        self.load_memory_lanes(HOST_XMM_SRC, operand);
                    } else {
                        self.load_lanes(HOST_XMM_SRC, insn.rm, lane);
                    }
                    match form.kind {
                        EvexKind::CompareEqualBytes => {
                            self.vector_op(OPCODE_PCMPEQB, HOST_XMM_DST, HOST_XMM_SRC);
                        }
                        EvexKind::CompareBytes { signed, predicate } => {
                            self.compare_bytes(signed, predicate);
                        }
                        _ => {
                            // (a & b) == 0 per byte
                            self.vector_op(OPCODE_PAND, HOST_XMM_DST, HOST_XMM_SRC);
                            self.vector_op(OPCODE_PCMPEQB, HOST_XMM_DST, HOST_XMM_ZERO);
                        }
                    }
                    self.vector_move_mask(VALUE, HOST_XMM_DST);
                    if form.kind == EvexKind::TestBytes {
                        // vptestmb wants the non-zero bytes: 16 or, wide, 32 mask bits (the
                        // sign-extended -1 is all of a 32-bit register)
                        let bytes = if wide { -1 } else { 0xffff };
                        self.a.alu_ri(XOR, VALUE, bytes, false);
                    }
                    if lane == 0 {
                        self.a.mov_rr(ACC, VALUE, false);
                    } else {
                        self.a
                            .shift_ri(SHL, VALUE, (LANE_BYTE_MASK_BITS * lane) as u8, true);
                        self.a.alu_rr(OR, ACC, VALUE, true);
                    }
                }
                if wide {
                    self.end_wide();
                }
                if insn.evex_mask != 0 {
                    self.a.ld(
                        SCRATCH_A,
                        mem(CPU, OPMASK + OPMASK_SIZE * insn.evex_mask as i32),
                    );
                    self.a.alu_rr(AND, ACC, SCRATCH_A, true);
                }
                self.a.st(
                    mem(
                        CPU,
                        OPMASK + OPMASK_SIZE * (insn.reg & OPMASK_REGISTER_MASK) as i32,
                    ),
                    ACC,
                    8,
                );
            }
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// A 128-bit whole-register move (`VectorMove`). The fast path needs the memory operand
    /// inside one page and, for the aligned forms, 16-byte aligned; anything else, and the SSE
    /// gate (#UD/#NM) failing, runs the instruction in the interpreter so faults and the
    /// partial-store rules (`Cpu::write128` probes both pages first) stay in one place.
    fn vector_move(&mut self, insn: &Insn, form: VectorMove, next: u64, insn_index: u32, rip: u64) {
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = |reg: u8| XMM + XMM_SIZE * reg as i32;
        if insn.md == MODRM_MOD_REGISTER {
            let (from, to) = if form.load {
                (insn.rm, insn.reg)
            } else {
                (insn.reg, insn.rm)
            };
            let source = self.lane_source(xmm(from));
            let destination = self.lane_destination(xmm(to));
            self.lane_copy(destination, source);
            self.a.bind(resume);
            self.live = false;
            return;
        }
        let register = xmm(insn.reg);
        let alignment = if form.aligned { VECTOR_ALIGNMENT } else { 1 };
        let kind = if form.load {
            TLB_TAG_READ
        } else {
            TLB_TAG_WRITE
        };
        let operand = self.host_operand(insn, next, XMM_SIZE as u8, kind, alignment, slow);
        if form.load {
            let destination = self.lane_destination(register);
            self.a.xmm_ld(destination, operand);
        } else {
            let source = self.lane_source(register);
            self.a.xmm_st(operand, source);
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// A lane-wise integer vector instruction (`VectorAlu`) on xmm registers, the source being a
    /// register or a 16-byte aligned memory operand (misaligned, page-crossing and gate failures
    /// run in the interpreter, as for `vector_move`). Register operands come from the vector
    /// cache (`VectorCache`).
    fn vector_alu(&mut self, insn: &Insn, form: VectorAlu, next: u64, insn_index: u32, rip: u64) {
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = |reg: u8| XMM + XMM_SIZE * reg as i32;
        if form.op == VectorOp::MoveMask {
            let source = self.lane_source(xmm(insn.rm));
            self.a.pmovmskb(VALUE, source);
            self.write_reg(insn.reg, false, 4, VALUE);
            self.a.bind(resume);
            self.live = false;
            return;
        }
        let source = if insn.md == MODRM_MOD_REGISTER {
            Source::Register(self.lane_source(xmm(insn.rm)))
        } else {
            // Every legacy-SSE form of these instructions needs a 16-byte aligned memory operand.
            let (bytes, kind) = (XMM_SIZE as u8, TLB_TAG_READ);
            let operand = self.host_operand(insn, next, bytes, kind, VECTOR_ALIGNMENT, slow);
            self.packed_source(Source::Memory(operand))
        };
        // The guest and host are the same `66 0f xx` instruction, so the opcode byte carries over
        // (pandn included: both compute `!dst & src`).
        let first = self.lane_source(xmm(insn.reg));
        let destination = self.lane_destination(xmm(insn.reg));
        self.vector_operation(VexOp::sse2(insn.op as u8), None, destination, first, source);
        self.a.bind(resume);
        self.live = false;
    }

    /// psrlq/psllq/psrldq/pslldq of xmm `rm` by an immediate (`vector_shift`): the host's own SSE2
    /// instruction, whose counts past the width clear the register as the guest's do.
    fn vector_shift(&mut self, insn: &Insn, count: u8, insn_index: u32, rip: u64) {
        let (_, resume) = self.sse_entry(insn_index, rip);
        let xmm = XMM + XMM_SIZE * insn.rm as i32;
        self.lane_source(xmm);
        let register = self.lane_destination(xmm);
        self.a
            .xmm_shift_immediate(insn.reg & OPCODE_REG_MASK, register, count);
        self.a.bind(resume);
        self.live = false;
    }

    /// movq xmm/m64, xmm (`is_movq_store`): the low quadword of xmm `reg` to memory inside one
    /// page (no alignment rule; a miss or a page crossing runs in the interpreter), or to xmm `rm`
    /// with its high quadword cleared.
    fn movq_store(&mut self, insn: &Insn, next: u64, insn_index: u32, rip: u64) {
        const QUADWORD_BYTES: u8 = 8;
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = |reg: u8| XMM + XMM_SIZE * reg as i32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        if memory {
            let operand = self.host_operand(insn, next, QUADWORD_BYTES, TLB_TAG_WRITE, 1, slow);
            let source = self.lane_source(xmm(insn.reg));
            self.a.movq_mem_xmm(operand, source);
        } else {
            let source = self.lane_source(xmm(insn.reg));
            let destination = self.lane_destination(xmm(insn.rm));
            self.a.movq_xmm_xmm(destination, source);
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// Whether the host has the instruction of an `MmxForm`'s lane operation: SSE2 has all of
    /// them, but `lane_alu_instruction` is the authority.
    fn mmx_form_supported(&self, form: MmxForm) -> bool {
        match form {
            MmxForm::Alu(alu) => matches!(
                lane_alu_instruction(alu.op, alu.lane_log2),
                Some(HostVectorInstruction::Sse2(_))
            ),
            _ => true,
        }
    }

    /// An `MmxForm`, as in `emit.rs`: the mm register is the low 8 bytes of a `Cpu::st` entry,
    /// values go through general registers and, for the lane forms, host xmm0 and xmm1 on the
    /// low quadword (the vector cache holds xmm registers only and stays). A memory operand
    /// takes the TLB probe at any alignment.
    fn mmx(&mut self, insn: &Insn, form: MmxForm, next: u64, insn_index: u32, rip: u64) {
        const MMX_REGISTER_MASK: u8 = 7;
        const X87_REGISTER_BYTES: i32 = 10;
        const QUADWORD_BYTES: i32 = 8;
        const MMX_EXPONENT_FIELD: u64 = 0xffff;
        const FSW_TOP_MASK: i32 = 7 << 11;
        const ALL_X87_REGISTERS_VALID: u64 = 0xff;
        let (slow, resume) = self.evex_entry(VectorGate::Mmx, insn_index, rip);
        let mm = |reg: u8| {
            mem(
                CPU,
                ST + X87_REGISTER_BYTES * (reg & MMX_REGISTER_MASK) as i32,
            )
        };
        let memory = insn.md != MODRM_MOD_REGISTER;
        let bytes = form.memory_bytes(insn);
        let stores = memory && form.stores();
        let mut operand = mem(ADDR, 0);
        if memory {
            let tag = if stores { TLB_TAG_WRITE } else { TLB_TAG_READ };
            operand = self.host_operand(insn, next, bytes, tag, 1, slow);
        }
        // The r/m operand into `rd`, zero-extended: memory, an mm register, or for
        // `FromGeneral` a general register.
        let load_source = |this: &mut Self, rd: u8| {
            if memory {
                this.a.ld_ext(rd, operand, bytes, false);
            } else if form == MmxForm::FromGeneral {
                this.read_reg(rd, insn.rm, false, bytes);
            } else {
                this.a.ld(rd, mm(insn.rm));
            }
        };
        let mut written = None;
        match form {
            MmxForm::Load | MmxForm::FromGeneral => {
                load_source(self, VALUE);
                written = Some(insn.reg);
            }
            MmxForm::Store | MmxForm::ToGeneral => {
                self.a.ld(VALUE, mm(insn.reg));
                if memory {
                    self.a.st(operand, VALUE, bytes);
                } else if form == MmxForm::ToGeneral {
                    if bytes == 4 {
                        // A 32-bit write clears the upper half (`write_reg`).
                        self.a.mov_rr(VALUE, VALUE, false);
                    }
                    self.write_reg(insn.rm, false, bytes, VALUE);
                } else {
                    written = Some(insn.rm);
                }
            }
            MmxForm::Alu(_) | MmxForm::UnpackLow(_) => {
                self.a.ld(VALUE, mm(insn.reg));
                self.a.movq_xmm_gpr(HOST_XMM_DST, VALUE);
                load_source(self, VALUE);
                self.a.movq_xmm_gpr(HOST_XMM_SRC, VALUE);
                match form {
                    MmxForm::Alu(alu) => self.lane_alu(
                        alu.op,
                        alu.lane_log2,
                        HOST_XMM_DST,
                        HOST_XMM_DST,
                        Source::Register(HOST_XMM_SRC),
                    ),
                    // The low 4 bytes of each fill the low 8 of the result.
                    MmxForm::UnpackLow(lane_log2) => self.a.xmm_op(
                        OPCODE_PUNPCKLBW + lane_log2 as u8,
                        HOST_XMM_DST,
                        HOST_XMM_SRC,
                    ),
                    _ => unreachable!(),
                }
                self.a.movq_gpr_xmm(VALUE, HOST_XMM_DST);
                written = Some(insn.reg);
            }
            MmxForm::ShuffleWords => {
                load_source(self, VALUE);
                self.a.movq_xmm_gpr(HOST_XMM_SRC, VALUE);
                self.a.pshuflw(HOST_XMM_DST, HOST_XMM_SRC, insn.imm as u8);
                self.a.movq_gpr_xmm(VALUE, HOST_XMM_DST);
                written = Some(insn.reg);
            }
        }
        if let Some(reg) = written {
            self.a.st(mm(reg), VALUE, QUADWORD_BYTES as u8);
            self.a.mov_imm(VALUE, MMX_EXPONENT_FIELD);
            self.a.st(mm(reg).plus(QUADWORD_BYTES), VALUE, 2);
        }
        // MMX state: TOP = 0 and every tag valid (`Cpu::mmx_enter`), after the memory access.
        self.a.ld_ext(SCRATCH_A, mem(CPU, FSW), 2, false);
        self.a.alu_ri(AND, SCRATCH_A, !FSW_TOP_MASK, false);
        self.a.st(mem(CPU, FSW), SCRATCH_A, 2);
        self.a.mov_imm(SCRATCH_A, ALL_X87_REGISTERS_VALID);
        self.a.st(mem(CPU, FTW), SCRATCH_A, 2);
        self.a.bind(resume);
        self.live = false;
    }

    /// A `PartialMove`: 4 or 8 bytes between part of an xmm register and memory (one access
    /// through the TLB probe, at any alignment that stays in the page) or another xmm register,
    /// behind the SSE gate.
    fn partial_move(
        &mut self,
        insn: &Insn,
        form: PartialMove,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = |reg: u8| XMM + XMM_SIZE * reg as i32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let bytes = form.bytes;
        let mut other = mem(ADDR, 0);
        if memory {
            let tag = if form.from_register {
                TLB_TAG_WRITE
            } else {
                TLB_TAG_READ
            };
            other = self.host_operand(insn, next, bytes, tag, 1, slow);
        }
        let register = xmm(insn.reg);
        if memory && form.from_register {
            let source = self.lane_source(register);
            match (form.offset, bytes) {
                (0, 4) => self.a.movd_mem_xmm(other, source),
                (0, _) => self.a.movq_mem_xmm(other, source),
                _ => self.a.movhpd_mem_xmm(other, source),
            }
        } else if memory && form.zero_rest {
            // movss, movsd and movq from memory: one host load straight into the register.
            let destination = self.lane_destination(register);
            if bytes == 8 {
                self.a.movq_xmm_mem(destination, other);
            } else {
                self.a.movd_xmm_mem(destination, other);
            }
        } else if memory {
            // movlps/movlpd and movhps/movhpd: half of the register.
            self.lane_source(register);
            let destination = self.lane_destination(register);
            self.a.movq_xmm_mem(HOST_XMM_SRC, other);
            if form.offset == 0 {
                let shape = FloatShape::ScalarDouble;
                self.a
                    .float_op(shape, OPCODE_FLOAT_MOVE_LOW, destination, HOST_XMM_SRC);
            } else {
                self.a.xmm_op(OPCODE_PUNPCKLQDQ, destination, HOST_XMM_SRC);
            }
        } else {
            let (from, to) = if form.from_register {
                (register, xmm(insn.rm))
            } else {
                (xmm(insn.rm), register)
            };
            let source = self.lane_source(from);
            if form.zero_rest {
                let destination = self.lane_destination(to);
                self.a.movq_xmm_xmm(destination, source);
            } else {
                // movss and movsd between registers merge element 0 into the destination.
                self.lane_source(to);
                let destination = self.lane_destination(to);
                let shape = FloatShape::new(bytes == 8, true);
                self.a
                    .float_op(shape, OPCODE_FLOAT_MOVE_LOW, destination, source);
            }
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// A `WholeVector` instruction (the SHA extensions, pshufd, palignr, pshufb and the rest of
    /// `WholeVectorOp`), the source being a register or a 16-byte aligned memory operand with the
    /// fallbacks of `vector_alu`. Each is a host instruction with the guest's own encoding, run
    /// as that where the host has it (`whole_vector_on_host`). Otherwise SHA-256 is worked out
    /// inline (`sha256_without_host_support`) and for the rest the source goes into the last two
    /// argument registers for `helper_whole_vector`, which skips the interpreter's decode and
    /// dispatch.
    fn whole_vector(
        &mut self,
        insn: &Insn,
        form: WholeVector,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (slow, resume) = self.sse_entry(insn_index, rip);
        let xmm = |reg: u8| XMM + XMM_SIZE * reg as i32;
        let half = XMM_SIZE / 2;
        // Where the source is: in `Cpu::xmm`, or at the operand's host address.
        let source = if insn.md == MODRM_MOD_REGISTER {
            mem(CPU, xmm(insn.rm))
        } else {
            // Every one of these needs a 16-byte aligned memory operand (legacy SSE).
            let (bytes, kind) = (XMM_SIZE as u8, TLB_TAG_READ);
            self.host_operand(insn, next, bytes, kind, VECTOR_ALIGNMENT, slow)
        };
        if self.whole_vector_on_host(form.op) {
            // The host instruction is the guest's own, on the destination's slot. sha256rnds2's
            // implicit third operand is host xmm0 (`HOST_XMM_DST`).
            let source = if insn.md == MODRM_MOD_REGISTER {
                Source::Register(self.lane_source(xmm(insn.rm)))
            } else {
                self.packed_source(Source::Memory(source))
            };
            if form.op == WholeVectorOp::Sha256Rounds2 {
                self.load_lane(HOST_XMM_DST, xmm(0));
            }
            // pshufd, pshuflw and pshufhw write all of the destination from the source.
            if !matches!(
                form.op,
                WholeVectorOp::ShuffleDwords
                    | WholeVectorOp::ShuffleLowWords
                    | WholeVectorOp::ShuffleHighWords
            ) {
                self.lane_source(xmm(insn.reg));
            }
            let imm = match form.op {
                WholeVectorOp::ShuffleDwords
                | WholeVectorOp::AlignRight
                | WholeVectorOp::ShuffleLowWords
                | WholeVectorOp::ShuffleHighWords
                | WholeVectorOp::BlendWords
                | WholeVectorOp::Sha1Rounds4 => Some(insn.imm as u8),
                _ => None,
            };
            let destination = self.lane_destination(xmm(insn.reg));
            self.legacy_operation(legacy_encoding(insn), imm, destination, source);
        } else if matches!(
            form.op,
            WholeVectorOp::Sha256Rounds2
                | WholeVectorOp::Sha256Message1
                | WholeVectorOp::Sha256Message2
        ) {
            let source = if insn.md == MODRM_MOD_REGISTER {
                Source::Register(self.lane_source(xmm(insn.rm)))
            } else {
                Source::Memory(source)
            };
            let source_lane = (insn.md == MODRM_MOD_REGISTER).then_some(xmm(insn.rm));
            self.sha256_without_host_support(form.op, xmm(insn.reg), source, source_lane);
        } else {
            self.flush_flags();
            self.forget_vector_registers();
            let source_high = source.plus(half);
            // Loaded into registers that are not the first two arguments on either ABI, then
            // moved into the last two (on SysV those are rdx, the guest address, and rcx).
            self.a.ld(SCRATCH_C, source);
            self.a.ld(VALUE, source_high);
            if ARGS[2] != SCRATCH_C {
                self.a.mov_rr(ARGS[2], SCRATCH_C, true);
            }
            if ARGS[3] != VALUE {
                self.a.mov_rr(ARGS[3], VALUE, true);
            }
            self.a.mov_imm(ARGS[1], form.packed(insn.reg));
            self.call_pure(self.addrs.whole_vector);
        }
        self.a.bind(resume);
        // The probe, and the call when there is one, clobbered the host flags.
        self.live = false;
    }

    /// Whether the host has `op` as an instruction of its own: SSSE3 for palignr and pshufb,
    /// SSE4.1 for pblendw, SHA-NI for the SHA extensions; the rest are SSE2, which every x86-64
    /// has.
    fn whole_vector_on_host(&self, op: WholeVectorOp) -> bool {
        let features = self.addrs.vector_features;
        match op {
            WholeVectorOp::Sha1Rounds4
            | WholeVectorOp::Sha1NextE
            | WholeVectorOp::Sha1Message1
            | WholeVectorOp::Sha1Message2
            | WholeVectorOp::Sha256Rounds2
            | WholeVectorOp::Sha256Message1
            | WholeVectorOp::Sha256Message2 => features.sha,
            WholeVectorOp::AlignRight | WholeVectorOp::ShuffleBytes => features.ssse3,
            WholeVectorOp::BlendWords => features.sse41,
            WholeVectorOp::ShuffleDwords
            | WholeVectorOp::SseInteger
            | WholeVectorOp::ShuffleLowWords
            | WholeVectorOp::ShuffleHighWords
            | WholeVectorOp::MoveHighToLow
            | WholeVectorOp::MoveLowToHigh => true,
        }
    }

    /// The memory operand of an EVEX.b instruction: the element of `1 << element_log2` bytes
    /// (dwords or quadwords) at the operand's address, its disp8 scaled by the element,
    /// repeated over the `bytes` of a whole vector at `BROADCAST_SLOT`, with `ADDR`
    /// left pointing there so that what follows reads an ordinary vector operand. Reads the
    /// guest's memory once, as the guest does.
    fn broadcast_memory(
        &mut self,
        insn: &Insn,
        element_log2: u32,
        bytes: u32,
        next: u64,
        slow: Label,
    ) -> Mem {
        const SPLAT: u8 = HOST_XMM_SRC;
        const QUADWORDS: u32 = 3;
        const FIRST_DWORD_EVERYWHERE: u8 = 0;
        let element = self.evex_memory(insn, 1 << element_log2, false, false, next, slow);
        let slot = |offset: u32| mem(RSP, BROADCAST_SLOT + offset as i32);
        if self.addrs.vector_features.avx2 {
            // 32-byte stores, which a wide load of a lane pair can be forwarded from whole: one
            // straddling two 16-byte stores waits for both to reach the cache.
            let op = if element_log2 == QUADWORDS {
                VEX_PBROADCASTQ
            } else {
                VEX_PBROADCASTD
            };
            self.a.vex_rm(op, true, SPLAT, 0, element);
            for offset in (0..bytes).step_by(WIDE_LITERAL_BYTES) {
                self.a
                    .vex_rm(VEX_MOVDQU_STORE, true, SPLAT, 0, slot(offset));
            }
            self.a.vzeroupper();
        } else {
            if element_log2 == QUADWORDS {
                self.a.movq_xmm_mem(SPLAT, element);
                self.a.xmm_op(OPCODE_PUNPCKLQDQ, SPLAT, SPLAT);
            } else {
                self.a.movd_xmm_mem(SPLAT, element);
                self.a.pshufd(SPLAT, SPLAT, FIRST_DWORD_EVERYWHERE);
            }
            for offset in (0..bytes).step_by(XMM_SIZE as usize) {
                self.a.xmm_st(slot(offset), SPLAT);
            }
        }
        self.a.lea(ADDR, mem(RSP, BROADCAST_SLOT));
        mem(ADDR, 0)
    }

    /// `ACC` = `bits`, the mask bits of lane 0 (`elements_per_lane` of them), or for a later
    /// lane `ACC |= bits` moved up to its place. Changes `bits`.
    fn gather_lane_bits(&mut self, bits: u8, lane: u32, elements_per_lane: u32) {
        if lane == 0 {
            self.a.mov_rr(ACC, bits, true);
        } else {
            self.a
                .shift_ri(SHL, bits, (lane * elements_per_lane) as u8, true);
            self.a.alu_rr(OR, ACC, bits, true);
        }
    }

    /// movmskps/movmskpd (`FloatMoveMaskForm`): the host's own on each 128-bit lane of
    /// ModRM.rm, the lanes' bits gathered into general register ModRM.reg.
    fn float_move_mask(&mut self, insn: &Insn, form: FloatMoveMaskForm, insn_index: u32, rip: u64) {
        let (_, resume) = self.evex_entry(form.gate, insn_index, rip);
        let elements_per_lane = if form.double { 2 } else { 4 };
        for lane in 0..form.bytes / XMM_SIZE as u32 {
            let source = self.lane_source(vector_lane_offset(insn.rm, lane) as i32);
            self.a.float_move_mask(form.double, VALUE, source);
            self.gather_lane_bits(VALUE, lane, elements_per_lane);
        }
        self.write_reg(insn.reg, false, 4, ACC);
        self.a.bind(resume);
        self.live = false;
    }

    /// pinsrb/w/d/q, pextrb/w/d/q, insertps and extractps (`InsertExtractForm`) on the host's
    /// own, which the caller checked it has (SSE4.1 but for words; extractps is pextrd). A
    /// general register is read or written whole: the extracts zero-extend to 32 bits, a write
    /// that clears the upper half too, or to 64 for pextrq; one to memory stores just the
    /// element.
    fn insert_extract(
        &mut self,
        insn: &Insn,
        form: InsertExtractForm,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let element_bytes = 1u8 << form.element_log2;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let mut operand = mem(ADDR, 0);
        if memory {
            let bytes = element_bytes as u32;
            operand = self.evex_memory(insn, bytes, false, !form.insert, next, slow);
        }
        let vector = vector_lane_offset(form.vector_source(insn), 0) as i32;
        let index = form.index as u8;
        if form.insertps {
            // The host's insertps takes the guest's immediate as it is, the zero mask and the
            // m32 form's ignored source bits included.
            let immediate = insn.imm as u8;
            let source = if memory {
                Source::Memory(operand)
            } else {
                Source::Register(self.lane_source(vector_lane_offset(insn.rm, 0) as i32))
            };
            let first = self.lane_source(vector);
            let destination = self.lane_destination(vector_lane_offset(insn.reg, 0) as i32);
            let op = VexOp::map3a(OPCODE3A_INSERTPS);
            self.vector_operation(op, Some(immediate), destination, first, source);
            if !form.legacy() {
                self.zero_vector_lanes(insn.reg, 1);
            }
        } else if form.insert {
            if memory {
                self.a.ld_ext(VALUE, operand, element_bytes, false);
            } else {
                self.read_reg(VALUE, insn.rm & GENERAL_REGISTER_MASK, false, 8);
            }
            let first = (!form.zero_rest).then(|| self.lane_source(vector));
            let destination = self.lane_destination(vector_lane_offset(insn.reg, 0) as i32);
            match first {
                Some(first) if first != destination => self.lane_copy(destination, first),
                Some(_) => {}
                None => self.a.xmm_op(OPCODE_PXOR, destination, destination),
            }
            self.a
                .insert_element(form.element_log2, destination, VALUE, index);
            if !form.legacy() {
                self.zero_vector_lanes(insn.reg, 1);
            }
        } else {
            let source = self.lane_source(vector);
            self.a
                .extract_element(form.element_log2, VALUE, source, index);
            if memory {
                self.a.st(operand, VALUE, element_bytes);
            } else {
                let general = if form.general_in_reg {
                    insn.reg
                } else {
                    insn.rm
                };
                self.write_reg(general & GENERAL_REGISTER_MASK, false, 8, VALUE);
            }
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// pmovzx/pmovsx (`ExtendForm`) on SSE4.1's, which the caller checked: result lane `n`
    /// widens the source bytes from `n * 16 / ratio`, read from memory where they are or
    /// shifted down from ModRM.rm's lane with psrldq. The lanes go from the last to the first:
    /// lane `n` reads only source lanes up to `n`, so with ModRM.rm the destination no lane is
    /// overwritten before it is read.
    fn extend(&mut self, insn: &Insn, form: ExtendForm, next: u64, insn_index: u32, rip: u64) {
        /// psrldq: `66 0f 73 /3 ib`.
        const SHIFT_GROUP_RIGHT_BYTES: u8 = 3;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let lanes = form.bytes / XMM_SIZE as u32;
        let per_lane = XMM_SIZE as u32 >> form.ratio_log2();
        let memory = insn.md != MODRM_MOD_REGISTER;
        let mut operand = mem(ADDR, 0);
        if memory {
            operand = self.evex_memory(insn, form.source_bytes(), false, false, next, slow);
            self.settle_operand(operand, form.source_bytes(), lanes > 1);
        }
        // The guest's opcode byte is the host's: 66 0f 38 20-25 (signed) and 30-35.
        let opcode = insn.op as u8;
        if insn.evex_mask != 0 {
            self.begin_masked_write(insn, form.to_log2);
        }
        for lane in (0..lanes).rev() {
            let start = lane * per_lane;
            if memory {
                let out = self.lane_result(insn, insn.reg, lane);
                self.a.xmm_op38_mem(opcode, out, operand.plus(start as i32));
            } else {
                let piece = start / XMM_SIZE as u32;
                let offset = start % XMM_SIZE as u32;
                let source = self.lane_source(vector_lane_offset(insn.rm, piece) as i32);
                let source = if offset == 0 {
                    source
                } else {
                    self.a.xmm_op(OPCODE_MOVDQA, HOST_XMM_SRC, source);
                    self.a
                        .xmm_shift_immediate(SHIFT_GROUP_RIGHT_BYTES, HOST_XMM_SRC, offset as u8);
                    HOST_XMM_SRC
                };
                let out = self.lane_result(insn, insn.reg, lane);
                self.a.xmm_op38(opcode, out, source);
            }
            self.commit_lane_result(insn, form.to_log2, insn.reg, lane);
        }
        if !form.legacy() {
            self.zero_vector_lanes(insn.reg, lanes);
        }
        self.a.bind(resume);
        self.live = false;
    }

    /// vpsllv/vpsrlv/vpsrav (`VariableShiftForm`): every element of vvvv shifted by the same
    /// element of ModRM.rm (memory, a broadcast element), the whole element being the count. An
    /// AVX2 host has the dword and quadword ones but vpsravq, with the guest's rules for large
    /// counts (zero, or the sign); the rest go an element at a time through general registers
    /// (`element_shifts`).
    fn variable_shift(
        &mut self,
        insn: &Insn,
        form: VariableShiftForm,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const WORDS: u32 = 1;
        const QUADWORDS: u32 = 3;
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let size = form.element_log2;
        let lanes = form.bytes / XMM_SIZE as u32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let mut operand = mem(ADDR, 0);
        if memory && form.broadcast {
            operand = self.broadcast_memory(insn, size, form.bytes, next, slow);
        } else if memory {
            operand = self.evex_memory(insn, form.bytes, false, false, next, slow);
        }
        let operand_lane = |lane: u32| operand.plus((lane * XMM_SIZE as u32) as i32);
        let on_host = self.addrs.vector_features.avx2
            && size != WORDS
            && !(form.shift == ElementShift::RightArithmetic && size == QUADWORDS);
        if on_host {
            self.settle_operand(operand, form.bytes, false);
            let op = match form.shift {
                ElementShift::Left => VEX_PSLLVD,
                ElementShift::RightLogical => VEX_PSRLVD,
                ElementShift::RightArithmetic => VEX_PSRAVD,
            };
            let op = VexOp {
                w: size == QUADWORDS,
                ..op
            };
            if insn.evex_mask != 0 {
                self.begin_masked_write(insn, size);
            }
            // Lane by lane straight to the destination: a lane reads only the same lane of
            // its operands.
            for lane in 0..lanes {
                let counts = if memory {
                    Source::Memory(operand_lane(lane))
                } else {
                    Source::Register(self.lane_source(vector_lane_offset(insn.rm, lane) as i32))
                };
                let value = self.lane_source(vector_lane_offset(insn.vex_v, lane) as i32);
                let out = self.lane_result(insn, insn.reg, lane);
                self.vector_operation(op, None, out, value, counts);
                self.commit_lane_result(insn, size, insn.reg, lane);
            }
        } else {
            self.element_shifts(insn, form, memory.then_some(operand));
            if insn.evex_mask != 0 {
                self.begin_masked_write(insn, size);
            }
            for lane in 0..lanes {
                self.a.xmm_ld(
                    HOST_XMM_DST,
                    mem(RSP, LANE_STAGING_SLOT + (lane * XMM_SIZE as u32) as i32),
                );
                self.commit_vector_lane(insn, size, insn.reg, lane);
            }
        }
        self.zero_vector_lanes(insn.reg, lanes);
        self.a.bind(resume);
        self.live = false;
    }

    /// The elements of a variable shift one at a time into `LANE_STAGING_SLOT`: the value
    /// zero- or (arithmetic) sign-extended to 64 bits from `Cpu`, the count from `Cpu` or the
    /// memory operand. A count past `width - 1` makes a logical shift's value zero first and an
    /// arithmetic one's count `width - 1`; within that range the 64-bit host shift's low bits
    /// are the element's result. The cmov comes before the shift, which changes the flags.
    fn element_shifts(&mut self, insn: &Insn, form: VariableShiftForm, memory: Option<Mem>) {
        const LARGEST_COUNT: u8 = SCRATCH_A;
        const ZERO: u8 = SCRATCH_C;
        let size = form.element_log2;
        let element_bytes = 1u8 << size;
        let arithmetic = form.shift == ElementShift::RightArithmetic;
        self.a
            .mov_imm(LARGEST_COUNT, ((u8::BITS << size) - 1) as u64);
        self.a.mov_imm(ZERO, 0);
        for lane in 0..form.bytes / XMM_SIZE as u32 {
            self.lane_in_memory(vector_lane_offset(insn.vex_v, lane) as i32);
            if memory.is_none() {
                self.lane_in_memory(vector_lane_offset(insn.rm, lane) as i32);
            }
        }
        for element in 0..form.bytes >> size {
            let byte = element << size;
            let (lane, within) = (byte / XMM_SIZE as u32, (byte % XMM_SIZE as u32) as i32);
            let at = |register: u8| mem(CPU, vector_lane_offset(register, lane) as i32 + within);
            self.a
                .ld_ext(VALUE, at(insn.vex_v), element_bytes, arithmetic);
            let count = memory.map_or_else(|| at(insn.rm), |operand| operand.plus(byte as i32));
            self.a.ld_ext(OPERAND, count, element_bytes, false);
            self.a.alu_rr(CMP, OPERAND, LARGEST_COUNT, true);
            let host_shift = match form.shift {
                ElementShift::Left => SHL,
                ElementShift::RightLogical => SHR,
                ElementShift::RightArithmetic => SAR,
            };
            if arithmetic {
                self.a
                    .cmov_rr(CONDITION_ABOVE, OPERAND, LARGEST_COUNT, true);
            } else {
                self.a.cmov_rr(CONDITION_ABOVE, VALUE, ZERO, true);
            }
            self.a.shift_cl(host_shift, VALUE, true);
            self.a.st(
                mem(RSP, LANE_STAGING_SLOT + byte as i32),
                VALUE,
                element_bytes,
            );
        }
    }

    /// pcmpeq (`equal`) or pcmpgt of host xmm `d` with `s`, elements of `1 << size` bytes:
    /// SSE2 for bytes, words and dwords, SSE4.1 and SSE4.2 for quadwords.
    fn compare_into(&mut self, equal: bool, size: u32, d: u8, s: u8) {
        const QUADWORDS: u32 = 3;
        if size == QUADWORDS {
            let opcode = if equal {
                OPCODE38_PCMPEQQ
            } else {
                OPCODE38_PCMPGTQ
            };
            self.a.xmm_op38(opcode, d, s);
        } else {
            // pcmpeqb/w/d (0f 74-76) and pcmpgtb/w/d (0f 64-66) by element size
            let first = if equal {
                OPCODE_PCMPEQB
            } else {
                OPCODE_PCMPGTB
            };
            self.a.xmm_op(first + size as u8, d, s);
        }
    }

    /// xmm0 = all ones in each element (of `1 << size` bytes) where `a` and `b` stand in the
    /// relation of vpcmp predicate `predicate` or its complement, which the returned `true`
    /// asks for: the caller inverts the mask bits, cheaper than the vector. SSE has signed
    /// greater-than and equality only; the unsigned orders flip both operands' sign bits first,
    /// which maps them onto the signed ones. xmm3 is scratch; `a` and `b` are only read.
    fn compare_elements(&mut self, size: u32, signed: bool, predicate: u8, a: u8, b: u8) -> bool {
        const OTHER: u8 = HOST_XMM_OLD;
        let element_bytes = 1usize << size;
        let ordered = matches!(
            predicate,
            VPCMP_LESS | VPCMP_LESS_EQUAL | VPCMP_NOT_LESS | VPCMP_NOT_LESS_EQUAL
        );
        let biased = !signed && ordered;
        let sign_bits: [u8; XMM_SIZE as usize] = core::array::from_fn(|byte| {
            if byte % element_bytes == element_bytes - 1 {
                0x80
            } else {
                0
            }
        });
        self.a.xmm_op(OPCODE_MOVDQA, HOST_XMM_DST, a);
        let b = if biased {
            let literal = self.a.literal16(sign_bits);
            self.a.xmm_op_literal(OPCODE_PXOR, HOST_XMM_DST, literal);
            self.a.xmm_op(OPCODE_MOVDQA, OTHER, b);
            self.a.xmm_op_literal(OPCODE_PXOR, OTHER, literal);
            OTHER
        } else {
            b
        };
        match predicate {
            VPCMP_EQUAL | VPCMP_NOT_EQUAL => self.compare_into(true, size, HOST_XMM_DST, b),
            // a > b
            VPCMP_LESS_EQUAL | VPCMP_NOT_LESS_EQUAL => {
                self.compare_into(false, size, HOST_XMM_DST, b)
            }
            // b > a
            VPCMP_LESS | VPCMP_NOT_LESS => {
                if b != OTHER {
                    self.a.xmm_op(OPCODE_MOVDQA, OTHER, b);
                }
                self.compare_into(false, size, OTHER, HOST_XMM_DST);
                self.a.xmm_op(OPCODE_MOVDQA, HOST_XMM_DST, OTHER);
            }
            // false, and true as its complement
            _ => self.a.xmm_op(OPCODE_PXOR, HOST_XMM_DST, HOST_XMM_DST),
        }
        matches!(
            predicate,
            VPCMP_NOT_EQUAL | VPCMP_LESS_EQUAL | VPCMP_NOT_LESS | VPCMP_TRUE
        )
    }

    /// General register `r` = the sign bit of each element (of `1 << size` bytes) of xmm0, one
    /// bit per element, zero above them. Words go through packsswb, which keeps an all-ones or
    /// zero word's sign in a byte; it changes xmm0.
    fn element_signs(&mut self, r: u8, size: u32) {
        const BYTE_BITS_OF_WORDS: i32 = 0xff;
        match size {
            0 => self.a.pmovmskb(r, HOST_XMM_DST),
            1 => {
                self.a.xmm_op(OPCODE_PACKSSWB, HOST_XMM_DST, HOST_XMM_DST);
                self.a.pmovmskb(r, HOST_XMM_DST);
                // The high eight bytes repeat the low ones.
                self.a.alu_ri(AND, r, BYTE_BITS_OF_WORDS, false);
            }
            2 => self.a.float_move_mask(false, r, HOST_XMM_DST),
            _ => self.a.float_move_mask(true, r, HOST_XMM_DST),
        }
    }

    /// EVEX compares into an opmask (`MaskCompareForm`): every element of vvvv against ModRM.rm,
    /// memory or a broadcast element on 128-bit SSE lanes, the elements' bits gathered a lane at
    /// a time into `ACC`, ANDed with the write mask (masked-off elements give 0, not the old
    /// bit) and stored to opmask ModRM.reg, zero past the vector length. The floating-point
    /// compares refuse NaN and denormal operands in every element, masked or not, as
    /// `float_vector`'s do, so that the relation is ordered and raises nothing under any MXCSR;
    /// the check comes before the opmask is written.
    fn mask_compare(
        &mut self,
        insn: &Insn,
        form: MaskCompareForm,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        const ZERO: u8 = HOST_XMM_OLD;
        /// The write mask of a float compare, whose table is in `OPERAND`: `ACC` gathers bits.
        const MASK: u8 = SCRATCH_C;
        let float = matches!(form.predicate, MaskPredicate::Float(_));
        let host_float = float && self.host_float;
        if host_float {
            self.arm_float();
        }
        let (slow, resume) = self.evex_entry(VectorGate::Avx512, insn_index, rip);
        let lanes = form.bytes / XMM_SIZE as u32;
        let size = form.element_log2;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let mut operand = mem(ADDR, 0);
        if memory && form.broadcast {
            operand = self.broadcast_memory(insn, size, form.bytes, next, slow);
        } else if memory {
            operand = self.evex_memory(insn, form.bytes, false, false, next, slow);
        }
        if host_float {
            // An earlier lane's exception flags are the guest's at once.
            self.settle_operand(operand, form.bytes, false);
        }
        let double = size == 3;
        let checked = float && !host_float;
        let masked = host_float && insn.evex_mask != 0;
        if masked {
            self.begin_masked_write(insn, size);
            self.a.mov_rr(MASK, ACC, true);
        }
        if checked {
            self.a.xmm_op(OPCODE_PXOR, FLOAT_REFUSED, FLOAT_REFUSED);
        }
        let elements_per_lane = XMM_SIZE as u32 >> size;
        let lane_bits = ((1u32 << elements_per_lane) - 1) as i32;
        for lane in 0..lanes {
            let b = if memory {
                self.a
                    .xmm_ld(HOST_XMM_SRC, operand.plus((lane * XMM_SIZE as u32) as i32));
                HOST_XMM_SRC
            } else {
                self.lane_source(vector_lane_offset(insn.rm, lane) as i32)
            };
            let a = self.lane_source(vector_lane_offset(insn.vex_v, lane) as i32);
            let invert = match form.predicate {
                MaskPredicate::Integer { signed, predicate } => {
                    self.compare_elements(size, signed, predicate, a, b)
                }
                MaskPredicate::Test { negate } => {
                    // The elements of a & b that are zero, which is vptestnm's answer.
                    self.a.xmm_op(OPCODE_MOVDQA, HOST_XMM_DST, a);
                    self.a.xmm_op(OPCODE_PAND, HOST_XMM_DST, b);
                    self.a.xmm_op(OPCODE_PXOR, ZERO, ZERO);
                    self.compare_into(true, size, HOST_XMM_DST, ZERO);
                    !negate
                }
                MaskPredicate::Float(_) if host_float => {
                    let (a, b) = if masked {
                        self.mask_compare_operands(MASK, size, lane, (a, b))
                    } else {
                        (a, b)
                    };
                    self.mask_compare_lane(double, insn.imm as u8, a, b);
                    false
                }
                MaskPredicate::Float(relation) => {
                    self.refuse_float_operand(double, a, true);
                    self.refuse_float_operand(double, b, true);
                    self.a.xmm_op(OPCODE_MOVDQA, HOST_XMM_DST, a);
                    self.a.float_compare(
                        FloatShape::new(double, false),
                        HOST_XMM_DST,
                        b,
                        legacy_float_predicate(relation),
                    );
                    false
                }
            };
            self.element_signs(VALUE, size);
            if invert {
                self.a.alu_ri(XOR, VALUE, lane_bits, false);
            }
            self.gather_lane_bits(VALUE, lane, elements_per_lane);
        }
        if checked {
            self.a.pmovmskb(SCRATCH_A, FLOAT_REFUSED);
            self.a.test_rr(SCRATCH_A, SCRATCH_A, false);
            self.a.jcc(NE, slow);
        }
        if insn.evex_mask != 0 {
            self.a.ld(
                SCRATCH_A,
                mem(CPU, OPMASK + OPMASK_SIZE * insn.evex_mask as i32),
            );
            self.a.alu_rr(AND, ACC, SCRATCH_A, true);
        }
        self.a.st(
            mem(
                CPU,
                OPMASK + OPMASK_SIZE * (insn.reg & OPMASK_REGISTER_MASK) as i32,
            ),
            ACC,
            8,
        );
        self.a.bind(resume);
        self.live = false;
    }

    /// `out` = the bitwise function of host xmm `b` and `c` whose truth table is the low four
    /// bits of `table`, bit `(b << 1) | c` (a quarter of a vpternlog immediate), in at most
    /// three SSE instructions. `out` is neither operand nor `ones`, which holds all ones where
    /// the table needs a complement (`TABLES_WITH_COMPLEMENT`).
    fn two_input_logic(&mut self, table: u8, out: u8, b: u8, c: u8, ones: u8) {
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
        let copy = |this: &mut Self, from: u8| this.a.xmm_op(OPCODE_MOVDQA, out, from);
        let op = |this: &mut Self, opcode: u8, s: u8| this.a.xmm_op(opcode, out, s);
        match table & TABLE_MASK {
            NONE => op(self, OPCODE_PXOR, out),
            NOR => {
                copy(self, b);
                op(self, OPCODE_POR, c);
                op(self, OPCODE_PXOR, ones);
            }
            // pandn: out = !out & s
            C_AND_NOT_B => {
                copy(self, b);
                op(self, OPCODE_PANDN, c);
            }
            NOT_B => {
                copy(self, b);
                op(self, OPCODE_PXOR, ones);
            }
            B_AND_NOT_C => {
                copy(self, c);
                op(self, OPCODE_PANDN, b);
            }
            NOT_C => {
                copy(self, c);
                op(self, OPCODE_PXOR, ones);
            }
            XOR => {
                copy(self, b);
                op(self, OPCODE_PXOR, c);
            }
            NAND => {
                copy(self, b);
                op(self, OPCODE_PAND, c);
                op(self, OPCODE_PXOR, ones);
            }
            AND => {
                copy(self, b);
                op(self, OPCODE_PAND, c);
            }
            XNOR => {
                copy(self, b);
                op(self, OPCODE_PXOR, c);
                op(self, OPCODE_PXOR, ones);
            }
            C => copy(self, c),
            C_OR_NOT_B => {
                copy(self, b);
                op(self, OPCODE_PXOR, ones);
                op(self, OPCODE_POR, c);
            }
            B => copy(self, b),
            B_OR_NOT_C => {
                copy(self, c);
                op(self, OPCODE_PXOR, ones);
                op(self, OPCODE_POR, b);
            }
            OR => {
                copy(self, b);
                op(self, OPCODE_POR, c);
            }
            // all ones
            _ => op(self, OPCODE_PCMPEQD, out),
        }
    }

    /// One lane of vpternlog on SSE: with `clear` and `set` the low and high nibbles of
    /// `table` (the function of B and C where A is clear or set), the result is
    /// `clear ^ (A & (clear ^ set))`, and `clear ^ set` is itself a function of B and C, so
    /// each is one `two_input_logic`. Returns the host register holding it, xmm0 or xmm4.
    fn ternary_logic_lane(&mut self, table: u8, a: u8, b: u8, c: u8) -> u8 {
        const NIBBLE_BITS: u8 = 4;
        const NIBBLE: u8 = (1 << NIBBLE_BITS) - 1;
        /// The two-input tables `two_input_logic` complements with `ONES`: NOR, NOT B, NOT C,
        /// NAND, XNOR, C OR NOT B and B OR NOT C.
        const TABLES_WITH_COMPLEMENT: u16 =
            1 << 0x1 | 1 << 0x3 | 1 << 0x5 | 1 << 0x7 | 1 << 0x9 | 1 << 0xb | 1 << 0xd;
        const ONES: u8 = HOST_XMM_OLD;
        const RESULT: u8 = HOST_XMM_DST;
        const DIFFERENCE: u8 = 4;
        let clear = table & NIBBLE;
        let difference = clear ^ (table >> NIBBLE_BITS);
        let complements = |nibble: u8| TABLES_WITH_COMPLEMENT >> nibble & 1 != 0;
        if complements(clear) || complements(difference) {
            self.a.xmm_op(OPCODE_PCMPEQD, ONES, ONES);
        }
        self.two_input_logic(clear, RESULT, b, c, ONES);
        match difference {
            // A does not matter
            0 => {}
            // A flips every bit
            NIBBLE => self.a.xmm_op(OPCODE_PXOR, RESULT, a),
            _ => {
                self.two_input_logic(difference, DIFFERENCE, b, c, ONES);
                self.a.xmm_op(OPCODE_PAND, DIFFERENCE, a);
                self.a.xmm_op(OPCODE_PXOR, RESULT, DIFFERENCE);
            }
        }
        RESULT
    }

    /// vpternlogd/q (`TernaryLogicForm`): the immediate is a truth table indexed by
    /// `(A << 2) | (B << 1) | C`, A the destination's old bit, B vvvv's, C ModRM.rm's (or
    /// memory, or the broadcast element). The host's own vpternlogd on AVX-512, else
    /// `ternary_logic_lane`; a lane reads only the same lane of its operands, so each is
    /// committed as it is done.
    fn ternary_logic(
        &mut self,
        insn: &Insn,
        form: TernaryLogicForm,
        next: u64,
        insn_index: u32,
        rip: u64,
    ) {
        let (slow, resume) = self.evex_entry(VectorGate::Avx512, insn_index, rip);
        let lanes = form.bytes / XMM_SIZE as u32;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let mut operand = mem(ADDR, 0);
        if memory && form.broadcast {
            operand = self.broadcast_memory(insn, form.element_log2, form.bytes, next, slow);
        } else if memory {
            operand = self.evex_memory(insn, form.bytes, false, false, next, slow);
            self.settle_operand(operand, form.bytes, false);
        }
        if insn.evex_mask != 0 {
            self.begin_masked_write(insn, form.element_log2);
        }
        for lane in 0..lanes {
            let c = if memory {
                self.a
                    .xmm_ld(HOST_XMM_SRC, operand.plus((lane * XMM_SIZE as u32) as i32));
                HOST_XMM_SRC
            } else {
                self.lane_source(vector_lane_offset(insn.rm, lane) as i32)
            };
            let b = self.lane_source(vector_lane_offset(insn.vex_v, lane) as i32);
            let destination = vector_lane_offset(insn.reg, lane) as i32;
            let result = if self.addrs.vector_features.avx512 {
                let a = self.lane_source(destination);
                let out = self.lane_result(insn, insn.reg, lane);
                if out != a {
                    self.lane_copy(out, a);
                }
                self.a.ternary_logic(out, b, c, form.table);
                self.commit_lane_result(insn, form.element_log2, insn.reg, lane);
                continue;
            } else {
                let a = self.lane_source(destination);
                self.ternary_logic_lane(form.table, a, b, c)
            };
            self.commit_vector_lane_from(result, insn, form.element_log2, insn.reg, lane);
        }
        self.zero_vector_lanes(insn.reg, lanes);
        self.a.bind(resume);
        self.live = false;
    }

    /// Whether the host has the instruction `form` lowers to (`crypto`).
    fn crypto_supported(&self, form: CryptoForm) -> bool {
        let features = self.addrs.vector_features;
        match form.op {
            CryptoOp::CarrylessMultiply(_) => features.pclmulqdq,
            _ => features.aes,
        }
    }

    /// An AES-NI or PCLMULQDQ instruction (`CryptoForm`) on the host's own, lane by lane. VAES
    /// and VPCLMULQDQ would save nothing: a ymm has to be put together from two slots first. The
    /// memory operand, read whole, must be inside one page (and aligned for the legacy forms),
    /// else the interpreter runs the instruction.
    fn crypto(&mut self, insn: &Insn, form: CryptoForm, next: u64, insn_index: u32, rip: u64) {
        let (slow, resume) = self.evex_entry(form.gate, insn_index, rip);
        let legacy = form.gate == VectorGate::Sse;
        let memory = insn.md != MODRM_MOD_REGISTER;
        let mut operand = mem(ADDR, 0);
        if memory {
            let bytes = form.lanes * XMM_SIZE as u32;
            operand = self.evex_memory(insn, bytes, legacy, false, next, slow);
            self.settle_operand(operand, bytes, false);
        }
        let first = if legacy { insn.reg } else { insn.vex_v };
        for lane in 0..form.lanes {
            let second = if memory {
                self.packed_source(Source::Memory(operand.plus(lane as i32 * XMM_SIZE)))
            } else {
                Source::Register(self.lane_source(vector_lane_offset(insn.rm, lane) as i32))
            };
            let first = (!form.op.unary())
                .then(|| self.lane_source(vector_lane_offset(first, lane) as i32));
            // No write mask (`crypto_form`).
            let out = self.lane_destination(vector_lane_offset(insn.reg, lane) as i32);
            let (op, imm) = match form.op {
                CryptoOp::Round(opcode) => (VexOp::map38(opcode), None),
                CryptoOp::InverseMixColumns => (VexOp::map38(OPCODE38_AESIMC), None),
                CryptoOp::KeyGenerationAssist(constant) => {
                    (VexOp::map3a(OPCODE3A_AESKEYGENASSIST), Some(constant))
                }
                CryptoOp::CarrylessMultiply(selector) => {
                    (VexOp::map3a(OPCODE3A_PCLMULQDQ), Some(selector))
                }
            };
            match first {
                Some(first) => self.vector_operation(op, imm, out, first, second),
                None => self.unary_operation(op, imm, out, second),
            }
        }
        if !legacy {
            self.zero_vector_lanes(insn.reg, form.lanes);
        }
        self.a.bind(resume);
        // The TLB probe clobbered the host flags.
        self.live = false;
    }

    /// `rips[k]` is the guest rip of instruction `k`; `end_rip` is the rip after the last one.
    pub fn compile(&mut self, rips: &[u64], end_rip: u64) {
        let count = self.insns.len();
        self.entry_rip = rips[0];
        self.plan.set(self.insns, rips);
        self.rips.extend_from_slice(rips);
        self.joins.resize(2 * count, None);
        self.a.expect_instructions(count);
        self.compile_body(rips, end_rip);
        self.vector_loop(rips, end_rip);
        self.emit_slows();
    }

    /// Generates every instruction once, up to and with the block's last exit.
    fn compile_body(&mut self, rips: &[u64], end_rip: u64) {
        let count = self.insns.len();
        let mut index_after_run = 0;
        for index in 0..count {
            if index < index_after_run {
                continue;
            }
            let rip = rips[index];
            let next = blocks::next_rip(self.insns, rips, index);
            if self.plan.joins[index] {
                self.enter_join(index);
            }
            self.a.count_from(Some(index), "");
            if let Some(run) = stack_run::stack_run(self.insns, &self.plan, index)
                && run.accesses > 1
                && self.accepts_stack_run(index, &run)
            {
                index_after_run = index + run.instructions;
                let mut run_rips = rips[index..index_after_run].to_vec();
                run_rips.push(blocks::next_rip(self.insns, rips, index_after_run - 1));
                self.stack_run(index, run, run_rips);
                continue;
            }
            let terminal = ends_block(&self.insns[index]);
            let conditional = is_conditional_branch(&self.insns[index]);
            self.ends_vector_loop = conditional
                && index + 1 == count
                && self.is_vector_loop_branch(next.wrapping_add(self.insns[index].imm as u64));
            let runs_on = conditional && (index + 1 < count || self.ends_vector_loop);
            if !keeps_pending_flags(&self.insns[index]) {
                self.flush_flags();
            }
            if terminal && !runs_on {
                self.flush_vectors();
                if self.plan.targets[index].is_none() {
                    // Nothing after it to keep the slots for.
                    self.vector_cache = VectorCache::default();
                }
            }
            let first_slow = self.slows.len();
            self.full_calls_before_instruction = self.full_calls;
            self.lowering = index;
            self.slows_before_instruction = Some(self.slows.len());
            let inline = self.try_inline(index, rip, next);
            self.slows_before_instruction = None;
            if !keeps_pending_flags(&self.insns[index]) {
                self.stored_flags = None;
            }
            if !inline {
                self.helper(index, rip, terminal);
            }
            self.sync_translations(&self.insns[index]);
            self.after_instruction(first_slow);
            if inline {
                if is_inline_terminator(&self.insns[index]) && !runs_on {
                    if index + 1 == count {
                        return;
                    }
                    // The rest of the region is reached by its internal branches.
                    continue;
                }
                if terminal && !is_inline_terminator(&self.insns[index]) {
                    // An inline instruction the run loop must see the effect of (sti): back to
                    // it, not on to the next block.
                    self.flush_flags();
                    self.set_rip(next);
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
        // Only the slow path of a store has code to check.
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
        let bits = 8 * size;
        let (factor, other, overflow) = (ACC, OPERAND, SCRATCH_C);
        match multiply.factor {
            Src::Reg(reg, high) => self.read_reg_extended(factor, reg, high, size, signed),
            _ => {
                let address = self.operand_address(insn, next);
                self.mem_load(address, factor, size, signed, index, rip);
            }
        }
        match multiply.other {
            Src::Reg(reg, high) => self.read_reg_extended(other, reg, high, size, signed),
            Src::Imm(value) => self.a.mov_imm(other, value),
            Src::Mem => unreachable!("only the first factor is in memory"),
        }
        self.a.imul_rr(factor, other, false);
        // These flags replace a deferred record whole.
        self.pending_flags = None;
        self.stored_flags = None;
        match (multiply.product, size) {
            (Product::Low(reg), _) => self.write_reg(reg, false, size, factor),
            // AX is written as one word: AL and AH of the product are where they belong.
            (Product::Accumulator, 1) => self.write_reg(GUEST_RAX, false, 2, factor),
            (Product::Accumulator, _) => {
                self.write_reg(GUEST_RAX, false, 2, factor);
                self.a.mov_rr(other, factor, false);
                self.a.shift_ri(SHR, other, bits, false);
                self.write_reg(GUEST_RDX, false, 2, other);
            }
        }
        self.live = false;
        if flags_dead_after(self.insns, index as usize) {
            return;
        }
        // CF = OF = the product is not its own low half extended.
        self.a.ext_rr(other, factor, size, signed);
        self.a.alu_rr(CMP, other, factor, false);
        self.a.setcc(NE, overflow);
        self.a.ext_rr(overflow, overflow, 1, false);
        self.a.mov_imm(OPERAND, IMUL_OVERFLOW_FLAGS as u64);
        self.a.imul_rr(OPERAND, overflow, false);
        self.store_lazy(LazyFlagsOp::SzpCfOf, size);
    }
}

#[cfg(test)]
mod tests {
    //! `Gen::rip_to` run as real code: the page base is in the frame slot the trampoline fills.

    use super::*;
    use crate::sys::ExecMem;

    const DUMMY_ADDRESSES: Addrs = Addrs {
        exec: 0,
        sti: 0,
        displaced_probe: [0; 2],
        ld: 0,
        st: 0,
        ld_stack: 0,
        st_stack: 0,
        cond: 0,
        whole_vector: 0,
        materialize_flags: 0,
        rdtsc: 0,
        pause: 0,
        rotate_flags: 0,
        vector_features: HostVectorFeatures::SSE2_ONLY,
        exit_ok: 0,
        exit_fail: 0,
        chain: 0,
        pinned_call: 0,
        pure_call: 0,
        flags: 0,
        arm_float: 0,
        direct: false,
        opmask_expansion: None,
    };

    /// `extern "C" fn(page_base) -> rip_to(offset)`, with the frame slot set up as the
    /// trampoline does.
    fn rip_to_function(offset: u64, live_flags: bool) -> (ExecMem, usize) {
        let memory = ExecMem::new(16384).unwrap();
        let insns: [Insn; 0] = [];
        let mut generator = Gen::new(memory.base(), &DUMMY_ADDRESSES, &insns);
        // Called straight from Rust, with a frame of its own instead of the trampoline's.
        generator.a.reserve(0);
        generator.a.alu_ri(SUB, RSP, FRAME, true);
        generator.a.st(mem(RSP, PAGE_BASE_SLOT), ARGS[0], 8);
        if live_flags {
            // 0 - 0 sets ZF, and the result must survive.
            generator.a.alu_rr(XOR, RAX, RAX, true);
        }
        let before = generator.a.code.len();
        generator.rip_to(RDX, offset);
        let bytes = generator.a.code.len() - before;
        if live_flags {
            generator.a.mov_imm(RAX, 0);
            generator.a.mov_imm(RCX, 1);
            // cmove rax, rcx
            generator
                .a
                .code
                .extend_from_slice(&[0x48, 0x0f, 0x44, 0xc1]);
            generator.a.alu_rr(ADD, RAX, RDX, true);
        } else {
            generator.a.mov_rr(RAX, RDX, true);
        }
        generator.a.alu_ri(ADD, RSP, FRAME, true);
        generator.a.ret();
        generator.a.finish();
        memory.write_bytes(0, &generator.a.code);
        (memory, bytes)
    }

    fn rip_to_result(page_base: u64, offset: u64) -> (u64, usize) {
        let _guard = crate::jit::serialize_jit_tests();
        let (memory, bytes) = rip_to_function(offset, false);
        let function: extern "C" fn(u64) -> u64 =
            unsafe { core::mem::transmute(memory.base() as usize) };
        (function(page_base), bytes)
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
            0x12_3456,
            0x4000_0000,
            0x7fff_ffff,
            0x8000_0000,
            0x8000_0fff,
            i64::MAX,
            -1,
            -4096,
            -0x12_3456,
            -0x4000_0000,
            -0x8000_0000,
            -0x8000_0001,
            -0x8000_1000,
            i64::MIN,
            i64::MIN + 1,
            0x1_0000_0000,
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
    fn rip_to_leaves_the_host_flags_alone_for_every_offset_size() {
        let _guard = crate::jit::serialize_jit_tests();
        for offset in [0u64, 8, 0x7fff_ffff, 0x8000_0000, u64::MAX, 1 << 40] {
            let (memory, _) = rip_to_function(offset, true);
            let function: extern "C" fn(u64) -> u64 =
                unsafe { core::mem::transmute(memory.base() as usize) };
            // rax = 1 (ZF was still set) + the address.
            assert_eq!(
                function(0x1000),
                1 + 0x1000u64.wrapping_add(offset),
                "offset {offset:#x}"
            );
        }
    }

    #[test]
    fn a_zero_offset_is_one_load_and_a_small_one_adds_a_single_lea() {
        let zero = rip_to_result(0, 0).1;
        let small = rip_to_result(0, 8).1;
        assert!(small > zero);
        assert!(
            rip_to_result(0, 1 << 40).1 > small,
            "an offset beyond i32 needs a scratch constant"
        );
    }

    #[test]
    fn the_page_base_slot_lies_above_the_helper_result_slot_and_inside_the_frame() {
        const {
            assert!(PAGE_BASE_SLOT >= OUT + 8);
            assert!(JUMP_CACHE_SLOT >= PAGE_BASE_SLOT + 8);
            assert!(VALID_SLOT >= JUMP_CACHE_SLOT + 8);
            assert!(CARRY_IN_SLOT >= VALID_SLOT + 8);
            assert!(CARRY_IN_SLOT + 8 <= FRAME);
            // The eight pushes leave rsp 8 mod 16, so calls from blocks see it 16-byte aligned.
            assert!((FRAME + 8 * 8) % 16 == 8);
        }
    }

    #[test]
    fn link_slots_are_padded_so_the_displacement_is_four_byte_aligned() {
        for padding in 0..8u64 {
            let memory = ExecMem::new(16384).unwrap();
            let insns: [Insn; 0] = [];
            let mut generator =
                Gen::new(memory.base() + padding, &DUMMY_ADDRESSES_WITH_CHAIN, &insns);
            generator.entry_rip = 0;
            for _ in 0..padding {
                generator.a.code.push(0x90);
            }
            generator.link_slot(0x10, None, LinkEntry::Body);
            generator.link_slot(0x10, None, LinkEntry::Checked);
            for (link, opcode) in generator.links.iter().zip([&LINK_JMP[..], &LINK_JS[..]]) {
                let displacement = link.code_offset as usize + LINK_WORD_OFFSET;
                assert_eq!(
                    (memory.base() + padding + displacement as u64) % 4,
                    0,
                    "padding {padding}"
                );
                let code = &generator.a.code;
                assert_eq!(&code[displacement - opcode.len()..displacement], opcode);
                assert_eq!(code[displacement..displacement + 4], [0; 4]);
            }
        }
    }

    const DUMMY_ADDRESSES_WITH_CHAIN: Addrs = Addrs {
        chain: 1,
        ..DUMMY_ADDRESSES
    };

    /// SSE4.2, the oldest host that compiles every lane form, plus whatever `extra` turns on.
    fn host_with(extra: impl FnOnce(&mut HostVectorFeatures)) -> Addrs {
        let mut features = HostVectorFeatures {
            ssse3: true,
            sse41: true,
            sse42: true,
            ..HostVectorFeatures::SSE2_ONLY
        };
        extra(&mut features);
        Addrs {
            vector_features: features,
            ..DUMMY_ADDRESSES
        }
    }

    /// Generated code for the one instruction `bytes` on `addrs`'s host (compiled, not run).
    /// The host code of `bytes`, the first instruction of a block that goes on with `after`.
    fn lowered(bytes: &[u8], after: &[u8]) -> Vec<u8> {
        let insns = [bytes, after].map(|code| crate::cpu::decode::decode(code).unwrap());
        let mut generator = Gen::new(0, &DUMMY_ADDRESSES, &insns);
        generator.joins = vec![None; insns.len()];
        generator.plan = RegionPlan::of(&insns, &[0, bytes.len() as u64]);
        assert!(generator.try_inline(0, 0, bytes.len() as u64));
        generator.a.code
    }

    /// A register-only instruction whose flags nobody reads is itself on the host registers.
    #[test]
    fn instructions_on_pinned_registers_compile_to_themselves() {
        /// `xor eax, ecx`, which replaces the flags of the instruction before it.
        const REPLACES_FLAGS: [u8; 2] = [0x31, 0xc8];
        let (rax, rcx) = (pinned_host(0).unwrap(), pinned_host(1).unwrap());
        type Emit = fn(&mut Asm, u8, u8);
        #[rustfmt::skip]
        let forms: [(&str, &[u8], Emit); 21] = [
            ("mov rax, rcx", &[0x48, 0x89, 0xc8], |a, d, s| a.mov_rr(d, s, true)),
            ("mov eax, ecx", &[0x89, 0xc8], |a, d, s| a.mov_rr(d, s, false)),
            ("mov eax, 5", &[0xb8, 5, 0, 0, 0], |a, d, _| a.mov_imm(d, 5)),
            ("movzx eax, cl", &[0x0f, 0xb6, 0xc1], |a, d, s| a.ext_rr(d, s, 1, false)),
            ("movsx eax, cx", &[0x0f, 0xbf, 0xc1], |a, d, s| a.sign_extend_rr32(d, s, 2)),
            ("movsxd rax, ecx", &[0x48, 0x63, 0xc1], |a, d, s| a.ext_rr(d, s, 4, true)),
            ("cdqe", &[0x48, 0x98], |a, d, _| a.ext_rr(d, d, 4, true)),
            ("lea rax, [rcx + 8]", &[0x48, 0x8d, 0x41, 8], |a, d, s| a.lea(d, mem(s, 8))),
            ("lea eax, [rax + rcx * 4]", &[0x8d, 0x04, 0x88],
             |a, d, s| a.lea32(d, mem_idx(d, s, 2, 0))),
            ("add rax, rcx", &[0x48, 0x01, 0xc8], |a, d, s| a.alu_rr_sized(ADD, d, s, 8)),
            ("sub al, cl", &[0x28, 0xc8], |a, d, s| a.alu_rr_sized(SUB, d, s, 1)),
            ("and eax, 0x1000", &[0x25, 0, 0x10, 0, 0], |a, d, _| a.alu_ri_sized(AND, d, 0x1000, 4)),
            ("cmp ax, cx", &[0x66, 0x39, 0xc8], |a, d, s| a.alu_rr_sized(CMP, d, s, 2)),
            ("test eax, eax", &[0x85, 0xc0], |a, d, _| a.test_rr_sized(d, d, 4)),
            ("inc rax", &[0x48, 0xff, 0xc0], |a, d, _| a.inc_r(d, 8)),
            ("neg eax", &[0xf7, 0xd8], |a, d, _| a.neg_r(d, 4)),
            ("not rax", &[0x48, 0xf7, 0xd0], |a, d, _| a.not_r(d, 8)),
            ("shl eax, 5", &[0xc1, 0xe0, 5], |a, d, _| a.shift_ri_sized(SHL, d, 5, 4)),
            ("ror rax, 14", &[0x48, 0xc1, 0xc8, 14], |a, d, _| a.shift_ri_sized(ROR, d, 14, 8)),
            ("imul rax, rcx", &[0x48, 0x0f, 0xaf, 0xc1], |a, d, s| a.imul_rr(d, s, true)),
            ("bswap eax", &[0x0f, 0xc8], |a, d, _| a.bswap_r(d, false)),
        ];
        for (name, bytes, emit) in forms {
            let mut expected = Asm::new(0);
            emit(&mut expected, rax, rcx);
            assert_eq!(lowered(bytes, &REPLACES_FLAGS), expected.code, "{name}");
        }
    }

    /// So are the BMI instructions and bit counts where the host has them.
    #[test]
    fn bmi_on_pinned_registers_compiles_to_itself() {
        let addrs = host_with(|features| {
            features.bmi = true;
            features.lzcnt = true;
        });
        const REPLACES_FLAGS: [u8; 2] = [0x31, 0xc8]; // xor eax, ecx
        let (rax, rcx, rdx) = (
            pinned_host(0).unwrap(),
            pinned_host(1).unwrap(),
            pinned_host(2).unwrap(),
        );
        let bmi = |op: VexOp, d: u8, v: u8, s: u8| {
            let mut asm = Asm::new(0);
            asm.bmi_rr(VexOp { w: true, ..op }, d, v, s);
            asm.code
        };
        #[rustfmt::skip]
        let forms: [(&str, &[u8], Vec<u8>); 8] = [
            ("andn rax, rcx, rdx", &[0xc4, 0xe2, 0xf0, 0xf2, 0xc2], bmi(BMI_ANDN, rax, rcx, rdx)),
            ("bzhi rax, rdx, rcx", &[0xc4, 0xe2, 0xf0, 0xf5, 0xc2], bmi(BMI_BZHI, rax, rcx, rdx)),
            ("bextr rax, rdx, rcx", &[0xc4, 0xe2, 0xf0, 0xf7, 0xc2], bmi(BMI_BEXTR, rax, rcx, rdx)),
            ("shlx rax, rdx, rcx", &[0xc4, 0xe2, 0xf1, 0xf7, 0xc2], bmi(BMI_SHLX, rax, rcx, rdx)),
            ("sarx rax, rdx, rcx", &[0xc4, 0xe2, 0xf2, 0xf7, 0xc2], bmi(BMI_SARX, rax, rcx, rdx)),
            ("blsr rax, rcx", &[0xc4, 0xe2, 0xf8, 0xf3, 0xc9], bmi(BMI_GROUP17, 1, rax, rcx)),
            ("tzcnt rax, rcx", &[0xf3, 0x48, 0x0f, 0xbc, 0xc1], {
                let mut asm = Asm::new(0);
                asm.tzcnt_rr(rax, rcx, true);
                asm.code
            }),
            ("lzcnt rax, rcx", &[0xf3, 0x48, 0x0f, 0xbd, 0xc1], {
                let mut asm = Asm::new(0);
                asm.lzcnt_rr(rax, rcx, true);
                asm.code
            }),
        ];
        for (name, bytes, expected) in forms {
            let code = compiled_before(&addrs, bytes, &REPLACES_FLAGS);
            assert!(contains(&code, &expected), "{name}: {code:02x?}");
            // Neither its own flags are kept nor those before it worked out.
            let mut record = Asm::new(0);
            record.setcc_m(B, mem(RSP, FLAG_CARRY_SLOT));
            assert!(!contains(&code, &record.code), "{name}: {code:02x?}");
        }
    }

    fn compiled_before(addrs: &Addrs, bytes: &[u8], next: &[u8]) -> Vec<u8> {
        let insns = [bytes, next].map(|bytes| crate::cpu::decode::decode(bytes).unwrap());
        let mut generator = Gen::new(0, addrs, &insns);
        let first = insns[0].len as u64;
        generator.compile(&[0, first], first + insns[1].len as u64);
        generator.a.finish();
        generator.a.code
    }

    fn compiled(addrs: &Addrs, bytes: &[u8]) -> Vec<u8> {
        let insn = crate::cpu::decode::decode(bytes).unwrap();
        let insns = [insn];
        let mut generator = Gen::new(0, addrs, &insns);
        generator.compile(&[0], insn.len as u64);
        generator.a.finish();
        generator.a.code
    }

    fn contains(code: &[u8], bytes: &[u8]) -> bool {
        code.windows(bytes.len()).any(|window| window == bytes)
    }

    const VPADDD_YMM: [u8; 4] = [0xc5, 0xf5, 0xfe, 0xc2]; // vpaddd ymm0, ymm1, ymm2
    const VPADDD_YMM_MASKED: [u8; 6] = [0x62, 0xf1, 0x75, 0x29, 0xfe, 0xc2]; // ... {k1}
    const VADDPS_YMM: [u8; 4] = [0xc5, 0xf4, 0x58, 0xc2]; // vaddps ymm0, ymm1, ymm2
    const VPUNPCKLBW_YMM: [u8; 4] = [0xc5, 0xf5, 0x60, 0xc2]; // vpunpcklbw ymm0, ymm1, ymm2
    const VPADDD_XMM: [u8; 4] = [0xc5, 0xf1, 0xfe, 0xc2]; // vpaddd xmm0, xmm1, xmm2
    /// What the first lanes of the above become with the operands in the first two slots: vpaddd
    /// xmm8, xmm6, xmm7, under a mask vpaddd xmm0, xmm6, xmm7, and vpunpcklbw xmm8, xmm6, xmm7.
    const HOST_VPADDD_LANE: [u8; 4] = [0xc5, 0x49, 0xfe, 0xc7];
    const HOST_VPADDD_MASKED_LANE: [u8; 4] = [0xc5, 0xc9, 0xfe, 0xc7];
    const HOST_VPUNPCKLBW_LANE: [u8; 4] = [0xc5, 0x49, 0x60, 0xc7];
    const HOST_VADDPS_YMM: [u8; 4] = [0xc5, 0xfc, 0x58, 0xd1]; // vaddps ymm2, ymm0, ymm1
    const HOST_VZEROUPPER: [u8; 3] = [0xc5, 0xf8, 0x77];
    /// The VEX.256 escape of vinserti128 with ymm0 as the destination (c4 /r 3a map, 66, L=1).
    const HOST_VINSERTI128_PREFIX: [u8; 2] = [0xe3, 0x7d];
    const HOST_KMOVQ_K1_RSI: [u8; 5] = [0xc4, 0xe1, 0xfb, 0x92, 0xce];

    /// The lowerings are picked from the features the host reports, so this host, which may have
    /// no AVX at all (Rosetta), still checks which code each feature level gets: the encodings
    /// themselves are checked against the assembler in `x64.rs`, and running them is left to CI
    /// on hosts that have them (`HostVectorFeatures::capped_for_tests`).
    #[test]
    fn an_avx2_host_runs_each_lane_as_the_guests_own_instruction() {
        let avx2 = host_with(|features| features.avx2 = true);
        for (guest, host) in [
            (&VPADDD_YMM[..], HOST_VPADDD_LANE),
            (&VPADDD_XMM, HOST_VPADDD_LANE),
            (&VPADDD_YMM_MASKED, HOST_VPADDD_MASKED_LANE),
            (&VPUNPCKLBW_YMM, HOST_VPUNPCKLBW_LANE),
        ] {
            let code = compiled(&avx2, guest);
            assert!(contains(&code, &host), "{guest:02x?}");
            assert!(!contains(&code, &HOST_VZEROUPPER), "{guest:02x?}");
        }
        // The checks on a guarded float instruction's operands are long enough to pair lanes.
        let code = compiled(&avx2, &VADDPS_YMM);
        assert!(contains(&code, &HOST_VADDPS_YMM));
        assert!(contains(&code, &HOST_VZEROUPPER));
    }

    /// Which code each feature level gets for the forms `variable_shift`, `ternary_logic` and
    /// `broadcast_memory` lower two ways; the SSE ones run on every host, the others on CI's.
    #[test]
    fn variable_shifts_ternary_logic_and_broadcasts_use_the_host_instructions_it_has() {
        const VPSLLVD_YMM: [u8; 6] = [0xc4, 0xe2, 0x6d, 0x47, 0xcb, 0xf4]; // ymm1, ymm2, ymm3
        const VPTERNLOGD_ZMM: [u8; 8] = [0x62, 0xf3, 0x6d, 0x48, 0x25, 0xcb, 0x96, 0xf4];
        // vpaddd zmm1, zmm2, dword ptr [rbx]{1to16}
        const VPADDD_BROADCAST: [u8; 7] = [0x62, 0xf1, 0x6d, 0x58, 0xfe, 0x0b, 0xf4];
        const HOST_SHL_R9_CL: [u8; 3] = [0x49, 0xd3, 0xe1];
        const HOST_PSHUFD_XMM1_SPLAT: [u8; 5] = [0x66, 0x0f, 0x70, 0xc9, 0x00];
        // vpbroadcastd ymm1, [rdx]
        const HOST_VPBROADCASTD: [u8; 5] = [0xc4, 0xe2, 0x7d, 0x58, 0x0a];
        // a VEX.128 0f38 instruction with opcode 47 (vpsllvd), or EVEX.128 0f3a 25 (vpternlogd)
        let host_vpsllvd = |code: &[u8]| {
            code.windows(4)
                .any(|window| window[0] == 0xc4 && window[1] & 0x1f == 2 && window[3] == 0x47)
        };
        let host_vpternlogd = |code: &[u8]| {
            code.windows(5)
                .any(|window| window[0] == 0x62 && window[3] == 0x08 && window[4] == 0x25)
        };
        let sse = host_with(|_| {});
        let avx2 = host_with(|features| features.avx2 = true);
        let avx512 = host_with(|features| {
            features.avx2 = true;
            features.avx512 = true;
        });
        let shift = compiled(&sse, &VPSLLVD_YMM);
        assert!(contains(&shift, &HOST_SHL_R9_CL) && !host_vpsllvd(&shift));
        let shift = compiled(&avx2, &VPSLLVD_YMM);
        assert!(host_vpsllvd(&shift) && !contains(&shift, &HOST_SHL_R9_CL));
        assert!(!host_vpternlogd(&compiled(&avx2, &VPTERNLOGD_ZMM)));
        assert!(host_vpternlogd(&compiled(&avx512, &VPTERNLOGD_ZMM)));
        let broadcast = compiled(&sse, &VPADDD_BROADCAST);
        assert!(contains(&broadcast, &HOST_PSHUFD_XMM1_SPLAT));
        assert!(!contains(&broadcast, &HOST_VPBROADCASTD));
        let broadcast = compiled(&avx2, &VPADDD_BROADCAST);
        assert!(contains(&broadcast, &HOST_VPBROADCASTD));
        assert!(!contains(&broadcast, &HOST_PSHUFD_XMM1_SPLAT));
    }

    #[test]
    fn a_host_without_avx2_keeps_every_lane_on_sse() {
        let sse = host_with(|_| {});
        for guest in [
            &VPADDD_YMM[..],
            &VPADDD_YMM_MASKED,
            &VADDPS_YMM,
            &VPUNPCKLBW_YMM,
        ] {
            let code = compiled(&sse, guest);
            assert!(!contains(&code, &HOST_VZEROUPPER), "{guest:02x?}");
            assert!(!contains(&code, &HOST_VINSERTI128_PREFIX), "{guest:02x?}");
            assert!(!contains(&code, &HOST_KMOVQ_K1_RSI), "{guest:02x?}");
        }
    }

    #[test]
    fn an_avx512_host_commits_a_write_mask_from_an_opmask_register() {
        let avx512 = host_with(|features| {
            features.avx2 = true;
            features.avx512 = true;
        });
        let code = compiled(&avx512, &VPADDD_YMM_MASKED);
        assert!(contains(&code, &HOST_VPADDD_MASKED_LANE));
        assert!(contains(&code, &HOST_KMOVQ_K1_RSI));
        // No pass through `OPMASK_EXPANSION`: no punpcklqdq to put its halves together.
        assert!(!contains(&code, &[0x66, 0x0f, 0x6c]));
    }

    #[test]
    fn a_host_with_aes_ni_and_pclmulqdq_runs_them_inline_and_one_without_does_not() {
        // aesenc xmm0, xmm1 and pclmulqdq xmm0, xmm1, 0x11
        let cases: [(&[u8], &[u8]); 2] = [
            (&[0x66, 0x0f, 0x38, 0xdc, 0xc1], &[0x66, 0x0f, 0x38, 0xdc]),
            (
                &[0x66, 0x0f, 0x3a, 0x44, 0xc1, 0x11],
                &[0x66, 0x0f, 0x3a, 0x44],
            ),
        ];
        let with = host_with(|features| {
            features.aes = true;
            features.pclmulqdq = true;
        });
        let without = host_with(|_| {});
        for (guest, host) in cases {
            assert!(contains(&compiled(&with, guest), host), "{guest:02x?}");
            assert!(!contains(&compiled(&without, guest), host), "{guest:02x?}");
        }
        // vaesenc ymm0, ymm1, ymm2, lane by lane: vaesenc xmm8, xmm7, xmm6 first.
        let vaesenc_ymm = [0xc4, 0xe2, 0x75, 0xdc, 0xc2];
        let with_avx = host_with(|features| {
            features.aes = true;
            features.avx2 = true;
        });
        let code = compiled(&with_avx, &vaesenc_ymm);
        assert!(contains(&code, &[0xc4, 0x62, 0x41, 0xdc, 0xc6]));
        let code = compiled(&with, &vaesenc_ymm);
        assert!(contains(&code, &[0x66, 0x44, 0x0f, 0x38, 0xdc]));
    }

    #[test]
    fn a_host_with_sha_ni_runs_the_sha_extensions_inline_and_one_without_calls_the_helper() {
        // sha256rnds2 xmm1, xmm2 (its implicit xmm0 loaded into host xmm0, the operands in
        // their slots) and sha1rnds4 xmm1, xmm2, 3
        let cases: [(&[u8], &[u8]); 2] = [
            (&[0x0f, 0x38, 0xcb, 0xca], &[0x0f, 0x38, 0xcb]),
            (&[0x0f, 0x3a, 0xcc, 0xca, 0x03], &[0x0f, 0x3a, 0xcc]),
        ];
        let with = host_with(|features| features.sha = true);
        let without = host_with(|_| {});
        for (guest, host) in cases {
            assert!(contains(&compiled(&with, guest), host), "{guest:02x?}");
            assert!(!contains(&compiled(&without, guest), host), "{guest:02x?}");
        }
        // pshufb xmm1, xmm2 needs only SSSE3.
        let pshufb = [0x66, 0x0f, 0x38, 0x00, 0xca];
        assert!(contains(&compiled(&without, &pshufb), &pshufb[..4]));
        assert!(!contains(
            &compiled(
                &Addrs {
                    vector_features: HostVectorFeatures::SSE2_ONLY,
                    ..DUMMY_ADDRESSES
                },
                &pshufb
            ),
            &pshufb[..4]
        ));
    }
}
