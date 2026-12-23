//! The shared lowering layer (`docs/plans/48-jit-lowering-layer.md`): what a decoded instruction
//! means to the generators, decided once for the aarch64 (`emit.rs`), x86-64 (`emit_x64.rs`) and
//! WebAssembly (`emit_wasm.rs`) backends. `Lowering::of` recognizes a form and describes it
//! (operation, operand size, operands); a generator turns the description into host code through
//! its `Lower` implementation, or declines it in `Lower::accepts`, which is where every gap
//! between the backends is written down. The lane engine (`vector.rs`) does the same for vector
//! instructions.
//!
//! Adding a lowering: describe the form here (a `Lowering` variant and its recognition in
//! `Lowering::of`, with every prefix rule it needs), add the `Lower` method, and implement it on
//! each backend, with a differential case through `testkit::assert_jit_matches_interpreter`. A
//! backend that cannot lower it yet declines it in `accepts` with the reason, and the parity
//! census (`hack/jit/parity.sh`) shows the form as interpreted there. Each generator's
//! `try_inline` asks `Lowering::of` at the place in its `match` where the family used to be, so a
//! form a generator handles earlier in the `match` (a locked read-modify-write) keeps that.

use super::helpers::plain_address_size;
use crate::cpu::decode::Insn;
use crate::cpu::{SEG_FS, SEG_GS};

/// ModRM `mod` of a register operand.
const MODRM_MOD_REGISTER: u8 = 3;

/// Group-1 ALU operation numbers (the x86 opcode extension: add, or, adc, sbb, and, sub, xor,
/// cmp), plus `ALU_TEST`, which runs as an `and` that keeps no result.
pub(crate) const ALU_ADD: u8 = 0;
pub(crate) const ALU_OR: u8 = 1;
pub(crate) const ALU_ADC: u8 = 2;
pub(crate) const ALU_SBB: u8 = 3;
pub(crate) const ALU_AND: u8 = 4;
pub(crate) const ALU_SUB: u8 = 5;
pub(crate) const ALU_XOR: u8 = 6;
pub(crate) const ALU_CMP: u8 = 7;
/// Not an x86 encoding: test, the and that keeps no result.
pub(crate) const ALU_TEST: u8 = 8;

/// Without a REX prefix, byte-register numbers 4..8 mean ah/ch/dh/bh (bits 15:8 of guest
/// registers 0..4), not the low byte of rsp/rbp/rsi/rdi.
const HIGH_BYTE_REGS: core::ops::Range<u8> = 4..8;
const HIGH_BYTE_REG_BASE: u8 = 4;
const GUEST_RAX: u8 = 0;

/// Where an instruction's result goes: a guest register (with `true` for bits 15:8, ah..bh) or
/// its memory operand.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Dst {
    Reg(u8, bool),
    Mem,
}

/// An instruction's other operand.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Src {
    Reg(u8, bool),
    Mem,
    Imm(u64),
}

/// The prefix rules every lowering of a ModRM instruction starts from.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    /// No LOCK prefix, nor a `67` one on a memory operand (in 64-bit code; in 32-bit code a
    /// `67` is 16-bit addressing, `helpers::plain_address_size`), so a memory operand can use
    /// the inline access path. A `67` prefix on a register form changes nothing (compilers pad
    /// with it).
    pub plain: bool,
}

impl Shape {
    pub(crate) fn of(insn: &Insn) -> Shape {
        let register_form = insn.has_modrm && insn.md == MODRM_MOD_REGISTER;
        let addressing_ok = plain_address_size(insn) || register_form;
        Shape {
            plain: addressing_ok && !insn.lock,
        }
    }
}

/// The register an instruction names with `reg` at operand `size`: without a REX prefix
/// byte-register numbers 4..=7 are ah, ch, dh and bh.
pub(crate) fn named_register(insn: &Insn, reg: u8, size: u8) -> (u8, bool) {
    if size == 1 && !insn.rex_present && HIGH_BYTE_REGS.contains(&reg) {
        (reg - HIGH_BYTE_REG_BASE, true)
    } else {
        (reg, false)
    }
}

/// The ModRM.rm operand as a destination.
pub(crate) fn rm_dst(insn: &Insn, size: u8) -> Dst {
    if insn.md == MODRM_MOD_REGISTER {
        let (reg, high) = named_register(insn, insn.rm, size);
        Dst::Reg(reg, high)
    } else {
        Dst::Mem
    }
}

/// The ModRM.rm operand as a source.
pub(crate) fn rm_src(insn: &Insn, size: u8) -> Src {
    match rm_dst(insn, size) {
        Dst::Reg(reg, high) => Src::Reg(reg, high),
        Dst::Mem => Src::Mem,
    }
}

/// The ModRM.reg operand as a destination.
pub(crate) fn reg_dst(insn: &Insn, size: u8) -> Dst {
    let (reg, high) = named_register(insn, insn.reg, size);
    Dst::Reg(reg, high)
}

/// The ModRM.reg operand as a source.
pub(crate) fn reg_src(insn: &Insn, size: u8) -> Src {
    let (reg, high) = named_register(insn, insn.reg, size);
    Src::Reg(reg, high)
}

/// An immediate as the operand of an operation of `size` bytes: truncated to the width, which
/// only differs from the sign-extended decode for 8-byte operations.
pub(crate) fn imm_for(size: u8, imm: i64) -> u64 {
    match size {
        1 => imm as u8 as u64,
        2 => imm as u16 as u64,
        4 => imm as u32 as u64,
        _ => imm as u64,
    }
}

/// `dst = dst op src` with the flags of `op` (an `ALU_*` number), at `size` bytes; `ALU_CMP`
/// and `ALU_TEST` keep no result. At most one operand is in memory.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Alu {
    pub op: u8,
    pub size: u8,
    pub dst: Dst,
    pub src: Src,
}

/// Where a `NarrowMultiply` puts its product.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Product {
    /// The whole product: AX for bytes, DX:AX for words.
    Accumulator,
    /// The low word, in this register (imul r16, r/m16 and imul r16, r/m16, imm).
    Low(u8),
}

/// mul and imul of 8- and 16-bit operands: `factor * other`, both `signed` or not. Only `factor`
/// can be in memory, so reading it first is the one thing that can fault. CF = OF = the product
/// does not fit the operand size, SF, ZF and PF from its low half (`Cpu::mul_div`), which is a
/// `LazyFlagsOp::SzpCfOf` record.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct NarrowMultiply {
    pub size: u8,
    pub signed: bool,
    pub factor: Src,
    pub other: Src,
    pub product: Product,
}

impl NarrowMultiply {
    fn of(insn: &Insn) -> Option<NarrowMultiply> {
        const GROUP3_MUL: u8 = 4;
        const GROUP3_IMUL: u8 = 5;
        let word = insn.opsize == 2;
        let (size, signed, other, product) = match (insn.op, insn.reg & 7) {
            (0xf6, row @ (GROUP3_MUL | GROUP3_IMUL)) => (
                1,
                row == GROUP3_IMUL,
                Src::Reg(GUEST_RAX, false),
                Product::Accumulator,
            ),
            (0xf7, row @ (GROUP3_MUL | GROUP3_IMUL)) if word => (
                2,
                row == GROUP3_IMUL,
                Src::Reg(GUEST_RAX, false),
                Product::Accumulator,
            ),
            (0x1af, _) if word => (2, true, reg_src(insn, 2), Product::Low(insn.reg)),
            (0x69 | 0x6b, _) if word => (
                2,
                true,
                Src::Imm(insn.imm as i16 as i64 as u64),
                Product::Low(insn.reg),
            ),
            _ => return None,
        };
        Some(NarrowMultiply {
            size,
            signed,
            factor: rm_src(insn, size),
            other,
            product,
        })
    }
}

/// A form the shared layer recognizes, described for the generators.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Lowering {
    /// add/or/adc/sbb/and/sub/xor/cmp in their six encodings (`00`-`3d`) and with an immediate
    /// (`80`, `81`, `83`), and test r/m, r and al/eax, imm (`84`, `85`, `a8`, `a9`), without
    /// LOCK (those are `Gen::memory_rmw`'s on each backend).
    Alu(Alu),
    NarrowMultiply(NarrowMultiply),
}

impl Lowering {
    pub(crate) fn of(insn: &Insn) -> Option<Lowering> {
        if !Shape::of(insn).plain {
            return None;
        }
        let operand_size = insn.opsize;
        let alu = match insn.op {
            // r/m8,r8 (0), r/m,r (1), r8,r/m8 (2), r,r/m (3), al,imm8 (4) and eax,imm32 (5). 6
            // and 7 of each row are push/pop of segment registers and prefixes.
            0x00..=0x3f if insn.op & 7 < 6 => {
                let form = insn.op & 7;
                let size = if form & 1 == 0 { 1 } else { operand_size };
                let (dst, src) = match form {
                    0 | 1 => (rm_dst(insn, size), reg_src(insn, size)),
                    2 | 3 => (reg_dst(insn, size), rm_src(insn, size)),
                    _ => (
                        Dst::Reg(GUEST_RAX, false),
                        Src::Imm(imm_for(size, insn.imm)),
                    ),
                };
                Alu {
                    op: ((insn.op >> 3) & 7) as u8,
                    size,
                    dst,
                    src,
                }
            }
            // group 1: r/m, imm8 (80) or imm32 / sign-extended imm8 (81, 83)
            0x80 | 0x81 | 0x83 => {
                let size = if insn.op == 0x80 { 1 } else { operand_size };
                Alu {
                    op: insn.reg & 7,
                    size,
                    dst: rm_dst(insn, size),
                    src: Src::Imm(imm_for(size, insn.imm)),
                }
            }
            0x84 | 0x85 | 0xa8 | 0xa9 => {
                let size = if insn.op & 1 == 0 { 1 } else { operand_size };
                let (dst, src) = if insn.op >= 0xa8 {
                    (
                        Dst::Reg(GUEST_RAX, false),
                        Src::Imm(imm_for(size, insn.imm)),
                    )
                } else {
                    (rm_dst(insn, size), reg_src(insn, size))
                };
                Alu {
                    op: ALU_TEST,
                    size,
                    dst,
                    src,
                }
            }
            _ => return NarrowMultiply::of(insn).map(Lowering::NarrowMultiply),
        };
        Some(Lowering::Alu(alu))
    }
}

/// What a generator supplies for the forms `Lowering` describes. Each method emits the
/// instruction at block index `index` (guest `rip`, followed by `next`) and returns whether it
/// stored to memory, which the caller follows with its self-modifying-code check.
pub(crate) trait Lower {
    /// Whether this backend lowers `lowering`; a declined form goes to `helper_exec`. Every
    /// backend-specific limit lives here, with its reason, so that the gaps between backends
    /// are in one place each and show in the parity census.
    fn accepts(&self, lowering: &Lowering) -> bool;

    fn alu(&mut self, insn: &Insn, alu: Alu, next: u64, index: u32, rip: u64) -> bool;

    fn narrow_multiply(
        &mut self,
        insn: &Insn,
        multiply: NarrowMultiply,
        next: u64,
        index: u32,
        rip: u64,
    );
}

/// Emits `insn` through `generator` if it is a form `Lowering::of` recognizes: `Some` with
/// whether it stored to memory, or `None` when the backend declines it (it then goes to
/// `helper_exec`, and nothing was emitted).
pub(crate) fn emit<G: Lower>(
    generator: &mut G,
    insn: &Insn,
    next: u64,
    index: u32,
    rip: u64,
) -> Option<bool> {
    let lowering = Lowering::of(insn)?;
    if !generator.accepts(&lowering) {
        return None;
    }
    Some(match lowering {
        Lowering::Alu(alu) => generator.alu(insn, alu, next, index, rip),
        Lowering::NarrowMultiply(multiply) => {
            generator.narrow_multiply(insn, multiply, next, index, rip);
            false
        }
    })
}

/// ES, CS, SS and DS bases are zero in 64-bit mode (the interpreter's `Cpu::linear_address`
/// ignores them too), so only FS and GS add a base.
pub(super) fn has_segment_base(insn: &Insn) -> bool {
    insn.seg == SEG_FS as u8 || insn.seg == SEG_GS as u8
}
