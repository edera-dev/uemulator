//! Which guest accesses of a block can share one soft-TLB probe, decided from the decoded
//! instructions alone. Accesses whose address is the same register expression (`AddressKey`) plus
//! different displacements usually fall in one page, so the first probes for the whole range
//! (`plan`) and the rest reuse its host address.
//!
//! Everything here is a guess about what is worth doing, never about what is right: the generator
//! follows the registers and translations it really emits (`emit::Gen::sync_translations`), so a
//! wrong answer for an instruction costs a probe, not a wrong access. The one exception is
//! `constant_step`, which must be exact.

use super::blocks::{MAX_INSNS, RegionPlan, next_rip};
use super::helpers::{is_conditional_branch, plain_address_size};
use super::lower::{ALU_CMP, named_register};
use crate::cpu::decode::{CodeMode, Insn, NO_REG, VEX_OP_FLAG};
use crate::cpu::{SEG_FS, SEG_GS};

const MODRM_MOD_REGISTER: u8 = 3;
const RAX: u8 = 0;
const RCX_SHIFT_COUNT_FORMS: core::ops::RangeInclusive<u16> = 0xd0..=0xd3;
const RDX: u8 = 2;
const RSP: u8 = 4;
const STACK_SLOT: i64 = 8;
const GENERAL_REGISTER_BYTES: u8 = 8;
/// `Insn::rep` of an F3 and of an F2 prefix.
pub(super) const REPE: u8 = 1;
pub(super) const REPNE: u8 = 2;

/// The most bytes one probe is made for. A range that straddles two pages misses and its accesses
/// probe one by one out of line, which costs more than never having merged them: that happens to
/// one range in 4096 / size. It also keeps nearly every displacement within the 9-bit signed
/// offset of an unscaled load or store (`Gen::translated_transfer` adds the others).
pub(super) const GROUP_BYTES: i64 = 256;

/// The part of a guest address that is not known at translation time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum AddressKey {
    /// `base + (index << scale)`, each absent as `None`.
    Registers {
        base: Option<u8>,
        index: Option<(u8, u8)>,
    },
    /// The block's page (`PAGE_BASE`): a RIP-relative operand.
    Page,
}

impl AddressKey {
    pub(super) fn reads(&self, register: u8) -> bool {
        match *self {
            AddressKey::Registers { base, index } => {
                base == Some(register) || index.is_some_and(|(index, _)| index == register)
            }
            AddressKey::Page => false,
        }
    }

    /// How much the key's value grows when `register` grows by `step`.
    pub(super) fn shift(&self, register: u8, step: i64) -> i64 {
        let AddressKey::Registers { base, index } = *self else {
            return 0;
        };
        let from_base = if base == Some(register) { step } else { 0 };
        let from_index = match index {
            Some((index, scale)) if index == register => step << scale,
            _ => 0,
        };
        from_base.wrapping_add(from_index)
    }
}

/// A 64-bit guest linear address: the value of `key` plus `displacement`, wrapping.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct GuestAddress {
    pub key: AddressKey,
    pub displacement: i64,
}

impl GuestAddress {
    /// The memory operand of `insn`, `next_rip` being the page offset after it. `None` for the
    /// forms that need more than the sum: 32-bit code, a `67` prefix, an FS or GS base.
    pub(super) fn of_operand(insn: &Insn, next_rip: u64) -> Option<GuestAddress> {
        if insn.mode != CodeMode::Long64
            || !plain_address_size(insn)
            || insn.seg == SEG_FS as u8
            || insn.seg == SEG_GS as u8
        {
            return None;
        }
        if insn.rip_rel {
            return Some(GuestAddress {
                key: AddressKey::Page,
                displacement: next_rip.wrapping_add(insn.disp as u64) as i64,
            });
        }
        Some(GuestAddress {
            key: AddressKey::Registers {
                base: (insn.base != NO_REG).then_some(insn.base),
                index: (insn.index != NO_REG).then_some((insn.index, insn.scale)),
            },
            displacement: insn.disp,
        })
    }
}

/// The access an instruction makes to its memory operand.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct OperandAccess {
    pub size: u8,
    loads: bool,
    pub stores: bool,
}

/// What the lowerings that go through `Gen::load_operand` and `Gen::store_operand` access. A form
/// missing here only ends up with a probe of its own.
pub(super) fn operand_access(insn: &Insn) -> Option<OperandAccess> {
    if !insn.has_modrm || insn.md == MODRM_MOD_REGISTER || insn.lock || insn.evex {
        return None;
    }
    if insn.vex || insn.op >> 8 != 0 {
        if let Some(access) = vector_access(insn) {
            return Some(access);
        }
        if insn.vex {
            return None;
        }
    }
    let row = insn.reg & 7;
    let byte_or_operand = if insn.op & 1 == 0 { 1 } else { insn.opsize };
    let access = |size: u8, loads: bool, stores: bool| {
        Some(OperandAccess {
            size,
            loads,
            stores,
        })
    };
    match insn.op {
        0x00..=0x3f if insn.op & 7 < 2 => {
            access(byte_or_operand, true, (insn.op >> 3) as u8 != ALU_CMP)
        }
        0x00..=0x3f if insn.op & 7 < 4 => access(byte_or_operand, true, false),
        0x80 | 0x81 | 0x83 => access(byte_or_operand, true, row != ALU_CMP),
        0x84 | 0x85 | 0x8a | 0x8b => access(byte_or_operand, true, false),
        0x88 | 0x89 | 0xc6 | 0xc7 => access(byte_or_operand, false, true),
        // group 3: not and neg write the operand back
        0xf6 | 0xf7 => access(byte_or_operand, true, matches!(row, 2 | 3)),
        0xfe | 0xff if row < 2 => access(byte_or_operand, true, true),
        0xff if matches!(row, 2 | 4 | 6) => access(8, true, false),
        0xc0 | 0xc1 | 0xd0..=0xd3 => access(byte_or_operand, true, true),
        0x63 => access(4, true, false),
        0x69 | 0x6b | 0x1af | 0x140..=0x14f => access(insn.opsize, true, false),
        0x190..=0x19f => access(1, false, true),
        0x1b6 | 0x1be => access(1, true, false),
        0x1b7 | 0x1bf => access(2, true, false),
        _ => None,
    }
}

/// `operand_access` of the SSE and AVX moves and lane operations.
fn vector_access(insn: &Insn) -> Option<OperandAccess> {
    let whole = if insn.vex_l { 32 } else { 16 };
    let general = if insn.opsize == 8 { 8 } else { 4 };
    let scalar_or_whole = match insn.rep {
        REPE => 4,
        REPNE => 8,
        _ => whole,
    };
    let (size, stores) = match insn.op & !VEX_OP_FLAG {
        0x110 | 0x151 | 0x158..=0x15f => (scalar_or_whole, false),
        0x111 => (scalar_or_whole, true),
        0x112 | 0x116 => (8, false),
        0x113 | 0x117 | 0x1d6 => (8, true),
        0x128 | 0x154..=0x157 => (whole, false),
        0x129 | 0x12b | 0x1e7 => (whole, true),
        0x12e | 0x12f => (if insn.p66 { 8 } else { 4 }, false),
        0x16e => (general, false),
        0x17e if insn.rep == REPE => (8, false),
        0x17e => (general, true),
        // Without a prefix these are the MMX forms.
        0x17f => (if insn.p66 || insn.rep != 0 { whole } else { 8 }, true),
        0x160..=0x16d
        | 0x16f
        | 0x170
        | 0x174..=0x176
        | 0x1d4
        | 0x1d8..=0x1df
        | 0x1e0..=0x1ef
        | 0x1f8..=0x1fe
        | 0x200..=0x20b => (if insn.p66 || insn.rep != 0 { whole } else { 8 }, false),
        _ => return None,
    };
    Some(OperandAccess {
        size,
        loads: !stores,
        stores,
    })
}

/// Vector instructions that write no general register.
fn is_vector_only(insn: &Insn) -> bool {
    match insn.op & !VEX_OP_FLAG {
        0x110..=0x117
        | 0x128..=0x12b
        | 0x12e
        | 0x12f
        | 0x151..=0x177
        | 0x17f
        | 0x1c2
        | 0x1c4
        | 0x1c6
        | 0x1d0..=0x1d6
        | 0x1d8..=0x1ff
        | 0x200..=0x2ef
        | 0x300..=0x313 => true,
        0x17e => insn.rep == REPE || insn.md != MODRM_MOD_REGISTER,
        _ => false,
    }
}

/// The guest general registers `insn` writes, as a mask, or `None` for one not listed.
pub(super) fn written_registers(insn: &Insn) -> Option<u16> {
    if is_vector_only(insn) {
        return Some(0);
    }
    if insn.evex {
        return None;
    }
    if insn.vex {
        return match insn.op & !VEX_OP_FLAG {
            // andn, bzhi (and pdep, pext), shlx and the like, rorx
            0x2f2 | 0x2f5 | 0x2f7 | 0x3f0 => Some(1 << insn.reg),
            // the blsr group
            0x2f3 => Some(1 << insn.vex_v),
            // mulx
            0x2f6 => Some(1 << insn.reg | 1 << insn.vex_v),
            _ => None,
        };
    }
    let row = insn.reg & 7;
    let byte = insn.op & 1 == 0;
    let size = if byte { 1 } else { insn.opsize };
    let bit = |register: u8, size: u8| 1u16 << named_register(insn, register, size).0;
    let rm = |size: u8| {
        if insn.md == MODRM_MOD_REGISTER {
            bit(insn.rm, size)
        } else {
            0
        }
    };
    let opcode_register = 1u16 << (insn.op as u8 & 7 | (insn.rex & 1) << 3);
    Some(match insn.op {
        0x00..=0x3f if (insn.op >> 3) as u8 == ALU_CMP && insn.op & 7 < 6 => 0,
        0x00..=0x3f if insn.op & 7 < 2 => rm(size),
        0x00..=0x3f if insn.op & 7 < 4 => bit(insn.reg, size),
        0x00..=0x3f if insn.op & 7 < 6 => 1 << RAX,
        0x80 | 0x81 | 0x83 if row == ALU_CMP => 0,
        0x80 | 0x81 | 0x83 | 0x88 | 0x89 | 0xc6 | 0xc7 => rm(size),
        0x84 | 0x85 | 0xa8 | 0xa9 | 0x90 | 0x70..=0x7f | 0x180..=0x18f | 0x118..=0x11f => 0,
        0x8a | 0x8b => bit(insn.reg, size),
        0x8d | 0x63 | 0x69 | 0x6b | 0x1af | 0x140..=0x14f => 1 << insn.reg,
        0x1b6 | 0x1b7 | 0x1be | 0x1bf | 0x1bc | 0x1bd | 0x1b8 => 1 << insn.reg,
        0xb0..=0xb7 => bit(insn.op as u8 & 7 | (insn.rex & 1) << 3, 1),
        0xb8..=0xbf | 0x1c8..=0x1cf => opcode_register,
        0x50..=0x57 | 0x68 | 0x6a => 1 << RSP,
        0x58..=0x5f => 1 << RSP | opcode_register,
        0xf6 | 0xf7 => match row {
            0 | 1 => 0,
            2 | 3 => rm(size),
            _ => 1 << RAX | 1 << RDX,
        },
        0xfe | 0xff if row < 2 => rm(size),
        0xff if row == 6 => 1 << RSP,
        0xc0 | 0xc1 => rm(size),
        _ if RCX_SHIFT_COUNT_FORMS.contains(&insn.op) => rm(size),
        0x98 => 1 << RAX,
        0x99 => 1 << RDX,
        0x190..=0x19f => rm(1),
        0x1a3 => 0,
        _ => return None,
    })
}

/// The register `insn` moves by a constant and by how much, when that is all it does to it:
/// `add`/`sub`/`inc`/`dec`/`lea` on 64 bits, `push` and `pop`. The generator moves the
/// translations it holds along, so an answer that is not exactly what the instruction does to
/// the register sends later accesses to a wrong host address.
pub(super) fn constant_step(insn: &Insn) -> Option<(u8, i64)> {
    if insn.mode != CodeMode::Long64 || insn.lock || insn.vex || insn.evex {
        return None;
    }
    let register_form = insn.md == MODRM_MOD_REGISTER;
    let row = insn.reg & 7;
    let opcode_register = insn.op as u8 & 7 | (insn.rex & 1) << 3;
    match insn.op {
        0x81 | 0x83 if insn.opsize == 8 && register_form && row == 0 => Some((insn.rm, insn.imm)),
        0x81 | 0x83 if insn.opsize == 8 && register_form && row == 5 => {
            Some((insn.rm, insn.imm.wrapping_neg()))
        }
        0xff if insn.opsize == 8 && register_form && row == 0 => Some((insn.rm, 1)),
        0xff if insn.opsize == 8 && register_form && row == 1 => Some((insn.rm, -1)),
        0x8d if insn.opsize == 8
            && !insn.addr32
            && !insn.rip_rel
            && !register_form
            && insn.index == NO_REG
            && insn.base == insn.reg =>
        {
            Some((insn.reg, insn.disp))
        }
        0x50..=0x57 | 0x68 | 0x6a if !insn.p66 => Some((RSP, -STACK_SLOT)),
        0x58..=0x5f if !insn.p66 && opcode_register != RSP => Some((RSP, STACK_SLOT)),
        0xff if row == 6 && !insn.p66 => Some((RSP, -STACK_SLOT)),
        _ => None,
    }
}

/// `Group::reuse` of one more access that every path from the first makes.
pub(super) const CERTAIN: u32 = 16;
/// How likely the code after a conditional branch is to run, as a fraction of `CERTAIN`.
/// Compilers put the common case there, but most of what follows a run of early exits is not
/// reached.
const FALL_THROUGH: u32 = 8;
/// The same for a branch back, whose fall-through is the end of a loop.
const LOOP_EXIT: u32 = 2;
/// A shared probe costs the first access two more instructions than its own (the host address,
/// the far end of the range) and saves each other one five or more.
const WORTHWHILE_REUSE: u32 = 2 * CERTAIN / 5;

/// What one probe should cover.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Group {
    /// Displacements from the key of the first byte and of the last one.
    pub low: i64,
    pub high: i64,
    /// The widest access of a general register, the first one of its size: its size and its
    /// displacement. An ordered access needs a natural alignment, and the probe checks this
    /// one's.
    pub widest: (u8, i64),
    /// Some access that needs it is a store.
    pub stores: bool,
    /// How many accesses after the first are expected to use it, in units of 1 / `CERTAIN`.
    pub reuse: u32,
}

impl Group {
    pub(super) fn is_worthwhile(&self) -> bool {
        self.reuse > WORTHWHILE_REUSE
    }

    /// Grows the range to take `[displacement, displacement + size)`, if it stays small enough.
    fn include(&mut self, displacement: i64, size: u8) -> bool {
        let low = self.low.min(displacement);
        let high = self.high.max(displacement.saturating_add(size as i64 - 1));
        if high.saturating_sub(low) >= GROUP_BYTES {
            return false;
        }
        (self.low, self.high) = (low, high);
        if size <= GENERAL_REGISTER_BYTES && size > self.widest.0 {
            self.widest = (size, displacement);
        }
        true
    }
}

/// One way of getting from the first access of a group to some instruction.
#[derive(Clone, Copy, Debug)]
struct Path {
    /// How far the key's value has moved.
    moved: i64,
    likelihood: u32,
}

/// What reaches an instruction from the branches to it.
#[derive(Clone, Copy, Debug)]
enum Arrivals {
    None,
    Path(Path),
    /// Some way in did not make the first access, or the ways disagree about the key.
    Lost,
}

impl Arrivals {
    fn add(&mut self, path: Option<Path>) {
        *self = match (*self, path) {
            (Arrivals::None, Some(path)) => Arrivals::Path(path),
            (Arrivals::Path(held), Some(path)) if held.moved == path.moved => {
                Arrivals::Path(Path {
                    moved: held.moved,
                    likelihood: held.likelihood + path.likelihood,
                })
            }
            _ => Arrivals::Lost,
        };
    }
}

/// The accesses that could share a probe with the one instruction `index` is about to make at
/// `address`: the instruction's own store after its load, and those of the later instructions
/// of the region that only paths through this one reach, with the key moved by the same constant
/// on all of them.
///
/// A store behind a conditional branch does not make the probe ask for write permission: on a
/// page that is only read (the branch is what keeps the guest from writing it) every access of
/// the group would then miss.
pub(super) fn plan(
    insns: &[Insn],
    rips: &[u64],
    region: &RegionPlan,
    index: usize,
    address: GuestAddress,
    size: u8,
    stores: bool,
) -> Group {
    let mut group = Group {
        low: address.displacement,
        high: address.displacement.saturating_add(size as i64 - 1),
        widest: if size <= GENERAL_REGISTER_BYTES {
            (size, address.displacement)
        } else {
            (1, address.displacement)
        },
        stores,
        reuse: 0,
    };
    if !stores && operand_access(&insns[index]).is_some_and(|own| own.stores) {
        group.stores = true;
        group.reuse += CERTAIN;
    }
    let mut arrivals = [Arrivals::None; MAX_INSNS];
    for target in region.targets[..index].iter().flatten() {
        arrivals[*target] = Arrivals::Lost;
    }
    let mut path = Some(Path {
        moved: 0,
        likelihood: CERTAIN,
    });
    let mut after_branch = false;
    for next in index..insns.len() {
        let insn = &insns[next];
        if next > index && region.joins[next] {
            if region.falls_into[next] {
                arrivals[next].add(path);
            }
            path = match arrivals[next] {
                Arrivals::Path(path) => Some(path),
                Arrivals::None | Arrivals::Lost => None,
            };
        }
        if next > index
            && let Some(Path { moved, likelihood }) = path
            && let Some(operand) = GuestAddress::of_operand(insn, next_rip(insns, rips, next))
            && let Some(access) = operand_access(insn)
            && operand.key == address.key
        {
            let displacement = operand.displacement.wrapping_add(moved);
            let store_allowed = access.stores && (group.stores || !after_branch);
            if (access.loads || store_allowed) && group.include(displacement, access.size) {
                group.stores |= store_allowed;
                group.reuse += likelihood * (access.loads as u32 + store_allowed as u32);
            }
        }
        if is_conditional_branch(insn) {
            after_branch = true;
            let taken = path.as_mut().map(|path| {
                let fraction = if insn.imm < 0 {
                    LOOP_EXIT
                } else {
                    FALL_THROUGH
                };
                let falls = path.likelihood * fraction / CERTAIN;
                let taken = Path {
                    likelihood: path.likelihood - falls,
                    ..*path
                };
                path.likelihood = falls;
                taken
            });
            if let Some(target) = region.targets[next] {
                arrivals[target].add(taken);
            }
            continue;
        }
        if let Some(target) = region.targets[next] {
            // A `jmp`. The one to the next instruction is a fall-through (`falls_into`).
            if target != next + 1 {
                arrivals[target].add(path);
            }
            continue;
        }
        path = path.and_then(|path| {
            let moved = key_step(insn, address.key)?;
            Some(Path {
                moved: path.moved.wrapping_add(moved),
                ..path
            })
        });
    }
    group
}

/// How far `insn` moves the value of `key`, or `None` if that is not a constant or it is not
/// known what the instruction does.
fn key_step(insn: &Insn, key: AddressKey) -> Option<i64> {
    let written = written_registers(insn)?;
    let mut moved = 0i64;
    for register in 0..u16::BITS as u8 {
        if written & 1 << register == 0 || !key.reads(register) {
            continue;
        }
        let (stepped, step) = constant_step(insn)?;
        if stepped != register {
            return None;
        }
        moved = moved.wrapping_add(key.shift(register, step));
    }
    Some(moved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::decode::decode;

    fn decoded(mut code: &[u8]) -> (Vec<Insn>, Vec<u64>) {
        let (mut insns, mut rips, mut rip) = (Vec::new(), Vec::new(), 0u64);
        while !code.is_empty() {
            let insn = decode(code).unwrap();
            rips.push(rip);
            rip += insn.len as u64;
            code = &code[insn.len as usize..];
            insns.push(insn);
        }
        (insns, rips)
    }

    fn plan_first(code: &[u8]) -> Group {
        let (insns, rips) = decoded(code);
        let region = RegionPlan::of(&insns, &rips);
        let address = GuestAddress::of_operand(&insns[0], insns[0].len as u64).unwrap();
        let access = operand_access(&insns[0]).unwrap();
        plan(
            &insns,
            &rips,
            &region,
            0,
            address,
            access.size,
            !access.loads,
        )
    }

    #[test]
    fn loads_through_one_register_share_a_probe() {
        // mov rax, [rbx+8]; mov rcx, [rbx+24]; mov dl, [rbx]
        let group = plan_first(&[0x48, 0x8b, 0x43, 0x08, 0x48, 0x8b, 0x4b, 0x18, 0x8a, 0x13]);
        assert_eq!(
            group,
            Group {
                low: 0,
                high: 31,
                widest: (8, 8),
                stores: false,
                reuse: 2 * CERTAIN
            }
        );
    }

    #[test]
    fn a_constant_step_keeps_the_group_and_moves_it() {
        // mov eax, [rsi]; add rsi, 4; mov ecx, [rsi]; push rax; mov edx, [rsi+4]
        let group = plan_first(&[
            0x8b, 0x06, 0x48, 0x83, 0xc6, 0x04, 0x8b, 0x0e, 0x50, 0x8b, 0x56, 0x04,
        ]);
        assert_eq!((group.low, group.high, group.reuse), (0, 11, 2 * CERTAIN));
    }

    #[test]
    fn a_new_base_value_ends_the_group() {
        // mov rbx, [rbx]; mov rax, [rbx+8]
        assert_eq!(
            plan_first(&[0x48, 0x8b, 0x1b, 0x48, 0x8b, 0x43, 0x08]).reuse,
            0
        );
        // mov eax, [rsi]; add esi, 4; mov ecx, [rsi]
        assert_eq!(
            plan_first(&[0x8b, 0x06, 0x83, 0xc6, 0x04, 0x8b, 0x0e]).reuse,
            0
        );
    }

    #[test]
    fn a_read_modify_write_and_a_store_ask_for_write_permission() {
        // add [rbx], eax
        let group = plan_first(&[0x01, 0x03]);
        assert_eq!((group.stores, group.reuse), (true, CERTAIN));
        // mov eax, [rbx]; mov [rbx+4], eax
        let group = plan_first(&[0x8b, 0x03, 0x89, 0x43, 0x04]);
        assert_eq!((group.stores, group.reuse), (true, CERTAIN));
    }

    #[test]
    fn a_store_behind_a_branch_does_not() {
        // mov eax, [rbx]; jz +5; mov [rbx+4], eax; mov ecx, [rbx+8]
        let group = plan_first(&[0x8b, 0x03, 0x74, 0x40, 0x89, 0x43, 0x04, 0x8b, 0x4b, 0x08]);
        assert_eq!((group.stores, group.reuse), (false, FALL_THROUGH));
        assert_eq!((group.low, group.high), (0, 11));
    }

    #[test]
    fn a_far_displacement_stays_out() {
        // mov eax, [rbx]; mov ecx, [rbx+0x1000]; mov edx, [rbx+4]
        let group = plan_first(&[
            0x8b, 0x03, 0x8b, 0x8b, 0x00, 0x10, 0x00, 0x00, 0x8b, 0x53, 0x04,
        ]);
        assert_eq!((group.high, group.reuse), (7, CERTAIN));
    }

    #[test]
    fn a_group_goes_on_past_an_arm_that_leaves_and_joins_that_agree() {
        // mov eax, [rbx]; je 1f; add rbx, 2; jmp far away; 1: mov ecx, [rbx+4]
        let group = plan_first(&[
            0x8b, 0x03, 0x74, 0x06, 0x48, 0x83, 0xc3, 0x02, 0xeb, 0x70, 0x8b, 0x4b, 0x04,
        ]);
        assert_eq!((group.high, group.reuse), (7, CERTAIN - FALL_THROUGH));
        // mov eax, [rbx]; je 1f; inc ecx; 1: mov ecx, [rbx+4]
        let group = plan_first(&[0x8b, 0x03, 0x74, 0x02, 0xff, 0xc1, 0x8b, 0x4b, 0x04]);
        assert_eq!((group.high, group.reuse), (7, CERTAIN));
    }

    #[test]
    fn a_join_where_the_base_differs_ends_the_group() {
        // mov eax, [rbx]; je 1f; inc rbx; 1: mov ecx, [rbx+4]
        let group = plan_first(&[0x8b, 0x03, 0x74, 0x03, 0x48, 0xff, 0xc3, 0x8b, 0x4b, 0x04]);
        assert_eq!((group.high, group.reuse), (3, 0));
    }

    #[test]
    fn a_way_in_from_before_the_first_access_ends_the_group() {
        // je 1f; mov eax, [rbx]; 1: mov ecx, [rbx+4]
        let (insns, rips) = decoded(&[0x74, 0x02, 0x8b, 0x03, 0x8b, 0x4b, 0x04]);
        let region = RegionPlan::of(&insns, &rips);
        let address = GuestAddress::of_operand(&insns[1], 4).unwrap();
        let group = plan(&insns, &rips, &region, 1, address, 4, false);
        assert_eq!((group.high, group.reuse), (3, 0));
    }

    #[test]
    fn steps_are_exact() {
        let step = |code: &[u8]| constant_step(&decode(code).unwrap());
        assert_eq!(step(&[0x48, 0x83, 0xc6, 0x04]), Some((6, 4))); // add rsi, 4
        assert_eq!(step(&[0x49, 0x83, 0xec, 0x80]), Some((12, 128))); // sub r12, -128
        assert_eq!(step(&[0x48, 0x8d, 0x5b, 0xf8]), Some((3, -8))); // lea rbx, [rbx-8]
        assert_eq!(step(&[0x48, 0xff, 0xc9]), Some((1, -1))); // dec rcx
        assert_eq!(step(&[0x41, 0x54]), Some((4, -8))); // push r12
        assert_eq!(step(&[0x41, 0x5c]), Some((4, 8))); // pop r12
        assert_eq!(step(&[0x83, 0xc6, 0x04]), None); // add esi, 4
        assert_eq!(step(&[0x5c]), None); // pop rsp
        assert_eq!(step(&[0x67, 0x48, 0x8d, 0x5b, 0x08]), None); // lea rbx, [ebx+8]
        assert_eq!(step(&[0x48, 0x8d, 0x5c, 0x0b, 0x08]), None); // lea rbx, [rbx+rcx+8]
        assert_eq!(step(&[0x48, 0x8d, 0x1d, 8, 0, 0, 0]), None); // lea rbx, [rip+8]
        assert_eq!(step(&[0x48, 0x83, 0x06, 0x04]), None); // add qword [rsi], 4
    }
}
