//! What the host JIT backends share: how a block's guest instructions are read out of RAM and how
//! blocks are keyed and found. `native` (aarch64, x86-64) and `wasm` each keep their own code
//! cache around these. See `docs/plans/06-jit.md`.

#[cfg(freestanding)]
use crate::prelude::*;

use crate::cpu::Cpu;
use crate::cpu::decode::{self, CodeMode, DecodeErr, Insn};
use crate::cpu::exception::Exception;
use crate::cpu::mem::AccessKind;

use super::helpers;

/// Linear addresses wrap at 4 GiB outside 64-bit mode.
const LINEAR_MASK_32: u64 = 0xffff_ffff;
/// `inc r32` / `dec r32`, one byte each (`40+r`, `48+r`): REX prefixes in 64-bit mode.
const INC_REG32_FIRST: u16 = 0x40;
const DEC_REG32_FIRST: u16 = 0x48;
const DEC_REG32_LAST: u16 = 0x4f;
/// Group 5 (`ff`): /0 inc, /1 dec.
const GROUP5: u16 = 0xff;
const MODRM_MOD_REGISTER: u8 = 3;

/// Rewrites a 32-bit instruction that has an equivalent 64-bit-mode encoding into that encoding,
/// so the generators' lowering of it applies: the one-byte `inc r32`/`dec r32` become the
/// `ff /0`/`ff /1` register forms. The interpreter runs both encodings the same way (same
/// operation, same flags, same length kept in `len`), so `helper_exec` and `--verify` see no
/// difference.
fn canonicalize_legacy(insn: &mut Insn) {
    if insn.mode == CodeMode::Long64 || insn.vex || insn.evex {
        return;
    }
    if (INC_REG32_FIRST..=DEC_REG32_LAST).contains(&insn.op) {
        let register = (insn.op & 7) as u8;
        let extension = (insn.op >= DEC_REG32_FIRST) as u8;
        insn.op = GROUP5;
        insn.has_modrm = true;
        insn.md = MODRM_MOD_REGISTER;
        insn.reg = extension;
        insn.rm = register;
        insn.modrm = (MODRM_MOD_REGISTER << 6) | (extension << 3) | register;
    }
}

/// Whether decoding goes on past a block-ending instruction: a conditional branch the generators
/// lower (its taken path is a side exit). One the interpreter runs ends the block (and a 32-bit
/// branch is lowered only when `helpers::legacy_inlinable` says so).
fn continues_past_branch(insn: &Insn) -> bool {
    helpers::is_conditional_branch(insn) && helpers::inlinable_in_mode(insn)
}

/// Longest block, in guest instructions.
pub(super) const MAX_INSNS: usize = 48;
pub(super) const MAX_INSN_LEN: usize = 15;
pub(super) const PAGE_SHIFT: u32 = 12;
pub(super) const PAGE_SIZE: u64 = 1 << PAGE_SHIFT;
pub(super) const PAGE_MASK: u64 = PAGE_SIZE - 1;

pub(super) const JUMP_CACHE_BITS: usize = 16;

/// Set in the `phys_addr` of a jump cache slot that holds a straddling block, so the chain stub
/// (which compares it with the exact physical address and validates only the first page) never
/// takes it. `Jit::lookup_straddler` does, after checking the second page. Physical addresses are
/// far below it.
pub(super) const STRADDLER_TAG: u64 = 1 << 63;
/// A straddling slot keeps the physical page number of the second page above the block index in
/// `JumpEntry::block`.
pub(super) const SLOT_BLOCK_BITS: u32 = 24;
pub(super) const SLOT_BLOCK_MASK: u64 = (1 << SLOT_BLOCK_BITS) - 1;

/// Where `JitMode::code_tag` puts a mode in a physical address: the bits between the largest
/// physical address and `STRADDLER_TAG`.
pub(super) const CODE_TAG_MASK: u64 = 0x7f00_0000_0000_0000;
const _: () = assert!(CODE_TAG_MASK & STRADDLER_TAG == 0);

/// The second-page part of a block's key when its instructions all lie in the first page.
pub(super) const NO_SECOND_PAGE: u64 = u64::MAX;

/// What identifies a translated block: the physical address of its first instruction (with the
/// code tag of the JIT mode it was compiled for ORed in, `JitMode::code_tag`: the same bytes are
/// other instructions in another mode), and for a
/// block that is one instruction straddling a page boundary the physical page it continues in.
/// There is deliberately no virtual address: blocks are position independent (`PAGE_BASE` in
/// `emit.rs`), so every mapping of the same physical code, in any address space, runs the one
/// translation. The straddling case needs the second page because its bytes come from another
/// mapping, which a different address space may point elsewhere.
pub(super) type BlockKey = (u64, u64);

pub(super) fn jump_cache_hash(rip: u64) -> usize {
    ((rip ^ (rip >> JUMP_CACHE_BITS)) as usize) & ((1 << JUMP_CACHE_BITS) - 1)
}

/// The guest instructions of one block, decoded and not yet compiled.
pub(super) struct Decoded {
    pub(super) insns: Vec<Insn>,
    /// Offset in the block's page of each entry in `insns`: the code works in offsets from the
    /// page start, never in guest addresses.
    pub(super) insn_rips: Vec<u64>,
    /// Offset after the last instruction (past the page end for one that straddles it).
    pub(super) end_rip: u64,
    /// Read by the native cache, which links only blocks that stay in their page.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(super) crosses_page: bool,
    /// Physical page the block's one straddling instruction continues in, else `NO_SECOND_PAGE`.
    pub(super) second_page: u64,
    /// Physical page numbers the bytes came from.
    pub(super) pages: Vec<u64>,
}

/// Reads the instructions of one block from guest RAM. Takes no lock.
///
/// A conditional branch does not end the block: decoding goes on with the
/// instruction after it, as long as that is in the same page and the block has room, so the
/// block runs on along the not-taken path and the taken one becomes a side exit. On WebAssembly a block boundary costs an indirect tail call into another module
/// instance plus the checks of a linked exit, and blocks that end at every jcc averaged 4.5
/// instructions in a desktop boot; natively each boundary pays the icount store and a linked
/// entry's deadline check. The side exits are what the generators must get right: flags they
/// clobber deciding one branch are not live for the next (`emit::Gen::jcc`), and an exit pays
/// icount with the prepayment as of its branch, not the block's end.
///
/// `mode` is the decoding mode of the block's JIT mode (`JitMode::code_mode`): the same bytes
/// decode to different instructions in 32-bit code.
pub(super) fn decode_block(
    cpu: &mut Cpu,
    rip: u64,
    phys_addr: u64,
    mode: CodeMode,
) -> Result<Decoded, Exception> {
    let bytes_left_in_page = (PAGE_SIZE - (phys_addr & PAGE_MASK)) as usize;
    let mut insns: Vec<Insn> = Vec::new();
    let mut insn_rips: Vec<u64> = Vec::new();
    let entry_rip = rip & PAGE_MASK;
    let mut offset = 0usize;
    let mut crosses_page = false;
    let mut end_rip = entry_rip;
    while insns.len() < MAX_INSNS {
        let window = (bytes_left_in_page - offset).min(MAX_INSN_LEN);
        if window == 0 {
            break;
        }
        let ram_offset = phys_addr as usize + offset;
        match decode::decode_in_mode(&cpu.ram[ram_offset..ram_offset + window], mode) {
            Ok(mut insn) => {
                canonicalize_legacy(&mut insn);
                insn_rips.push(entry_rip + offset as u64);
                offset += insn.len as usize;
                end_rip = entry_rip + offset as u64;
                insns.push(insn);
                let last = insns.last().unwrap();
                if helpers::ends_block(last) && !continues_past_branch(last) {
                    break;
                }
            }
            // Ran off the page mid-instruction. If it is the first instruction the block is
            // that one instruction, decoded through the interpreter's page-crossing path;
            // otherwise end the block here and let the next one start on the new page.
            Err(DecodeErr::Truncated) => {
                if insns.is_empty() {
                    let insn = cpu.fetch_decode()?;
                    insn_rips.push(entry_rip);
                    end_rip = entry_rip + insn.len as u64;
                    insns.push(insn);
                    crosses_page = true;
                }
                break;
            }
            // Undecodable bytes become a one-byte marker instruction that exec turns into
            // #UD when (and only if) the guest reaches it.
            Err(DecodeErr::Invalid) => {
                let marker = Insn {
                    op: helpers::OP_INVALID,
                    len: 1,
                    ..Default::default()
                };
                insn_rips.push(entry_rip + offset as u64);
                end_rip = entry_rip + offset as u64 + 1;
                insns.push(marker);
                break;
            }
        }
    }
    // The first iteration always runs (`MAX_INSNS > 0`, at least one byte is left in the page)
    // and either pushes an instruction, returns, or takes the first-instruction `Truncated`
    // arm, so a block is never empty. An empty one would compile to "jump to `rip`" and spin.
    debug_assert!(!insns.is_empty());
    let mut pages = vec![phys_addr >> PAGE_SHIFT];
    let mut second_page = NO_SECOND_PAGE;
    if crosses_page {
        let mut next_page = (rip & !PAGE_MASK).wrapping_add(PAGE_SIZE);
        if mode != CodeMode::Long64 {
            // Linear addresses wrap at 4 GiB outside 64-bit mode.
            next_page &= LINEAR_MASK_32;
        }
        let next_page_phys = cpu.translate(next_page, AccessKind::Exec, false)?;
        pages.push(next_page_phys >> PAGE_SHIFT);
        second_page = next_page_phys & !PAGE_MASK;
    }
    Ok(Decoded {
        insns,
        insn_rips,
        end_rip,
        crosses_page,
        second_page,
        pages,
    })
}
