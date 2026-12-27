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
#[cfg(target_arch = "wasm32")]
const CALL_REL32: u16 = 0xe8;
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

/// `jmp rel8` and `jmp rel32`.
const JMP_REL32: u16 = 0xe9;
const JMP_REL8: u16 = 0xeb;

/// A direct branch the generators lower inline, whose target can become an internal edge of a
/// region (`RegionPlan`): jcc, jrcxz and jmp rel.
pub(super) fn is_direct_branch(insn: &Insn) -> bool {
    (helpers::is_conditional_branch(insn) || matches!(insn.op, JMP_REL32 | JMP_REL8))
        && helpers::inlinable_in_mode(insn)
}

/// The page offset a direct branch at page offset `rip` goes to. Offsets wrap like the
/// generators' (`Gen::rip_to`): a target below the page is a huge offset, never in it.
fn branch_target(insn: &Insn, rip: u64) -> u64 {
    rip.wrapping_add(insn.len as u64)
        .wrapping_add(insn.imm as u64)
}

/// Longest block, in guest instructions.
pub(super) const MAX_INSNS: usize = 48;
const _: () = assert!((MAX_INSNS as u64) < crate::cpu::BLOCK_INSNS_LIMIT);
pub(super) const MAX_INSN_LEN: usize = 15;
pub(super) const PAGE_SHIFT: u32 = 12;
pub(super) const PAGE_SIZE: u64 = 1 << PAGE_SHIFT;
pub(super) const PAGE_MASK: u64 = PAGE_SIZE - 1;

pub(super) const JUMP_CACHE_BITS: usize = 16;

/// Set in the `phys_addr` of a jump cache slot that holds a straddling block, so it never equals
/// the exact physical address the chain stub and `Jit::lookup` compare it with after validating
/// only the first page. The stub's straddler path and `Jit::lookup_straddler` take it, after
/// checking the second page. Physical addresses are far below it.
pub(super) const STRADDLER_TAG: u64 = 1 << 63;
/// A straddling slot keeps the physical page number of the second page above the block index in
/// `JumpEntry::block`.
pub(super) const SLOT_BLOCK_BITS: u32 = 24;
pub(super) const SLOT_BLOCK_MASK: u64 = (1 << SLOT_BLOCK_BITS) - 1;

/// Where `Cpu::code_tag` goes in a physical address: the bits between the largest
/// physical address and `STRADDLER_TAG`.
pub(super) const CODE_TAG_MASK: u64 = 0x7f00_0000_0000_0000;
const _: () = assert!(CODE_TAG_MASK & STRADDLER_TAG == 0);

/// The second-page part of a block's key when its instructions all lie in the first page.
pub(super) const NO_SECOND_PAGE: u64 = u64::MAX;

/// What identifies a translated block: the physical address of its first instruction (with the
/// tag of what it was compiled for ORed in, `Cpu::code_tag`: the same bytes are other
/// instructions in another mode, and calls and returns other code with a shadow stack), and for a
/// block that is one instruction straddling a page boundary the physical page it continues in.
/// There is deliberately no virtual address: blocks are position independent (`PAGE_BASE` in
/// `emit.rs`), so every mapping of the same physical code, in any address space, runs the one
/// translation. The straddling case needs the second page because its bytes come from another
/// mapping, which a different address space may point elsewhere.
pub(super) type BlockKey = (u64, u64);

pub(super) fn jump_cache_hash(rip: u64) -> usize {
    ((rip ^ (rip >> JUMP_CACHE_BITS)) as usize) & ((1 << JUMP_CACHE_BITS) - 1)
}

/// The internal control flow of a region (`decode_block`), worked out from its instructions and
/// their page offsets alone, so every generator (and the persistent cache, which has only those)
/// sees the same graph. Instructions are in increasing address order and every internal edge
/// goes forward in that order.
#[derive(Default)]
pub(super) struct RegionPlan {
    /// For a direct branch whose target is an instruction later in the list: that instruction's
    /// index. The branch is then internal instead of an exit (for a jcc, its taken side).
    pub(super) targets: Vec<Option<usize>>,
    /// Whether the instruction is reached other than by falling through from the one before it
    /// in the list: the target of an internal branch that is not the one before it, or the one
    /// after an instruction that never falls through. The generators bind a label there and
    /// keep only what every way in agrees on (live host flags, a deferred flag record, cached
    /// vector registers: each generator's `Gen::enter_join`).
    pub(super) joins: Vec<bool>,
    /// Whether the instruction before this one in the list can continue into it: not after a
    /// `jmp`, `ret`, call or other block end, unless that is a jmp to this very instruction.
    pub(super) falls_into: Vec<bool>,
}

/// The most memory one list of a `Jit` handle's scratch keeps from one block to the next. The lists
/// of nearly every block fit; one that is longer costs the next block an allocation, and no block
/// can leave the handle holding its memory for good.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(super) const KEPT_LIST_BYTES: usize = 64 << 10;

/// `list` without its elements, to be filled again for the next block.
#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
pub(super) fn emptied<T>(mut list: Vec<T>) -> Vec<T> {
    if list.capacity() * size_of::<T>() > KEPT_LIST_BYTES {
        return Vec::new();
    }
    list.clear();
    list
}

impl RegionPlan {
    #[cfg(any(test, target_arch = "wasm32"))]
    pub(super) fn of(insns: &[Insn], rips: &[u64]) -> RegionPlan {
        let mut plan = RegionPlan::default();
        plan.set(insns, rips);
        plan
    }

    /// Replaces the plan of another block, in its lists.
    pub(super) fn set(&mut self, insns: &[Insn], rips: &[u64]) {
        let count = insns.len();
        let RegionPlan {
            targets,
            joins,
            falls_into,
        } = self;
        targets.clear();
        targets.resize(count, None);
        for list in [&mut *joins, &mut *falls_into] {
            list.clear();
            list.resize(count, false);
        }
        for index in 0..count {
            let insn = &insns[index];
            if is_direct_branch(insn) {
                let target = branch_target(insn, rips[index]);
                targets[index] = rips[index + 1..]
                    .iter()
                    .position(|&rip| rip == target)
                    .map(|position| index + 1 + position)
                    // A jcc to the next instruction stays an ordinary side exit; a jmp there is
                    // the one `decode_block` followed.
                    .filter(|&found| found != index + 1 || !continues_past_branch(insn));
            }
            if index + 1 < count {
                let next_is_target = targets[index] == Some(index + 1);
                falls_into[index + 1] =
                    !helpers::ends_block(insn) || continues_past_branch(insn) || next_is_target;
            }
        }
        for index in 0..count {
            if let Some(target) = targets[index]
                && target != index + 1
            {
                joins[target] = true;
            }
            if index > 0 && !falls_into[index] {
                joins[index] = true;
            }
        }
    }

    /// Whether the instruction at `index` is an internal `jmp` to the instruction right after
    /// it, which then needs no code at all.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(super) fn falls_to_target(&self, index: usize) -> bool {
        self.targets[index] == Some(index + 1)
    }
}

/// The page offset after instruction `index` (where its fall-through and a call's return go),
/// which in a region is not always where the next instruction in the list is.
pub(super) fn next_rip(insns: &[Insn], rips: &[u64], index: usize) -> u64 {
    rips[index].wrapping_add(insns[index].len as u64)
}

/// The guest instructions of one block, decoded and not yet compiled.
#[derive(Default)]
pub(super) struct Decoded {
    pub(super) insns: Vec<Insn>,
    /// Offset in the block's page of each entry in `insns`: the code works in offsets from the
    /// page start, never in guest addresses.
    pub(super) insn_rips: Vec<u64>,
    /// Offset after the last instruction (past the page end for one that straddles it), or after
    /// all the bytes that made the last one invalid.
    pub(super) end_rip: u64,
    /// Read by the native cache, which links only blocks that stay in their page.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    pub(super) crosses_page: bool,
    /// Physical page the block's one straddling instruction continues in, else `NO_SECOND_PAGE`.
    pub(super) second_page: u64,
    /// Physical page numbers the bytes came from.
    pub(super) pages: Vec<u64>,
    /// Page offsets later in the page that a decoded forward branch goes to.
    forward_targets: Vec<u64>,
}

/// Which of the page offsets a block goes on at start with code that replaces every arithmetic flag
/// before anything can look at one or leave the block (`helpers::flags_dead_before`): on the way
/// there the flags need not be stored. The caller has marked the page as code and checks, as for
/// the block's own bytes, that nothing has written it since.
///
/// The generated code relies on bytes that are not the block's own. That holds only as long as a
/// store anywhere in the page drops the block (`wasm::Jit::write_misses_code`); the native cache
/// keeps blocks over stores beside them and may not use this.
#[cfg(target_arch = "wasm32")]
pub(super) fn flag_dead_exits(
    cpu: &Cpu,
    decoded: &Decoded,
    phys_addr: u64,
    mode: CodeMode,
) -> Vec<u64> {
    // A move or two before a compare is common; more is not worth decoding for.
    const MAX_LOOKAHEAD: usize = 4;
    const _: () = assert!(MAX_LOOKAHEAD <= MAX_INSNS);
    let page = phys_addr & !PAGE_MASK;
    let starts_with_dead_flags = |target: u64| {
        let mut insns: Vec<Insn> = Vec::with_capacity(MAX_LOOKAHEAD);
        let mut offset = target;
        while insns.len() < MAX_LOOKAHEAD && offset < PAGE_SIZE {
            let start = (page + offset) as usize;
            let window = ((PAGE_SIZE - offset) as usize).min(MAX_INSN_LEN);
            let Ok(insn) = decode::decode_in_mode(&cpu.ram[start..start + window], mode) else {
                return false;
            };
            offset += insn.len as u64;
            insns.push(insn);
            if helpers::flags_dead_before(&insns) {
                return true;
            }
        }
        false
    };
    let branches = decoded
        .insns
        .iter()
        .zip(&decoded.insn_rips)
        .filter(|(insn, _)| {
            is_direct_branch(insn) || (insn.op == CALL_REL32 && helpers::inlinable_in_mode(insn))
        })
        .map(|(insn, &rip)| branch_target(insn, rip));
    let mut exits: Vec<u64> = branches.chain([decoded.end_rip]).collect();
    exits.sort_unstable();
    exits.dedup();
    exits.retain(|&target| target < PAGE_SIZE && starts_with_dead_flags(target));
    exits
}

/// Reads the instructions of one block from guest RAM. Takes no lock.
///
/// A block is a region (`docs/plans/46-jit-regions.md`): a forward-only graph of instructions in
/// one page, in increasing address order, which the generators compile with internal branches
/// (`RegionPlan`). Decoding goes on past a block-ending instruction in two cases, as long as the
/// block has room and stays in its page:
/// - a direct `jmp` forward in the page is followed: decoding goes on at its target, unless the
///   instruction after the jmp is itself the target of an earlier forward branch (the else arm of
///   an if-then-else), in which case it goes on there and the jmp becomes a branch forward;
/// - after any other block end (or a jmp it cannot follow), decoding goes on at the nearest
///   target of an earlier forward branch still ahead in the page, if there is one, over whatever
///   lies between: the code an early `ret` or an unconditional jump away skips to.
///
/// Every instruction is still at most `MAX_INSNS` from the block's start along any path, which
/// keeps interrupt latency where it was, and every byte comes from the one page, which keeps
/// the SMC page set and the persistent cache's key (the bytes from the first instruction to
/// `end_rip`, gaps included) as they were.
///
/// A conditional branch does not end the block: decoding goes on with the
/// instruction after it, as long as that is in the same page and the block has room, so the
/// block runs on along the not-taken path and the taken one becomes a side exit, or an internal
/// branch when its target is decoded later. On WebAssembly a block boundary costs an indirect tail call into another module
/// instance plus the checks of a linked exit, and blocks that end at every jcc averaged 4.5
/// instructions in a desktop boot; natively each boundary pays the icount store and a linked
/// entry's deadline check. The side exits are what the generators must get right: flags they
/// clobber deciding one branch are not live for the next (`emit::Gen::jcc`), and an exit pays
/// icount with the prepayment as of its branch, not the block's end.
///
/// `mode` is the decoding mode of the block's JIT mode (`JitMode::code_mode`): the same bytes
/// decode to different instructions in 32-bit code.
///
/// `decoded` may hold another block, whose lists are used again. After an error it holds nothing of use.
pub(super) fn decode_block(
    cpu: &mut Cpu,
    rip: u64,
    phys_addr: u64,
    mode: CodeMode,
    decoded: &mut Decoded,
) -> Result<(), Exception> {
    let bytes_left_in_page = (PAGE_SIZE - (phys_addr & PAGE_MASK)) as usize;
    let Decoded {
        insns,
        insn_rips,
        pages,
        forward_targets,
        ..
    } = decoded;
    #[cfg(test)]
    let max_insns = cpu.test_block_insns.min(MAX_INSNS);
    #[cfg(not(test))]
    let max_insns = MAX_INSNS;
    insns.clear();
    insn_rips.clear();
    pages.clear();
    forward_targets.clear();
    insns.reserve(MAX_INSNS);
    insn_rips.reserve(MAX_INSNS);
    let entry_rip = rip & PAGE_MASK;
    let mut offset = 0usize;
    let mut crosses_page = false;
    let mut end_rip = entry_rip;
    while insns.len() < max_insns {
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
                let last_rip = *insn_rips.last().unwrap();
                let page_end = entry_rip + bytes_left_in_page as u64;
                let target = branch_target(last, last_rip);
                // Targets of earlier branches only: a `jmp` to the next instruction alone is not
                // worth going on for.
                let next_is_target = forward_targets.contains(&end_rip);
                if is_direct_branch(last) && target > last_rip && target < page_end {
                    forward_targets.push(target);
                }
                if helpers::ends_block(last) && !continues_past_branch(last) {
                    if next_is_target {
                        continue;
                    }
                    if is_direct_branch(last) && target > end_rip && target < page_end {
                        // Follow the jmp: it becomes a fall-through into its target.
                        offset = (target - entry_rip) as usize;
                        continue;
                    }
                    // Go on at the nearest target still ahead, over whatever lies between.
                    if let Some(&nearest) = forward_targets.iter().filter(|&&t| t > end_rip).min() {
                        offset = (nearest - entry_rip) as usize;
                        continue;
                    }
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
                // Everything the decoder may have looked at, not the marker's one byte: a store
                // to a later byte can make this an instruction, and stores that miss a block's
                // bytes leave it alone (`native::Jit::write_misses_code`).
                end_rip = entry_rip + (offset + window) as u64;
                insns.push(marker);
                break;
            }
        }
    }
    // The first iteration always runs (`MAX_INSNS > 0`, at least one byte is left in the page)
    // and either pushes an instruction, returns, or takes the first-instruction `Truncated`
    // arm, so a block is never empty. An empty one would compile to "jump to `rip`" and spin.
    debug_assert!(!insns.is_empty());
    pages.push(phys_addr >> PAGE_SHIFT);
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
    decoded.end_rip = end_rip;
    decoded.crosses_page = crosses_page;
    decoded.second_page = second_page;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::{CODE_BASE, Harness};

    /// The block the decoder makes at the harness's code base: its instructions' page offsets
    /// relative to the first one, and its region plan.
    fn region_of(code: &[u8]) -> (Vec<u64>, RegionPlan) {
        let mut cpu = Harness::new(code).cpu;
        let mut decoded = Decoded::default();
        decode_block(
            &mut cpu,
            CODE_BASE,
            CODE_BASE,
            CodeMode::Long64,
            &mut decoded,
        )
        .expect("decodes");
        let start = decoded.insn_rips[0];
        let plan = RegionPlan::of(&decoded.insns, &decoded.insn_rips);
        let offsets = decoded.insn_rips.iter().map(|rip| rip - start).collect();
        (offsets, plan)
    }

    #[test]
    fn a_list_keeps_its_memory_only_up_to_the_cap() {
        let list = emptied(vec![1u8; KEPT_LIST_BYTES]);
        assert!(list.is_empty() && list.capacity() == KEPT_LIST_BYTES);
        let list = emptied(vec![1u8; KEPT_LIST_BYTES + 1]);
        assert_eq!(list.capacity(), 0);
    }

    #[test]
    fn a_forward_jmp_is_followed_and_needs_no_code() {
        // add rax, rcx; jmp over; ud2; over: hlt
        let (offsets, plan) = region_of(&[0x48, 0x01, 0xc8, 0xeb, 0x02, 0x0f, 0x0b, 0xf4]);
        assert_eq!(offsets, [0, 3, 7], "the ud2 is jumped over");
        assert!(plan.falls_to_target(1));
        assert_eq!(plan.joins, [false, false, false]);
    }

    #[test]
    fn a_jmp_to_the_next_instruction_still_ends_the_block() {
        // add rax, rcx; jmp next; next: hlt
        let (offsets, _) = region_of(&[0x48, 0x01, 0xc8, 0xeb, 0x00, 0xf4]);
        assert_eq!(offsets, [0, 3]);
    }

    #[test]
    fn an_if_then_else_is_one_region_with_two_joins() {
        // test cl, 1; jz even; add rax, rcx; jmp join; even: sub rbx, rcx; join: hlt
        let (offsets, plan) = region_of(&[
            0xf6, 0xc1, 0x01, 0x74, 0x05, 0x48, 0x01, 0xc8, 0xeb, 0x03, 0x48, 0x29, 0xcb, 0xf4,
        ]);
        assert_eq!(offsets, [0, 3, 5, 8, 10, 13]);
        assert_eq!(plan.targets, [None, Some(4), None, Some(5), None, None]);
        assert_eq!(plan.joins, [false, false, false, false, true, true]);
        assert_eq!(plan.falls_into, [false, true, true, true, false, true]);
    }

    #[test]
    fn code_after_a_ret_that_a_branch_jumps_to_is_in_the_region() {
        // test cl, 3; jnz later; ret; later: hlt
        let (offsets, plan) = region_of(&[0xf6, 0xc1, 0x03, 0x75, 0x01, 0xc3, 0xf4]);
        assert_eq!(offsets, [0, 3, 5, 6]);
        assert_eq!(plan.targets[1], Some(3));
        assert!(plan.joins[3] && !plan.falls_into[3]);
    }

    #[test]
    fn decoding_goes_on_at_the_nearest_target_ahead_past_a_ret() {
        // test cl, 3; jnz later; ret; ud2; nop; ud2; later: hlt
        let (offsets, plan) = region_of(&[
            0xf6, 0xc1, 0x03, 0x75, 0x06, 0xc3, 0x0f, 0x0b, 0x90, 0x0f, 0x0b, 0xf4,
        ]);
        assert_eq!(
            offsets,
            [0, 3, 5, 11],
            "the bytes between the ret and `later` are skipped"
        );
        assert_eq!(plan.targets[1], Some(3));
        assert!(plan.joins[3] && !plan.falls_into[3]);
    }

    #[test]
    fn a_ret_that_nothing_jumps_over_ends_the_block() {
        // top: test cl, 3; jnz top; ret; hlt
        let (offsets, _) = region_of(&[0xf6, 0xc1, 0x03, 0x75, 0xfb, 0xc3, 0xf4]);
        assert_eq!(offsets, [0, 3, 5]);
    }

    #[test]
    fn a_jcc_to_the_next_instruction_stays_a_side_exit() {
        // test cl, 3; jnz next; next: hlt
        let (_, plan) = region_of(&[0xf6, 0xc1, 0x03, 0x75, 0x00, 0xf4]);
        assert_eq!(plan.targets, [None, None, None]);
        assert_eq!(plan.joins, [false, false, false]);
    }
}
