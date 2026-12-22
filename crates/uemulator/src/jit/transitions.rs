//! Counters of the ways control leaves one translated block for another, compiled into generated
//! code only with the `jit-stats` feature and printed by `--debug` (`Cpu::dump`). They decide
//! which phases of `docs/plans/46-jit-regions.md` are worth building: what a region would turn
//! into an internal branch (same-page jumps, forward and back), what it would not (cross-page
//! and indirect exits), and what the chain stub and the run loop still see.
//!
//! Without the feature `counter_offset` is `None` and the generators emit nothing, so release
//! code is byte for byte what it was. With it every counted exit costs one memory increment.

#[cfg(freestanding)]
use crate::prelude::*;

use super::blocks::PAGE_SHIFT;

/// What a counter counts. Exits are counted where they leave, linked or not; the `Stub*` ones
/// count the exits that went on to the chain stub (no link yet, or a cross-page link whose
/// mapping check failed), and `StubHit`/`StubMiss` what the stub did with them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Transition {
    /// A direct `jmp` to a later offset in the block's page.
    JumpForward,
    /// A direct `jmp` or `jcc` back to the first instruction of its own block: a loop phase 2
    /// would close inside the block.
    JumpToSelf,
    /// A direct `jmp` to an earlier offset in the page, not the block's own start.
    JumpBackward,
    /// A direct `jmp` to another page.
    JumpCrossPage,
    /// The taken side of a `jcc` (or `jrcxz`) to a later offset in the page.
    BranchForward,
    BranchBackward,
    BranchCrossPage,
    /// Falling through to the next block in the same page: the not-taken side of a block-ending
    /// `jcc`, or the block reaching `MAX_INSNS`.
    FallThrough,
    /// Falling through into the next page.
    FallThroughCrossPage,
    /// A direct near call, wherever it goes.
    Call,
    /// ret, and jmp or call through a register or memory.
    Indirect,
    /// Fixed exits that reached the chain stub, by where they go.
    StubSamePage,
    StubCrossPage,
    /// Indirect exits that missed the return ring (aarch64) and went to the chain stub.
    StubIndirect,
    /// The stub found the successor and jumped into it.
    StubHit,
    /// The stub left for the run loop: deadline, exit request, exec TLB or jump cache miss.
    StubMiss,
    /// A ret that matched its return-ring entry (aarch64 only).
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    ReturnStackHit,
    /// Blocks the run loop entered (`Cpu::step_block`): every chain starts with one.
    RunLoopEntry,
    /// A `jcc` that had no live host flags and evaluated its condition from the lazy record in
    /// `Cpu` (rebuilt inline or through the condition helper).
    LazyCondition,
    /// A materialization of the lazy record into `Cpu::eflags` that did not find it done.
    Materialization,
}

pub(crate) const TRANSITION_KINDS: usize = Transition::Materialization as usize + 1;

const NAMES: [&str; TRANSITION_KINDS] = [
    "jmp forward in page",
    "jmp/jcc to own block start",
    "jmp backward in page",
    "jmp cross page",
    "jcc taken forward in page",
    "jcc taken backward in page",
    "jcc taken cross page",
    "fall through in page",
    "fall through cross page",
    "direct call",
    "indirect (ret, jmp/call r/m)",
    "to chain stub: same page",
    "to chain stub: cross page",
    "to chain stub: indirect",
    "chain stub hit",
    "chain stub miss",
    "return stack hit",
    "run loop entry",
    "lazy jcc condition",
    "flag materialization",
];

/// What ends a block at a fixed guest address, for `fixed_exit_kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExitSource {
    Jump,
    Branch,
    FallThrough,
    Call,
}

/// The counter for an exit of the block starting at page offset `entry_rip`, by the instruction
/// that ends at `next`, to the fixed page offset `target` (all as `Gen::rip_to` takes them:
/// offsets from the block's page base, wrapping below it). Forward means past the branch.
pub(crate) fn fixed_exit_kind(
    source: ExitSource,
    entry_rip: u64,
    next: u64,
    target: u64,
) -> Transition {
    let same_page = target >> PAGE_SHIFT == entry_rip >> PAGE_SHIFT;
    match source {
        ExitSource::Call => Transition::Call,
        ExitSource::FallThrough if same_page => Transition::FallThrough,
        ExitSource::FallThrough => Transition::FallThroughCrossPage,
        _ if same_page && target == entry_rip => Transition::JumpToSelf,
        ExitSource::Jump if !same_page => Transition::JumpCrossPage,
        ExitSource::Jump if target >= next => Transition::JumpForward,
        ExitSource::Jump => Transition::JumpBackward,
        ExitSource::Branch if !same_page => Transition::BranchCrossPage,
        ExitSource::Branch if target >= next => Transition::BranchForward,
        ExitSource::Branch => Transition::BranchBackward,
    }
}

/// Offset in `Cpu` of the counter for `kind`, or `None` when counting is compiled out.
#[cfg(jit_stats)]
pub(crate) fn counter_offset(kind: Transition) -> Option<u32> {
    let base = core::mem::offset_of!(crate::cpu::Cpu, jit_transitions);
    Some((base + kind as usize * size_of::<u64>()) as u32)
}

#[cfg(not(jit_stats))]
pub(crate) fn counter_offset(_kind: Transition) -> Option<u32> {
    None
}

/// Counts `kind` from Rust (the run loop's side of the counters).
#[cfg(jit_stats)]
pub(crate) fn count(cpu: &mut crate::cpu::Cpu, kind: Transition) {
    cpu.jit_transitions[kind as usize] += 1;
}

#[cfg(not(jit_stats))]
pub(crate) fn count(_cpu: &mut crate::cpu::Cpu, _kind: Transition) {}

/// The counters as `--debug` prints them, with each exit kind's share of all exits.
#[cfg_attr(not(jit_stats), allow(dead_code))]
pub(crate) fn report(counters: &[u64; TRANSITION_KINDS]) -> String {
    let exits: u64 = counters[..=Transition::Indirect as usize].iter().sum();
    let mut text = format!("jit transitions: {exits} block exits\n");
    for (index, (name, count)) in NAMES.iter().zip(counters).enumerate() {
        if index <= Transition::Indirect as usize {
            let per_mille = count.saturating_mul(1000) / exits.max(1);
            text += &format!(
                "  {count:>14}  {:>3}.{}%  {name}\n",
                per_mille / 10,
                per_mille % 10
            );
        } else {
            text += &format!("  {count:>14}          {name}\n");
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exits_are_classified_by_page_and_direction() {
        const ENTRY: u64 = 0x100;
        const BRANCH: u64 = 0x140;
        const NEXT: u64 = 0x142;
        let kind = |source, target| fixed_exit_kind(source, ENTRY, NEXT, target);
        assert_eq!(kind(ExitSource::Jump, 0x180), Transition::JumpForward);
        assert_eq!(kind(ExitSource::Jump, ENTRY), Transition::JumpToSelf);
        assert_eq!(kind(ExitSource::Branch, ENTRY), Transition::JumpToSelf);
        assert_eq!(kind(ExitSource::Jump, 0x120), Transition::JumpBackward);
        assert_eq!(kind(ExitSource::Jump, 0x80), Transition::JumpBackward);
        assert_eq!(
            kind(ExitSource::Branch, 0x2000),
            Transition::BranchCrossPage
        );
        // A jump below the page is a negative offset, wrapped.
        assert_eq!(
            kind(ExitSource::Branch, 0u64.wrapping_sub(0x10)),
            Transition::BranchCrossPage
        );
        assert_eq!(kind(ExitSource::Branch, BRANCH), Transition::BranchBackward);
        assert_eq!(kind(ExitSource::Branch, NEXT), Transition::BranchForward);
        assert_eq!(
            kind(ExitSource::FallThrough, 0x150),
            Transition::FallThrough
        );
        assert_eq!(
            kind(ExitSource::FallThrough, 0x1000),
            Transition::FallThroughCrossPage
        );
        assert_eq!(kind(ExitSource::Call, ENTRY), Transition::Call);
    }

    #[test]
    fn every_counter_has_a_name_in_the_report() {
        let counters = [1; TRANSITION_KINDS];
        let report = report(&counters);
        assert_eq!(report.lines().count(), TRANSITION_KINDS + 1);
        assert!(report.starts_with("jit transitions: 11 block exits"));
    }
}
