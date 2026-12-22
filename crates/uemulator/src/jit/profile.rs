//! What the aarch64 generator's code costs per guest instruction, compiled in only with the
//! `jit-profile` feature and printed by `--debug` (`Cpu::dump`); `hack/perf/jit/expansion.py`
//! runs it and reads the output (`docs/plans/49-jit-one-to-one.md`).
//!
//! Every compiled instruction, and every out-of-line exit, counts its executions, and the
//! generator notes how many host instructions it emitted for it and what each was for (`Role`).
//! Executions times emitted instructions is an upper bound on what ran: a branch inside an
//! instruction's own code (a zero count, a passed gate) skips some of them. The counters' own
//! instructions are left out. Code outside blocks (the prologue's stubs, Rust) is not counted:
//! `hack/perf/tcg/ab.py`'s host instruction counts have everything.
//!
//! Not for tests or for timing: the counters' addresses are in the generated code, so the
//! persistent cache is off, and each counter costs up to seven host instructions.

use super::blocks::PAGE_MASK;
use crate::cpu::decode::{Insn, histogram_label};
use std::collections::BTreeMap;
use std::fmt::Write;

/// What a host instruction is for. The innermost function that sets one wins, except inside
/// `ShadowStack`, whose own probe is part of its price.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Role {
    /// The operation itself, and whatever no other role claims.
    #[default]
    Compute,
    /// The guest address of a memory operand.
    Address,
    /// The soft-TLB probe in front of a guest access.
    Probe,
    /// Moves between scratch registers and the guest's, pinned or in `Cpu`.
    Registers,
    /// Storing the lazy flag record.
    FlagRecord,
    /// Evaluating or materializing a lazy flag record.
    FlagRead,
    /// Guest vector registers between `Cpu`, the vector cache and the operands.
    VectorMove,
    /// Shadow-stack accesses and the test for one.
    ShadowStack,
    /// The self-modifying-code check after a store.
    CodeCheck,
    /// Leaving the block: `icount`, links, the return stack.
    Exit,
}

pub(crate) const ROLE_COUNT: usize = Role::Exit as usize + 1;
const ROLE_NAMES: [&str; ROLE_COUNT] = [
    "compute",
    "address",
    "probe",
    "registers",
    "flag-record",
    "flag-read",
    "vector-move",
    "shadow-stack",
    "code-check",
    "exit",
];
/// How many of the costliest blocks the report lists.
const REPORTED_BLOCKS: usize = 600;

/// A counted run of host instructions.
pub(crate) struct Span {
    /// Index of the guest instruction in the block, or `None` for an out-of-line exit.
    insn: Option<usize>,
    /// What an out-of-line run is.
    tail: &'static str,
    /// Index into `BlockProfile::counts`.
    counter: usize,
    start: usize,
    end: usize,
}

/// The counters and host code of one compiled block.
pub(crate) struct BlockProfile {
    /// Written by generated code through the address in it, so never moved or resized; relaxed
    /// and not atomic there, so several vCPUs may lose a few counts.
    counts: Box<[core::sync::atomic::AtomicU64]>,
    used_counters: usize,
    spans: Vec<Span>,
    open: Option<usize>,
    pub keys: Vec<u64>,
    /// Page offset, then the length, of each instruction.
    pub places: Vec<(u64, usize)>,
    pub code: Vec<u32>,
    pub roles: Vec<Role>,
    /// The guest bytes from the first instruction on; empty for a block that crosses a page.
    pub guest: Vec<u8>,
}

impl BlockProfile {
    pub fn new(insns: &[Insn], rips: &[u64], capacity: usize) -> BlockProfile {
        BlockProfile {
            counts: (0..capacity).map(|_| Default::default()).collect(),
            used_counters: 0,
            spans: Vec::new(),
            open: None,
            keys: insns.iter().map(Insn::histogram_key).collect(),
            places: insns
                .iter()
                .zip(rips)
                .map(|(insn, &rip)| (rip, insn.len as usize))
                .collect(),
            code: Vec::new(),
            roles: Vec::new(),
            guest: Vec::new(),
        }
    }

    /// The address of a fresh counter, or `None` when the block has run out of them.
    pub fn claim_counter(&mut self) -> Option<(usize, u64)> {
        let index = self.used_counters;
        let counter = self.counts.get(index)?;
        self.used_counters += 1;
        Some((index, counter as *const _ as u64))
    }

    /// Starts a span at code word `at`, just after its counter's code.
    pub fn begin(&mut self, insn: Option<usize>, tail: &'static str, counter: usize, at: usize) {
        self.open = Some(self.spans.len());
        self.spans.push(Span {
            insn,
            tail,
            counter,
            start: at,
            end: at,
        });
    }

    pub fn end(&mut self, at: usize) {
        if let Some(open) = self.open.take() {
            self.spans[open].end = at;
        }
    }

    /// Instruction `insn` was compiled into the span before it (`Gen::try_stack_pair`).
    pub fn joined_previous(&mut self, insn: usize) {
        if let Some(last) = self.spans.last() {
            let (counter, at) = (last.counter, last.end);
            self.spans.push(Span {
                insn: Some(insn),
                tail: "",
                counter,
                start: at,
                end: at,
            });
        }
    }

    fn count(&self, span: &Span) -> u64 {
        self.counts[span.counter].load(core::sync::atomic::Ordering::Relaxed)
    }
}

#[derive(Default)]
struct Totals {
    executions: u64,
    host: u64,
    roles: [u64; ROLE_COUNT],
}

impl Totals {
    fn add(&mut self, count: u64, roles: &[Role]) {
        self.executions += count;
        self.host += count * roles.len() as u64;
        for &role in roles {
            self.roles[role as usize] += count;
        }
    }
}

/// Tab-separated lines for `expansion.py`:
/// - `jitprofile roles NAME...`
/// - `jitprofile form LABEL EXECUTIONS HOST ROLE...` and `jitprofile tail KIND ...` alike;
/// - `jitprofile block HOST OFFSET SPAN...`, the costliest blocks, with a span
///   `GUESTHEX:EXECUTIONS:HOSTHEX:ROLES` (`tail KIND` for the guest bytes of an exit, one digit
///   per role).
pub(crate) fn report(blocks: &[BlockProfile]) -> String {
    let mut forms: BTreeMap<u64, Totals> = BTreeMap::new();
    let mut tails: BTreeMap<&str, Totals> = BTreeMap::new();
    let mut costs = Vec::new();
    for (index, block) in blocks.iter().enumerate() {
        let mut cost = 0;
        for span in &block.spans {
            let count = block.count(span);
            let roles = &block.roles[span.start..span.end];
            cost += count * roles.len() as u64;
            match span.insn {
                Some(insn) => forms.entry(block.keys[insn]).or_default().add(count, roles),
                None => tails.entry(span.tail).or_default().add(count, roles),
            }
        }
        costs.push((cost, index));
    }
    costs.sort_unstable_by_key(|&cost| core::cmp::Reverse(cost));
    let mut text = format!("jitprofile\troles\t{}\n", ROLE_NAMES.join("\t"));
    let mut line = |kind: &str, name: &str, totals: &Totals| {
        if totals.executions == 0 {
            return;
        }
        let _ = write!(
            text,
            "jitprofile\t{kind}\t{name}\t{}\t{}",
            totals.executions, totals.host
        );
        for role in totals.roles {
            let _ = write!(text, "\t{role}");
        }
        text.push('\n');
    };
    for (key, totals) in &forms {
        line("form", &histogram_label(*key), totals);
    }
    for (kind, totals) in &tails {
        line("tail", kind, totals);
    }
    for (cost, index) in costs.into_iter().take(REPORTED_BLOCKS) {
        let block = &blocks[index];
        if cost == 0 || block.guest.is_empty() {
            continue;
        }
        let first = block.places[0].0;
        let _ = write!(text, "jitprofile\tblock\t{cost}\t{:x}", first & PAGE_MASK);
        for span in &block.spans {
            text.push('\t');
            match span.insn {
                Some(insn) => {
                    let (rip, length) = block.places[insn];
                    let start = (rip - first) as usize;
                    for byte in block.guest.iter().skip(start).take(length) {
                        let _ = write!(text, "{byte:02x}");
                    }
                }
                None => {
                    let _ = write!(text, "tail {}", span.tail);
                }
            }
            let _ = write!(text, ":{}:", block.count(span));
            for word in &block.code[span.start..span.end] {
                let _ = write!(text, "{word:08x}");
            }
            text.push(':');
            for role in &block.roles[span.start..span.end] {
                let _ = write!(text, "{}", *role as u8);
            }
        }
        text.push('\n');
    }
    text
}
