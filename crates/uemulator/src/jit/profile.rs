//! What the generators' code costs per guest instruction, compiled in only with the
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
//! What a host instruction is depends on the backend. On aarch64 and x86-64 it is one (under
//! Rosetta the x86-64 one, before translation). On WebAssembly it is a wasm operator, which is
//! not a host instruction: V8 makes none of a `local.get` or a constant most of the time and
//! several of others. Structure (`block`, `loop`, `else`, `end`) is listed but not counted.
//! Compare such counts between builds of that backend, never with another backend's.
//!
//! The aarch64 generator (`emit.rs`) drives `BlockProfile` itself; the other two through
//! `recorder.rs`, with the counting code in their assemblers (`Asm::count_from`,
//! `Code::count_from`).
//!
//! Not for tests or for timing: the counters' addresses are in the generated code, so the
//! persistent cache is off, and each counter costs up to seven host instructions.

use super::blocks::PAGE_MASK;
pub(crate) use super::recorder::Role;
use crate::cpu::decode::{Insn, histogram_label};
#[cfg(freestanding)]
use crate::prelude::*;
#[cfg(freestanding)]
use alloc::collections::BTreeMap;
use core::fmt::Write;
#[cfg(not(freestanding))]
use std::collections::BTreeMap;

pub(crate) const ROLE_COUNT: usize = Role::Interpreter as usize + 1;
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
    "interpreter",
];
const HOST: &str = if cfg!(target_arch = "aarch64") {
    "aarch64"
} else if cfg!(target_arch = "x86_64") {
    "x86_64"
} else {
    "wasm32"
};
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
    /// It goes on with an earlier span of the same instruction, whose executions are counted.
    resumed: bool,
    /// Range of `BlockProfile::host`; while the block is being emitted, of the generator's code:
    /// words on aarch64, bytes elsewhere (`attach_code`).
    start: usize,
    end: usize,
}

/// One host instruction.
pub(crate) struct HostInsn {
    /// Its bytes in `BlockProfile::code`.
    pub start: u32,
    pub length: u8,
    /// `None` for what is not counted.
    pub role: Option<Role>,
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
    pub code: Vec<u8>,
    pub host: Vec<HostInsn>,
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
            host: Vec::new(),
            guest: Vec::new(),
        }
    }

    /// `new` with counters for every instruction and path of nearly any block; one that has more
    /// goes on uncounted.
    #[cfg(not(target_arch = "aarch64"))]
    pub fn for_block(insns: &[Insn], rips: &[u64]) -> BlockProfile {
        const COUNTERS_PER_INSN: usize = 8;
        BlockProfile::new(insns, rips, COUNTERS_PER_INSN * (insns.len() + 1))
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
            resumed: false,
            start: at,
            end: at,
        });
    }

    #[cfg(not(target_arch = "aarch64"))]
    pub fn open_span(&self) -> Option<usize> {
        self.open
    }

    /// Starts a span that goes on with `span`, by the same counter.
    #[cfg(not(target_arch = "aarch64"))]
    pub fn resume(&mut self, span: usize, at: usize) {
        let Span {
            insn,
            tail,
            counter,
            ..
        } = self.spans[span];
        self.begin(insn, tail, counter, at);
        self.spans.last_mut().expect("just added").resumed = true;
    }

    /// Splits `code` into host instructions and makes the spans ranges of those. `roles` says
    /// what the code from each offset on is for, in order; see `Recorder::finish` for `measure`.
    #[cfg(not(target_arch = "aarch64"))]
    pub fn attach_code(
        &mut self,
        code: &[u8],
        roles: &[(usize, Role)],
        measure: impl Fn(&[u8]) -> Option<(usize, bool)>,
    ) {
        self.code = code.to_vec();
        for span in &mut self.spans {
            let first = self.host.len();
            let mut at = span.start;
            while at < span.end {
                let Some((length, counted)) = measure(&code[at..]) else {
                    panic!(
                        "jit-profile cannot tell the length of the host instruction at {at:#x} of \
                         {:02x?}",
                        &code[span.start..span.end]
                    );
                };
                let change = roles.partition_point(|&(from, _)| from <= at);
                let role = change
                    .checked_sub(1)
                    .map_or(Role::default(), |index| roles[index].1);
                self.host.push(HostInsn {
                    start: at as u32,
                    length: length as u8,
                    role: counted.then_some(role),
                });
                at += length;
            }
            assert_eq!(at, span.end, "a host instruction across the end of a span");
            (span.start, span.end) = (first, self.host.len());
        }
    }

    pub fn end(&mut self, at: usize) {
        if let Some(open) = self.open.take() {
            self.spans[open].end = at;
        }
    }

    /// Instruction `insn` was compiled into the span before it (`Gen::stack_run`).
    #[cfg(target_arch = "aarch64")]
    pub fn joined_previous(&mut self, insn: usize) {
        if let Some(last) = self.spans.last() {
            let (counter, at) = (last.counter, last.end);
            self.spans.push(Span {
                insn: Some(insn),
                tail: "",
                counter,
                resumed: false,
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
    fn add(&mut self, count: u64, resumed: bool, host: &[HostInsn]) {
        if !resumed {
            self.executions += count;
        }
        for role in host.iter().filter_map(|insn| insn.role) {
            self.host += count;
            self.roles[role as usize] += count;
        }
    }
}

/// Tab-separated lines for `expansion.py`:
/// - `jitprofile host ARCH`: what `HOSTHEX` below is code of;
/// - `jitprofile roles NAME...`
/// - `jitprofile form LABEL EXECUTIONS HOST ROLE...` and `jitprofile tail KIND ...` alike;
/// - `jitprofile block HOST OFFSET SPAN...`, the costliest blocks, with a span
///   `GUESTHEX:EXECUTIONS:HOSTHEX:ROLES` (`tail KIND` for the guest bytes of an exit, one hex
///   digit per role, `-` for a host instruction that is not counted).
pub(crate) fn report(blocks: &[BlockProfile]) -> String {
    let mut forms: BTreeMap<u64, Totals> = BTreeMap::new();
    let mut tails: BTreeMap<&str, Totals> = BTreeMap::new();
    let mut costs = Vec::new();
    for (index, block) in blocks.iter().enumerate() {
        let mut cost = 0;
        for span in &block.spans {
            let count = block.count(span);
            let host = &block.host[span.start..span.end];
            cost += count * host.iter().filter(|insn| insn.role.is_some()).count() as u64;
            match span.insn {
                Some(insn) => {
                    forms
                        .entry(block.keys[insn])
                        .or_default()
                        .add(count, span.resumed, host)
                }
                None => tails
                    .entry(span.tail)
                    .or_default()
                    .add(count, span.resumed, host),
            }
        }
        costs.push((cost, index));
    }
    costs.sort_unstable_by_key(|&cost| core::cmp::Reverse(cost));
    let mut text = format!(
        "jitprofile\thost\t{HOST}\njitprofile\troles\t{}\n",
        ROLE_NAMES.join("\t")
    );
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
            let host = &block.host[span.start..span.end];
            for insn in host {
                let start = insn.start as usize;
                for byte in &block.code[start..start + insn.length as usize] {
                    let _ = write!(text, "{byte:02x}");
                }
            }
            text.push(':');
            for insn in host {
                let _ = match insn.role {
                    Some(role) => write!(text, "{:x}", role as u8),
                    None => write!(text, "-"),
                };
            }
        }
        text.push('\n');
    }
    text
}
