//! The proof that a direct block keeps the guest out of the library's memory, checked on the bytes
//! of every block a test translates (`Jit::install`): this and the page tables are all there is
//! between the two (`docs/plans/53-host-mmu-vm.md`), so what the checker does not understand is a
//! failure, never a pass.
//!
//! It runs the host code over abstract values, sums of unknowns and a constant, until nothing
//! changes, and wants of every memory operand that it is one of these:
//! - a field of the frame, of `Cpu`, of its TLB or of the block's own segment, in bounds;
//! - a guest address that a `test r, r; js` on every path here showed to have bit 63 clear, moved
//!   by less than `PROOF_REACH` since. Then the instruction must also be a fault site.
//!
//! It takes every way into the block: its two entries, the recovery of each fault site, the landings
//! whose addresses the block puts in the return ring, and the links by which a loop goes on in the
//! block, which are not in its code yet (`Checker::loop_target`).
//!
//! Pointers into the frame, `Cpu` and the code are the VM's, so no helper may get one but the
//! first argument, which the host translates.

use super::*;
use crate::cpu::decode::{NO_REG, decode};
use crate::cpu::{TLB_ENTRIES_PER_MODE, TLB_EXEC_OFFSET, TlbEntry};
use crate::jit::blocks::JUMP_CACHE_BITS;
use crate::jit::helpers::chains_after;
use crate::jit::native::{
    CompiledBlock, JUMP_ENTRY_SHIFT, LinkEntry, RETURN_RING_ENTRIES, ReturnEntry,
};
use crate::jit::probe_groups::{REPE, REPNE, constant_step, operand_access, written_registers};
use std::collections::{BTreeMap, BTreeSet};

/// An unknown: named after the instruction and the register it came out of, so that going over the
/// code again finds the same names.
type Atom = u64;

const TOP: Atom = 0;
const FRAME_POINTER: Atom = 1;
const CPU_POINTER: Atom = 2;
const TLB_POINTER: Atom = 3;
const JUMP_CACHE_POINTER: Atom = 4;
const VALID_POINTER: Atom = 5;
const CODE_POINTER: Atom = 6;
const RETURN_RING_POINTER: Atom = 7;
const POINTERS: core::ops::RangeInclusive<Atom> = FRAME_POINTER..=RETURN_RING_POINTER;
const PAGE_BASE: Atom = 8;
const FIRST_PLACE: Atom = 0x100;

/// What an instruction writes, by kind: a register, a merge at its address, a guest register that
/// the interpreter wrote, a name for an unknown it read.
#[derive(Clone, Copy)]
enum Origin {
    Register = 1,
    Merge = 2,
    Interpreter = 3,
    Read = 4,
}

fn atom(origin: Origin, pc: usize, which: usize) -> Atom {
    (origin as u64) << 56 | (pc as u64) << 16 | which as u64
}

fn is_merge_at(name: Atom, pc: usize) -> bool {
    name >> 16 == atom(Origin::Merge, pc, 0) >> 16
}

const TERMS: usize = 4;

/// The sum of `terms` (sorted, coefficient times unknown) and `constant`, modulo 2^64.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Form {
    terms: [(Atom, i64); TERMS],
    count: usize,
    constant: i64,
}

impl Form {
    fn order(&self) -> ([(Atom, i64); TERMS], i64) {
        (self.terms, self.constant)
    }

    fn constant(constant: i64) -> Form {
        Form {
            terms: [(TOP, 0); TERMS],
            count: 0,
            constant,
        }
    }

    fn of(atom: Atom) -> Form {
        let mut form = Form::constant(0);
        form.terms[0] = (atom, 1);
        form.count = 1;
        form
    }

    fn terms(&self) -> &[(Atom, i64)] {
        &self.terms[..self.count]
    }

    fn mentions(&self, atom: Atom) -> bool {
        self.terms().iter().any(|term| term.0 == atom)
    }

    fn is_unknown(&self) -> bool {
        self.mentions(TOP)
    }

    fn as_constant(&self) -> Option<i64> {
        (self.count == 0).then_some(self.constant)
    }

    fn plus(&self, constant: i64) -> Form {
        Form {
            constant: self.constant.wrapping_add(constant),
            ..*self
        }
    }

    /// `self + other * scale`, or unknown if that has too many terms.
    fn add(&self, other: &Form, scale: i64) -> Form {
        let unknown = Form::of(TOP);
        if self.is_unknown() || other.is_unknown() {
            return unknown;
        }
        let constant = other.constant.wrapping_mul(scale);
        let mut sum = Form::constant(self.constant.wrapping_add(constant));
        let (mut left, mut right) = (
            self.terms().iter().peekable(),
            other.terms().iter().peekable(),
        );
        loop {
            let atom = match (left.peek(), right.peek()) {
                (None, None) => return sum,
                (Some(left), None) => left.0,
                (None, Some(right)) => right.0,
                (Some(left), Some(right)) => left.0.min(right.0),
            };
            let mine = left.next_if(|term| term.0 == atom).map_or(0, |term| term.1);
            let theirs = right
                .next_if(|term| term.0 == atom)
                .map_or(0, |term| term.1);
            let times = mine.wrapping_add(theirs.wrapping_mul(scale));
            if times == 0 {
                continue;
            }
            if sum.count == TERMS {
                return unknown;
            }
            sum.terms[sum.count] = (atom, times);
            sum.count += 1;
        }
    }

    fn scaled(&self, scale: i64) -> Form {
        Form::constant(0).add(self, scale)
    }
}

/// Where a value is followed: the host registers, then `Cpu::gpr`, then `FOLLOWED`.
type Place = usize;

const GUEST_PLACES: Place = 16;
const OTHER_PLACES: Place = 32;
/// The other 8-byte fields that hold addresses across instructions, by the pointer they are at.
const FOLLOWED: [(Atom, i32); 6] = [
    (CPU_POINTER, RETURN_RING),
    (FRAME_POINTER, PAGE_BASE_SLOT),
    (FRAME_POINTER, JUMP_CACHE_SLOT),
    (FRAME_POINTER, VALID_SLOT),
    (FRAME_POINTER, REP_DESTINATION_SLOT),
    (FRAME_POINTER, REP_SAVED_RDI_SLOT),
];
const PLACES: usize = OTHER_PLACES + FOLLOWED.len();

/// What `place`, one in memory, is at.
fn field(place: Place) -> (Atom, i64) {
    match place.checked_sub(OTHER_PLACES) {
        Some(other) => (FOLLOWED[other].0, FOLLOWED[other].1 as i64),
        None => {
            let slot = register_slot((place - GUEST_PLACES) as u8, false);
            (CPU_POINTER, slot.displacement() as i64)
        }
    }
}

/// The place at a field of the frame or `Cpu`, if it is a followed one.
fn place_at(accessed: Option<(Atom, i64)>) -> Option<Place> {
    let accessed = accessed?;
    (GUEST_PLACES..PLACES).find(|&place| field(place) == accessed)
}

#[derive(Clone, PartialEq, Debug)]
struct State {
    values: [Form; PLACES],
    /// Sums known to have bit 63 clear.
    proofs: Vec<Form>,
    /// What the host flags are the `test r, r` of.
    tested: Option<Form>,
}

impl State {
    fn at_entry() -> State {
        let mut values = core::array::from_fn(|at| Form::of(FIRST_PLACE + at as u64));
        values[RSP as usize] = Form::of(FRAME_POINTER);
        values[CPU as usize] = Form::of(CPU_POINTER);
        values[TLB_BASE as usize] = Form::of(TLB_POINTER);
        let others = [
            RETURN_RING_POINTER,
            PAGE_BASE,
            JUMP_CACHE_POINTER,
            VALID_POINTER,
        ];
        for (at, atom) in others.into_iter().enumerate() {
            values[OTHER_PLACES + at] = Form::of(atom);
        }
        State {
            values,
            proofs: Vec::new(),
            tested: None,
        }
    }

    /// Forgets what `atom` was: the instruction that names it runs again.
    fn define(&mut self, atom: Atom) -> Form {
        for value in &mut self.values {
            if value.mentions(atom) {
                *value = Form::of(TOP);
            }
        }
        self.proofs.retain(|proof| !proof.mentions(atom));
        Form::of(atom)
    }

    /// Drops the proofs that nothing can come to need: every address is made of the values held.
    /// Fewer proofs allow less, so this is safe whatever it drops.
    fn forget_unused_proofs(&mut self) {
        let values = &self.values;
        let is_held = |atom: Atom| values.iter().any(|value| value.mentions(atom));
        self.proofs
            .retain(|proof| proof.terms().iter().all(|term| is_held(term.0)));
        self.proofs.sort_by_key(Form::order);
        self.proofs.dedup();
    }

    /// Whether `form` is known to have bit 63 clear, in a state from `forget_unused_proofs`: the
    /// proofs are sorted.
    fn proves(&self, form: &Form) -> bool {
        // Seen with bit 63 clear, a constant that has it set says that nothing gets here.
        form.as_constant().is_some_and(|constant| constant >= 0) || self.has_proof(form)
    }

    fn has_proof(&self, form: &Form) -> bool {
        let found = self.proofs.binary_search_by_key(&form.order(), Form::order);
        found.is_ok()
    }

    /// Whether `bytes` at `form` are the guest's, or nobody's.
    fn allows(&self, form: &Form, bytes: i64) -> bool {
        self.proofs
            .iter()
            .copied()
            .chain([Form::constant(0)])
            .any(|proof| {
                proof.terms() == form.terms()
                    && form
                        .constant
                        .checked_sub(proof.constant)
                        .is_some_and(|away| {
                            // From 0 every constant up to 2^63 will do.
                            (away >= -PROOF_REACH || proof.count == 0 && away >= 0)
                                && (away <= PROOF_REACH - bytes || proof.count == 0)
                        })
            })
            && !form.is_unknown()
    }
}

/// `Join::ways`: added to the instruction's offset if the way is past it, or its fault, not its jump.
const NEXT: usize = 1 << 32;
const FAULT: usize = 1 << 33;
/// The way from outside the block.
const ENTRY: usize = 1 << 34;

/// Code that is reached in more than one way.
struct Join {
    /// What each way there comes with, by the instruction it is from.
    ways: BTreeMap<usize, State>,
    /// The places where the ways did not agree once, whose values are unknowns of the join since.
    named: [bool; PLACES],
    /// What holds whichever way was taken.
    state: State,
    changes: usize,
}

impl Join {
    fn new() -> Join {
        Join {
            ways: BTreeMap::new(),
            named: [false; PLACES],
            state: State::at_entry(),
            changes: 0,
        }
    }

    /// Makes `state` from `ways`, at `pc`. Whether it changed.
    fn update(&mut self, pc: usize) -> bool {
        /// A proof can be said with any of the names whose values share its atom, so their number
        /// may double with every name. To leave some out is safe: it allows less.
        const MOST_CANDIDATES: usize = 512;
        /// Of proofs that differ in the constant alone, those nearest 0 stay. In a loop that adds 8
        /// to a register each round makes another of its name, 8 less than the last one, and with
        /// a constant in it on the way in they all hold. One would do for the accesses
        /// (`PROOF_REACH`), the others are for the ways that prove a different one.
        const MOST_CONSTANTS: usize = 8;
        let name = |place: Place| atom(Origin::Merge, pc, place);
        let first = self.ways.values().next().expect("a join has a way there");
        let mut values = first.values;
        for (place, value) in values.iter_mut().enumerate() {
            self.named[place] |= value.terms().iter().any(|term| is_merge_at(term.0, pc))
                || self.ways.values().any(|way| way.values[place] != *value);
            if self.named[place] {
                *value = Form::of(name(place));
            }
        }
        let mut proofs = Vec::new();
        for way in self.ways.values() {
            let mut candidates = way.proofs.clone();
            for place in (0..PLACES).filter(|&place| self.named[place]) {
                // What was proven of the value, said of its name.
                let mine = way.values[place];
                for at in 0..candidates.len() {
                    if candidates.len() >= MOST_CANDIDATES.max(2 * way.proofs.len()) {
                        break;
                    }
                    let proof = candidates[at];
                    // Adding `times * (name - mine)`, which is 0. Each atom they share may say
                    // another `times`: rbx + 8 * rbp with rbp = rbx + 8 * rsp has rbx 9 times.
                    for &(atom, coefficient) in mine.terms() {
                        let shared = proof.terms().iter().find(|term| term.0 == atom);
                        let Some(times) = shared.and_then(|term| {
                            (term.1.checked_rem(coefficient)? == 0).then(|| term.1 / coefficient)
                        }) else {
                            continue;
                        };
                        let rest = proof.add(&mine, times.wrapping_neg());
                        let renamed = rest.add(&Form::of(name(place)), times);
                        // The values of a loop's names are often of each other: with a copy for
                        // each way to say the same there would be no end of them.
                        if !candidates.contains(&renamed) {
                            candidates.push(renamed);
                        }
                    }
                }
            }
            proofs.extend(candidates);
        }
        proofs.sort_by_key(Form::order);
        proofs.dedup();
        // However they were found, only what every way proves with its own values for the names is
        // true here. All names at once: in a loop those values can have the name's last ones in
        // them.
        proofs.retain(|proof| {
            !proof.is_unknown()
                && self.ways.values().all(|way| {
                    let mut there = Form::constant(proof.constant);
                    for &(atom, times) in proof.terms() {
                        let value = if is_merge_at(atom, pc) {
                            let place = (atom & 0xffff) as Place;
                            if !self.named[place] {
                                return false;
                            }
                            way.values[place]
                        } else {
                            Form::of(atom)
                        };
                        there = there.add(&value, times);
                    }
                    !there.is_unknown() && way.proves(&there)
                })
        });
        proofs.sort_by_key(|proof| (proof.terms, proof.constant.unsigned_abs(), proof.constant));
        let mut alike = (None, 0);
        proofs.retain(|proof| {
            if alike.0 != Some(proof.terms) {
                alike = (Some(proof.terms), 0);
            }
            alike.1 += 1;
            alike.1 <= MOST_CONSTANTS
        });
        proofs.sort_by_key(Form::order);
        let state = State {
            values,
            proofs,
            tested: None,
        };
        let changed = self.changes == 0 || self.state != state;
        self.changes += changed as usize;
        self.state = state;
        changed
    }
}

pub(crate) struct Block<'a> {
    pub addr: u64,
    pub compiled: &'a CompiledBlock,
    pub insns: &'a [Insn],
    pub addrs: &'a Addrs,
}

struct Checker<'a> {
    block: &'a Block<'a>,
    /// The largest each unknown can be.
    limits: BTreeMap<Atom, u64>,
    decoded: Vec<Option<Insn>>,
    join_at: BTreeSet<usize>,
    joins: BTreeMap<usize, Join>,
    work: Vec<usize>,
    /// Off until the states are final: a limit found too small is only right in the end.
    checking: bool,
    checked_accesses: usize,
}

/// The guest accesses in `block`, all of which are safe; panics if one may not be.
pub(crate) fn check(block: &Block) -> usize {
    let mut checker = Checker {
        block,
        limits: BTreeMap::new(),
        decoded: vec![None; block.compiled.code.len()],
        join_at: BTreeSet::new(),
        joins: BTreeMap::new(),
        work: Vec::new(),
        checking: false,
        checked_accesses: 0,
    };
    let sites = &block.compiled.fault_sites;
    if !sites.windows(2).all(|pair| pair[0].start < pair[1].start) {
        checker.fail(0, "the fault sites are not in order");
    }
    checker.find_joins();
    for entry in [0, block.compiled.body_offset as usize] {
        checker.flow_to(entry, ENTRY, &State::at_entry());
    }
    // The limits grow on the way and are no part of the states, so until a whole round changes
    // nothing.
    while !checker.work.is_empty() {
        while let Some(pc) = checker.work.pop() {
            checker.walk(pc);
        }
        for pc in checker.joins.keys().copied().collect::<Vec<_>>() {
            checker.walk(pc);
        }
    }
    checker.checking = true;
    for pc in checker.joins.keys().copied().collect::<Vec<_>>() {
        checker.walk(pc);
    }
    checker.work.clear();
    checker.checked_accesses
}

/// The host registers `insn` writes. The guest's instructions that the generator uses on the host,
/// too, or that the interpreter does for a block, are in here. `None` for one nobody looked at.
fn writes(insn: &Insn) -> Option<u16> {
    /// Of `Insn::op`, without its length; folds maps 5 and 6 on 1 and 2.
    const MAP_AND_OPCODE: u16 = 0x3ff;
    let register_form = insn.md == MODRM_MOD_REGISTER;
    if insn.evex {
        return match insn.op & MAP_AND_OPCODE {
            // cvt(t)ss2si, cvt(t)ss2usi and pextrw. What shares their opcodes writes a vector
            // register, for which this only says too much.
            0x12c | 0x12d | 0x178..=0x17d | 0x1c5 => Some(1 << (insn.reg & 15)),
            // movd, movq, pextr, extractps: to memory only the store
            0x17e | 0x314..=0x317 if register_form => Some(1 << (insn.rm & 15)),
            // The rest is for vector and mask registers alone, but for kmov, which is VEX.
            _ => Some(0),
        };
    }
    // Byte forms name ah, ch, dh and bh by the numbers of rsp to rdi.
    let exchanges_bytes = matches!(insn.op, 0x86 | 0x1b0 | 0x1c0);
    let size = if exchanges_bytes { 1 } else { insn.opsize };
    let bit = |register| 1u16 << lower::named_register(insn, register, size).0;
    let rm = if register_form { bit(insn.rm) } else { 0 };
    let reg = bit(insn.reg);
    let count = if insn.rep != 0 { 1u16 << RCX } else { 0 };
    const RAX_RDX: u16 = 1 << RAX | 1 << RDX;
    match insn.op & !VEX_OP_FLAG {
        // cmpxchg, xadd, xchg, cmpxchg16b
        0x1b0 | 0x1b1 => Some(rm | 1 << RAX),
        0x1c0 | 0x1c1 | 0x86 | 0x87 => Some(rm | reg),
        0x1c7 if insn.reg & 7 == 1 => Some(RAX_RDX),
        // bt and its kind
        0x1ba if insn.reg & 7 == 4 => Some(0),
        0x1ba | 0x1ab | 0x1b3 | 0x1bb => Some(rm),
        // cvt(t)ss2si, movmsk, pmovmskb, pextrw
        0x12c | 0x12d | 0x150 | 0x1d7 | 0x1c5 => Some(reg),
        // movd, movq, pextr, extractps
        0x17e if insn.rep != REPE => Some(rm),
        0x314..=0x317 => Some(rm),
        0x110..=0x117 | 0x128..=0x12b | 0x12e | 0x12f | 0x16e => Some(0),
        // rdfsbase and rdgsbase. Else ldmxcsr, stmxcsr, the fences and the like
        0x1ae if insn.rep == REPE && insn.reg & 7 < 2 => Some(rm),
        0x1ae => Some(0),
        // swapgs exchanges two bases, the others write RFLAGS.AC
        0x101 if matches!(insn.modrm, MODRM_SWAPGS | MODRM_CLAC | MODRM_STAC) => Some(0),
        // With memory: sgdt, sidt, lgdt, lidt, smsw, lmsw and invlpg
        0x101 if !register_form => Some(0),
        // rdtsc, cpuid
        0x131 => Some(RAX_RDX),
        0x1a2 => Some(RAX_RDX | 1 << RCX | 1 << RBX),
        // pushfq, popfq; hlt, cmc, clc, stc, cli, sti, cld, std
        0x9c | 0x9d => Some(1 << RSP),
        0xf4 | 0xf5 | 0xf8..=0xfd => Some(0),
        // xchg with rax, and pop to memory or a register
        0x91..=0x97 => Some(1 << RAX | 1 << (insn.op as u8 & 7 | (insn.rex & 1) << 3)),
        0x8f if insn.reg & 7 == 0 => Some(1 << RSP | rm),
        // shld, shrd, lahf, crc32 and movbe
        0x1a4 | 0x1a5 | 0x1ac | 0x1ad => Some(rm),
        0x9f => Some(1 << RAX),
        0x9e => Some(0),
        0x2f0 | 0x2f1 => Some(if insn.op == 0x2f1 && insn.rep != REPNE {
            rm
        } else {
            reg
        }),
        // pinsrb, insertps and pinsrd, vinserti128, vextractf128 and vextracti128, vcvtps2ph,
        // pclmulqdq, sha1rnds4, aeskeygenassist: to a vector register or memory
        0x320 | 0x321 | 0x322 | 0x338 | 0x318 | 0x319 | 0x339 | 0x31d => Some(0),
        0x344 | 0x3cc | 0x3df => Some(0),
        // kmov to a mask. Without the prefix it is setb.
        0x192 if insn.vex => Some(0),
        // kmov from a mask to a general register, kortest and ktest
        0x193 if insn.vex => Some(1 << insn.reg),
        0x198 | 0x199 if insn.vex => Some(0),
        // vperm2f128 and vperm2i128
        0x306 | 0x346 if insn.vex => Some(0),
        // movs and cmps, stos and scas, lods
        0xa4..=0xa7 => Some(count | 1 << RSI | 1 << RDI),
        0xaa | 0xab | 0xae | 0xaf => Some(count | 1 << RDI),
        0xac | 0xad => Some(1 << RAX | count | 1 << RSI),
        // xchg r8, rax: `written_registers` takes every 0x90 for a nop
        0x90 if insn.rex & 1 != 0 => Some(1 << RAX | 1 << R8),
        // mul, imul, div and idiv of a byte leave rdx alone: product, quotient and remainder are
        // in ax
        0xf6 if insn.reg & 7 >= 4 => Some(1 << RAX),
        // mov from a control register, whose ModRM names a general register whatever mod says
        0x120 => Some(1 << insn.rm),
        0x122 => Some(0),
        0x152 | 0x153 => Some(0),
        0xc9 => Some(1 << RSP | 1 << RBP),
        _ => written_registers(insn),
    }
}

impl Checker<'_> {
    fn fail(&self, pc: usize, problem: &str) -> ! {
        let code = &self.block.compiled.code;
        let guest: Vec<_> = self
            .block
            .insns
            .iter()
            .map(|insn| format!("{:x}", insn.op))
            .collect();
        // Taken to write every register if the interpreter runs them.
        let unlisted = self
            .block
            .insns
            .iter()
            .filter(|insn| writes(insn).is_none());
        let unlisted: BTreeSet<_> = unlisted.map(|insn| (insn.op, insn.reg & 7)).collect();
        let bytes: Vec<_> = code.iter().map(|byte| format!("{byte:02x}")).collect();
        panic!(
            "direct block: {problem} at host offset {pc:#x}\nguest opcodes: {}, not in \
             `writes`: {unlisted:x?}\nfault sites: {:x?}\n\
             host code: {}",
            guest.join(" "),
            self.block.compiled.fault_sites,
            bytes.join(" ")
        );
    }

    fn decode(&mut self, pc: usize) -> Insn {
        if let Some(Some(insn)) = self.decoded.get(pc) {
            return *insn;
        }
        match decode(&self.block.compiled.code[pc..]) {
            Ok(insn) => {
                self.decoded[pc] = Some(insn);
                insn
            }
            Err(_) => self.fail(pc, "an instruction the decoder does not know"),
        }
    }

    /// Where a relative jump or call goes: inside the block, or an absolute address.
    fn target(&self, pc: usize, insn: &Insn) -> Result<usize, u64> {
        let offset = (pc + insn.len as usize) as i64 + insn.imm;
        match usize::try_from(offset) {
            Ok(offset) if offset < self.block.compiled.code.len() => Ok(offset),
            _ => Err(self.block.addr.wrapping_add_signed(offset)),
        }
    }

    /// Where the jump at `pc` goes once `Jit::install` has filled in its link slot, if that is into
    /// this block. The compiled code has 0 there still, a jump to the next instruction, and a
    /// round of `Gen::vector_loop` seems to end the loop.
    fn loop_target(&self, pc: usize, insn: &Insn) -> Option<usize> {
        let links = self.block.compiled.links.iter();
        links
            .filter_map(|link| match link.entry {
                LinkEntry::Loop(target) => Some((link.code_offset as usize, target as usize)),
                LinkEntry::Checked | LinkEntry::Body => None,
            })
            .find(|(slot, _)| (pc..pc + insn.len as usize).contains(&(slot + LINK_WORD_OFFSET)))
            .map(|(_, target)| target)
    }

    /// The place in the block whose address the instruction at `pc` makes, which is a return
    /// landing: the ret that takes it comes from generated code, with an entry's state.
    fn landing(&self, pc: usize, insn: &Insn) -> Option<usize> {
        let at = (pc + insn.len as usize) as i64 + insn.disp;
        (insn.op == 0x8d && insn.rip_rel)
            .then_some(at as usize)
            .filter(|&at| at < self.block.compiled.code.len())
    }

    fn find_joins(&mut self) {
        let sites = &self.block.compiled.fault_sites;
        let recoveries = sites.iter().map(|site| site.recovery as usize);
        let mut work: Vec<usize> = recoveries.collect();
        work.extend([0, self.block.compiled.body_offset as usize]);
        let mut seen = BTreeSet::new();
        self.join_at.extend(&work);
        while let Some(mut pc) = work.pop() {
            while seen.insert(pc) {
                let insn = self.decode(pc);
                let jump = is_jump(&insn).then(|| self.target(pc, &insn).ok());
                let others = [self.loop_target(pc, &insn), self.landing(pc, &insn)];
                for target in others.into_iter().chain(jump).flatten() {
                    self.join_at.insert(target);
                    work.push(target);
                }
                if ends_flow(&insn) {
                    break;
                }
                pc += insn.len as usize;
            }
        }
    }

    /// `from` tells the way there from the others.
    fn flow_to(&mut self, pc: usize, from: usize, state: &State) {
        assert!(self.join_at.contains(&pc));
        let mut state = state.clone();
        state.forget_unused_proofs();
        let join = self.joins.entry(pc).or_insert_with(Join::new);
        if join.ways.get(&from) == Some(&state) {
            return;
        }
        join.ways.insert(from, state);
        if join.update(pc) {
            const ENDLESS: usize = 10_000;
            if self.checking || join.changes > ENDLESS {
                self.fail(pc, "the states have no fixpoint");
            }
            self.work.push(pc);
        }
    }

    fn walk(&mut self, mut pc: usize) {
        let mut state = self.joins[&pc].state.clone();
        loop {
            let insn = self.decode(pc);
            self.step(pc, &insn, &mut state);
            if ends_flow(&insn) {
                return;
            }
            let from = pc;
            pc += insn.len as usize;
            if self.join_at.contains(&pc) {
                self.flow_to(pc, from | NEXT, &state);
                return;
            }
        }
    }

    /// The value of host register `register`, which gets a name if it has none.
    fn read(&mut self, pc: usize, state: &mut State, register: u8) -> Form {
        let value = state.values[register as usize];
        if !value.is_unknown() {
            return value;
        }
        let named = state.define(atom(Origin::Read, pc, register as usize));
        state.values[register as usize] = named;
        named
    }

    fn write(
        &mut self,
        pc: usize,
        state: &mut State,
        register: u8,
        value: Option<Form>,
        limit: u64,
    ) {
        let value = match value {
            Some(value) if !value.is_unknown() => value,
            _ => {
                let atom = atom(Origin::Register, pc, register as usize);
                let known = self.limits.entry(atom).or_insert(limit);
                *known = limit.max(*known);
                state.define(atom)
            }
        };
        state.values[register as usize] = value;
    }

    /// The largest `form` can be, if it is a sum that cannot wrap.
    fn limit(&self, form: &Form) -> u64 {
        let mut sum = u64::try_from(form.constant).ok();
        for (atom, coefficient) in form.terms() {
            let limit = self.limits.get(atom).copied();
            sum = sum.and_then(|sum| {
                let coefficient = u64::try_from(*coefficient).ok()?;
                sum.checked_add(limit?.checked_mul(coefficient)?)
            });
        }
        sum.unwrap_or(u64::MAX)
    }

    fn address(&mut self, pc: usize, insn: &Insn, state: &mut State) -> Form {
        if insn.seg <= 5 && insn.seg >= 4 || insn.addr32 {
            self.fail(pc, "an address with a segment or size prefix");
        }
        if insn.evex {
            self.fail(pc, "an EVEX memory operand, whose displacement is scaled");
        }
        if insn.rip_rel {
            let next = self.block.addr + (pc + insn.len as usize) as u64;
            return Form::of(CODE_POINTER).plus(next.wrapping_add_signed(insn.disp) as i64);
        }
        let mut address = Form::constant(insn.disp);
        if insn.base != NO_REG {
            address = address.add(&self.read(pc, state, insn.base), 1);
        }
        if insn.index != NO_REG {
            address = address.add(&self.read(pc, state, insn.index), 1 << insn.scale);
        }
        address
    }

    /// Checks an access to `address` by the instruction at `pc`. Which byte of the frame or of
    /// `Cpu` it is at, if one of those.
    fn access(
        &mut self,
        pc: usize,
        length: u8,
        address: &Form,
        bytes: i64,
        stores: bool,
        state: &State,
    ) -> Option<(Atom, i64)> {
        let pointers = address
            .terms()
            .iter()
            .filter(|term| POINTERS.contains(&term.0));
        let pointers: Vec<_> = pointers.copied().collect();
        if let [(pointer, 1)] = pointers[..] {
            let offset = address.add(&Form::of(pointer), -1);
            if pointer == CODE_POINTER {
                // The block's literals, and the masks in its prologue by an index in bounds.
                let first = offset.constant as u64;
                let varying = self.limit(&offset.plus(offset.constant.wrapping_neg()));
                let last = first.checked_add(varying);
                let last = last.and_then(|last| last.checked_add(bytes as u64));
                let code = self.block.addr;
                let masks = self.block.addrs.opmask_expansion.unwrap_or(0);
                let inside = [
                    (code, self.block.compiled.code.len()),
                    (masks, size_of_val(&OPMASK_EXPANSION)),
                ]
                .into_iter()
                .any(|(start, size)| {
                    first >= start && last.is_some_and(|last| last <= start + size as u64)
                });
                if self.checking && (stores || !inside) {
                    self.fail(pc, "a bad access to the code");
                }
                return None;
            }
            // `pushfq` below the frame.
            const RED: i64 = 64;
            let (low, size) = match pointer {
                FRAME_POINTER => (-RED, FRAME as i64),
                CPU_POINTER => (0, size_of::<Cpu>() as i64),
                TLB_POINTER => (
                    0,
                    (TLB_EXEC_OFFSET + TLB_ENTRIES_PER_MODE * size_of::<TlbEntry>()) as i64,
                ),
                RETURN_RING_POINTER => (0, (RETURN_RING_ENTRIES * size_of::<ReturnEntry>()) as i64),
                JUMP_CACHE_POINTER => (0, 1 << (JUMP_CACHE_BITS + JUMP_ENTRY_SHIFT as usize)),
                _ => self.fail(pc, "an access through a pointer no block uses"),
            };
            let constant = offset.constant;
            let varying = self.limit(&offset.plus(constant.wrapping_neg()));
            let last = i64::try_from(varying)
                .ok()
                .and_then(|varying| varying.checked_add(constant)?.checked_add(bytes));
            if self.checking && (constant < low || last.is_none_or(|last| last > size)) {
                self.fail(pc, &format!("an access out of bounds, {address:x?}"));
            }
            if pointer == TLB_POINTER && stores {
                self.fail(pc, "a store to the TLB");
            }
            if !matches!(pointer, FRAME_POINTER | CPU_POINTER) {
                return None;
            }
            if stores && offset.count != 0 {
                self.fail(pc, "a store to an unknown field");
            }
            return (offset.count == 0).then_some((pointer, offset.constant));
        }
        let sites = &self.block.compiled.fault_sites;
        let site = sites.iter().find(|site| site.start as usize == pc).copied();
        let Some(site) = site else {
            self.fail(
                pc,
                &format!("a guest access that is no fault site, {address:x?}"),
            );
        };
        if site.end <= site.start || site.end as usize > pc + length as usize {
            self.fail(pc, "a fault site that is not its instruction");
        }
        self.flow_to(site.recovery as usize, pc | FAULT, state);
        if self.checking {
            self.checked_accesses += 1;
            if !pointers.is_empty() || !state.allows(address, bytes) {
                self.fail(
                    pc,
                    &format!("an unproven access, {address:x?} with {:x?}", state.proofs),
                );
            }
        }
        None
    }

    fn step(&mut self, pc: usize, insn: &Insn, state: &mut State) {
        let tested = state.tested.take();
        if is_jump(insn) {
            if let Some(target) = self.loop_target(pc, insn) {
                self.flow_to(target, pc, state);
            }
            let target = self.target(pc, insn);
            match target {
                Ok(target) => self.flow_to(target, pc, state),
                Err(address) => {
                    let addrs = self.block.addrs;
                    if insn.op != 0xe9
                        || ![addrs.exit_ok, addrs.exit_fail, addrs.chain].contains(&address)
                    {
                        self.fail(pc, "a jump out of the block to somewhere unknown");
                    }
                }
            }
            if matches!(insn.op, 0x78 | 0x188)
                && let Some(tested) = tested
            {
                state.proofs.push(tested);
            }
            return;
        }
        if insn.op == 0xe8 {
            self.call(pc, insn, state);
            return;
        }
        if ends_flow(insn) {
            // An indirect jump, whose target generated code or Rust wrote.
            if insn.op == 0xff && insn.md != MODRM_MOD_REGISTER {
                let address = self.address(pc, insn, state);
                self.access(pc, insn.len, &address, 8, false, state);
            }
            return;
        }
        let register_form = !insn.has_modrm || insn.md == MODRM_MOD_REGISTER;
        let string = matches!(insn.op, 0xa4 | 0xa5 | 0xaa | 0xab);
        if string {
            for (register, used, stores) in [(RSI, insn.op < 0xa6, false), (RDI, true, true)] {
                if used {
                    // Upwards from a guest address there is nothing else before the hole.
                    let address = self.read(pc, state, register);
                    self.access(pc, insn.len, &address, 8, stores, state);
                }
            }
        }
        const UNSUPPORTED: [u16; 14] = [
            0xa0, 0xa1, 0xa2, 0xa3, 0xa6, 0xa7, 0xac, 0xad, 0xae, 0xaf, 0xc8, 0xc9, 0xd7, 0x1f7,
        ];
        if UNSUPPORTED.contains(&insn.op) {
            self.fail(pc, "an instruction with a memory operand nobody checks");
        }
        let address = (!register_form).then(|| self.address(pc, insn, state));
        let nop = insn.op == 0x11f;
        let mut accessed = None;
        // What a followed field held before the instruction.
        let mut held = Form::of(TOP);
        if let Some(address) = &address
            && insn.op != 0x8d
            && !nop
        {
            let access = operand_access(insn);
            let whole = if insn.evex {
                16 << insn.evex_ll
            } else if insn.vex_l {
                32
            } else {
                16
            };
            let bytes = access.map_or(if insn.op < 0x100 { 8 } else { whole }, |access| {
                access.size as i64
            });
            let stores = access.is_none_or(|access| access.stores) && !is_load(insn);
            accessed = self.access(pc, insn.len, address, bytes, stores, state);
            if let Some(place) = place_at(accessed) {
                held = state.values[place];
            }
            if stores && let Some((region, offset)) = accessed {
                for (place, value) in state.values.iter_mut().enumerate().skip(GUEST_PLACES) {
                    let (held, at) = field(place);
                    if held == region && at < offset + bytes && offset < at + 8 {
                        *value = Form::of(TOP);
                    }
                }
            }
        }
        let place = place_at(accessed);
        let wide = insn.opsize == 8;
        let source = |checker: &mut Self, state: &mut State| {
            if register_form {
                Some(checker.read(pc, state, insn.rm))
            } else {
                None
            }
        };
        const MASK32: u64 = u32::MAX as u64;
        let result_limit = if wide { u64::MAX } else { MASK32 };
        let opcode_register = insn.op as u8 & 7 | (insn.rex & 1) << 3;
        match insn.op {
            0x89 if wide || register_form && insn.opsize == 4 => {
                let value = self.read(pc, state, insn.reg);
                if let Some(place) = place {
                    state.values[place] = value;
                } else if register_form {
                    self.move_to(pc, state, insn.rm, value, wide);
                }
            }
            0x8b if insn.opsize >= 4 => {
                let value = match (register_form, place) {
                    (true, _) => source(self, state).unwrap(),
                    (_, Some(place)) if wide => {
                        if state.values[place].is_unknown() {
                            state.values[place] = state.define(atom(Origin::Read, pc, 0x20));
                        }
                        state.values[place]
                    }
                    _ => Form::of(TOP),
                };
                self.move_to(pc, state, insn.reg, value, wide);
            }
            0xb8..=0xbf if insn.opsize >= 4 => {
                let value = if wide {
                    insn.imm
                } else {
                    insn.imm as u32 as i64
                };
                state.values[opcode_register as usize] = Form::constant(value);
            }
            0xc7 if register_form && insn.opsize >= 4 => {
                let value = if wide {
                    insn.imm
                } else {
                    insn.imm as u32 as i64
                };
                state.values[insn.rm as usize] = Form::constant(value);
            }
            0xc7 if wide => {
                if let Some(place) = place {
                    state.values[place] = Form::constant(insn.imm);
                }
            }
            0x8d => {
                if let Some(landing) = self.landing(pc, insn) {
                    self.flow_to(landing, ENTRY, &State::at_entry());
                }
                let value = address.filter(|_| wide);
                self.write(pc, state, insn.reg, value, result_limit);
            }
            0x01 | 0x03 | 0x29 | 0x2b if wide && (register_form || insn.op & 2 != 0) => {
                let (to, from) = if insn.op & 2 == 0 {
                    (insn.rm, insn.reg)
                } else {
                    (insn.reg, insn.rm)
                };
                let value = register_form.then(|| {
                    let from = self.read(pc, state, from);
                    let sign = if insn.op < 0x20 { 1 } else { -1 };
                    self.read(pc, state, to).add(&from, sign)
                });
                self.write(pc, state, to, value, u64::MAX);
            }
            // The generator's `add` and the like of a guest register that is only in `Cpu`.
            0x81 | 0x83 if matches!(insn.reg & 7, 0 | 5) && wide && place.is_some() => {
                let sign = if insn.reg & 7 == 0 { 1 } else { -1 };
                state.values[place.unwrap()] = held.plus(insn.imm.wrapping_mul(sign));
            }
            0xff if insn.reg & 7 < 2 && wide && place.is_some() => {
                let step = if insn.reg & 7 == 0 { 1 } else { -1 };
                state.values[place.unwrap()] = held.plus(step);
            }
            0x01 | 0x29 if wide && place.is_some() => {
                let from = self.read(pc, state, insn.reg);
                let sign = if insn.op < 0x20 { 1 } else { -1 };
                state.values[place.unwrap()] = held.add(&from, sign);
            }
            0x81 | 0x83 if register_form && matches!(insn.reg & 7, 0 | 5) && wide => {
                let sign = if insn.reg & 7 == 0 { 1 } else { -1 };
                let value = self
                    .read(pc, state, insn.rm)
                    .plus(insn.imm.wrapping_mul(sign));
                self.write(pc, state, insn.rm, Some(value), u64::MAX);
            }
            0x81 | 0x83 if register_form && insn.reg & 7 == 4 && insn.opsize >= 4 => {
                let mask = if wide {
                    insn.imm as u64
                } else {
                    insn.imm as u32 as u64
                };
                let before = self.read(pc, state, insn.rm);
                self.write(pc, state, insn.rm, None, mask.min(self.limit(&before)));
            }
            0xff if register_form && insn.reg & 7 < 2 && wide => {
                let step = if insn.reg & 7 == 0 { 1 } else { -1 };
                let value = self.read(pc, state, insn.rm).plus(step);
                self.write(pc, state, insn.rm, Some(value), u64::MAX);
            }
            0xc1 if register_form && matches!(insn.reg & 7, 4 | 5) && insn.opsize >= 4 => {
                let value = self.read(pc, state, insn.rm);
                let limit = self.limit(&value).min(result_limit);
                let count = insn.imm as u32 & if wide { 63 } else { 31 };
                if insn.reg & 7 == 5 {
                    self.write(pc, state, insn.rm, None, limit >> count);
                } else {
                    let limit = if limit.leading_zeros() >= count {
                        (limit << count).min(result_limit)
                    } else {
                        result_limit
                    };
                    let value = wide.then(|| value.scaled(1 << count));
                    self.write(pc, state, insn.rm, value, limit);
                }
            }
            0x31 | 0x33 if register_form && insn.rm == insn.reg && insn.opsize >= 4 => {
                state.values[insn.rm as usize] = Form::constant(0);
            }
            0x33 if wide && insn.reg == TLB_BASE => {
                let active_base = (CPU_POINTER, TLB_ACTIVE_BASE as i64);
                let biased = self.read(pc, state, insn.reg).as_constant() == Some(HOST_BIAS as i64)
                    && accessed == Some(active_base);
                if !biased {
                    self.fail(pc, "the TLB base is not a biased one");
                }
                state.values[TLB_BASE as usize] = Form::of(TLB_POINTER);
            }
            0x85 if register_form && insn.rm == insn.reg && wide => {
                state.tested = Some(self.read(pc, state, insn.rm));
            }
            0x87 if register_form && wide => {
                let (first, second) = (
                    self.read(pc, state, insn.rm),
                    self.read(pc, state, insn.reg),
                );
                state.values[insn.rm as usize] = second;
                state.values[insn.reg as usize] = first;
            }
            0x1b6 => self.write(pc, state, insn.reg, None, u8::MAX as u64),
            0x1b7 => self.write(pc, state, insn.reg, None, u16::MAX as u64),
            0x50..=0x57 | 0x9c => {
                let below = self.read(pc, state, RSP).plus(-8);
                self.access(pc, insn.len, &below, 8, true, state);
                state.values[RSP as usize] = below;
            }
            0x58..=0x5f | 0x9d => {
                let at = self.read(pc, state, RSP);
                self.access(pc, insn.len, &at, 8, false, state);
                if insn.op != 0x9d {
                    self.write(pc, state, opcode_register, None, u64::MAX);
                }
                state.values[RSP as usize] = at.plus(8);
            }
            _ => {
                let Some(written) = writes(insn) else {
                    self.fail(pc, &format!("an unlisted instruction, op {:x}", insn.op));
                };
                for register in 0..16 {
                    if written >> register & 1 != 0 {
                        let limit = if insn.opsize == 4 && !insn.vex {
                            MASK32
                        } else {
                            u64::MAX
                        };
                        self.write(pc, state, register, None, limit);
                    }
                }
            }
        }
        let fixed = [(RSP, FRAME_POINTER), (TLB_BASE, TLB_POINTER)];
        for (register, pointer) in fixed {
            let value = state.values[register as usize];
            if self.checking
                && !value.mentions(pointer)
                && value.as_constant() != Some(HOST_BIAS as i64)
            {
                self.fail(pc, "a fixed register lost its value");
            }
        }
    }

    fn move_to(&mut self, pc: usize, state: &mut State, register: u8, value: Form, wide: bool) {
        let limit = self.limit(&value);
        let whole = wide || limit <= u32::MAX as u64;
        let limit = if wide {
            limit
        } else {
            limit.min(u32::MAX as u64)
        };
        self.write(pc, state, register, whole.then_some(value), limit);
    }

    fn call(&mut self, pc: usize, insn: &Insn, state: &mut State) {
        let addrs = self.block.addrs;
        let Err(stub) = self.target(pc, insn) else {
            self.fail(pc, "a call inside the block");
        };
        if stub == addrs.arm_float {
            return;
        }
        if stub == addrs.flags {
            for register in [RAX, RCX, RDX, RSI, R8] {
                self.write(pc, state, register, None, u64::MAX);
            }
            return;
        }
        if stub != addrs.pinned_call && stub != addrs.pure_call {
            self.fail(pc, "a call of something else than the stubs");
        }
        let function = state.values[RAX as usize].as_constant().map(|at| at as u64);
        let accesses = [addrs.ld, addrs.st, addrs.ld_stack, addrs.st_stack];
        let arguments = match function {
            Some(function) if function == addrs.exec => 2,
            Some(function) if accesses.contains(&function) => 3,
            Some(function) if function == addrs.whole_vector => 3,
            Some(function) if [addrs.cond, addrs.rotate_flags, addrs.sti].contains(&function) => 1,
            Some(function)
                if [addrs.materialize_flags, addrs.rdtsc, addrs.pause].contains(&function) =>
            {
                0
            }
            _ => self.fail(pc, "a call of an unknown helper"),
        };
        for &register in &ARGS[1..][..arguments] {
            let value = state.values[register as usize];
            let code = self.block.addr..self.block.addr + self.block.compiled.code.len() as u64;
            let constant = value.as_constant();
            if value.terms().iter().any(|term| POINTERS.contains(&term.0))
                || constant.is_some_and(|value| code.contains(&(value as u64)))
                || value.is_unknown()
            {
                self.fail(
                    pc,
                    &format!("a helper argument is the VM's pointer or unknown, {value:x?}"),
                );
            }
        }
        let instruction = state.values[ARGS[1] as usize];
        let kept = [RSP, CPU, TLB_BASE];
        for register in 0..16u8 {
            if !kept.contains(&register) && PINNED.iter().all(|pinned| pinned.1 != register) {
                self.write(pc, state, register, None, u64::MAX);
            }
        }
        if function == Some(addrs.exec) {
            self.interpret(pc, instruction, state);
        }
    }

    /// `helper_exec` ran an instruction of the block and it did not fault.
    fn interpret(&mut self, pc: usize, instruction: Form, state: &mut State) {
        let insns = self.block.insns;
        let at = instruction.as_constant().map(|at| at as u64);
        let index = at.and_then(|at| {
            insns
                .iter()
                .position(|insn| insn as *const Insn as u64 == at)
        });
        let Some(index) = index else {
            self.fail(pc, "the interpreter gets no instruction of the block");
        };
        let insn = &insns[index];
        let written = writes(insn).unwrap_or(u16::MAX);
        let step = constant_step(insn);
        for guest in 0..16u8 {
            if written >> guest & 1 == 0 {
                continue;
            }
            let place = match PINNED.iter().find(|pinned| pinned.0 == guest) {
                Some(&(_, host)) => host as Place,
                None => GUEST_PLACES + guest as Place,
            };
            let before = state.values[place];
            let after = match step {
                Some((stepped, step)) if stepped == guest && !before.is_unknown() => {
                    before.plus(step)
                }
                _ => state.define(atom(Origin::Interpreter, pc, guest as usize)),
            };
            state.values[place] = after;
        }
        if chains_after(insn) {
            // The privilege level may have changed, and with it `Cpu::tlb_active_base`.
            state.values[TLB_BASE as usize] = Form::constant(HOST_BIAS as i64);
        }
    }
}

/// Instructions with a memory operand that `operand_access` does not list and that only read it.
fn is_load(insn: &Insn) -> bool {
    match insn.op & !VEX_OP_FLAG {
        0x81 | 0x83 | 0x80 => insn.reg & 7 == ALU_CMP,
        0x1ba => insn.reg & 7 == 4,
        0x1ae => insn.reg & 7 == 2,
        0x110 | 0x128 | 0x12a..=0x12d | 0x12e | 0x12f | 0x150..=0x176 | 0x1c2 | 0x1c4 | 0x1c6 => {
            true
        }
        0x1d0..=0x1d5 | 0x1d8..=0x1e6 | 0x1e8..=0x1ff | 0x200..=0x2ef => true,
        // andn, the blsr group, bzhi, pext and pdep, mulx, and the shifts with the count in vvvv
        0x2f2 | 0x2f3 | 0x2f5..=0x2f7 => insn.vex,
        0x300..=0x313 | 0x318..=0x3ff => insn.op & 0xff != 0x19 && insn.op & 0xff != 0x39,
        0x17e => insn.rep == REPE,
        _ => false,
    }
}

fn is_jump(insn: &Insn) -> bool {
    matches!(insn.op, 0x70..=0x7f | 0x180..=0x18f | 0xe0..=0xe3 | 0xe9 | 0xeb)
}

fn ends_flow(insn: &Insn) -> bool {
    matches!(insn.op, 0xe9 | 0xeb | 0xc3 | 0xcc)
        || insn.op == 0x10b
        || insn.op == 0xff && matches!(insn.reg & 7, 4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jit::arch;

    const PROLOGUE: u64 = 0x7000_0000_0000;
    const RIP: u64 = 0x40_0000;
    /// mov rax, [rdi]; mov rcx, [rdi+8]; hlt
    const TWO_LOADS: &[u8] = &[0x48, 0x8b, 0x07, 0x48, 0x8b, 0x4f, 0x08, 0xf4];

    /// Checks `code`'s direct block after `damage` changed it.
    fn check_damaged(code: &[u8], damage: impl FnOnce(&mut CompiledBlock)) -> usize {
        let prologue = arch::direct_prologue(PROLOGUE);
        let addrs = arch::direct_addrs(&prologue, true);
        let addr = PROLOGUE + prologue.code.len().next_multiple_of(16) as u64;
        let (mut insns, mut rips, mut at) = (Vec::new(), Vec::new(), 0);
        while at < code.len() {
            let insn = decode(&code[at..]).unwrap();
            rips.push(RIP + at as u64);
            at += insn.len as usize;
            insns.push(insn);
        }
        let mut compiled = arch::compile_block(
            addr,
            &addrs,
            &insns,
            &rips,
            RIP + at as u64,
            false,
            false,
            false,
            false,
            &|_| None,
            &mut Default::default(),
        );
        damage(&mut compiled);
        check(&Block {
            addr,
            compiled: &compiled,
            insns: &insns,
            addrs: &addrs,
        })
    }

    fn replace_first(compiled: &mut CompiledBlock, old: &[u8], new: &[u8]) {
        assert_eq!(old.len(), new.len());
        let mut windows = compiled.code.windows(old.len());
        let at = windows.position(|window| window == old).unwrap();
        compiled.code[at..][..new.len()].copy_from_slice(new);
    }

    const JS: &[u8] = &[0x0f, 0x88];
    const JNS: &[u8] = &[0x0f, 0x89];

    #[test]
    fn one_check_covers_both_loads_through_a_register() {
        let accesses = check_damaged(TWO_LOADS, |compiled| {
            let checks = compiled.code.windows(2).filter(|window| *window == JS);
            assert_eq!(checks.count(), 1);
            assert_eq!(compiled.fault_sites.len(), 2);
        });
        assert_eq!(accesses, 2);
    }

    /// rbx is in the address twice, itself and in rbp, and the join behind the first store names
    /// rbp.
    #[test]
    fn one_check_covers_both_stores_through_registers_made_of_each_other() {
        // jle over the push; push rbp; mov rbp, rsp; lea rbp, [rbx + rbp * 8];
        // mov [rbx + rbp * 8 + 0x52], r14; mov [rbx + rbp * 8 + 0xd0], rcx; hlt
        let stores: &[u8] = &[
            0x7e, 0x01, 0x55, 0x48, 0x89, 0xe5, 0x48, 0x8d, 0x2c, 0xeb, 0x4c, 0x89, 0x74, 0xeb,
            0x52, 0x48, 0x89, 0x8c, 0xeb, 0xd0, 0, 0, 0, 0xf4,
        ];
        assert_eq!(check_damaged(stores, |_| {}), 3);
    }

    /// The later rounds of the loop come with a constant rsp, which has a name in the joins.
    #[test]
    fn one_check_covers_the_accesses_through_a_constant_with_a_name() {
        // again: mov r15d, [r8 - 0x30]; pop r15; vmovdqu [rsp + 0x28], ymm1; jns over the mov;
        // mov esp, 0x40015fd8; jno again; hlt
        let stores: &[u8] = &[
            0x45, 0x8b, 0x78, 0xd0, 0x41, 0x5f, 0xc4, 0xe1, 0x7e, 0x7f, 0x4c, 0x24, 0x28, 0x79,
            0x05, 0xbc, 0xd8, 0x5f, 1, 0x40, 0x71, 0xea, 0xf4,
        ];
        assert!(check_damaged(stores, |_| {}) >= 2);
    }

    #[test]
    #[should_panic(expected = "an unproven access")]
    fn an_address_with_bit_63_set_is_refused() {
        check_damaged(TWO_LOADS, |compiled| replace_first(compiled, JS, JNS));
    }

    #[test]
    #[should_panic(expected = "direct block")]
    fn an_access_without_a_fault_site_is_refused() {
        check_damaged(TWO_LOADS, |compiled| {
            compiled.fault_sites.pop();
        });
    }

    #[test]
    #[should_panic(expected = "direct block")]
    fn a_fault_site_that_misses_its_first_byte_is_refused() {
        check_damaged(TWO_LOADS, |compiled| compiled.fault_sites[0].start += 1);
    }

    #[test]
    #[should_panic(expected = "direct block")]
    fn a_pointer_of_the_vm_in_a_second_argument_is_refused() {
        // mov rsi, rdx; mov rsi, rbx: the slow path's address, and `Cpu` in its place.
        let (address, cpu) = (&[0x48, 0x89, 0xd6], &[0x48, 0x89, 0xde]);
        check_damaged(TWO_LOADS, |compiled| replace_first(compiled, address, cpu));
    }

    #[test]
    #[should_panic(expected = "an unproven access")]
    fn a_check_of_another_register_is_refused() {
        // mov rax, [rdi]; mov rcx, [rsi]; hlt
        let code = &[0x48, 0x8b, 0x07, 0x48, 0x8b, 0x0e, 0xf4];
        check_damaged(code, |compiled| {
            let second = compiled.code.windows(2).rposition(|window| window == JS);
            compiled.code[second.unwrap() + 1] = JNS[1];
        });
    }

    /// 1: mov rax, [rbx + rdx * 8]; sub rdx, 0xffffff8; sub ecx, 1; jnz 1b; hlt
    const STEPPING_LOOP: &[u8] = &[
        0x48, 0x8b, 0x04, 0xd3, 0x48, 0x81, 0xea, 0xf8, 0xff, 0xff, 0x0f, 0x83, 0xe9, 0x01, 0x75,
        0xf0, 0xf4,
    ];

    /// The offsets where `compiled`'s loops go on.
    fn loop_entries(compiled: &mut CompiledBlock) -> Vec<&mut u32> {
        let entries = compiled.links.iter_mut().map(|link| &mut link.entry);
        entries
            .filter_map(|entry| match entry {
                LinkEntry::Loop(target) => Some(target),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn a_loops_later_rounds_have_a_check_of_their_own() {
        let accesses = check_damaged(STEPPING_LOOP, |compiled| {
            assert_eq!(loop_entries(compiled).len(), 1);
        });
        assert_eq!(accesses, 2);
    }

    /// Only the link, which the code does not have yet, leads to the access unchecked.
    #[test]
    #[should_panic(expected = "an unproven access")]
    fn a_loop_that_goes_on_past_its_check_is_refused() {
        check_damaged(STEPPING_LOOP, |compiled| {
            let start = *loop_entries(compiled)[0];
            let mut later_rounds = compiled.code[start as usize..].windows(2);
            let check = later_rounds.position(|window| window == JS).unwrap();
            let past_the_check = start + (check + JS.len() + size_of::<i32>()) as u32;
            *loop_entries(compiled)[0] = past_the_check;
        });
    }

    /// The interpreter runs every opcode of every map that `writes` answers for. A register that
    /// is missing there lets an unproven address through.
    #[test]
    fn the_interpreter_writes_no_register_that_is_not_listed() {
        use crate::cpu::sys::{CR4_OSFXSR, CR4_OSXSAVE};
        use crate::cpu::xsave::XCR0_SUPPORTED;
        use crate::testkit::{CODE_BASE, Harness, SCRATCH, Stop};
        const PADDED: usize = 32;
        // Registers with high-byte names and without, rm = reg too, and memory at rbx + 0x40.
        const FORMS: [&[u8]; 6] = [
            &[0xc1],
            &[0xe5],
            &[0xcf],
            &[0xfe],
            &[0x43, 0x40],
            &[0x6b, 0x40],
        ];
        let mut cases = Vec::new();
        for opcode in 0..=255u8 {
            for form in FORMS {
                for prefix in [&[][..], &[0x66], &[0xf2], &[0xf3], &[0x48], &[0x66, 0x4d]] {
                    for map in [&[][..], &[0x0f], &[0x0f, 0x38], &[0x0f, 0x3a]] {
                        cases.push([prefix, map, &[opcode], form].concat());
                    }
                }
                for map in 1..=3u8 {
                    for pp in 0..4u8 {
                        for w in [0, 0x80] {
                            // vvvv is rcx, or none; 128 bits, which all have but a few.
                            for vvvv in [0x70, 0x78] {
                                let vex = [0xc4, 0xe0 | map, w | vvvv | pp, opcode];
                                cases.push([&vex, form].concat());
                                let evex = [0x62, 0xf0 | map, w | vvvv | 4 | pp, 0x08, opcode];
                                cases.push([&evex, form].concat());
                            }
                        }
                    }
                }
            }
        }
        let mut harness = Harness::new(&[]);
        let (mut ran, mut wrong) = (0, Vec::new());
        for (at, mut code) in cases.into_iter().enumerate() {
            code.resize(PADDED, 1);
            let Ok(insn) = decode(&code) else { continue };
            let Some(written) = writes(&insn) else {
                continue;
            };
            let cpu = &mut harness.cpu;
            cpu.cr4 |= CR4_OSXSAVE | CR4_OSFXSR;
            cpu.xcr0 = XCR0_SUPPORTED;
            for (register, value) in cpu.gpr.iter_mut().enumerate() {
                *value = (SCRATCH + 0x1_0101 * (register as u64 + 1)) & !0x3f;
            }
            cpu.gpr[RCX as usize] = 3;
            let before = cpu.gpr;
            cpu.rip = CODE_BASE + (at * PADDED) as u64;
            harness.write(CODE_BASE + (at * PADDED) as u64, &code);
            if harness.run(1) != Stop::Limit {
                continue;
            }
            ran += 1;
            let changed = (0..16).filter(|&at| harness.cpu.gpr[at] != before[at]);
            let changed = changed.fold(0u16, |mask, at| mask | 1 << at);
            if changed & !written != 0 {
                let code = &code[..insn.len as usize];
                wrong.push(format!(
                    "{code:02x?} wrote {changed:#06x}, not {written:#06x}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        assert!(ran > 10_000, "{ran}");
    }
}
