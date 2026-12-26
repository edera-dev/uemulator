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
//! Pointers into the frame, `Cpu` and the code are the VM's, so no helper may get one but the
//! first argument, which the host translates.

use super::*;
use crate::cpu::decode::{NO_REG, decode};
use crate::cpu::{TLB_ENTRIES_PER_MODE, TLB_EXEC_OFFSET, TlbEntry};
use crate::jit::blocks::JUMP_CACHE_BITS;
use crate::jit::helpers::chains_after;
use crate::jit::native::{
    CompiledBlock, JUMP_ENTRY_SHIFT, RETURN_RING_ENTRIES, ReturnEntry, SEGMENT_SIZE,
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
const FIRST_REGISTER: Atom = 0x100;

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
        let mut sum: BTreeMap<Atom, i64> = self.terms().iter().copied().collect();
        for (atom, coefficient) in other.terms() {
            let entry = sum.entry(*atom).or_default();
            *entry = entry.wrapping_add(coefficient.wrapping_mul(scale));
        }
        if self.is_unknown() || other.is_unknown() {
            return Form::of(TOP);
        }
        sum.retain(|_, coefficient| *coefficient != 0);
        if sum.len() > TERMS {
            return Form::of(TOP);
        }
        let constant = other.constant.wrapping_mul(scale);
        let mut form = Form::constant(self.constant.wrapping_add(constant));
        for (slot, term) in sum.into_iter().enumerate() {
            form.terms[slot] = term;
            form.count = slot + 1;
        }
        form
    }

    fn scaled(&self, scale: i64) -> Form {
        Form::constant(0).add(self, scale)
    }
}

/// Where a value can be: a host register, or 8 bytes of the frame or of `Cpu::gpr`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Place {
    Register(u8),
    Memory(Atom, i64),
}

impl Place {
    fn index(self) -> usize {
        match self {
            Place::Register(register) => register as usize,
            Place::Memory(region, offset) => {
                (0x100 << (region == CPU_POINTER) as usize) + offset as usize % 0xff00 / 8
            }
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
struct State {
    registers: [Form; 16],
    memory: BTreeMap<(Atom, i64), Form>,
    /// Sums known to have bit 63 clear.
    proofs: Vec<Form>,
    /// What the host flags are the `test r, r` of.
    tested: Option<Form>,
}

impl State {
    fn at_entry() -> State {
        let mut registers = core::array::from_fn(|at| Form::of(FIRST_REGISTER + at as u64));
        registers[RSP as usize] = Form::of(FRAME_POINTER);
        registers[CPU as usize] = Form::of(CPU_POINTER);
        registers[TLB_BASE as usize] = Form::of(TLB_POINTER);
        let frame = |slot: i32, atom| ((FRAME_POINTER, slot as i64), Form::of(atom));
        let mut memory = BTreeMap::from([
            frame(PAGE_BASE_SLOT, PAGE_BASE),
            frame(JUMP_CACHE_SLOT, JUMP_CACHE_POINTER),
            frame(VALID_SLOT, VALID_POINTER),
        ]);
        let return_ring = Form::of(RETURN_RING_POINTER);
        memory.insert((CPU_POINTER, RETURN_RING as i64), return_ring);
        for guest in 0..16 {
            let name = Form::of(FIRST_REGISTER + 16 + guest as u64);
            memory.insert((CPU_POINTER, guest_slot(guest)), name);
        }
        State {
            registers,
            memory,
            proofs: Vec::new(),
            tested: None,
        }
    }

    fn get(&self, place: Place) -> Form {
        match place {
            Place::Register(register) => self.registers[register as usize],
            Place::Memory(region, offset) => {
                let held = self.memory.get(&(region, offset));
                held.copied().unwrap_or(Form::of(TOP))
            }
        }
    }

    fn set(&mut self, place: Place, value: Form) {
        match place {
            Place::Register(register) => self.registers[register as usize] = value,
            Place::Memory(region, offset) => {
                self.memory.insert((region, offset), value);
            }
        }
    }

    fn places(&self) -> Vec<Place> {
        let memory = self.memory.keys();
        (0..16)
            .map(Place::Register)
            .chain(memory.map(|&(region, offset)| Place::Memory(region, offset)))
            .collect()
    }

    /// Forgets what `atom` was: the instruction that names it runs again.
    fn define(&mut self, atom: Atom) -> Form {
        for value in self.registers.iter_mut().chain(self.memory.values_mut()) {
            if value.mentions(atom) {
                *value = Form::of(TOP);
            }
        }
        self.proofs.retain(|proof| !proof.mentions(atom));
        Form::of(atom)
    }

    fn proves(&self, form: &Form) -> bool {
        match form.as_constant() {
            Some(constant) => constant >= 0,
            None => self.proofs.contains(form),
        }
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

    /// Weakens this state, of the code at `pc`, by another way to get there. Whether it changed.
    fn merge(&mut self, pc: usize, other: &State) -> bool {
        let before = self.clone();
        self.tested = self.tested.filter(|_| self.tested == other.tested);
        self.memory.retain(|at, _| other.memory.contains_key(at));
        let mut merged = Vec::new();
        for place in self.places() {
            let (mine, theirs) = (self.get(place), other.get(place));
            let name = atom(Origin::Merge, pc, place.index());
            if mine == Form::of(name) {
                merged.push((name, theirs));
                continue;
            }
            if mine == theirs {
                continue;
            }
            // What was proven of the value is still proven of it under its new name.
            let renamed: Vec<Form> = self
                .proofs
                .iter()
                .filter_map(|proof| {
                    let &(first, 1) = mine.terms().first()? else {
                        return None;
                    };
                    let &(_, times) = proof.terms().iter().find(|term| term.0 == first)?;
                    let rest = proof.add(&mine, times.wrapping_neg());
                    Some(rest.add(&Form::of(name), times))
                })
                .filter(|proof| !proof.is_unknown())
                .collect();
            self.proofs.extend(renamed);
            self.set(place, Form::of(name));
            merged.push((name, theirs));
        }
        self.proofs.retain(|proof| {
            // What it says there. A name of this merge in `other`'s own values is the value of
            // the last time around, hence all at once.
            let mut theirs = Form::constant(proof.constant);
            for &(name, times) in proof.terms() {
                let value = merged.iter().find(|merged| merged.0 == name);
                if value.is_none() && is_merge_at(name, pc) {
                    return false;
                }
                theirs = theirs.add(&value.map_or(Form::of(name), |value| value.1), times);
            }
            !theirs.is_unknown() && other.proves(&theirs)
        });
        self.proofs
            .sort_by_key(|proof| (proof.terms, proof.constant));
        self.proofs.dedup();
        *self != before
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
    joins: BTreeSet<usize>,
    states: BTreeMap<usize, State>,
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
        joins: BTreeSet::new(),
        states: BTreeMap::new(),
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
        checker.flow_to(entry, &State::at_entry());
    }
    while let Some(pc) = checker.work.pop() {
        checker.walk(pc);
    }
    checker.checking = true;
    for pc in checker.states.keys().copied().collect::<Vec<_>>() {
        checker.walk(pc);
    }
    checker.work.clear();
    checker.checked_accesses
}

/// The host registers `insn` writes. The guest's instructions that the generator uses on the host,
/// too, or that the interpreter does for a block, are in here. `None` for one nobody looked at.
fn writes(insn: &Insn) -> Option<u16> {
    let rm = if insn.md == MODRM_MOD_REGISTER {
        1 << insn.rm
    } else {
        0
    };
    let reg = 1 << insn.reg;
    if insn.evex {
        // Only guests have it: the interpreter's converts and moves to general registers.
        let op = insn.op & 0x3ff;
        let general = matches!(op, 0x12c | 0x12d | 0x178..=0x17e | 0x1c5 | 0x314..=0x317);
        return (!general).then_some(0);
    }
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
        // ldmxcsr, stmxcsr and the fences
        0x1ae => Some(0),
        // pushfq, popfq, clc, stc, cmc
        0x9c | 0x9d => Some(1 << RSP),
        0xf5 | 0xf8 | 0xf9 => Some(0),
        // shld, shrd, lahf, crc32 and movbe
        0x1a4 | 0x1a5 | 0x1ac | 0x1ad => Some(rm),
        0x9f => Some(1 << RAX),
        0x2f0 | 0x2f1 => Some(if insn.op == 0x2f1 && insn.rep != REPNE {
            rm
        } else {
            reg
        }),
        // pinsrb and pinsrd, vinserti128, sha1rnds4, kmov to a mask
        0x320 | 0x322 | 0x338 | 0x318 | 0x3cc | 0x192 => Some(0),
        // The string instructions
        0xa4..=0xaf => Some(1 << RAX | 1 << RCX | 1 << RSI | 1 << RDI),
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
        let bytes: Vec<_> = code.iter().map(|byte| format!("{byte:02x}")).collect();
        panic!(
            "direct block: {problem} at host offset {pc:#x}\nguest opcodes: {}\nfault sites: {:x?}\n\
             host code: {}",
            guest.join(" "),
            self.block.compiled.fault_sites,
            bytes.join(" ")
        );
    }

    fn decode(&self, pc: usize) -> Insn {
        match decode(&self.block.compiled.code[pc..]) {
            Ok(insn) => insn,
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

    fn find_joins(&mut self) {
        let sites = &self.block.compiled.fault_sites;
        let recoveries = sites.iter().map(|site| site.recovery as usize);
        let mut work: Vec<usize> = recoveries.collect();
        work.extend([0, self.block.compiled.body_offset as usize]);
        let mut seen = BTreeSet::new();
        self.joins.extend(&work);
        while let Some(mut pc) = work.pop() {
            while seen.insert(pc) {
                let insn = self.decode(pc);
                if is_jump(&insn)
                    && let Ok(target) = self.target(pc, &insn)
                {
                    self.joins.insert(target);
                    work.push(target);
                }
                if ends_flow(&insn) {
                    break;
                }
                pc += insn.len as usize;
            }
        }
    }

    fn flow_to(&mut self, pc: usize, state: &State) {
        assert!(self.joins.contains(&pc));
        let changed = match self.states.get_mut(&pc) {
            Some(held) => held.merge(pc, state),
            None => {
                self.states.insert(pc, state.clone());
                true
            }
        };
        if changed {
            assert!(!self.checking, "the states were final");
            self.work.push(pc);
        }
    }

    fn walk(&mut self, mut pc: usize) {
        let mut state = self.states[&pc].clone();
        loop {
            let insn = self.decode(pc);
            self.step(pc, &insn, &mut state);
            if ends_flow(&insn) {
                return;
            }
            pc += insn.len as usize;
            if self.joins.contains(&pc) {
                self.flow_to(pc, &state);
                return;
            }
        }
    }

    /// The value of host register `register`, which gets a name if it has none.
    fn read(&mut self, pc: usize, state: &mut State, register: u8) -> Form {
        let value = state.registers[register as usize];
        if !value.is_unknown() {
            return value;
        }
        let named = state.define(atom(Origin::Read, pc, register as usize));
        state.registers[register as usize] = named;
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
        state.registers[register as usize] = value;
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

    /// Checks an access to `address` by the instruction at `pc`. The place in the frame or in
    /// `Cpu::gpr` it is, if one of those.
    fn access(
        &mut self,
        pc: usize,
        length: u8,
        address: &Form,
        bytes: i64,
        stores: bool,
        state: &State,
    ) -> Option<Place> {
        let pointers = address
            .terms()
            .iter()
            .filter(|term| POINTERS.contains(&term.0));
        let pointers: Vec<_> = pointers.copied().collect();
        if let [(pointer, 1)] = pointers[..] {
            let offset = address.add(&Form::of(pointer), -1);
            if pointer == CODE_POINTER {
                let near = (offset.constant as u64).abs_diff(self.block.addr) < SEGMENT_SIZE as u64;
                if self.checking && (stores || offset.count != 0 || !near) {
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
            return (offset.count == 0 && matches!(pointer, FRAME_POINTER | CPU_POINTER))
                .then_some(Place::Memory(pointer, offset.constant));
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
        self.flow_to(site.recovery as usize, state);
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
            let target = self.target(pc, insn);
            match target {
                Ok(target) => self.flow_to(target, state),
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
        let mut place = None;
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
            place = self.access(pc, insn.len, address, bytes, stores, state);
            if stores && let Some(Place::Memory(region, offset)) = place {
                state.memory.retain(|&(held, at), _| {
                    held != region || at + 8 <= offset || offset + bytes <= at
                });
            }
        }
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
                    state.set(place, value);
                } else if register_form {
                    self.move_to(pc, state, insn.rm, value, wide);
                }
            }
            0x8b if insn.opsize >= 4 => {
                let value = match (register_form, place) {
                    (true, _) => source(self, state).unwrap(),
                    (_, Some(place)) if wide => {
                        let tracked = matches!(place, Place::Memory(FRAME_POINTER, _))
                            || is_guest_slot(place)
                            || place == Place::Memory(CPU_POINTER, RETURN_RING as i64);
                        if tracked && state.get(place).is_unknown() {
                            let named = state.define(atom(Origin::Read, pc, 0x20));
                            state.set(place, named);
                        }
                        state.get(place)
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
                state.registers[opcode_register as usize] = Form::constant(value);
            }
            0xc7 if register_form && insn.opsize >= 4 => {
                let value = if wide {
                    insn.imm
                } else {
                    insn.imm as u32 as i64
                };
                state.registers[insn.rm as usize] = Form::constant(value);
            }
            0xc7 if wide => {
                if let Some(place) = place {
                    state.set(place, Form::constant(insn.imm));
                }
            }
            0x8d => {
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
                state.registers[insn.rm as usize] = Form::constant(0);
            }
            0x33 if wide && insn.reg == TLB_BASE => {
                let active_base = Place::Memory(CPU_POINTER, TLB_ACTIVE_BASE as i64);
                let biased = self.read(pc, state, insn.reg).as_constant() == Some(HOST_BIAS as i64)
                    && place == Some(active_base);
                if !biased {
                    self.fail(pc, "the TLB base is not a biased one");
                }
                state.registers[TLB_BASE as usize] = Form::of(TLB_POINTER);
            }
            0x85 if register_form && insn.rm == insn.reg && wide => {
                state.tested = Some(self.read(pc, state, insn.rm));
            }
            0x87 if register_form && wide => {
                let (first, second) = (
                    self.read(pc, state, insn.rm),
                    self.read(pc, state, insn.reg),
                );
                state.registers[insn.rm as usize] = second;
                state.registers[insn.reg as usize] = first;
            }
            0x1b6 => self.write(pc, state, insn.reg, None, u8::MAX as u64),
            0x1b7 => self.write(pc, state, insn.reg, None, u16::MAX as u64),
            0x50..=0x57 | 0x9c => {
                let below = self.read(pc, state, RSP).plus(-8);
                self.access(pc, insn.len, &below, 8, true, state);
                state.registers[RSP as usize] = below;
            }
            0x58..=0x5f | 0x9d => {
                let at = self.read(pc, state, RSP);
                self.access(pc, insn.len, &at, 8, false, state);
                if insn.op != 0x9d {
                    self.write(pc, state, opcode_register, None, u64::MAX);
                }
                state.registers[RSP as usize] = at.plus(8);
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
            let value = state.registers[register as usize];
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
        let function = state.registers[RAX as usize]
            .as_constant()
            .map(|at| at as u64);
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
            let value = state.registers[register as usize];
            let code = self.block.addr as i64;
            let constant = value.as_constant();
            if value.terms().iter().any(|term| POINTERS.contains(&term.0))
                || constant.is_some_and(|value| value.abs_diff(code) < SEGMENT_SIZE as u64)
                || value.is_unknown()
            {
                self.fail(
                    pc,
                    &format!("a helper argument is the VM's pointer or unknown, {value:x?}"),
                );
            }
        }
        let instruction = state.registers[ARGS[1] as usize];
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
                Some(&(_, host)) => Place::Register(host),
                None => Place::Memory(CPU_POINTER, guest_slot(guest)),
            };
            let before = state.get(place);
            let after = match step {
                Some((stepped, step)) if stepped == guest && !before.is_unknown() => {
                    before.plus(step)
                }
                _ => state.define(atom(Origin::Interpreter, pc, guest as usize)),
            };
            state.set(place, after);
        }
        if chains_after(insn) {
            // The privilege level may have changed, and with it `Cpu::tlb_active_base`.
            state.registers[TLB_BASE as usize] = Form::constant(HOST_BIAS as i64);
        }
    }
}

fn guest_slot(guest: u8) -> i64 {
    register_slot(guest, false).displacement() as i64
}

fn is_guest_slot(place: Place) -> bool {
    let first = guest_slot(0);
    matches!(place, Place::Memory(CPU_POINTER, at) if (first..first + 16 * 8).contains(&at))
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
