//! Single-step traces: what each instruction of a corpus case changed on the real CPU, recorded
//! with the trap flag (`hack/hwcorpus/trace.c`), so that a wrong instruction fails by itself
//! instead of somewhere in the state a whole program ends in. `hack/hwcorpus/traces.py` makes
//! `data/traces.bin`; `docs/plans/52-formal-corpus.md` describes the format.
//!
//! The emulator starts every step from the hardware's state and not from its own last one, so
//! each step is a check of its own, and what one leaves undefined does not reach the next.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::OnceLock;

use super::{
    CODE_BASE, CORPORA, Case, Corpus, Engine, FSW_TOP_SHIFT, GPR_NAMES, MODE_USER64, Parsed,
    RFLAGS_COMPARED, Reader, SCRATCH, STACK_MAP, STACK_MAP_END, STOP_FAULT, State, X87,
    X87_REGISTERS, hex, set_zmm, x87_of, zmm_of,
};
use crate::cpu::debug::VECTOR_DEBUG;
use crate::cpu::decode::{Insn, decode_in_mode};
use crate::cpu::exception::VECTOR_PAGE_FAULT;
use crate::cpu::flags::{AC, ARITH, DF, IF, NT, RESERVED_ONE, RF, TF};
use crate::jit::{Jit, JitTestGuard, serialize_jit_tests};
use crate::testkit::{HLT, Harness, SCRATCH_BYTES, Stop};

static TRACES: Traces = Traces {
    bytes: include_bytes!("data/traces.bin"),
    parsed: OnceLock::new(),
};

/// The parts of a record, by bit of its first byte (`RECORD_*` in `trace.c`).
const RECORD_SKIP: u8 = 0x01;
const RECORD_GPR: u8 = 0x02;
const RECORD_RFLAGS: u8 = 0x04;
const RECORD_MEMORY: u8 = 0x08;
const RECORD_EXTENDED: u8 = 0x10;
const RECORD_UNDEFINED: u8 = 0x20;
const RECORD_FAULT: u8 = 0x40;
/// The parts of its extended state.
const EXTENDED_MXCSR: u8 = 0x01;
const EXTENDED_OPMASK: u8 = 0x02;
const EXTENDED_ZMM: u8 = 0x04;
const EXTENDED_X87: u8 = 0x08;
const EXTENDED_SELECTORS: u8 = 0x10;
/// In a record's undefined bits, RFLAGS bits are in the low half and FSW bits in the high one,
/// but for the top one: the result itself is up to the processor, so only `rip` is compared.
const RESULT_UNDEFINED: u32 = 1 << 31;
const FSW_UNDEFINED_SHIFT: u32 = 16;

/// `Trace::end`: the next instruction is the case's final `hlt`.
const END_HALTED: u8 = 1;

/// The CPUID flag, which a program can toggle.
const ID: u64 = 1 << 21;
/// RFLAGS bits a program can change and see. IF and IOPL are the recorder's kernel's.
const COMPARED_FLAGS: u64 = ARITH | DF | TF | NT | RF | AC | ID;

const PAGE: usize = 4096;
/// Where `runner.c` maps the code (`CODE_PAGE`).
const CODE_PAGE: u64 = 0x100_0000;

/// A `mov ss` holds its trap back over the next instruction.
const MOST_INSTRUCTIONS_PER_TRAP: usize = 2;
const MAX_INSN_BYTES: usize = 15;
/// Differing steps of one trace to describe.
const SHOWN_STEPS: usize = 4;

struct Traces {
    bytes: &'static [u8],
    parsed: OnceLock<Vec<Trace>>,
}

struct Trace {
    corpus: &'static Corpus,
    case: usize,
    /// Of what the case depends on (`fingerprint`), so that a trace of a case which has since
    /// been generated anew says so.
    fingerprint: u64,
    end: u8,
    records: u32,
    stream: &'static [u8],
}

/// What a trace says about the machine at one point. The emulator has to be in the same state
/// after a step, and is put into it before the next one.
#[derive(Clone, PartialEq)]
struct Hardware {
    gpr: [u64; 16],
    rip: u64,
    rflags: u64,
    mxcsr: u32,
    fcw: u16,
    fsw: u16,
    ftw: u8,
    /// By physical register: R0 to R7, not ST(0) to ST(7).
    x87: [[u8; 10]; X87_REGISTERS],
    zmm: [[u8; 64]; 32],
    opmask: [u64; 8],
    /// By segment register number: es, cs, ss, ds, fs, gs.
    selector: [u16; 6],
}

struct Fault {
    vector: u8,
    error_code: u32,
    cr2: Option<u64>,
}

struct Record {
    skip: bool,
    undefined: u32,
    writes: Vec<(u64, &'static [u8])>,
    fault: Option<Fault>,
}

impl Reader {
    fn varint(&mut self) -> u64 {
        let mut value = 0;
        for shift in (0..u64::BITS).step_by(7) {
            let byte = self.u8();
            value |= u64::from(byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                return value;
            }
        }
        panic!("a number of more than 64 bits");
    }

    /// `from` plus a signed difference, whose sign is in its lowest bit.
    fn moved(&mut self, from: u64) -> u64 {
        let zigzag = self.varint();
        from.wrapping_add((zigzag >> 1) ^ (zigzag & 1).wrapping_neg())
    }

    /// Reads one record and applies its register changes to `hardware`.
    fn record(&mut self, hardware: &mut Hardware) -> Record {
        let parts = self.u8();
        let has = |part| parts & part != 0;
        hardware.rip = self.moved(hardware.rip);
        if has(RECORD_GPR) {
            let changed = self.varint();
            for (i, register) in hardware.gpr.iter_mut().enumerate() {
                if changed & 1 << i != 0 {
                    *register = self.moved(*register);
                }
            }
        }
        if has(RECORD_RFLAGS) {
            hardware.rflags ^= self.varint();
        }
        let mut writes = Vec::new();
        if has(RECORD_MEMORY) {
            for _ in 0..self.varint() {
                let address = self.varint();
                let length = self.varint() as usize;
                writes.push((address, self.take(length)));
            }
        }
        if has(RECORD_EXTENDED) {
            self.extended(hardware);
        }
        let undefined = if has(RECORD_UNDEFINED) {
            self.varint() as u32
        } else {
            0
        };
        let fault = has(RECORD_FAULT).then(|| {
            let vector = self.u8();
            Fault {
                vector,
                error_code: self.varint() as u32,
                cr2: (vector == VECTOR_PAGE_FAULT).then(|| self.varint()),
            }
        });
        Record {
            skip: has(RECORD_SKIP),
            undefined,
            writes,
            fault,
        }
    }

    fn extended(&mut self, hardware: &mut Hardware) {
        let parts = self.u8();
        let has = |part| parts & part != 0;
        if has(EXTENDED_MXCSR) {
            hardware.mxcsr ^= self.varint() as u32;
        }
        if has(EXTENDED_OPMASK) {
            let changed = self.u8();
            for (i, register) in hardware.opmask.iter_mut().enumerate() {
                if changed & 1 << i != 0 {
                    *register = self.varint();
                }
            }
        }
        if has(EXTENDED_ZMM) {
            let changed = self.varint();
            for (i, register) in hardware.zmm.iter_mut().enumerate() {
                if changed & 1 << i == 0 {
                    continue;
                }
                let lanes = self.u8();
                for (lane, bytes) in register.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    if lanes & 1 << lane != 0 {
                        bytes.copy_from_slice(self.take(8));
                    }
                }
            }
        }
        if has(EXTENDED_X87) {
            hardware.fcw = self.u16();
            hardware.fsw = self.u16();
            hardware.ftw = self.u8();
            let changed = self.u8();
            for (i, register) in hardware.x87.iter_mut().enumerate() {
                if changed & 1 << i != 0 {
                    register.copy_from_slice(self.take(10));
                }
            }
        }
        if has(EXTENDED_SELECTORS) {
            let changed = self.u8();
            for (i, selector) in hardware.selector.iter_mut().enumerate() {
                if changed & 1 << i != 0 {
                    *selector = self.u16();
                }
            }
        }
    }
}

impl Hardware {
    /// The machine as the emulator has it.
    fn of(h: &Harness) -> Hardware {
        let X87 { fcw, fsw, ftw, .. } = x87_of(h);
        Hardware {
            gpr: h.cpu.gpr,
            rip: h.cpu.rip,
            rflags: h.cpu.eflags_full(),
            mxcsr: h.cpu.mxcsr,
            fcw,
            fsw,
            ftw,
            x87: h.cpu.st,
            zmm: std::array::from_fn(|register| zmm_of(h, register)),
            opmask: h.cpu.opmask,
            selector: std::array::from_fn(|index| h.cpu.seg[index].sel),
        }
    }

    /// Puts the emulator into this state, segments aside: those follow from the instructions.
    fn enter(&self, h: &mut Harness, trap: bool) {
        h.cpu.gpr = self.gpr;
        h.cpu.rip = self.rip;
        h.cpu.set_eflags_arith(self.rflags);
        h.cpu.eflags &= !COMPARED_FLAGS | ARITH;
        h.cpu.eflags |= self.rflags & COMPARED_FLAGS;
        if !trap {
            h.cpu.eflags &= !(TF | RF);
        }
        h.cpu.mxcsr = self.mxcsr;
        h.cpu.fcw = self.fcw;
        h.cpu.fsw = self.fsw;
        h.cpu.ftw = self.ftw.into();
        h.cpu.st = self.x87;
        for (register, bytes) in self.zmm.iter().enumerate() {
            set_zmm(h, register, bytes);
        }
        h.cpu.opmask = self.opmask;
    }

    fn differences(&self, emulator: &Hardware, undefined: u32, ignored_flags: u64) -> Vec<String> {
        let mut out = Vec::new();
        let mut number = |name: &str, hardware: u64, emulator: u64| {
            if hardware != emulator {
                out.push(format!(
                    "{name}: hardware {hardware:#x}, emulator {emulator:#x}"
                ));
            }
        };
        number("rip", self.rip, emulator.rip);
        if undefined & RESULT_UNDEFINED != 0 {
            return out;
        }
        for (i, name) in GPR_NAMES.iter().enumerate() {
            number(name, self.gpr[i], emulator.gpr[i]);
        }
        let flags = COMPARED_FLAGS & !(u64::from(undefined) & RFLAGS_COMPARED) & !ignored_flags;
        number("rflags", self.rflags & flags, emulator.rflags & flags);
        number("mxcsr", self.mxcsr.into(), emulator.mxcsr.into());
        number("fcw", self.fcw.into(), emulator.fcw.into());
        let status = !((undefined >> FSW_UNDEFINED_SHIFT) as u16);
        number(
            "fsw",
            (self.fsw & status).into(),
            (emulator.fsw & status).into(),
        );
        number("abridged ftw", self.ftw.into(), emulator.ftw.into());
        for i in 0..self.opmask.len() {
            number(&format!("k{i}"), self.opmask[i], emulator.opmask[i]);
        }
        for i in 0..self.selector.len() {
            let name = format!("selector {i}");
            number(&name, self.selector[i].into(), emulator.selector[i].into());
        }
        for i in 0..self.x87.len() {
            if self.x87[i] != emulator.x87[i] {
                out.push(format!(
                    "x87 r{i}: hardware {}, emulator {}",
                    hex(&self.x87[i]),
                    hex(&emulator.x87[i])
                ));
            }
        }
        for i in 0..self.zmm.len() {
            if self.zmm[i] != emulator.zmm[i] {
                out.push(format!(
                    "zmm{i}: hardware {}, emulator {}",
                    hex(&self.zmm[i]),
                    hex(&emulator.zmm[i])
                ));
            }
        }
        out
    }
}

impl Hardware {
    /// Checks the recorder against itself: the steps of a whole trace add up to the state the
    /// case ended in when `runner.c` ran it at full speed. A write that `trace.c` missed, or an
    /// effect of stepping, would show here.
    fn differences_from_case(
        &self,
        memory: &Memory<'_>,
        case: &Case,
        state: &State,
    ) -> Vec<String> {
        let expected = &case.expected;
        let top = (self.fsw >> FSW_TOP_SHIFT) as usize;
        let x87 = expected.x87.unwrap_or(X87 {
            fcw: state.fcw,
            fsw: 0,
            ftw: 0,
            st: [[0; 10]; X87_REGISTERS],
        });
        let ended = Hardware {
            gpr: std::array::from_fn(|i| expected.gpr[i].unwrap_or(state.gpr[i])),
            // Its record has the emulator's convention, which steps over the hlt.
            rip: expected.rip - 1,
            rflags: expected.rflags,
            mxcsr: expected.mxcsr,
            fcw: x87.fcw,
            fsw: x87.fsw,
            ftw: x87.ftw,
            x87: std::array::from_fn(|i| x87.st[i.wrapping_sub(top) & (X87_REGISTERS - 1)]),
            zmm: std::array::from_fn(|i| expected.zmm[i].unwrap_or(state.zmm[i])),
            opmask: std::array::from_fn(|i| expected.opmask[i].unwrap_or(state.opmask[i])),
            selector: self.selector,
        };
        // The fault on the hlt sets RF in the image.
        let mut out = ended.differences(self, 0, TF | RF);
        for region in &expected.regions {
            if super::fnv(&memory.read(region.base, region.len)) != region.hash {
                out.push(format!("memory from {:#x} differs", region.base));
            }
        }
        out
    }
}

/// The hardware's memory: what the case starts with, and the pages the records have changed since.
struct Memory<'a> {
    scratch: &'a [u8],
    code: &'a [u8],
    pages: BTreeMap<u64, Box<[u8; PAGE]>>,
}

impl Memory<'_> {
    /// What the page at `address` holds before the first step.
    fn initial(&self, address: u64) -> Box<[u8; PAGE]> {
        let mut page = Box::new([0; PAGE]);
        let copies = [(SCRATCH, self.scratch), (CODE_BASE, self.code)];
        for (base, bytes) in copies {
            let start = address.max(base);
            let end = (address + PAGE as u64).min(base + bytes.len() as u64);
            if start < end {
                page[(start - address) as usize..(end - address) as usize]
                    .copy_from_slice(&bytes[(start - base) as usize..(end - base) as usize]);
            }
        }
        page
    }

    fn page(&self, address: u64) -> Cow<'_, [u8; PAGE]> {
        match self.pages.get(&address) {
            Some(page) => Cow::Borrowed(page),
            None => Cow::Owned(*self.initial(address)),
        }
    }

    /// The recorder writes no run across the end of a page.
    fn apply(&mut self, writes: &[(u64, &[u8])]) {
        for &(address, bytes) in writes {
            let page = address & !(PAGE as u64 - 1);
            let offset = (address - page) as usize;
            if !self.pages.contains_key(&page) {
                self.pages.insert(page, self.initial(page));
            }
            self.pages.get_mut(&page).unwrap()[offset..offset + bytes.len()].copy_from_slice(bytes);
        }
    }

    fn read(&self, base: u64, len: usize) -> Vec<u8> {
        let first = base & !(PAGE as u64 - 1);
        let mut bytes: Vec<u8> = (first..base + len as u64)
            .step_by(PAGE)
            .flat_map(|page| *self.page(page))
            .collect();
        bytes.drain(..(base - first) as usize);
        bytes.truncate(len);
        bytes
    }

    /// Compares a page with the emulator's, and mends that.
    fn reconcile(&self, h: &mut Harness, address: u64) -> Option<String> {
        let want = self.page(address);
        let have = &h.cpu.ram[address as usize..address as usize + PAGE];
        if have == want.as_slice() {
            return None;
        }
        const SHOWN: usize = 64;
        let first = (0..PAGE).find(|&at| have[at] != want[at])?;
        let shown = first..PAGE.min(first + SHOWN);
        let report = format!(
            "memory {:#x}: hardware {}, emulator {}",
            address + first as u64,
            hex(&want[shown.clone()]),
            hex(&have[shown])
        );
        h.write(address, want.as_slice());
        Some(report)
    }

    /// `reconcile` for the pages `writes` are in.
    fn reconcile_written(&self, h: &mut Harness, writes: &[(u64, &[u8])]) -> Vec<String> {
        let mut pages: Vec<u64> = writes
            .iter()
            .map(|&(address, _)| address & !(PAGE as u64 - 1))
            .collect();
        pages.dedup();
        pages
            .into_iter()
            .filter_map(|page| self.reconcile(h, page))
            .collect()
    }

    /// `reconcile` for all memory the emulator gave the case, but for what follows its code.
    fn reconcile_all(&self, h: &mut Harness) -> Vec<String> {
        let code_bytes = CODE_BASE - CODE_PAGE + self.code.len() as u64;
        let windows = [
            (SCRATCH, SCRATCH_BYTES),
            (STACK_MAP, STACK_MAP_END - STACK_MAP),
            (CODE_PAGE, code_bytes),
        ];
        windows
            .into_iter()
            .flat_map(|(base, bytes)| (base..base + bytes).step_by(PAGE))
            .filter_map(|page| self.reconcile(h, page))
            .collect()
    }
}

const PUSHF: u16 = 0x9c;

fn insn_at(h: &Harness, address: usize) -> Option<Insn> {
    let bytes = h.cpu.ram.get(address..address + MAX_INSN_BYTES)?;
    decode_in_mode(bytes, h.cpu.code_mode()).ok()
}

fn next_insn(h: &Harness) -> Option<Insn> {
    insn_at(h, h.cpu.rip as usize)
}

/// Whether the next step runs a `pushf`, which a `mov ss` in front of it may hide.
fn stores_trap_flag(h: &Harness) -> bool {
    let at = h.cpu.rip as usize;
    let is_pushf = |insn: Insn| insn.op == PUSHF;
    next_insn(h).is_some_and(|insn| {
        is_pushf(insn)
            || loads_stack_segment(&insn)
                && insn_at(h, at + insn.len as usize).is_some_and(is_pushf)
    })
}

fn loads_stack_segment(insn: &Insn) -> bool {
    const MOV_TO_SEGMENT: u16 = 0x8e;
    const POP_SS: u16 = 0x17;
    const SS: u8 = 2;
    insn.op == POP_SS || insn.op == MOV_TO_SEGMENT && insn.reg & 7 == SS
}

/// Whether running `insn` with the trap flag clear is a different transition: it stores or loads
/// the flag, puts off the trap, or would run all its iterations.
fn depends_on_trap_flag(insn: &Insn) -> bool {
    const POPF: u16 = 0x9d;
    const IRET: u16 = 0xcf;
    match insn.op {
        PUSHF | POPF | IRET => true,
        0x6c..=0x6f | 0xa4..=0xa7 | 0xaa..=0xaf => insn.rep != 0,
        _ => loads_stack_segment(insn),
    }
}

/// The first bytes of the SHA-256 of what the case starts from, as `traces.py` hashes it.
fn fingerprint(parsed: &Parsed, case: &Case) -> u64 {
    let mut bytes = parsed.blobs[case.blob].to_vec();
    bytes.extend(case.entry.to_le_bytes());
    bytes.extend(case.seed.to_le_bytes());
    bytes.push(case.overrides.len() as u8);
    for &(register, value) in &case.overrides {
        bytes.push(register);
        bytes.extend(value.to_le_bytes());
    }
    let digest = uemulator_crypto::sha::sha256(&bytes);
    u64::from_le_bytes(digest[..8].try_into().unwrap())
}

impl Traces {
    fn traces(&self) -> &[Trace] {
        self.parsed.get_or_init(|| parse(self.bytes, None))
    }
}

/// `other` is a corpus to look for categories in besides the repository's.
fn parse(bytes: &'static [u8], other: Option<&'static Corpus>) -> Vec<Trace> {
    let mut r = Reader { bytes, at: 0 };
    assert_eq!(r.take(4), b"HWT1", "not a file of traces");
    let categories: Vec<&Corpus> = (0..r.u8())
        .map(|_| {
            let length = r.u8() as usize;
            let name = r.str(length);
            *CORPORA
                .iter()
                .chain(&other)
                .find(|corpus| corpus.category() == name)
                .unwrap_or_else(|| panic!("no category {name}"))
        })
        .collect();
    let traces = (0..r.u32())
        .map(|_| {
            let corpus = categories[r.u8() as usize];
            let case = r.u32() as usize;
            let fingerprint = r.u64();
            let end = r.u8();
            let records = r.u32();
            let length = r.u32() as usize;
            Trace {
                corpus,
                case,
                fingerprint,
                end,
                records,
                stream: r.take(length),
            }
        })
        .collect();
    assert_eq!(r.at, bytes.len(), "trailing bytes after the traces");
    traces
}

/// What replaying one trace on one engine found.
#[derive(Default)]
struct Outcome {
    /// Steps the emulator ran and that were compared.
    compared: usize,
    differing: usize,
    report: String,
}

/// A thread's JIT, emptied between traces: mapping a code buffer costs more than most traces.
struct Compiler {
    jit: Option<Jit>,
    _turn: JitTestGuard,
}

impl Compiler {
    fn new() -> Compiler {
        Compiler {
            _turn: serialize_jit_tests(),
            jit: Self::fresh(),
        }
    }

    /// Without chaining, so that no block goes on to the next.
    fn fresh() -> Option<Jit> {
        Jit::new(false)
    }

    #[cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]
    fn give_back(&mut self, mut jit: Jit) {
        jit.reset();
        self.jit = Some(jit);
    }

    #[cfg(not(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64"))))]
    fn give_back(&mut self, _jit: Jit) {
        self.jit = Self::fresh();
    }
}

impl Trace {
    fn replay(
        &self,
        case: &Case,
        state: &State,
        engine: Engine,
        compiler: &mut Compiler,
    ) -> Option<Outcome> {
        let parsed = self.corpus.parsed();
        let mut h = Corpus::harness(parsed, case, state, Engine::Interpreter)?;
        if engine == Engine::Jit {
            h.cpu.jit = Some(Box::new(compiler.jit.take()?));
            h.cpu.test_block_insns = 1;
        }
        let mut hardware = Hardware {
            // popfq in the recorder's entry leaves IF, which a process always has, and TF.
            rflags: state.rflags | TF | IF | RESERVED_ONE,
            ..Hardware::of(&h)
        };
        let mut memory = Memory {
            scratch: &state.scratch,
            code: parsed.blobs[case.blob],
            pages: BTreeMap::new(),
        };
        hardware.enter(&mut h, engine == Engine::Interpreter);
        let mut outcome = Outcome::default();
        let mut r = Reader {
            bytes: self.stream,
            at: 0,
        };
        let mut stored_trap_flag = false;
        for number in 0..self.records {
            let before = hardware.rip;
            stored_trap_flag |= stores_trap_flag(&h);
            let record = r.record(&mut hardware);
            memory.apply(&record.writes);
            if record.skip {
                for &(address, bytes) in &record.writes {
                    h.write(address, bytes);
                }
                hardware.rflags |= TF;
                hardware.enter(&mut h, engine == Engine::Interpreter);
                continue;
            }
            if let Some(differences) = self.step(&mut h, engine, &hardware, &memory, &record) {
                outcome.compared += 1;
                if !differences.is_empty() {
                    outcome.differing += 1;
                    if outcome.differing <= SHOWN_STEPS {
                        let _ = writeln!(
                            outcome.report,
                            "  {engine:?}, record {number}, {}:\n    {}",
                            describe(&h, before),
                            differences.join("\n    ")
                        );
                    }
                }
            }
            hardware.rflags |= TF;
            hardware.enter(&mut h, engine == Engine::Interpreter);
        }
        assert_eq!(r.at, self.stream.len(), "trailing bytes in a trace");
        // A case that sets TF itself ended in its own #DB.
        if self.end == END_HALTED {
            assert_eq!(h.cpu.ram[hardware.rip as usize], HLT);
            if !stored_trap_flag && case.expected.stop != STOP_FAULT {
                for line in hardware.differences_from_case(&memory, case, state) {
                    outcome.differing += 1;
                    let _ = writeln!(
                        outcome.report,
                        "  the trace and the case, both hardware: {line}"
                    );
                }
            }
        }
        // The steps compared only the pages the hardware wrote; a stray write is still there.
        for line in memory.reconcile_all(&mut h) {
            outcome.differing += 1;
            let _ = writeln!(outcome.report, "  {engine:?}, at the end:\n    {line}");
        }
        if let Some(jit) = h.cpu.jit.take() {
            compiler.give_back(*jit);
        }
        Some(outcome)
    }

    /// Runs the emulator, which is in the state before the step, over one trap of the hardware's
    /// and compares it with `hardware`, the state after. `None` if `engine` has no such step.
    fn step(
        &self,
        h: &mut Harness,
        engine: Engine,
        hardware: &Hardware,
        memory: &Memory<'_>,
        record: &Record,
    ) -> Option<Vec<String>> {
        let trap = engine == Engine::Interpreter;
        let mut ignored_flags = 0;
        if !trap {
            if next_insn(h).is_some_and(|insn| depends_on_trap_flag(&insn)) {
                // The interpreter's to check; the caller puts the emulator behind the step.
                for &(address, bytes) in &record.writes {
                    h.write(address, bytes);
                }
                return None;
            }
            ignored_flags |= TF;
        }
        let retired = h.cpu.icount;
        let mut stop = h.run(1);
        if trap {
            for _ in 1..MOST_INSTRUCTIONS_PER_TRAP {
                if stop == Stop::Limit {
                    stop = h.run(1);
                }
            }
        }
        let mut differences = Vec::new();
        let expected = match &record.fault {
            Some(fault) => format!("fault {}", fault.vector),
            None => "none".to_string(),
        };
        let actual = match &stop {
            Stop::Fault { vector, .. } if *vector == VECTOR_DEBUG && trap => "none".to_string(),
            Stop::Fault { vector, .. } => format!("fault {vector}"),
            Stop::Limit if !trap => "none".to_string(),
            other => format!("{other:?}"),
        };
        if expected != actual {
            differences.push(format!("stop: hardware {expected}, emulator {actual}"));
        } else if let Some(fault) = &record.fault {
            // The processor sets RF in the image it pushes, the emulator when it delivers.
            ignored_flags |= RF;
            // The kernel gives the recorder 0 for an exception that has no error code.
            if let Stop::Fault { error_code, .. } = stop
                && error_code.unwrap_or(0) != fault.error_code
            {
                differences.push(format!(
                    "error code: hardware {:#x}, emulator {error_code:x?}",
                    fault.error_code
                ));
            }
            if let Some(cr2) = fault.cr2
                && cr2 != h.cpu.cr2
            {
                differences.push(format!("cr2: hardware {cr2:#x}, emulator {:#x}", h.cpu.cr2));
            }
        } else if !trap && h.cpu.icount != retired + 1 {
            differences.push(format!("{} instructions ran", h.cpu.icount - retired));
        }
        differences.extend(hardware.differences(&Hardware::of(h), record.undefined, ignored_flags));
        let stored = memory.reconcile_written(h, &record.writes);
        if record.undefined & RESULT_UNDEFINED == 0 {
            differences.extend(stored);
        }
        Some(differences)
    }

    /// Replays the trace on both engines: the steps compared on each, and how they differ.
    fn failure(&self, compiler: &mut Compiler) -> ([usize; 2], Option<String>) {
        let parsed = self.corpus.parsed();
        let case = &parsed.cases[self.case];
        assert_eq!(
            fingerprint(parsed, case),
            self.fingerprint,
            "{}/{} is not the case that was traced: run hack/hwcorpus/traces.py",
            self.corpus.category(),
            case.name
        );
        let mut state = State::derive(case.seed, &case.overrides);
        // A trace is of a user process whether the case says so or not.
        state.mode.get_or_insert(MODE_USER64);
        let mut compared = [0; 2];
        let mut report = String::new();
        for (compared, engine) in compared.iter_mut().zip([Engine::Interpreter, Engine::Jit]) {
            if let Some(outcome) = self.replay(case, &state, engine, compiler) {
                *compared = outcome.compared;
                if outcome.differing != 0 {
                    let _ = writeln!(
                        report,
                        "  {engine:?}: {} of {} steps differ\n{}",
                        outcome.differing, outcome.compared, outcome.report
                    );
                }
            }
        }
        if report.is_empty() {
            return (compared, None);
        }
        let report = format!(
            "{}/{} (case {}):\n{}\n{report}",
            self.corpus.category(),
            case.name,
            self.case,
            case.source
        );
        (compared, Some(report))
    }
}

/// Where a step was: the address and the bytes there, for a disassembler.
fn describe(h: &Harness, rip: u64) -> String {
    let bytes = &h.cpu.ram[rip as usize..][..MAX_INSN_BYTES];
    let length = decode_in_mode(bytes, h.cpu.code_mode()).map_or(1, |insn| insn.len as usize);
    format!(
        "{rip:#x} (offset {:#x}): {}",
        rip.wrapping_sub(CODE_BASE),
        hex(&bytes[..length])
    )
}

/// The tests over `TRACES`, so that they run in parallel.
const PARTS: usize = 16;

fn check_part(part: usize) {
    let traces = TRACES.traces();
    let mut compiler = Compiler::new();
    let mut compared = 0;
    let mut failures = Vec::new();
    for trace in traces.iter().skip(part).step_by(PARTS) {
        let (steps, failure) = trace.failure(&mut compiler);
        compared += steps[0];
        failures.extend(failure);
    }
    assert!(compared > 0, "nothing was compared");
    assert!(
        failures.is_empty(),
        "{} traces differ from hardware:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

macro_rules! parts {
    ($($name:ident $part:literal),* $(,)?) => {
        $(#[test]
        fn $name() {
            check_part($part);
        })*

        #[test]
        fn every_part_has_a_test() {
            assert_eq!([$($part),*], std::array::from_fn::<usize, PARTS, _>(|part| part));
        }
    };
}

parts!(
    steps_00 0, steps_01 1, steps_02 2, steps_03 3, steps_04 4, steps_05 5, steps_06 6,
    steps_07 7, steps_08 8, steps_09 9, steps_10 10, steps_11 11, steps_12 12, steps_13 13,
    steps_14 14, steps_15 15,
);

/// The file of traces to replay.
const FILE_VARIABLE: &str = "UEMULATOR_HWCORPUS_TRACES";
/// The file of the cases they are of, if those are not the repository's.
const RESEEDED_VARIABLE: &str = "UEMULATOR_HWCORPUS_RESEEDED";
const RESEEDED: &str = "reseeded";

/// Replays every trace of a file, on every host thread, and prints what differs.
#[test]
#[ignore = "hack/hwcorpus/traces.py --full runs it on freshly recorded traces"]
fn replay_file() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let Ok(path) = std::env::var(FILE_VARIABLE) else {
        panic!("set {FILE_VARIABLE} to a file hack/hwcorpus/traces.py wrote");
    };
    let other: Option<&Corpus> = std::env::var(RESEEDED_VARIABLE)
        .ok()
        .filter(|path| !path.is_empty())
        .map(|path| {
            let bytes = std::fs::read(path).unwrap().leak();
            &*Box::leak(Box::new(Corpus::new(RESEEDED, bytes)))
        });
    let traces = parse(std::fs::read(&path).unwrap().leak(), other);
    let next = AtomicUsize::new(0);
    let totals = Mutex::new([0usize; 2]);
    let failed = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                let mut compiler = Compiler::new();
                while let Some(trace) = traces.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let (compared, failure) = trace.failure(&mut compiler);
                    let mut totals = totals.lock().unwrap();
                    totals[0] += compared[0];
                    totals[1] += compared[1];
                    if let Some(report) = failure {
                        failed.fetch_add(1, Ordering::Relaxed);
                        println!("FAIL {report}");
                    }
                }
            });
        }
    });
    let [interpreted, compiled] = totals.into_inner().unwrap();
    let failed = failed.into_inner();
    println!(
        "{} traces, {interpreted} steps on the interpreter, {compiled} on the JIT, {failed} traces differ",
        traces.len()
    );
    assert_eq!(failed, 0);
}
