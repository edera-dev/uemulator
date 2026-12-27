//! Footprints: which bytes each instruction form with a memory operand reads and writes, what it
//! needs permission for, and at which alignments it faults, with and without RFLAGS.AC. The
//! recorder (`hack/hwcorpus/footprint.py`) slid every operand across a page boundary with one side
//! absent or read-only; this replays the slides on both engines. A file (`write_file` in
//! `footprint_host.py` describes the format) names an outcome for every position of every sweep of
//! every form, and `priority.rs` uses the same format for which of several faults wins.

use std::fmt::Write as _;
use std::ops::Range;
use std::sync::OnceLock;

use super::{
    CODE_BASE, Engine, FCW_RESET, FSW_TOP_SHIFT, MODE_COMPAT32, MODE_USER64, MXCSR_RESET,
    OVERRIDE_FCW, OVERRIDE_MODE, OVERRIDE_MXCSR, OVERRIDE_RFLAGS, SCRATCH, State, X87_REGISTERS,
    environment, fnv, hex, set_zmm, zmm_of,
};
use crate::cpu::CR0_AM;
use crate::cpu::exception::{VECTOR_ALIGNMENT_CHECK, VECTOR_PAGE_FAULT};
use crate::cpu::flags::{AC, ARITH, DF, IF, RESERVED_ONE, RF, TF};
use crate::cpu::sys::{CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE};
use crate::cpu::test_support::{
    PAGE, PTE_ADDRESS_BITS, PTE_NX, PTE_P, PTE_U, PTE_W, read_pte, write_pte,
};
use crate::cpu::xsave::XCR0_SUPPORTED;
use crate::testkit::{HLT, Harness, Stop};

/// The pages whose protections a sweep sets (`footprint.c` has the same constants).
const WINDOW: u64 = SCRATCH + 0x4_0000;
const WINDOW_PAGES: usize = 8;
const WINDOW_BYTES: usize = WINDOW_PAGES * PAGE as usize;
const BOUNDARY: u64 = WINDOW + 2 * PAGE;
const BASE_SEED: u64 = 1;
const PATTERN_SEED: u64 = 2;
const FILL_ZERO: u8 = 1;
/// Overrides beyond the corpus's own (`footprint.c`). RFLAGS is taken whole.
const OVERRIDE_K0: u8 = 30;
const OVERRIDE_K7: u8 = 37;
const OVERRIDE_FSW: u8 = 38;
const OVERRIDE_FTW: u8 = 39;
const OVERRIDE_VECTOR: u8 = 64;
const NO_SLIDE: u8 = 0xff;
/// Form i of a group has its code at `CODE_BASE` + i * this, in the recorder too: a call leaves the
/// address in memory.
const SLOT_BYTES: usize = 32;

const PROTECT_NONE: u8 = 0;
const PROTECT_READ: u8 = 1;
const PROTECT_WRITE: u8 = 2;

const COMPLETED: u8 = 0xff;
const RIP_AFTER_INSTRUCTION: u8 = 1;
const RIP_ELSEWHERE: u8 = 2;
const CR2_NONE: u8 = 0;
const CR2_FROM_SLIDE: u8 = 1;
const CR2_FROM_BOUNDARY: u8 = 2;
const CHANGED_RFLAGS: u8 = 1;
const CHANGED_MXCSR: u8 = 2;
const CHANGED_X87: u8 = 4;
const CHANGED_VECTORS: u8 = 8;
const CHANGED_MASKS: u8 = 16;
const CHANGED_MEMORY: u8 = 32;

/// What a result is not compared on, for the reason the file gives: Intel and AMD differ there, or
/// the manuals leave it to the processor.
const IGNORE_ALL: u8 = 1;
const IGNORE_CR2: u8 = 2;
const IGNORE_STATE: u8 = 4;
const IGNORE_WRITTEN: u8 = 8;

/// A repeated string instruction of the corpus takes a few steps, one per iteration.
const STEP_LIMIT: u64 = 256;
const FAILURES_SHOWN: usize = 60;

type Override = (u8, u64);

struct Sweep {
    layout: [u8; WINDOW_PAGES],
    overrides: Vec<Override>,
    slide: u8,
    start: u64,
    step: u64,
    count: usize,
    /// The overrides of each position, when no register slides.
    positions: Vec<Vec<Override>>,
}

struct SweepResult {
    sweep: usize,
    ignored: u8,
    /// (how many positions in a row, outcome)
    runs: Vec<(usize, usize)>,
}

struct Form {
    name: &'static str,
    source: &'static str,
    code: &'static [u8],
    overrides: Vec<Override>,
    fill: u8,
    ignored: u8,
    written: usize,
    profile: usize,
}

pub(super) struct File {
    bytes: &'static [u8],
    parsed: OnceLock<Contents>,
}

struct Contents {
    base: Vec<Override>,
    sweeps: Vec<Sweep>,
    outcomes: Vec<Outcome>,
    profiles: Vec<Vec<SweepResult>>,
    /// (offset from the slide register, length)
    written: Vec<Vec<(i64, usize)>>,
    /// (name, first form, forms)
    groups: Vec<(&'static str, usize, usize)>,
    forms: Vec<Form>,
}

struct Reader(super::Reader);

impl Reader {
    fn number(&mut self) -> usize {
        let mut value = 0;
        for shift in (0..).step_by(7) {
            let byte = self.0.u8() as usize;
            value |= (byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                break;
            }
        }
        value
    }
    fn signed(&mut self) -> i64 {
        let value = self.number() as i64;
        (value >> 1) ^ -(value & 1)
    }
    fn text(&mut self) -> &'static str {
        let length = self.number();
        self.0.str(length)
    }
    fn overrides(&mut self) -> Vec<Override> {
        let count = self.0.u8();
        (0..count).map(|_| (self.0.u8(), self.0.u64())).collect()
    }
    fn table<T>(&mut self, mut entry: impl FnMut(&mut Self) -> T) -> Vec<T> {
        let count = self.number();
        (0..count).map(|_| entry(self)).collect()
    }
}

fn parse(bytes: &'static [u8]) -> Contents {
    let mut r = Reader(super::Reader { bytes, at: 0 });
    assert_eq!(r.0.take(4), b"HWF1", "not a footprint file");
    let reasons = r.table(Reader::text);
    let base = r.overrides();
    let sweeps = r.table(|r| Sweep {
        layout: r.0.take(WINDOW_PAGES).try_into().unwrap(),
        overrides: r.overrides(),
        slide: r.0.u8(),
        start: r.0.u64(),
        step: r.0.u64(),
        count: r.number(),
        positions: r.table(Reader::overrides),
    });
    let outcomes = r.table(|r| {
        let length = r.number();
        Outcome::parse(r.0.take(length))
    });
    let profiles = r.table(|r| {
        r.table(|r| {
            let sweep = r.number();
            let ignored = r.0.u8();
            let reason = r.number();
            assert_eq!(
                ignored != 0,
                !reasons[reason].is_empty(),
                "a reason for every exception"
            );
            SweepResult {
                sweep,
                ignored,
                runs: r.table(|r| (r.number(), r.number())),
            }
        })
    });
    let written = r.table(|r| r.table(|r| (r.signed(), r.number())));
    let mut groups = Vec::new();
    let mut forms = Vec::new();
    for _ in 0..r.number() {
        let name = r.text();
        let first = forms.len();
        forms.extend(r.table(|r| Form {
            name: r.text(),
            source: r.text(),
            code: {
                let length = r.number();
                r.0.take(length)
            },
            overrides: r.overrides(),
            fill: r.0.u8(),
            ignored: r.0.u8(),
            written: {
                let _reason = r.number();
                r.number()
            },
            profile: r.number(),
        }));
        groups.push((name, first, forms.len() - first));
    }
    assert_eq!(r.0.at, bytes.len(), "trailing bytes");
    Contents {
        base,
        sweeps,
        outcomes,
        profiles,
        written,
        groups,
        forms,
    }
}

/// What one run did (`describe` in `footprint.c`).
struct Outcome {
    /// `None` when the instruction completed.
    fault: Option<Fault>,
}

struct Fault {
    vector: u8,
    error_code: u32,
    rip: u8,
    rip_elsewhere: u64,
    cr2: u8,
    cr2_offset: u64,
    gpr: [Option<u64>; 16],
    rflags: Option<u64>,
    mxcsr: Option<u32>,
    x87: Option<X87>,
    zmm: Vec<(usize, [u8; 64])>,
    opmask: Vec<(usize, u64)>,
    memory: Vec<(usize, &'static [u8])>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct X87 {
    fcw: u16,
    fsw: u16,
    ftw: u8,
    st: [[u8; 10]; X87_REGISTERS],
}

impl Outcome {
    fn parse(bytes: &'static [u8]) -> Outcome {
        let mut r = super::Reader { bytes, at: 0 };
        let vector = r.u8();
        if vector == COMPLETED {
            assert_eq!(r.at, bytes.len());
            return Outcome { fault: None };
        }
        let error_code = r.u32();
        let rip = r.u8();
        let rip_elsewhere = if rip == RIP_ELSEWHERE { r.u64() } else { 0 };
        let cr2 = r.u8();
        let cr2_offset = if cr2 == CR2_NONE { 0 } else { r.u64() };
        let registers = r.u16();
        let gpr = std::array::from_fn(|i| (registers & 1 << i != 0).then(|| r.u64()));
        let changed = r.u8();
        let has = |bit: u8| changed & bit != 0;
        let fault = Fault {
            vector,
            error_code,
            rip,
            rip_elsewhere,
            cr2,
            cr2_offset,
            gpr,
            rflags: has(CHANGED_RFLAGS).then(|| r.u32() as u64),
            mxcsr: has(CHANGED_MXCSR).then(|| r.u32()),
            x87: has(CHANGED_X87).then(|| X87 {
                fcw: r.u16(),
                fsw: r.u16(),
                ftw: r.u8(),
                st: std::array::from_fn(|_| r.take(10).try_into().unwrap()),
            }),
            zmm: if has(CHANGED_VECTORS) {
                let mask = r.u32();
                (0..32)
                    .filter(|v| mask & 1 << v != 0)
                    .map(|v| (v, r.take(64).try_into().unwrap()))
                    .collect()
            } else {
                Vec::new()
            },
            opmask: if has(CHANGED_MASKS) {
                let mask = r.u8();
                (0..8)
                    .filter(|k| mask & 1 << k != 0)
                    .map(|k| (k, r.u64()))
                    .collect()
            } else {
                Vec::new()
            },
            memory: if has(CHANGED_MEMORY) {
                let count = r.u16();
                (0..count)
                    .map(|_| {
                        let offset = r.u16() as usize;
                        let length = r.u16() as usize;
                        (offset, r.take(length))
                    })
                    .collect()
            } else {
                Vec::new()
            },
        };
        assert_eq!(r.at, bytes.len());
        Outcome { fault: Some(fault) }
    }
}

/// The user-visible state a run starts from or ends in, apart from memory and rip.
#[derive(Clone)]
struct Registers {
    gpr: [u64; 16],
    rflags: u64,
    mxcsr: u32,
    x87: X87,
    zmm: [[u8; 64]; 32],
    opmask: [u64; 8],
}

impl Registers {
    fn derived() -> Registers {
        let state = State::derive(BASE_SEED, &[]);
        Registers {
            gpr: state.gpr,
            rflags: RESERVED_ONE | IF,
            mxcsr: MXCSR_RESET,
            x87: X87 {
                fcw: FCW_RESET,
                fsw: 0,
                ftw: 0,
                st: [[0; 10]; X87_REGISTERS],
            },
            zmm: state.zmm,
            opmask: state.opmask,
        }
    }

    fn set(&mut self, id: u8, value: u64) {
        match id {
            0..16 => self.gpr[id as usize] = value,
            OVERRIDE_RFLAGS => self.rflags = value | RESERVED_ONE | IF,
            OVERRIDE_MXCSR => self.mxcsr = value as u32,
            OVERRIDE_FCW => self.x87.fcw = value as u16,
            OVERRIDE_K0..=OVERRIDE_K7 => self.opmask[(id - OVERRIDE_K0) as usize] = value,
            OVERRIDE_FSW => self.x87.fsw = value as u16,
            OVERRIDE_FTW => self.x87.ftw = value as u8,
            OVERRIDE_VECTOR.. => {
                let quadword = (id - OVERRIDE_VECTOR) as usize;
                self.zmm[quadword / 8].as_chunks_mut::<8>().0[quadword % 8] = value.to_le_bytes();
            }
            // applied by `Machine::set_mode`
            OVERRIDE_MODE => {}
            _ => panic!("unknown override {id}"),
        }
    }

    fn set_all(&mut self, overrides: &[Override]) {
        for &(id, value) in overrides {
            self.set(id, value);
        }
    }
}

/// An emulated CPU with the recorder's address space, on which forms run one after another.
struct Machine {
    h: Harness,
    engine: Engine,
    mode: u64,
    layout: Option<[u8; WINDOW_PAGES]>,
    pattern: Vec<u8>,
}

impl Machine {
    fn new(forms: &[Form], engine: Engine) -> Option<Machine> {
        let mut code = vec![HLT; (forms.len() + 1) * SLOT_BYTES];
        for (form, slot) in forms.iter().zip(code.as_chunks_mut::<SLOT_BYTES>().0) {
            slot[..form.code.len()].copy_from_slice(form.code);
        }
        let mut h = Harness::new(&code);
        if engine == Engine::Jit && !h.enable_jit() {
            return None;
        }
        h.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
        h.cpu.xcr0 = XCR0_SUPPORTED;
        let mut rng = super::Rng(PATTERN_SEED);
        let pattern = (0..WINDOW_BYTES / 8)
            .flat_map(|_| (rng.next() | 0x0101_0101_0101_0101).to_le_bytes())
            .collect();
        Some(Machine {
            h,
            engine,
            mode: 0,
            layout: None,
            pattern,
        })
    }

    fn set_mode(&mut self, mode: u64) {
        if self.mode != mode {
            assert!(matches!(mode, MODE_USER64 | MODE_COMPAT32));
            self.mode = mode;
            self.layout = None;
            environment::enter_user_process(&mut self.h, mode == MODE_COMPAT32);
            // As under Linux; it does nothing until RFLAGS.AC is set.
            self.h.cpu.cr0 |= CR0_AM;
        }
    }

    fn protect(&mut self, layout: [u8; WINDOW_PAGES]) {
        if self.layout == Some(layout) {
            return;
        }
        self.layout = Some(layout);
        const PAGE_TABLE_INDEX: u64 = 0x1ff;
        let cpu = &mut self.h.cpu;
        for (page, protection) in layout.into_iter().enumerate() {
            let linear = WINDOW + page as u64 * PAGE;
            let mut table = cpu.cr3;
            for shift in [39, 30, 21] {
                let entry = table + (linear >> shift & PAGE_TABLE_INDEX) * 8;
                table = read_pte(cpu, entry) & PTE_ADDRESS_BITS;
            }
            let rights = match protection {
                PROTECT_NONE => 0,
                PROTECT_READ => PTE_P | PTE_U,
                PROTECT_WRITE => PTE_P | PTE_U | PTE_W,
                _ => panic!("unknown protection {protection}"),
            };
            let entry = table + (linear >> 12 & PAGE_TABLE_INDEX) * 8;
            write_pte(cpu, entry, linear | PTE_NX | rights);
        }
        cpu.flush_tlb();
    }

    fn run(&mut self, start: &Registers, memory: &[u8], rip: u64) -> Stop {
        self.h.write(WINDOW, memory);
        for (register, bytes) in start.zmm.iter().enumerate() {
            set_zmm(&mut self.h, register, bytes);
        }
        let cpu = &mut self.h.cpu;
        cpu.gpr = start.gpr;
        cpu.rip = rip;
        cpu.set_eflags_arith(start.rflags);
        cpu.eflags = start.rflags;
        cpu.opmask = start.opmask;
        cpu.mxcsr = start.mxcsr;
        cpu.fcw = start.x87.fcw;
        cpu.fsw = start.x87.fsw;
        cpu.ftw = start.x87.ftw as _;
        // The recorder loads them as zeros each time, and fnstenv shows what the last form left.
        cpu.x87_pointers = Default::default();
        cpu.st = start.x87.st;
        self.h.run(STEP_LIMIT)
    }

    fn registers(&self) -> Registers {
        let cpu = &self.h.cpu;
        let top = (cpu.fsw >> FSW_TOP_SHIFT) as usize;
        Registers {
            gpr: cpu.gpr,
            rflags: cpu.eflags_full(),
            mxcsr: cpu.mxcsr,
            x87: X87 {
                fcw: cpu.fcw,
                fsw: cpu.fsw,
                ftw: cpu.ftw as u8,
                st: std::array::from_fn(|i| cpu.st[(top + i) % X87_REGISTERS]),
            },
            zmm: std::array::from_fn(|register| zmm_of(&self.h, register)),
            opmask: cpu.opmask,
        }
    }

    /// How a run differs from `expected`, or `None`.
    fn difference(
        &mut self,
        start: &Registers,
        memory: &[u8],
        code: Range<u64>,
        slide: u64,
        expected: &Outcome,
        ignored: u8,
    ) -> Option<String> {
        let Range {
            start: at,
            end: next,
        } = code;
        let stop = self.run(start, memory, at);
        let rip = self.h.cpu.rip;
        // In ring 3 the hlt that ends every form is a #GP.
        let completed = matches!(stop, Stop::Fault { vector: 13, .. }) && rip == next;
        let Stop::Fault {
            vector, error_code, ..
        } = stop
        else {
            return Some(format!("stopped with {stop:?} at {rip:#x}"));
        };
        let Some(fault) = &expected.fault else {
            return (!completed).then(|| {
                format!(
                    "hardware completed, emulator raised {} at {:+}",
                    self.fault_text(vector, error_code, slide),
                    rip.wrapping_sub(at) as i64
                )
            });
        };
        let cr2 = match fault.cr2 {
            CR2_FROM_SLIDE => slide.wrapping_add(fault.cr2_offset),
            CR2_FROM_BOUNDARY => BOUNDARY.wrapping_add(fault.cr2_offset),
            _ => fault.cr2_offset,
        };
        let hardware = || {
            let mut text = format!("hardware #{}({:#x})", fault.vector, fault.error_code);
            if fault.cr2 != CR2_NONE {
                let _ = write!(text, " cr2 {cr2:#x}");
            }
            text
        };
        if completed {
            return Some(format!("{}, emulator completed", hardware()));
        }
        let cr2_matches =
            vector != VECTOR_PAGE_FAULT || ignored & IGNORE_CR2 != 0 || self.h.cpu.cr2 == cr2;
        if vector != fault.vector || error_code.unwrap_or(0) != fault.error_code || !cr2_matches {
            return Some(format!(
                "{}, emulator {}",
                hardware(),
                self.fault_text(vector, error_code, slide)
            ));
        }
        let want_rip = match fault.rip {
            RIP_AFTER_INSTRUCTION => next,
            RIP_ELSEWHERE => fault.rip_elsewhere,
            _ => at,
        };
        if rip != want_rip {
            return Some(format!(
                "{}: rip {want_rip:#x}, emulator {rip:#x}",
                hardware()
            ));
        }
        if ignored & IGNORE_STATE != 0 {
            return None;
        }
        self.state_difference(start, memory, fault)
            .map(|difference| format!("{}: {difference}", hardware()))
    }

    fn fault_text(&self, vector: u8, error_code: Option<u32>, slide: u64) -> String {
        let mut text = format!("#{vector}({:#x})", error_code.unwrap_or(0));
        if vector == VECTOR_PAGE_FAULT {
            let cr2 = self.h.cpu.cr2;
            let _ = write!(text, " cr2 {cr2:#x} (slide {slide:#x})");
        }
        text
    }

    fn state_difference(&self, start: &Registers, memory: &[u8], fault: &Fault) -> Option<String> {
        const COMPARED_FLAGS: u64 = ARITH | DF | AC | TF;
        let have = self.registers();
        let mut text = String::new();
        for register in 0..16 {
            let want = fault.gpr[register].unwrap_or(start.gpr[register]);
            if have.gpr[register] != want {
                let _ = write!(
                    text,
                    "{} {want:#x}, emulator {:#x}; ",
                    super::GPR_NAMES[register],
                    have.gpr[register]
                );
            }
        }
        let want = fault.rflags.unwrap_or(start.rflags & !RF);
        if (have.rflags ^ want) & COMPARED_FLAGS != 0 {
            let _ = write!(text, "rflags {want:#x}, emulator {:#x}; ", have.rflags);
        }
        let want = fault.mxcsr.unwrap_or(start.mxcsr);
        if have.mxcsr != want {
            let _ = write!(text, "mxcsr {want:#x}, emulator {:#x}; ", have.mxcsr);
        }
        let want = fault.x87.unwrap_or(start.x87);
        if have.x87 != want {
            let _ = write!(
                text,
                "x87 fcw {:#x} fsw {:#x} ftw {:#x} st0 {}, emulator {:#x} {:#x} {:#x} {}; ",
                want.fcw,
                want.fsw,
                want.ftw,
                hex(&want.st[0]),
                have.x87.fcw,
                have.x87.fsw,
                have.x87.ftw,
                hex(&have.x87.st[0])
            );
        }
        let mut vectors = start.zmm;
        for &(register, value) in &fault.zmm {
            vectors[register] = value;
        }
        for register in 0..32 {
            if have.zmm[register] != vectors[register] {
                let _ = write!(
                    text,
                    "zmm{register} {}, emulator {}; ",
                    hex(&vectors[register]),
                    hex(&have.zmm[register])
                );
            }
        }
        let mut masks = start.opmask;
        for &(register, value) in &fault.opmask {
            masks[register] = value;
        }
        if have.opmask != masks {
            let _ = write!(text, "k {masks:x?}, emulator {:x?}; ", have.opmask);
        }
        let window = &self.h.cpu.ram[WINDOW as usize..][..WINDOW_BYTES];
        let mut contents = memory.to_vec();
        for &(offset, bytes) in &fault.memory {
            contents[offset..offset + bytes.len()].copy_from_slice(bytes);
        }
        if let Some(offset) = (0..WINDOW_BYTES).find(|&at| window[at] != contents[at]) {
            let end = (offset + 16).min(WINDOW_BYTES);
            let _ = write!(
                text,
                "memory {:#x} {}, emulator {}; ",
                WINDOW + offset as u64,
                hex(&contents[offset..end]),
                hex(&window[offset..end])
            );
        }
        (!text.is_empty()).then_some(text)
    }

    /// The bytes of the window the form changes, over two runs from complementary contents.
    fn written(&mut self, start: &Registers, memory: &[u8], at: u64) -> Vec<bool> {
        let complement: Vec<u8> = memory.iter().map(|byte| !byte).collect();
        let mut changed = vec![false; WINDOW_BYTES];
        for contents in [memory, &complement] {
            self.run(start, contents, at);
            let window = &self.h.cpu.ram[WINDOW as usize..][..WINDOW_BYTES];
            for (offset, changed) in changed.iter_mut().enumerate() {
                *changed |= window[offset] != contents[offset];
            }
        }
        changed
    }
}

/// Which positions of a run of equal outcomes to replay.
#[derive(Clone, Copy)]
pub(super) enum Positions {
    /// The first and the last, where the extent of an access shows, and with AC set the powers of
    /// two between them.
    Ends,
    Every,
}

impl File {
    pub(super) const fn new(bytes: &'static [u8]) -> File {
        File {
            bytes,
            parsed: OnceLock::new(),
        }
    }

    fn contents(&self) -> &Contents {
        self.parsed.get_or_init(|| parse(self.bytes))
    }

    pub(super) fn group_names(&self) -> Vec<&'static str> {
        self.contents().groups.iter().map(|group| group.0).collect()
    }

    /// Replays the forms of a group on both engines and panics with what differs.
    #[track_caller]
    pub(super) fn check(&self, group: &str, positions: Positions) {
        self.check_on(&[Engine::Interpreter, Engine::Jit], group, positions);
    }

    /// `check` on some engines, for a group that takes long.
    #[track_caller]
    fn check_on(&self, engines: &[Engine], group: &str, positions: Positions) {
        let contents = self.contents();
        let &(_, first, count) = contents
            .groups
            .iter()
            .find(|(name, ..)| *name == group)
            .unwrap_or_else(|| panic!("no group {group}"));
        assert!(count > 0);
        let forms = &contents.forms[first..first + count];
        let mut failures = Vec::new();
        for &engine in engines {
            let Some(mut machine) = Machine::new(forms, engine) else {
                continue;
            };
            let derived = Registers::derived();
            for (slot, form) in forms.iter().enumerate() {
                let at = CODE_BASE + (slot * SLOT_BYTES) as u64;
                check_form(
                    contents,
                    form,
                    at,
                    &derived,
                    &mut machine,
                    positions,
                    &mut failures,
                );
            }
        }
        if !failures.is_empty() {
            let shown = failures.len().min(shown_limit());
            panic!(
                "{} differences from hardware in {group}:\n{}",
                failures.len(),
                failures[..shown].join("\n")
            );
        }
    }
}

fn shown_limit() -> usize {
    std::env::var("UEMULATOR_HWCORPUS_SHOWN").map_or(FAILURES_SHOWN, |n| n.parse().unwrap())
}

fn check_form(
    contents: &Contents,
    form: &Form,
    at: u64,
    derived: &Registers,
    machine: &mut Machine,
    positions: Positions,
    failures: &mut Vec<String>,
) {
    let mode = form
        .overrides
        .iter()
        .find(|(id, _)| *id == OVERRIDE_MODE)
        .map_or(MODE_USER64, |&(_, mode)| mode);
    machine.set_mode(mode);
    let memory = if form.fill == FILL_ZERO {
        vec![0; WINDOW_BYTES]
    } else {
        machine.pattern.clone()
    };
    let mut start = derived.clone();
    start.set_all(&contents.base);
    start.set_all(&form.overrides);
    let engine = machine.engine;
    let mut fail = |what: String| {
        failures.push(format!(
            "{engine:?} {}: {} [{}{}]: {what}",
            form.name,
            form.source,
            hex(form.code),
            if mode == MODE_COMPAT32 {
                ", 32-bit"
            } else {
                ""
            },
        ));
    };
    for result in &contents.profiles[form.profile] {
        if result.ignored & IGNORE_ALL != 0 {
            continue;
        }
        let sweep = &contents.sweeps[result.sweep];
        assert_eq!(
            result.runs.iter().map(|run| run.0).sum::<usize>(),
            sweep.count
        );
        machine.protect(sweep.layout);
        let mut swept = start.clone();
        swept.set_all(&sweep.overrides);
        let checks_alignment = sweep
            .overrides
            .iter()
            .any(|&(number, value)| number == OVERRIDE_RFLAGS && value & AC != 0);
        let mut first = 0;
        for &(count, outcome) in &result.runs {
            let chosen: Vec<usize> = match positions {
                Positions::Ends if count > 1 => {
                    let powers = (0..usize::BITS).map(|bit| 1 << bit);
                    let inside = powers.take_while(|&at| checks_alignment && at < count - 1);
                    inside
                        .map(|at| first + at)
                        .chain([first, first + count - 1])
                        .collect()
                }
                _ => (first..first + count).collect(),
            };
            first += count;
            for position in chosen {
                let mut state = swept.clone();
                let mut slide = 0;
                if sweep.slide == NO_SLIDE {
                    state.set_all(&sweep.positions[position]);
                } else {
                    slide = if sweep.step == 0 {
                        sweep.start << position
                    } else {
                        (sweep.step.wrapping_mul(position as u64)).wrapping_add(sweep.start)
                    };
                    state.set(sweep.slide, slide);
                }
                if let Some(difference) = machine.difference(
                    &state,
                    &memory,
                    at..at + form.code.len() as u64,
                    slide,
                    &contents.outcomes[outcome],
                    result.ignored,
                ) {
                    fail(format!(
                        "{} at {position} ({}): {difference}",
                        layout_text(&sweep.layout, &sweep.overrides),
                        if sweep.slide == NO_SLIDE {
                            format!("{:x?}", sweep.positions[position])
                        } else {
                            format!("boundary {:+}", slide.wrapping_sub(BOUNDARY) as i64)
                        }
                    ));
                }
            }
        }
    }
    // The register that slides is the one of the first slide.
    let slide = contents.profiles[form.profile]
        .iter()
        .map(|result| contents.sweeps[result.sweep].slide)
        .find(|slide| *slide != NO_SLIDE);
    if form.ignored & IGNORE_WRITTEN == 0
        && let Some(slide) = slide
    {
        machine.protect([PROTECT_WRITE; WINDOW_PAGES]);
        start.set(slide, BOUNDARY);
        let have = machine.written(&start, &memory, at);
        let mut want = vec![false; WINDOW_BYTES];
        for &(offset, length) in &contents.written[form.written] {
            let first = (BOUNDARY - WINDOW).wrapping_add_signed(offset) as usize;
            want[first..first + length].fill(true);
        }
        if let Some(byte) = (0..WINDOW_BYTES).find(|&byte| have[byte] != want[byte]) {
            fail(format!(
                "byte {:+} written: hardware {}, emulator {}",
                (WINDOW + byte as u64).wrapping_sub(BOUNDARY) as i64,
                want[byte],
                have[byte]
            ));
        }
    }
}

fn layout_text(layout: &[u8], overrides: &[Override]) -> String {
    let mut text: String = layout
        .iter()
        .map(|&protection| ['-', 'r', 'w'][protection as usize])
        .collect();
    if !overrides.is_empty() {
        let _ = write!(text, " {overrides:x?}");
    }
    text
}

static FOOTPRINTS: File = File::new(include_bytes!("data/footprint.bin"));

/// The recorder derives the starting state like the rest of the corpus, and its memory pattern by
/// the same generator; this pins the second (`footprint --pattern-hash`).
#[test]
fn window_pattern_matches_the_recorder() {
    let machine = Machine::new(&[], Engine::Interpreter).unwrap();
    assert_eq!(fnv(&machine.pattern), PATTERN_HASH);
}

const PATTERN_HASH: u64 = 0x769e_b4a8_67dc_7e0d;

#[test]
fn legacy() {
    FOOTPRINTS.check("legacy", Positions::Ends);
}

#[test]
fn legacy_32() {
    FOOTPRINTS.check("legacy_32", Positions::Ends);
}

#[test]
fn vex() {
    FOOTPRINTS.check("vex", Positions::Ends);
}

#[test]
fn vex_32() {
    FOOTPRINTS.check("vex_32", Positions::Ends);
}

#[test]
fn evex_interpreter() {
    FOOTPRINTS.check_on(&[Engine::Interpreter], "evex", Positions::Ends);
}

#[test]
fn evex_jit() {
    FOOTPRINTS.check_on(&[Engine::Jit], "evex", Positions::Ends);
}

#[test]
fn evex_32() {
    FOOTPRINTS.check("evex_32", Positions::Ends);
}

#[test]
fn implicit() {
    FOOTPRINTS.check("implicit", Positions::Ends);
}

/// The recordings start with AC set. Here popf sets it in the middle of a block, whose next
/// instruction is already subject to the check.
#[test]
fn popf_turns_alignment_checks_on_within_a_block() {
    // pushfq; or dword ptr [rsp], 0x40000; popfq; mov eax, dword ptr [rbx + 1]; hlt
    const LOAD_AT: u64 = 9;
    let form = Form {
        name: "popf",
        source: "",
        code: &[
            0x9c, 0x81, 0x0c, 0x24, 0x00, 0x00, 0x04, 0x00, 0x9d, 0x8b, 0x43, 0x01, 0xf4,
        ],
        overrides: Vec::new(),
        fill: FILL_ZERO,
        ignored: 0,
        written: 0,
        profile: 0,
    };
    const RBX: u8 = 3;
    const RSP: u8 = 4;
    for engine in [Engine::Interpreter, Engine::Jit] {
        let Some(mut machine) = Machine::new(core::slice::from_ref(&form), engine) else {
            continue;
        };
        machine.set_mode(MODE_USER64);
        machine.protect([PROTECT_WRITE; WINDOW_PAGES]);
        let mut start = Registers::derived();
        start.set_all(&[(RBX, WINDOW), (RSP, BOUNDARY)]);
        let stop = machine.run(&start, &[0; WINDOW_BYTES], CODE_BASE);
        assert!(
            matches!(
                stop,
                Stop::Fault {
                    vector: VECTOR_ALIGNMENT_CHECK,
                    error_code: Some(0),
                    ..
                }
            ),
            "{engine:?}: {stop:?}"
        );
        assert_eq!(machine.h.cpu.rip, CODE_BASE + LOAD_AT, "{engine:?}");
    }
}

/// Every position of a file `footprint.py --out` or `priority.py --out` wrote, or of the committed
/// footprints.
#[test]
#[ignore = "slow: every position, not only where outcomes change"]
fn every_position() {
    let from_disk;
    let file = match std::env::var("UEMULATOR_FOOTPRINT_FILE") {
        Ok(path) => {
            from_disk = File::new(std::fs::read(path).unwrap().leak());
            &from_disk
        }
        Err(_) => &FOOTPRINTS,
    };
    let positions = match std::env::var("UEMULATOR_FOOTPRINT_ENDS") {
        Ok(_) => Positions::Ends,
        Err(_) => Positions::Every,
    };
    let mut failed = false;
    for group in file.group_names() {
        failed |= std::panic::catch_unwind(|| file.check(group, positions)).is_err();
    }
    assert!(!failed);
}
