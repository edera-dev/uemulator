//! The hardware corpus: thousands of cases recorded on a real x86_64 CPU (instruction snippets
//! and compiled C programs), each replayed here on the interpreter and on the JIT and compared
//! with what the silicon did. Unlike the differential tests, the oracle is not the interpreter,
//! so a bug both engines share still fails. `hack/hwcorpus/README.md` says how the data is made
//! and how to regenerate it; nothing here may be edited by hand except this file.
//!
//! A case starts from a state derived from its seed (`State::derive`, which must stay
//! bit-for-bit identical to `derive_state` in `hack/hwcorpus/runner.c`) plus a few register
//! overrides, runs from `CODE_BASE + entry` until `hlt` or a fault, and is compared on the
//! general registers, the arithmetic flags its generator says are defined, MXCSR, the x87
//! state, all 32 ZMM registers, the opmask registers, and three memory windows (scratch, the
//! top of the stack and the code itself).

use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::cpu::exception::{VECTOR_GENERAL_PROTECTION, VECTOR_PAGE_FAULT};
use crate::cpu::flags::ARITH;
use crate::cpu::sys::{CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE};
use crate::cpu::xsave::XCR0_SUPPORTED;
use crate::testkit::{CODE_BASE, HLT, Harness, SCRATCH, SCRATCH_BYTES, STACK_TOP, Stop};

use segment_state::{
    NOT_COMPARED, OVERRIDE_LAST, OVERRIDE_SELECTORS, SegmentEnd, SegmentStart, linear_rip,
};

mod addressing;
mod alu;
mod approx;
mod approx_forms;
mod avx;
mod avx512;
mod bits;
mod bmi;
mod code16;
mod compiled32;
mod compiled64;
mod crypto;
mod decode_strings;
mod decoding;
mod environment;
mod faults;
mod float_images;
mod float_sequences;
mod float_tables;
mod flow;
mod footprint;
mod hunt;
mod integer;
mod lanes;
mod litmus;
mod mmx;
mod moves;
mod muldiv;
mod opcode_map;
mod priority;
mod programs;
mod programs32;
mod segment_state;
mod segments;
mod sequences;
mod sequences_hunt;
mod sequences_x87;
mod shifts;
mod smc;
mod sse_fp;
mod sse_int;
mod state;
mod stepping;
mod strings;
mod sweep32;
mod sweep64;
mod sweep_evex;
mod sweep_evex32;
mod sweep_vex;
mod sweep_vex32;
mod system;
mod tables;
mod trace;
mod undefined;
mod undefined_state;
mod vector;
mod x87;

/// The bytes of scratch memory the seed fills; the rest of `SCRATCH_BYTES` starts zero.
const SEEDED_BYTES: usize = 0x10000;
/// Native runs map the stack from here to `STACK_MAP_END`, zeroed; the emulator matches it.
const STACK_MAP: u64 = 0x70_0000;
const STACK_MAP_END: u64 = 0x81_0000;
/// Overrides 0-15 are general registers; these are the others (`runner.c` has the same list).
const OVERRIDE_RFLAGS: u8 = 16;
const OVERRIDE_MXCSR: u8 = 17;
const OVERRIDE_FCW: u8 = 18;
/// How the case runs: absent, at CPL 0 on the harness's identity map; otherwise as the
/// recorder's user process did (`environment`), in one of these modes.
const OVERRIDE_MODE: u8 = 19;
/// Not part of the starting state: the general register an instruction leaves undefined, and which
/// of its bits, so that they are not compared.
const OVERRIDE_UNDEFINED_REGISTER: u8 = 40;
const OVERRIDE_UNDEFINED_BITS: u8 = 41;
/// The general registers, a bit each, that hold what another processor may answer differently.
const OVERRIDE_PROCESSOR_REGISTERS: u8 = 42;
const MODE_USER64: u64 = 1;
const MODE_COMPAT32: u64 = 2;
/// Where the code is mapped a second time, in ring 3 (`environment::map_code_alias`).
const OVERRIDE_CODE_ALIAS: u8 = 60;
const MXCSR_RESET: u32 = 0x1f80;
const FCW_RESET: u16 = 0x37f;
const FSW_TOP_SHIFT: u16 = 11;
/// A case's `flags_mask` holds the RFLAGS bits to compare in its low half and the x87 status
/// word bits to ignore in its high half.
const RFLAGS_COMPARED: u64 = 0xffff;
const FSW_IGNORE_SHIFT: u32 = 16;
const X87_REGISTERS: usize = 8;
/// More than this many retired instructions means a runaway case; the slowest compiled
/// program in the corpus needs a few million.
const INSTRUCTION_LIMIT: u64 = 400_000_000;
/// `runner.c` drops the changed runs of a region past this many bytes and keeps only its hash.
const RUNS_OMITTED: u32 = u32::MAX;

/// `Expected::stop` of a case that ended in a fault.
const STOP_FAULT: u8 = 1;

/// The longest x86 instruction.
#[cfg(feature = "jit")]
const MAX_INSN_BYTES: usize = 15;

/// Every category, for walking the whole corpus (`Corpus::take_census`) and finding one by name.
pub(crate) static CORPORA: &[&Corpus] = &[
    &addressing::CORPUS,
    &alu::CORPUS,
    &approx_forms::CORPUS,
    &avx::CORPUS,
    &avx512::CORPUS,
    &bits::CORPUS,
    &bmi::CORPUS,
    &code16::CORPUS,
    &compiled32::CORPUS,
    &compiled64::CORPUS,
    &crypto::CORPUS,
    &faults::CORPUS,
    &float_sequences::CORPUS,
    &flow::CORPUS,
    &lanes::CORPUS,
    &mmx::CORPUS,
    &moves::CORPUS,
    &muldiv::CORPUS,
    &programs::CORPUS,
    &programs32::CORPUS,
    &segments::CORPUS,
    &sequences::CORPUS,
    &sequences_x87::CORPUS,
    &shifts::CORPUS,
    &smc::CORPUS,
    &sse_fp::CORPUS,
    &sse_int::CORPUS,
    &state::CORPUS,
    &stepping::CORPUS,
    &strings::CORPUS,
    &sweep32::CORPUS,
    &sweep64::CORPUS,
    &sweep_evex::CORPUS,
    &sweep_evex32::CORPUS,
    &sweep_vex::CORPUS,
    &sweep_vex32::CORPUS,
    &system::CORPUS,
    &undefined::CORPUS,
    &undefined_state::CORPUS,
    &x87::CORPUS,
];

/// What one JIT backend did with the corpus, by instruction form (`Insn::histogram_key`).
#[cfg(feature = "jit")]
#[derive(Default)]
pub(crate) struct Census {
    /// Instructions the interpreter retired, stepping one at a time (a repeated string
    /// instruction counts once per iteration).
    pub executed: std::collections::BTreeMap<u64, u64>,
    /// `helper_exec` calls on the JIT: the form went to the interpreter, whether because no
    /// lowering exists or because an inline lowering's fallback was taken.
    pub interpreted: std::collections::BTreeMap<u64, u64>,
    /// The first case that ran each form, as `category/case`.
    pub example: std::collections::BTreeMap<u64, String>,
}

/// One category's data file, parsed on first use.
pub(crate) struct Corpus {
    category: &'static str,
    bytes: &'static [u8],
    parsed: OnceLock<Parsed>,
}

struct Parsed {
    blobs: Vec<&'static [u8]>,
    cases: Vec<Case>,
}

struct Case {
    name: &'static str,
    source: &'static str,
    blob: usize,
    entry: u32,
    seed: u64,
    overrides: Vec<(u8, u64)>,
    flags_mask: u64,
    expected: Expected,
}

impl Case {
    /// The bits of general register `register` that the case leaves undefined, or to the processor.
    fn undefined_bits(&self, register: usize) -> u64 {
        let label = |key| self.overrides.iter().find(|label| label.0 == key);
        if label(OVERRIDE_PROCESSOR_REGISTERS).is_some_and(|label| label.1 >> register & 1 != 0) {
            return u64::MAX;
        }
        match label(OVERRIDE_UNDEFINED_REGISTER) {
            Some(&(_, undefined)) if undefined == register as u64 => {
                label(OVERRIDE_UNDEFINED_BITS).unwrap().1
            }
            _ => 0,
        }
    }
}

struct Expected {
    /// 0: halted at the final `hlt`; 1: faulted with `vector`.
    stop: u8,
    vector: u8,
    error_code: u32,
    rip: u64,
    gpr: [Option<u64>; 16],
    rflags: u64,
    mxcsr: u32,
    x87: Option<X87>,
    zmm: [Option<[u8; 64]>; 32],
    opmask: [Option<u64>; 8],
    regions: Vec<Region>,
    /// Recorded for page faults only.
    cr2: Option<u64>,
    /// Recorded for segmented cases only.
    segments: Option<SegmentEnd>,
}

#[derive(PartialEq, Eq, Clone, Copy)]
struct X87 {
    fcw: u16,
    fsw: u16,
    /// Abridged tag word, one bit per physical register (FXSAVE layout).
    ftw: u8,
    /// ST(0)-ST(7) in stack order, as FXSAVE stores them.
    st: [[u8; 10]; 8],
}

struct Region {
    base: u64,
    len: usize,
    hash: u64,
    /// The bytes that differ from the initial contents, as (offset, bytes); `None` when the
    /// recorder found too many to keep.
    runs: Option<Vec<(usize, &'static [u8])>>,
}

impl Region {
    /// Whether memory is as recorded, without copying it. Says no when there are no runs.
    fn matches(&self, h: &Harness, state: &State, blob: &[u8]) -> bool {
        static ZEROS: [u8; (STACK_MAP_END - STACK_MAP) as usize] =
            [0; (STACK_MAP_END - STACK_MAP) as usize];
        let Some(runs) = &self.runs else {
            return false;
        };
        let start = self.base as usize;
        let actual = &h.cpu.ram[start..start + self.len];
        let initial = match self.base {
            SCRATCH => &state.scratch[..],
            CODE_BASE => blob,
            _ => &ZEROS[..self.len],
        };
        let mut at = 0;
        for &(offset, bytes) in runs {
            let end = offset + bytes.len();
            if actual[at..offset] != initial[at..offset] || &actual[offset..end] != bytes {
                return false;
            }
            at = end;
        }
        actual[at..] == initial[at..self.len]
    }
}

struct Reader {
    bytes: &'static [u8],
    at: usize,
}

impl Reader {
    fn take(&mut self, len: usize) -> &'static [u8] {
        let slice = &self.bytes[self.at..self.at + len];
        self.at += len;
        slice
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u16(&mut self) -> u16 {
        u16::from_le_bytes(self.take(2).try_into().unwrap())
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn str(&mut self, len: usize) -> &'static str {
        std::str::from_utf8(self.take(len)).unwrap()
    }
}

fn parse(bytes: &'static [u8]) -> Parsed {
    let mut r = Reader { bytes, at: 0 };
    assert_eq!(r.take(4), b"HWC1", "not a hardware corpus file");
    let blob_count = r.u32() as usize;
    let blobs = (0..blob_count)
        .map(|_| {
            let len = r.u32() as usize;
            r.take(len)
        })
        .collect();
    let case_count = r.u32() as usize;
    let mut cases = Vec::with_capacity(case_count);
    for _ in 0..case_count {
        let name_len = r.u16() as usize;
        let name = r.str(name_len);
        let source_len = r.u32() as usize;
        let source = r.str(source_len);
        let blob = r.u32() as usize;
        let entry = r.u32();
        let seed = r.u64();
        let override_count = r.u8();
        let overrides: Vec<(u8, u64)> = (0..override_count).map(|_| (r.u8(), r.u64())).collect();
        let segmented = overrides.iter().any(|&(o, _)| o == OVERRIDE_SELECTORS);
        let flags_mask = r.u32() as u64;
        let expected_len = r.u32() as usize;
        let end = r.at + expected_len;
        let expected = parse_expected(&mut r, segmented);
        assert_eq!(r.at, end, "{name}: expected-state record length");
        cases.push(Case {
            name,
            source,
            blob,
            entry,
            seed,
            overrides,
            flags_mask,
            expected,
        });
    }
    assert_eq!(r.at, bytes.len(), "trailing bytes in the corpus");
    Parsed { blobs, cases }
}

fn parse_expected(r: &mut Reader, segmented: bool) -> Expected {
    let stop = r.u8();
    let vector = r.u8();
    let error_code = r.u32();
    let rip = r.u64();
    let changed = r.u16();
    let gpr = std::array::from_fn(|i| (changed & 1 << i != 0).then(|| r.u64()));
    let rflags = r.u64();
    let mxcsr = r.u32();
    let x87 = (r.u8() != 0).then(|| X87 {
        fcw: r.u16(),
        fsw: r.u16(),
        ftw: r.u8(),
        st: std::array::from_fn(|_| r.take(10).try_into().unwrap()),
    });
    let vectors_changed = r.u32();
    let zmm = std::array::from_fn(|v| {
        (vectors_changed & 1 << v != 0).then(|| r.take(64).try_into().unwrap())
    });
    let masks_changed = r.u8();
    let opmask = std::array::from_fn(|i| (masks_changed & 1 << i != 0).then(|| r.u64()));
    let region_count = r.u8();
    let regions = (0..region_count)
        .map(|_| {
            let base = r.u64();
            let len = r.u32() as usize;
            let hash = r.u64();
            let run_count = r.u32();
            let runs = (run_count != RUNS_OMITTED).then(|| {
                (0..run_count)
                    .map(|_| {
                        let offset = r.u32() as usize;
                        let len = r.u16() as usize;
                        (offset, r.take(len))
                    })
                    .collect()
            });
            Region {
                base,
                len,
                hash,
                runs,
            }
        })
        .collect();
    let cr2 = (stop == STOP_FAULT && vector == VECTOR_PAGE_FAULT).then(|| r.u64());
    let segments = segmented.then(|| SegmentEnd::parse(r));
    Expected {
        stop,
        vector,
        error_code,
        rip,
        gpr,
        rflags,
        mxcsr,
        x87,
        zmm,
        opmask,
        regions,
        cr2,
        segments,
    }
}

/// splitmix64, matching `next` in `runner.c`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn interesting(&mut self) -> u64 {
        const BOUNDARIES: [u64; 16] = [
            0x7f,
            0x80,
            0xff,
            0x7fff,
            0x8000,
            0xffff,
            0x7fff_ffff,
            0x8000_0000,
            0xffff_ffff,
            0x7fff_ffff_ffff_ffff,
            0x8000_0000_0000_0000,
            0x1_0000_0000,
            0xffff_ffff_0000_0000,
            0x8000_0000_0000_0001,
            0x8080_8080_8080_8080,
            0x0101_0101_0101_0101,
        ];
        match self.next() % 16 {
            0 => 0,
            1 => 1,
            2 => !0,
            3 => self.next() & 0xff,
            4 => self.next() & 0xffff,
            5 => self.next() & 0xffff_ffff,
            6 => BOUNDARIES[(self.next() % 16) as usize],
            7 => {
                let boundary = BOUNDARIES[(self.next() % 16) as usize];
                boundary.wrapping_add(self.next() % 3).wrapping_sub(1)
            }
            8 => ((self.next() % 512) as i64 - 256) as u64,
            _ => self.next(),
        }
    }

    /// One 64-bit lane of a vector register or of seeded memory: random bits, pairs of
    /// interesting singles, an interesting double, small bytes, or an interesting integer.
    fn vector_lane(&mut self) -> u64 {
        // Zeros, ones, halves, NaNs (quiet and signaling), infinities, denormals, the largest
        // finite values and the integer-conversion boundaries.
        const SINGLES: [u32; 32] = [
            0x0000_0000,
            0x8000_0000,
            0x3f80_0000,
            0xbf80_0000,
            0x3fc0_0000,
            0x3dcc_cccd,
            0x4040_0000,
            0xc020_0000,
            0x5015_02f9,
            0x2edb_e6ff,
            0x7f80_0000,
            0xff80_0000,
            0x7fc0_0000,
            0x7f80_0001,
            0x0000_0001,
            0x7f7f_ffff,
            0x4b80_0001,
            0x3f00_0000,
            0x477f_e000,
            0xf149_f2ca,
            0x0080_0000,
            0x807f_ffff,
            0x47f1_2065,
            0x4f00_0000,
            0xcf00_0001,
            0x3eaa_aaab,
            0x40e0_0000,
            0x437f_8000,
            0xbf40_0000,
            0x7e96_7699,
            0x4f80_0000,
            0xffc0_0001,
        ];
        const DOUBLES: [u64; 16] = [
            0x0000_0000_0000_0000,
            0x8000_0000_0000_0000,
            0x3ff0_0000_0000_0000,
            0xbff8_0000_0000_0000,
            0x3fb9_9999_9999_999a,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff8_0000_0000_0000,
            0x7ff0_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x7fef_ffff_ffff_ffff,
            0x41e0_0000_0000_0000,
            0xc3e0_0000_0000_0000,
            0x4415_af1d_78b5_8c40,
            0x3fd5_5555_5555_5555,
            0x0010_0000_0000_0000,
        ];
        match self.next() % 8 {
            4 => {
                let low = SINGLES[(self.next() % 32) as usize] as u64;
                let high = SINGLES[(self.next() % 32) as usize] as u64;
                low | high << 32
            }
            5 => DOUBLES[(self.next() % 16) as usize],
            6 => self.next() & 0x00ff_00ff_00ff_00ff,
            7 => self.interesting(),
            _ => self.next(),
        }
    }
}

/// The architectural state a case starts from.
struct State {
    gpr: [u64; 16],
    rflags: u64,
    zmm: [[u8; 64]; 32],
    opmask: [u64; 8],
    mxcsr: u32,
    fcw: u16,
    mode: Option<u64>,
    segments: Option<SegmentStart>,
    code_alias: Option<u64>,
    scratch: Vec<u8>,
}

impl State {
    /// Must consume the generator exactly as `derive_state` in `runner.c` does.
    fn derive(seed: u64, overrides: &[(u8, u64)]) -> State {
        let mut rng = Rng(seed);
        let mut gpr: [u64; 16] = std::array::from_fn(|_| rng.interesting());
        let mut rflags = rng.next() & ARITH;
        let mut zmm = [[0u8; 64]; 32];
        for register in &mut zmm {
            for lane in register.as_chunks_mut::<8>().0 {
                lane.copy_from_slice(&rng.vector_lane().to_le_bytes());
            }
        }
        let opmask = std::array::from_fn(|_| rng.next());
        let mut scratch = vec![0u8; SCRATCH_BYTES as usize];
        for qword in scratch[..SEEDED_BYTES].as_chunks_mut::<8>().0 {
            qword.copy_from_slice(&rng.vector_lane().to_le_bytes());
        }
        gpr[crate::testkit::RSP] = STACK_TOP;
        let mut mxcsr = MXCSR_RESET;
        let mut fcw = FCW_RESET;
        let mut mode = None;
        let mut segments = None;
        let mut code_alias = None;
        for &(register, value) in overrides {
            match register {
                0..16 => gpr[register as usize] = value,
                OVERRIDE_RFLAGS => rflags = value & ARITH,
                OVERRIDE_MXCSR => mxcsr = value as u32,
                OVERRIDE_FCW => fcw = value as u16,
                OVERRIDE_MODE => mode = Some(value),
                OVERRIDE_SELECTORS..=OVERRIDE_LAST => segments
                    .get_or_insert_with(SegmentStart::default)
                    .apply(register, value),
                OVERRIDE_UNDEFINED_REGISTER
                | OVERRIDE_UNDEFINED_BITS
                | OVERRIDE_PROCESSOR_REGISTERS => {}
                OVERRIDE_CODE_ALIAS => code_alias = Some(value),
                _ => panic!("unknown override {register}"),
            }
        }
        State {
            gpr,
            rflags,
            zmm,
            opmask,
            mxcsr,
            fcw,
            mode,
            segments,
            code_alias,
            scratch,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Engine {
    Interpreter,
    Jit,
}

/// FNV-1a, as `fnv` in `runner.c`.
fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

fn zmm_of(h: &Harness, register: usize) -> [u8; 64] {
    let cpu = &h.cpu;
    let lanes: [u128; 4] = if register < 16 {
        [
            cpu.xmm[register],
            cpu.ymm_hi[register],
            cpu.zmm_hi[register][0],
            cpu.zmm_hi[register][1],
        ]
    } else {
        cpu.zmm_extra[register - 16]
    };
    let mut bytes = [0u8; 64];
    for (chunk, lane) in bytes.as_chunks_mut::<16>().0.iter_mut().zip(lanes) {
        chunk.copy_from_slice(&lane.to_le_bytes());
    }
    bytes
}

fn set_zmm(h: &mut Harness, register: usize, bytes: &[u8; 64]) {
    let lane = |k: usize| u128::from_le_bytes(bytes[16 * k..16 * k + 16].try_into().unwrap());
    let cpu = &mut h.cpu;
    if register < 16 {
        cpu.xmm[register] = lane(0);
        cpu.ymm_hi[register] = lane(1);
        cpu.zmm_hi[register] = [lane(2), lane(3)];
    } else {
        cpu.zmm_extra[register - 16] = [lane(0), lane(1), lane(2), lane(3)];
    }
}

fn x87_of(h: &Harness) -> X87 {
    let cpu = &h.cpu;
    let top = (cpu.fsw >> FSW_TOP_SHIFT) as usize & (X87_REGISTERS - 1);
    X87 {
        fcw: cpu.fcw,
        fsw: cpu.fsw,
        ftw: cpu.ftw as u8,
        st: std::array::from_fn(|i| cpu.st[(top + i) & (X87_REGISTERS - 1)]),
    }
}

const GPR_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The starting values of the registers and memory a snippet names, for failure reports: the
/// state comes from a seed, so without this the inputs would be invisible.
fn describe_operands(source: &str, state: &State) -> String {
    let mut out = String::new();
    let mut seen = Vec::new();
    let words: Vec<&str> = source
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    for word in &words {
        if seen.contains(word) {
            continue;
        }
        seen.push(word);
        for prefix in ["xmm", "ymm", "zmm"] {
            if let Some(number) = word.strip_prefix(prefix)
                && let Ok(register) = number.parse::<usize>()
                && register < 32
            {
                let _ = writeln!(out, "  zmm{register} = {}", hex(&state.zmm[register]));
            }
        }
        if let Some(register) = GPR_NAMES.iter().position(|name| gpr_alias(word) == *name) {
            let _ = writeln!(
                out,
                "  {} = {:#018x}",
                GPR_NAMES[register], state.gpr[register]
            );
        }
        if let Some(number) = word.strip_prefix('k')
            && let Ok(register) = number.parse::<usize>()
            && register < 8
        {
            let _ = writeln!(out, "  k{register} = {:#018x}", state.opmask[register]);
        }
    }
    // [r15 + disp] operands: the 64 bytes there.
    for piece in source.split("[r15 + ").skip(1) {
        let digits: String = piece.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(displacement) = digits.parse::<u64>() {
            let address = state.gpr[15].wrapping_add(displacement);
            if let Some(offset) = address.checked_sub(SCRATCH)
                && offset + 64 <= SCRATCH_BYTES
            {
                let offset = offset as usize;
                let _ = writeln!(
                    out,
                    "  memory {address:#x} = {}",
                    hex(&state.scratch[offset..offset + 64])
                );
            }
        }
    }
    let _ = writeln!(
        out,
        "  rflags = {:#x}, mxcsr = {:#x}, fcw = {:#x}",
        state.rflags, state.mxcsr, state.fcw
    );
    out
}

/// The 64-bit name of a general register operand of any size.
fn gpr_alias(word: &str) -> &str {
    const ALIASES: [[&str; 5]; 16] = [
        ["rax", "eax", "ax", "al", "ah"],
        ["rcx", "ecx", "cx", "cl", "ch"],
        ["rdx", "edx", "dx", "dl", "dh"],
        ["rbx", "ebx", "bx", "bl", "bh"],
        ["rsp", "esp", "sp", "spl", "-"],
        ["rbp", "ebp", "bp", "bpl", "-"],
        ["rsi", "esi", "si", "sil", "-"],
        ["rdi", "edi", "di", "dil", "-"],
        ["r8", "r8d", "r8w", "r8b", "-"],
        ["r9", "r9d", "r9w", "r9b", "-"],
        ["r10", "r10d", "r10w", "r10b", "-"],
        ["r11", "r11d", "r11w", "r11b", "-"],
        ["r12", "r12d", "r12w", "r12b", "-"],
        ["r13", "r13d", "r13w", "r13b", "-"],
        ["r14", "r14d", "r14w", "r14b", "-"],
        ["r15", "r15d", "r15w", "r15b", "-"],
    ];
    ALIASES
        .iter()
        .find(|names| names.contains(&word))
        .map_or("", |names| names[0])
}

impl Corpus {
    pub(super) const fn new(category: &'static str, bytes: &'static [u8]) -> Self {
        Corpus {
            category,
            bytes,
            parsed: OnceLock::new(),
        }
    }

    pub(crate) fn category(&self) -> &'static str {
        self.category
    }

    fn parsed(&self) -> &Parsed {
        self.parsed.get_or_init(|| parse(self.bytes))
    }

    /// Replays case `index` on the interpreter and the JIT; panics with every difference from
    /// the hardware's result.
    #[track_caller]
    pub(super) fn check(&self, index: usize) {
        if let Some(failure) = self.failure(index) {
            panic!("{failure}");
        }
    }

    /// `check` for `count` cases from `first` on: every way to encode and address one instruction.
    #[track_caller]
    pub(super) fn check_range(&self, first: usize, count: usize) {
        let failures: Vec<String> = (first..first + count)
            .filter_map(|index| self.failure(index))
            .collect();
        if !failures.is_empty() {
            panic!(
                "{} of {count} cases:\n{}",
                failures.len(),
                failures.join("\n")
            );
        }
    }

    /// Replays case `index` on both engines and describes how they differ from the hardware.
    fn failure(&self, index: usize) -> Option<String> {
        let parsed = self.parsed();
        let case = &parsed.cases[index];
        if case.source.starts_with(NOT_COMPARED) {
            return None;
        }
        let state = State::derive(case.seed, &case.overrides);
        let mut report = String::new();
        for engine in [Engine::Interpreter, Engine::Jit] {
            if let Some(differences) = Self::replay(parsed, case, &state, engine)
                && !differences.is_empty()
            {
                let _ = writeln!(report, "  {engine:?}:");
                for line in differences {
                    let _ = writeln!(report, "    {line}");
                }
            }
        }
        if report.is_empty() {
            return None;
        }
        Some(format!(
            "{}/{} differs from hardware (seed {:#x}):\n{}\ninitial operands:\n{}{report}",
            self.category,
            case.name,
            case.seed,
            case.source,
            describe_operands(case.source, &state)
        ))
    }

    /// A harness for `case` in its initial state, ready to run, or `None` when `engine` is not
    /// available on this host.
    fn harness(parsed: &Parsed, case: &Case, state: &State, engine: Engine) -> Option<Harness> {
        let mut h = Harness::new(parsed.blobs[case.blob]);
        if engine == Engine::Jit && !h.enable_jit() {
            return None;
        }
        h.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
        h.cpu.xcr0 = XCR0_SUPPORTED;
        h.cpu.gpr = state.gpr;
        h.cpu.rip = CODE_BASE + case.entry as u64;
        h.cpu.set_eflags_arith(state.rflags);
        h.cpu.eflags &= !crate::cpu::flags::DF;
        for (register, bytes) in state.zmm.iter().enumerate() {
            set_zmm(&mut h, register, bytes);
        }
        h.cpu.opmask = state.opmask;
        h.cpu.mxcsr = state.mxcsr;
        h.cpu.fcw = state.fcw;
        h.cpu.fsw = 0;
        h.cpu.ftw = 0;
        h.cpu.st = [[0; 10]; X87_REGISTERS];
        h.write(SCRATCH, &state.scratch);
        h.write(STACK_MAP, &vec![0; (STACK_MAP_END - STACK_MAP) as usize]);
        match state.mode {
            None => {}
            Some(mode @ (MODE_USER64 | MODE_COMPAT32)) => {
                environment::enter_user_process(&mut h, mode == MODE_COMPAT32);
            }
            Some(mode) => panic!("unknown mode {mode}"),
        }
        if let Some(segments) = &state.segments {
            segments.enter(&mut h);
        }
        if let Some(alias) = state.code_alias {
            environment::map_code_alias(&mut h, alias);
        }
        Some(h)
    }

    /// Runs every case on the interpreter, one instruction at a time, and on the JIT with
    /// `Cpu::helper_histogram` on, and adds to `census` how often each instruction form ran and
    /// how often the JIT sent it to the interpreter (`jit::parity_tests`). Does nothing on a host
    /// without a JIT.
    #[cfg(feature = "jit")]
    pub(crate) fn take_census(&self, census: &mut Census) {
        let parsed = self.parsed();
        for case in &parsed.cases {
            let state = State::derive(case.seed, &case.overrides);
            let Some(mut jitted) = Self::harness(parsed, case, &state, Engine::Jit) else {
                return;
            };
            jitted.cpu.helper_histogram = Some(Default::default());
            jitted.run(INSTRUCTION_LIMIT);
            for (key, count) in jitted.cpu.helper_histogram.take().unwrap() {
                *census.interpreted.entry(key).or_default() += count;
            }
            let mut interpreted = Self::harness(parsed, case, &state, Engine::Interpreter).unwrap();
            let mut retired = 0;
            while retired < INSTRUCTION_LIMIT {
                let at = linear_rip(&interpreted);
                let Some(bytes) = interpreted.cpu.ram.get(at..at + MAX_INSN_BYTES) else {
                    break;
                };
                let mode = interpreted.cpu.code_mode();
                if let Ok(insn) = crate::cpu::decode::decode_in_mode(bytes, mode) {
                    let key = insn.histogram_key();
                    *census.executed.entry(key).or_default() += 1;
                    census
                        .example
                        .entry(key)
                        .or_insert_with(|| format!("{}/{}", self.category, case.name));
                }
                if interpreted.run(1) != Stop::Limit {
                    break;
                }
                retired += 1;
            }
        }
    }

    /// The differences between one engine's run and the hardware's, or `None` when the engine
    /// is not available on this host.
    fn replay(parsed: &Parsed, case: &Case, state: &State, engine: Engine) -> Option<Vec<String>> {
        let mut h = Self::harness(parsed, case, state, engine)?;
        Some(Self::run_and_compare(parsed, case, state, &mut h))
    }

    /// Runs `h`, which is in `case`'s initial state, and describes how it differs from the hardware
    /// at the end.
    fn run_and_compare(
        parsed: &Parsed,
        case: &Case,
        state: &State,
        h: &mut Harness,
    ) -> Vec<String> {
        let mut stop = h.run(INSTRUCTION_LIMIT);
        // In ring 3 the hlt that ends a case is a #GP; the recorder reports it as the end too.
        if state.mode.is_some()
            && matches!(stop, Stop::Fault { vector, .. } if vector == VECTOR_GENERAL_PROTECTION)
            && h.cpu.ram.get(linear_rip(h)..linear_rip(h) + 1) == Some(&[HLT])
        {
            h.cpu.rip += 1;
            stop = Stop::Halted;
        }
        let expected = &case.expected;
        let mut differences = Vec::new();
        let expected_stop = match expected.stop {
            0 => "hlt".to_string(),
            _ => format!("fault {}", expected.vector),
        };
        let actual_stop = match &stop {
            Stop::Halted => "hlt".to_string(),
            Stop::Fault { vector, .. } => format!("fault {vector}"),
            other => format!("{other:?}"),
        };
        if expected_stop != actual_stop {
            differences.push(format!(
                "stop: hardware {expected_stop}, emulator {actual_stop}"
            ));
        }
        if let Stop::Fault {
            error_code: Some(code),
            ..
        } = stop
            && expected.stop == 1
            && code != expected.error_code
        {
            differences.push(format!(
                "error code: hardware {:#x}, emulator {code:#x}",
                expected.error_code
            ));
        }
        if h.cpu.rip != expected.rip {
            differences.push(format!(
                "rip: hardware {:#x}, emulator {:#x}",
                expected.rip, h.cpu.rip
            ));
        }
        if let Some(cr2) = expected.cr2
            && h.cpu.cr2 != cr2
        {
            differences.push(format!("cr2: hardware {cr2:#x}, emulator {:#x}", h.cpu.cr2));
        }
        if let Some(segments) = &expected.segments {
            segments.compare(h, &mut differences);
        }
        for (i, name) in GPR_NAMES.iter().enumerate() {
            let want = expected.gpr[i].unwrap_or(state.gpr[i]);
            if (h.cpu.gpr[i] ^ want) & !case.undefined_bits(i) != 0 {
                differences.push(format!(
                    "{name}: hardware {want:#018x}, emulator {:#018x}",
                    h.cpu.gpr[i]
                ));
            }
        }
        let rflags = h.cpu.eflags_full();
        let flags_mask = case.flags_mask & RFLAGS_COMPARED;
        if (rflags ^ expected.rflags) & flags_mask != 0 {
            differences.push(format!(
                "rflags (compared bits {flags_mask:#x}): hardware {:#x}, emulator {rflags:#x}",
                expected.rflags & flags_mask,
            ));
        }
        if h.cpu.mxcsr != expected.mxcsr {
            differences.push(format!(
                "mxcsr: hardware {:#x}, emulator {:#x}",
                expected.mxcsr, h.cpu.mxcsr
            ));
        }
        let want_x87 = expected.x87.unwrap_or(X87 {
            fcw: state.fcw,
            fsw: 0,
            ftw: 0,
            st: [[0; 10]; X87_REGISTERS],
        });
        let mut x87 = x87_of(h);
        // C0-C3 the generator says are undefined after the last x87 instruction.
        let fsw_ignored = (case.flags_mask >> FSW_IGNORE_SHIFT) as u16;
        if (x87.fsw ^ want_x87.fsw) & !fsw_ignored == 0 {
            x87.fsw = want_x87.fsw;
        }
        if x87 != want_x87 {
            if x87.fcw != want_x87.fcw {
                differences.push(format!(
                    "fcw: hardware {:#x}, emulator {:#x}",
                    want_x87.fcw, x87.fcw
                ));
            }
            if x87.fsw != want_x87.fsw {
                differences.push(format!(
                    "fsw: hardware {:#x}, emulator {:#x}",
                    want_x87.fsw, x87.fsw
                ));
            }
            if x87.ftw != want_x87.ftw {
                differences.push(format!(
                    "abridged ftw: hardware {:#x}, emulator {:#x}",
                    want_x87.ftw, x87.ftw
                ));
            }
            for i in 0..X87_REGISTERS {
                if x87.st[i] != want_x87.st[i] {
                    differences.push(format!(
                        "st({i}): hardware {}, emulator {}",
                        hex(&want_x87.st[i]),
                        hex(&x87.st[i])
                    ));
                }
            }
        }
        for register in 0..32 {
            let want = expected.zmm[register].unwrap_or(state.zmm[register]);
            let have = zmm_of(h, register);
            if have != want {
                differences.push(format!(
                    "zmm{register} (bytes little-endian): hardware {}, emulator {}",
                    hex(&want),
                    hex(&have)
                ));
            }
        }
        for (i, have) in h.cpu.opmask.iter().enumerate() {
            let want = expected.opmask[i].unwrap_or(state.opmask[i]);
            if *have != want {
                differences.push(format!("k{i}: hardware {want:#x}, emulator {have:#x}"));
            }
        }
        for region in &expected.regions {
            if region.matches(h, state, parsed.blobs[case.blob]) {
                continue;
            }
            let actual = h.read(region.base, region.len);
            // The hash is only for what has no runs: it takes much longer than the comparison.
            if region.runs.is_none() && fnv(&actual) == region.hash {
                continue;
            }
            let mut want: Vec<u8> = if region.base == SCRATCH {
                state.scratch.clone()
            } else if region.base == CODE_BASE {
                parsed.blobs[case.blob].to_vec()
            } else {
                vec![0; region.len]
            };
            match &region.runs {
                Some(runs) => {
                    for &(offset, bytes) in runs {
                        want[offset..offset + bytes.len()].copy_from_slice(bytes);
                    }
                    if actual == want {
                        continue;
                    }
                    let mut shown = 0;
                    let mut offset = 0;
                    while offset < region.len && shown < 8 {
                        if actual[offset] == want[offset] {
                            offset += 1;
                            continue;
                        }
                        let end = (offset..region.len)
                            .find(|&o| actual[o] == want[o])
                            .unwrap_or(region.len)
                            .min(offset + 32);
                        differences.push(format!(
                            "memory {:#x}: hardware {}, emulator {}",
                            region.base + offset as u64,
                            hex(&want[offset..end]),
                            hex(&actual[offset..end])
                        ));
                        shown += 1;
                        offset = end;
                    }
                }
                None => differences.push(format!(
                    "memory {:#x}..{:#x} differs (too many changed bytes to show)",
                    region.base,
                    region.base + region.len as u64
                )),
            }
        }
        differences
    }
}

/// The derivation must match `runner.c` exactly, or every case fails; this pins it so a drift
/// shows up here first, with a clear name.
#[test]
fn state_derivation_matches_the_recorder() {
    let state = State::derive(1, &[]);
    assert_eq!(fnv(&state.scratch[..SEEDED_BYTES]), 0x3c68_c24c_c3cc_bf68);
}
