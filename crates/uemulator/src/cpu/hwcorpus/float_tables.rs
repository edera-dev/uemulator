//! Floating-point operations as tables recorded on a real CPU: every operand pair (or triple) in
//! every rounding, DAZ and FTZ or precision mode, with the flags, and all the instruction forms
//! that compute the same function. `hack/hwcorpus/float_tables.py` makes the files; the format
//! (HWF1) is in `docs/spec/hardware-corpus-format.md`.
//!
//! The file holds the code of each form, a loop over arrays of operands, so that the emulator runs
//! what the recorder ran.

use std::fmt::Write as _;

use super::hunt::FILE_VARIABLE;
use super::{
    CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE, Engine, FCW_RESET, Reader, XCR0_SUPPORTED, hex,
    set_zmm, zmm_of,
};
use crate::cpu::flags::{OF, PF, ZF};
use crate::testkit::{CODE_BASE, Harness, RAX, RBX, RCX, RDI, RDX, RSI, SCRATCH, Stop};

/// The arrays a stub works on, as `float_runner.c` places them: three of operands, then results,
/// status words and the control word.
const AREA_BYTES: usize = 0x2_0000;
const RESULTS: u64 = SCRATCH + 3 * AREA_BYTES as u64;
const STATUS: u64 = SCRATCH + 4 * AREA_BYTES as u64;
const CONTROL: u64 = SCRATCH + 5 * AREA_BYTES as u64;
const MAX_CHUNK: usize = 8192;
/// The most lanes a form has: how far past its end an operand array repeats, so that every form
/// can finish its last vector.
const MAX_LANES: usize = 16;
/// Each form's code goes to an address of its own, or the JIT would run the one before it.
const CODE_STRIDE: usize = 512;

/// The recorder found all forms alike in all modes, so the tests can do with less for most.
const FORMS_IN_EVERY_MODE: usize = 2;

const STATUS_NONE: u8 = 0;
const STATUS_MXCSR: u8 = 1;
const STATUS_FSW: u8 = 2;
const MXCSR_FLAGS: u16 = 0x3f;
const FSW_TOP: u16 = 0x3800;

const VECTOR_SIMD_FLOATING_POINT: u8 = 19;

const NO_REFERENCE: u8 = 0xff;
const NO_ROUNDING: u8 = 0xff;
const LITERAL_RAW: u8 = 0;
const ROUNDING_SHIFT: u32 = 13;
const MASKS: u32 = 0x1f80;
const MASK_SHIFT: u32 = 7;
/// In a recorded status: the instruction raised #XM.
const FAULTED: u16 = 0x40;

const SINK_VECTOR: u8 = 0;
const SINK_MASK: u8 = 1;
const SINK_INTEGER: u8 = 2;
/// What the destination registers hold before an instruction that may fault.
const PATTERN: u8 = 0xa5;
/// Instructions of the longest stub run, with room.
const RUN_LIMIT: u64 = 10_000_000;

fn varint(r: &mut Reader) -> u128 {
    let mut value = 0;
    for shift in (0..).step_by(7) {
        let byte = r.u8();
        value |= ((byte & 0x7f) as u128) << shift;
        if byte & 0x80 == 0 {
            break;
        }
    }
    value
}

fn unzigzag(value: u128) -> u128 {
    if value & 1 == 0 {
        value >> 1
    } else {
        !(value >> 1)
    }
}

fn short_string(r: &mut Reader) -> &'static str {
    let len = r.u8() as usize;
    r.str(len)
}

/// Bytes a value takes in memory.
fn slot(size: usize) -> usize {
    if size == 10 { 16 } else { size }
}

/// The operands of every case, a column each: a product of lists, then explicit rows.
struct Operands {
    sizes: Vec<usize>,
    columns: Vec<Vec<u8>>,
    cases: usize,
}

impl Operands {
    fn parse(bytes: &'static [u8]) -> Self {
        let mut r = Reader { bytes, at: 0 };
        let arity = r.u8() as usize;
        let sizes: Vec<usize> = (0..arity).map(|_| r.u8() as usize).collect();
        let lists: Vec<Vec<&[u8]>> = sizes
            .iter()
            .map(|&size| (0..r.u16()).map(|_| r.take(size)).collect())
            .collect();
        let product: usize = lists.iter().map(Vec::len).product();
        let mut columns = vec![Vec::new(); arity];
        let mut repeat = product;
        for (column, list) in columns.iter_mut().zip(&lists) {
            // The last operand changes fastest.
            repeat /= list.len().max(1);
            for case in 0..product {
                column.extend(list[case / repeat % list.len()]);
            }
        }
        let explicit = r.u32() as usize;
        for _ in 0..explicit {
            for (column, &size) in columns.iter_mut().zip(&sizes) {
                column.extend(r.take(size));
            }
        }
        assert_eq!(r.at, bytes.len());
        Operands {
            sizes,
            columns,
            cases: product + explicit,
        }
    }

    fn value(&self, operand: usize, case: usize) -> &[u8] {
        let size = self.sizes[operand];
        &self.columns[operand][case * size..][..size]
    }

    fn describe(&self, case: usize) -> String {
        (0..self.sizes.len())
            .map(|k| number(self.value(k, case)))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// Little-endian bytes as one hexadecimal number.
fn number(bytes: &[u8]) -> String {
    hex(&bytes.iter().rev().copied().collect::<Vec<_>>())
}

struct Form {
    name: &'static str,
    code: &'static [u8],
    lanes: usize,
    /// The rounding mode of {er} forms, or `NO_ROUNDING`.
    rounding: u8,
    /// {er} and {sae} forms leave the flags of MXCSR alone.
    quiet: bool,
}

/// Cases of one form with exceptions unmasked. The stub does one vector, and has the destination
/// in a register at the end.
struct Unmasked {
    form: usize,
    sink: u8,
    /// The operand that is in the destination register before the instruction.
    preloaded: u8,
    code: &'static [u8],
    cases: Vec<UnmaskedCase>,
}

struct UnmaskedCase {
    /// Lane `n` holds case `start + n * stride` of the table.
    start: usize,
    stride: usize,
    mode: usize,
    masks: u32,
    status: u16,
}

struct Table {
    name: &'static str,
    operands: usize,
    result: usize,
    status: u8,
    /// The status bits both vendors define.
    compared: u16,
    modes: Vec<u32>,
    forms: Vec<Form>,
    /// Of each mode, the results and flags of every case.
    values: Vec<Vec<u8>>,
    flags: Vec<Vec<u16>>,
    unmasked: Vec<Unmasked>,
}

/// A file, with its tables still encoded.
struct File {
    operands: Vec<&'static [u8]>,
    tables: Vec<(&'static str, &'static [u8])>,
}

impl File {
    fn parse(bytes: &'static [u8]) -> Self {
        let mut r = Reader { bytes, at: 0 };
        assert_eq!(r.take(4), b"HWF1");
        let operands = (0..r.u16())
            .map(|_| {
                let len = r.u32() as usize;
                r.take(len)
            })
            .collect();
        let tables = (0..r.u16())
            .map(|_| {
                let name = short_string(&mut r);
                let len = r.u32() as usize;
                (name, r.take(len))
            })
            .collect();
        assert_eq!(r.at, bytes.len());
        File { operands, tables }
    }
}

impl Table {
    fn parse(name: &'static str, bytes: &'static [u8], sets: &[&'static [u8]]) -> (Self, Operands) {
        let mut r = Reader { bytes, at: 0 };
        let mut table = Table {
            name,
            operands: r.u16() as usize,
            result: r.u8() as usize,
            status: r.u8(),
            compared: r.u16(),
            modes: Vec::new(),
            forms: Vec::new(),
            values: Vec::new(),
            flags: Vec::new(),
            unmasked: Vec::new(),
        };
        let operands = Operands::parse(sets[table.operands]);
        table.modes = (0..r.u8()).map(|_| r.u32()).collect();
        table.forms = (0..r.u16())
            .map(|_| {
                let name = short_string(&mut r);
                let len = r.u16() as usize;
                Form {
                    name,
                    code: r.take(len),
                    lanes: r.u8() as usize,
                    rounding: r.u8(),
                    quiet: r.u8() != 0,
                }
            })
            .collect();
        for _ in 0..table.modes.len() {
            table.parse_mode(&mut r, operands.cases);
        }
        table.unmasked = (0..r.u16())
            .map(|_| {
                let (form, sink, preloaded) = (r.u16() as usize, r.u8(), r.u8());
                let len = r.u16() as usize;
                let code = r.take(len);
                let cases = (0..r.u16())
                    .map(|_| UnmaskedCase {
                        start: r.u16() as usize,
                        stride: r.u16() as usize,
                        mode: r.u8() as usize,
                        masks: r.u8() as u32,
                        status: r.u8() as u16,
                    })
                    .collect();
                Unmasked {
                    form,
                    sink,
                    preloaded,
                    code,
                    cases,
                }
            })
            .collect();
        assert_eq!(r.at, bytes.len(), "{name}");
        (table, operands)
    }

    /// The results of one mode: those of an earlier one, or zeros, and what is different.
    fn parse_mode(&mut self, r: &mut Reader, cases: usize) {
        let (reference, kind) = (r.u8(), r.u8());
        let (mut values, mut flags) = if reference == NO_REFERENCE {
            (vec![0; cases * self.result], vec![0; cases])
        } else {
            let reference = reference as usize;
            (
                self.values[reference].clone(),
                self.flags[reference].clone(),
            )
        };
        let different = r.u32();
        let end = r.u32() as usize + r.at;
        let mut case = 0;
        for _ in 0..different {
            case += varint(r) as usize;
            let value = &mut values[case * self.result..][..self.result];
            if kind == LITERAL_RAW {
                flags[case] ^= varint(r) as u16;
                value.copy_from_slice(r.take(self.result));
            } else {
                // Read by halves: a token of a 128-bit result has 129 bits.
                let first = r.u8();
                let mut token = (first >> 1 & 0x3f) as u128;
                if first & 0x80 != 0 {
                    token |= varint(r) << 6;
                }
                let mut wide = [0; 16];
                wide[..self.result].copy_from_slice(value);
                let sum = u128::from_le_bytes(wide).wrapping_add(unzigzag(token));
                value.copy_from_slice(&sum.to_le_bytes()[..self.result]);
                if first & 1 != 0 {
                    flags[case] ^= varint(r) as u16;
                }
            }
            case += 1;
        }
        assert_eq!(r.at, end, "{}", self.name);
        self.values.push(values);
        self.flags.push(flags);
    }

    fn value(&self, mode: usize, case: usize) -> &[u8] {
        &self.values[mode][case * self.result..][..self.result]
    }

    /// The mode whose results a form has to give when MXCSR or FCW is that of mode `mode`.
    fn expected_mode(&self, form: &Form, mode: usize) -> usize {
        if form.rounding == NO_ROUNDING {
            return mode;
        }
        let word =
            self.modes[mode] & !(3 << ROUNDING_SHIFT) | (form.rounding as u32) << ROUNDING_SHIFT;
        self.modes.iter().position(|&m| m == word).unwrap()
    }

    fn chunk(&self, operands: &Operands) -> usize {
        let widest = operands
            .sizes
            .iter()
            .chain([&self.result])
            .copied()
            .map(slot)
            .max();
        MAX_CHUNK.min(AREA_BYTES / widest.unwrap())
    }
}

fn harness(engine: Engine) -> Option<Harness> {
    let mut h = Harness::new(&[]);
    if engine == Engine::Jit && !h.enable_jit() {
        return None;
    }
    h.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
    h.cpu.xcr0 = XCR0_SUPPORTED;
    h.cpu.fcw = FCW_RESET;
    Some(h)
}

/// What went wrong in one table.
struct Report {
    text: String,
    failed: usize,
    checked: usize,
    /// Every form in every mode, as in a hunt; the tests give most forms a quarter of the modes.
    thorough: bool,
}

impl Report {
    /// Counts a failure, and says what it was for the first few.
    fn fail(&mut self, message: impl FnOnce() -> String) {
        const SHOWN: usize = 12;
        self.failed += 1;
        if self.failed <= SHOWN {
            let _ = writeln!(self.text, "{}", message());
        }
    }
}

fn replay(table: &Table, operands: &Operands, report: &mut Report) {
    for engine in [Engine::Interpreter, Engine::Jit] {
        let Some(mut h) = harness(engine) else {
            continue;
        };
        for (index, form) in table.forms.iter().enumerate() {
            assert!(form.code.len() <= CODE_STRIDE);
            h.write(CODE_BASE + (index * CODE_STRIDE) as u64, form.code);
        }
        let unmasked_code =
            |index: usize| CODE_BASE + ((table.forms.len() + index) * CODE_STRIDE) as u64;
        for (index, group) in table.unmasked.iter().enumerate() {
            h.write(unmasked_code(index), group.code);
        }
        replay_masked(table, operands, &mut h, engine, report);
        for (index, group) in table.unmasked.iter().enumerate() {
            let code = unmasked_code(index);
            replay_unmasked(table, operands, group, &mut h, code, engine, report);
        }
    }
}

fn replay_masked(
    table: &Table,
    operands: &Operands,
    h: &mut Harness,
    engine: Engine,
    report: &mut Report,
) {
    let chunk = table.chunk(operands);
    let result_slot = slot(table.result);
    for start in (0..operands.cases).step_by(chunk) {
        let count = chunk.min(operands.cases - start);
        for (k, &size) in operands.sizes.iter().enumerate() {
            let mut array = vec![0; AREA_BYTES];
            for (n, place) in array.chunks_exact_mut(slot(size)).enumerate() {
                if n < count + MAX_LANES {
                    place[..size].copy_from_slice(operands.value(k, start + n % count));
                }
            }
            h.write(SCRATCH + (k * AREA_BYTES) as u64, &array);
        }
        for (index, form) in table.forms.iter().enumerate() {
            let runs = count.div_ceil(form.lanes);
            for (mode, &word) in table.modes.iter().enumerate() {
                if !report.thorough && index >= FORMS_IN_EVERY_MODE && (index + mode) % 4 != 0 {
                    continue;
                }
                h.write(CONTROL, &word.to_le_bytes());
                h.write(STATUS, &vec![0; 4 * runs]);
                point(h, 0, runs);
                h.cpu.rip = CODE_BASE + (index * CODE_STRIDE) as u64;
                let stop = h.run(RUN_LIMIT);
                assert_eq!(stop, Stop::Halted, "{} {}", table.name, form.name);
                let expected = table.expected_mode(form, mode);
                let results = &h.cpu.ram[RESULTS as usize..][..runs * form.lanes * result_slot];
                let statuses = &h.cpu.ram[STATUS as usize..][..4 * runs];
                let where_ = |case: usize| {
                    format!(
                        "{} {} {engine:?} control {word:#x}, {}",
                        table.name,
                        form.name,
                        operands.describe(case)
                    )
                };
                report.checked += count;
                for n in 0..count {
                    let have = &results[n * result_slot..][..table.result];
                    let want = table.value(expected, start + n);
                    if have != want {
                        report.fail(|| {
                            format!(
                                "{}: hardware {}, emulator {}",
                                where_(start + n),
                                number(want),
                                number(have)
                            )
                        });
                    }
                }
                if table.status == STATUS_NONE {
                    continue;
                }
                for run in 0..runs {
                    let have = u16::from_le_bytes([statuses[4 * run], statuses[4 * run + 1]]);
                    let have = match table.status {
                        STATUS_MXCSR => have & MXCSR_FLAGS,
                        STATUS_FSW => have & !FSW_TOP,
                        other => panic!("status kind {other}"),
                    };
                    let mut want = 0;
                    if !form.quiet {
                        for lane in 0..form.lanes {
                            let n = (run * form.lanes + lane) % count;
                            want |= table.flags[expected][start + n];
                        }
                    }
                    if (have ^ want) & table.compared != 0 {
                        report.fail(|| {
                            format!(
                                "{} and {} more: hardware's status {want:#x}, emulator's {have:#x}",
                                where_(start + run * form.lanes % count),
                                form.lanes - 1
                            )
                        });
                    }
                }
            }
        }
    }
}

/// Points the argument registers at vector `run` of the arrays.
fn point(h: &mut Harness, run: usize, count: usize) {
    const R8: usize = 8;
    const R9: usize = 9;
    let offset = (run * 64) as u64;
    h.cpu.gpr[RSI] = SCRATCH + offset;
    h.cpu.gpr[RDX] = SCRATCH + AREA_BYTES as u64 + offset;
    h.cpu.gpr[RCX] = SCRATCH + 2 * AREA_BYTES as u64 + offset;
    h.cpu.gpr[RDI] = RESULTS;
    h.cpu.gpr[RBX] = STATUS;
    h.cpu.gpr[R8] = CONTROL;
    h.cpu.gpr[R9] = count as u64;
    h.cpu.halted = false;
}

fn replay_unmasked(
    table: &Table,
    operands: &Operands,
    group: &Unmasked,
    h: &mut Harness,
    code: u64,
    engine: Engine,
    report: &mut Report,
) {
    let form = &table.forms[group.form];
    for unmasked in &group.cases {
        let lanes: Vec<usize> = (0..form.lanes)
            .map(|lane| (unmasked.start + lane * unmasked.stride) % operands.cases)
            .collect();
        let vector = |k: usize| -> Vec<u8> {
            lanes
                .iter()
                .flat_map(|&case| operands.value(k, case).to_vec())
                .collect()
        };
        for k in 0..operands.sizes.len() {
            h.write(SCRATCH + (k * AREA_BYTES) as u64, &vector(k));
        }
        let word = table.modes[unmasked.mode] & !MASKS | unmasked.masks << MASK_SHIFT;
        h.write(CONTROL, &word.to_le_bytes());
        point(h, 0, 1);
        set_zmm(h, 0, &[PATTERN; 64]);
        h.cpu.opmask[1] = u64::from_le_bytes([PATTERN; 8]);
        h.cpu.gpr[RAX] = u64::from_le_bytes([PATTERN; 8]);
        h.cpu.set_eflags_arith(ZF | PF);
        h.cpu.rip = code;
        let stop = h.run(RUN_LIMIT);
        let faulted = match stop {
            Stop::Halted => false,
            Stop::Fault { vector, .. } if vector == VECTOR_SIMD_FLOATING_POINT => true,
            other => panic!("{} {}: {other:?}", table.name, form.name),
        };
        let have_status = h.cpu.mxcsr as u16 & MXCSR_FLAGS | if faulted { FAULTED } else { 0 };
        let want = if unmasked.status & FAULTED != 0 {
            match group.sink {
                SINK_VECTOR if group.preloaded == NO_REFERENCE => vec![PATTERN; 64],
                SINK_VECTOR => {
                    let mut before = vector(group.preloaded as usize);
                    before.resize(64, 0);
                    before
                }
                SINK_MASK | SINK_INTEGER => vec![PATTERN; 8],
                _ => flag_bytes(ZF | PF).to_vec(),
            }
        } else {
            let mode = table.expected_mode(form, unmasked.mode);
            let values = lanes.iter().map(|&case| table.value(mode, case));
            if group.sink == SINK_MASK {
                let bits = values
                    .enumerate()
                    .filter(|(_, value)| value.iter().any(|&byte| byte != 0))
                    .fold(0u64, |bits, (lane, _)| bits | 1 << lane);
                bits.to_le_bytes().to_vec()
            } else {
                values.flatten().copied().collect()
            }
        };
        let have = match group.sink {
            SINK_VECTOR => zmm_of(h, 0)[..want.len()].to_vec(),
            SINK_MASK => h.cpu.opmask[1].to_le_bytes().to_vec(),
            SINK_INTEGER => h.cpu.gpr[RAX].to_le_bytes()[..want.len()].to_vec(),
            _ => flag_bytes(h.cpu.eflags_full()).to_vec(),
        };
        report.checked += 1;
        if have_status != unmasked.status || have != want {
            report.fail(|| {
                format!(
                    "{} {} {engine:?} mxcsr {word:#x}, {}: hardware {:#x} {}, emulator \
                     {have_status:#x} {} ({FAULTED:#x} is a fault)",
                    table.name,
                    form.name,
                    lanes
                        .iter()
                        .map(|&case| operands.describe(case))
                        .collect::<Vec<_>>()
                        .join(", "),
                    unmasked.status,
                    hex(&want),
                    hex(&have)
                )
            });
        }
    }
}

/// OF, then what lahf stores.
fn flag_bytes(rflags: u64) -> [u8; 2] {
    const ALWAYS_SET: u8 = 2;
    [(rflags & OF != 0) as u8, rflags as u8 | ALWAYS_SET]
}

fn replay_tables(bytes: &'static [u8], wanted: impl Fn(&str) -> bool, report: &mut Report) {
    let file = File::parse(bytes);
    let mut found = false;
    for (name, body) in &file.tables {
        if wanted(name) {
            found = true;
            let (table, operands) = Table::parse(name, body, &file.operands);
            replay(&table, &operands, report);
        }
    }
    assert!(found, "no such table");
}

fn new_report(thorough: bool) -> Report {
    Report {
        thorough,
        text: String::new(),
        failed: 0,
        checked: 0,
    }
}

/// Replays the tables whose name, up to the `_` and without the number of an immediate, is one of
/// `operations`.
#[track_caller]
fn check(bytes: &'static [u8], operations: &[&str]) {
    let mut report = new_report(false);
    let wanted = |name: &str| operations.contains(&operation(name));
    replay_tables(bytes, wanted, &mut report);
    if report.failed > 0 {
        panic!("{} of {}:\n{}", report.failed, report.checked, report.text);
    }
}

fn operation(name: &str) -> &str {
    let name = name.split('_').next().unwrap();
    name.trim_end_matches(|c: char| c.is_ascii_digit())
}

/// Replays a file `float_tables.py hunt` wrote.
#[test]
#[ignore = "hunting: hack/hwcorpus/float_tables.py runs it on freshly recorded tables"]
fn replay_file() {
    let path = std::env::var(FILE_VARIABLE).expect("a file float_tables.py hunt wrote");
    let bytes: &'static [u8] = std::fs::read(path).unwrap().leak();
    let file = File::parse(bytes);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let total = std::sync::Mutex::new((0, 0));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, usize::from) {
            scope.spawn(|| {
                while let Some(&(name, body)) = file
                    .tables
                    .get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                {
                    let (table, operands) = Table::parse(name, body, &file.operands);
                    let mut report = new_report(true);
                    replay(&table, &operands, &mut report);
                    if report.failed > 0 {
                        println!(
                            "FAIL {name}: {} of {}\n{}",
                            report.failed, report.checked, report.text
                        );
                    }
                    let mut total = total.lock().unwrap();
                    total.0 += report.checked;
                    total.1 += report.failed;
                }
            });
        }
    });
    let (checked, failed) = *total.lock().unwrap();
    println!("{checked} results checked, {failed} wrong");
}

static ARITHMETIC: &[u8] = include_bytes!("data/float_arithmetic.bin");
static CONVERSIONS: &[u8] = include_bytes!("data/float_conversions.bin");
static FUNCTIONS: &[u8] = include_bytes!("data/float_functions.bin");
static X87: &[u8] = include_bytes!("data/float_x87.bin");

#[test]
fn add_and_sub() {
    check(ARITHMETIC, &["add", "sub"]);
}

#[test]
fn mul() {
    check(ARITHMETIC, &["mul"]);
}

#[test]
fn div() {
    check(ARITHMETIC, &["div"]);
}

#[test]
fn min_and_max() {
    check(ARITHMETIC, &["min", "max"]);
}

#[test]
fn sqrt() {
    check(ARITHMETIC, &["sqrt"]);
}

#[test]
fn fused_add() {
    check(ARITHMETIC, &["fmadd", "fmsub"]);
}

#[test]
fn fused_negated() {
    check(ARITHMETIC, &["fnmadd", "fnmsub"]);
}

#[test]
fn fused_alternating() {
    check(ARITHMETIC, &["fmaddsub", "fmsubadd"]);
}

#[test]
fn horizontal() {
    check(ARITHMETIC, &["addsub", "hadd", "hsub"]);
}

#[test]
fn dot_product() {
    check(ARITHMETIC, &["dp"]);
}

#[test]
fn between_formats() {
    check(
        CONVERSIONS,
        &["cvtps2pd", "cvtpd2ps", "cvtph2ps", "cvtps2ph"],
    );
}

#[test]
fn to_signed() {
    check(
        CONVERSIONS,
        &[
            "cvtps2dq",
            "cvttps2dq",
            "cvtpd2dq",
            "cvttpd2dq",
            "cvtps2qq",
            "cvttps2qq",
            "cvtpd2qq",
            "cvttpd2qq",
            "cvtss2si",
            "cvttss2si",
            "cvtsd2si",
            "cvttsd2si",
        ],
    );
}

#[test]
fn to_unsigned() {
    check(
        CONVERSIONS,
        &[
            "cvtps2udq",
            "cvttps2udq",
            "cvtpd2udq",
            "cvttpd2udq",
            "cvtps2uqq",
            "cvttps2uqq",
            "cvtpd2uqq",
            "cvttpd2uqq",
            "cvtss2usi",
            "cvttss2usi",
            "cvtsd2usi",
            "cvttsd2usi",
        ],
    );
}

#[test]
fn from_integers() {
    check(
        CONVERSIONS,
        &[
            "cvtdq2ps",
            "cvtdq2pd",
            "cvtudq2ps",
            "cvtudq2pd",
            "cvtqq2ps",
            "cvtqq2pd",
            "cvtuqq2ps",
            "cvtuqq2pd",
            "cvtsi2ss",
            "cvtsi2sd",
            "cvtusi2ss",
            "cvtusi2sd",
        ],
    );
}

#[test]
fn compare() {
    check(CONVERSIONS, &["cmp"]);
}

#[test]
fn compare_into_flags() {
    check(CONVERSIONS, &["comiss", "ucomiss", "comisd", "ucomisd"]);
}

#[test]
fn fixupimm() {
    check(FUNCTIONS, &["fixupimm"]);
}

#[test]
fn fpclass() {
    check(FUNCTIONS, &["fpclass"]);
}

#[test]
fn getexp() {
    check(FUNCTIONS, &["getexp"]);
}

#[test]
fn getmant() {
    check(FUNCTIONS, &["getmant"]);
}

#[test]
fn range() {
    check(FUNCTIONS, &["range"]);
}

#[test]
fn reduce() {
    check(FUNCTIONS, &["reduce"]);
}

#[test]
fn scalef() {
    check(FUNCTIONS, &["scalef"]);
}

#[test]
fn round_to_integer() {
    check(FUNCTIONS, &["round", "rndscale"]);
}

#[test]
fn x87_arithmetic() {
    check(
        X87,
        &["fadd", "fmul", "fsub", "fdiv", "fsubr", "fdivr", "fsqrt"],
    );
}

#[test]
fn x87_integer_operands() {
    check(
        X87,
        &[
            "fiadd", "fimul", "fisub", "fisubr", "fidiv", "fidivr", "ficom", "ficomp",
        ],
    );
}

#[test]
fn x87_compare() {
    check(
        X87,
        &["fcom", "fcomp", "fcomi", "fucom", "fucomi", "ftst", "fxam"],
    );
}

#[test]
fn x87_remainder_and_scale() {
    check(X87, &["fprem", "fscale", "fxtract", "frndint"]);
}

#[test]
fn x87_load_and_store() {
    check(
        X87,
        &[
            "fabs", "fchs", "fst", "fstp", "fld", "fldz", "fldpi", "fldl2e", "fldl2t", "fldlg",
            "fldln",
        ],
    );
}

#[test]
fn x87_integers_and_decimals() {
    check(X87, &["fist", "fisttp", "fild", "fbstp", "fbld"]);
}
