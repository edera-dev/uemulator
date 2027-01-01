//! The general-register instruction set, dense per form: one instruction with many inputs each,
//! hundreds of thousands in all, recorded on a real CPU by `hack/hwcorpus/integer.py` and replayed
//! in ring 3 on the interpreter and the JIT. The format is in
//! `docs/spec/hardware-corpus-format.md` ("Integer forms"). A harness is kept for all the forms of
//! a test, and what a row changed is put back after it: that is what makes a row cost microseconds.

use std::sync::OnceLock;

use super::{Engine, GPR_NAMES, MODE_COMPAT32, Reader, Rng, environment, hex};
use crate::cpu::exception::{VECTOR_GENERAL_PROTECTION, VECTOR_PAGE_FAULT};
use crate::cpu::flags::{ARITH, DF, IF, RESERVED_ONE, RF};
use crate::testkit::{CODE_BASE, HLT, Harness, RCX, RDI, RSI, RSP, SCRATCH, STACK_TOP, Stop};

static DATA: &[u8] = include_bytes!("data/integer.bin");

/// The memory of `integer_runner.c`'s process below 4 GiB.
const REGIONS: [(u64, u64); 3] = [
    (SCRATCH, 0x1_0000),
    (STACK_TOP - 0x1000, 0x2000),
    (0x100_0000, 0x4000),
];
const CODE_REGION: usize = 2;
/// Scratch after this is zero, for repeated string instructions to run through.
const DRAWN_SCRATCH_BYTES: usize = 0xf000;
const COMPARE_BYTES: usize = 0x1000;

/// The vendor and CPUID signature of the processor that recorded the file.
const HOST_BYTES: usize = 16;
const GPRS: usize = 16;
const TARGET_RFLAGS: usize = 16;
const TARGET_CELLS: usize = 17;
const TARGET_MEMORY: u8 = 0xff;

/// The bits of a row's first byte; the low three count its changed registers.
const ROW_REGISTERS: u8 = 7;
const ROW_FLAGS: u8 = 1 << 3;
const ROW_RIP: u8 = 1 << 4;
const ROW_FAULT: u8 = 1 << 5;
const ROW_MEMORY: u8 = 1 << 6;
const ROW_MASK: u8 = 1 << 7;
/// In a flags mask, where RFLAGS has its reserved bit: registers and memory are defined too.
const MASK_RESULTS: u64 = RESERVED_ONE;
/// And, in another bit RFLAGS keeps constant, the upper halves of `STRING_REGISTERS`.
const MASK_UPPER_HALVES: u64 = 1 << 5;
const STRING_REGISTERS: [usize; 3] = [RCX, RSI, RDI];

/// Linux tells a process that every fault past its last possible page (`TASK_SIZE_MAX`) is a
/// protection violation.
const PROCESS_END: u64 = (1 << 47) - 0x1000;
const PAGE_FAULT_PRESENT: u32 = 1;

/// Longer than any row takes: a repeated string instruction crosses all of scratch at most.
const INSTRUCTION_LIMIT: u64 = 1 << 20;

struct Table {
    width: usize,
    bytes: &'static [u8],
}

impl Table {
    fn at(&self, index: usize) -> u64 {
        let start = index % (self.bytes.len() / self.width) * self.width;
        let mut value = [0; 8];
        value[..self.width].copy_from_slice(&self.bytes[start..start + self.width]);
        u64::from_le_bytes(value)
    }
}

struct Column {
    target: usize,
    table: usize,
    stride: usize,
}

struct Form {
    group: usize,
    mode: u64,
    code: &'static [u8],
    seed: u32,
    first_row: u32,
    rows: u16,
    mask: u16,
    cells: Vec<(u64, usize)>,
    columns: Vec<Column>,
    record: &'static [u8],
}

struct File {
    memory: [Vec<u8>; 3],
    tables: Vec<Table>,
    groups: Vec<&'static str>,
    forms: Vec<Form>,
}

/// One input's starting state.
struct Input {
    gpr: [u64; GPRS],
    rflags: u64,
    cells: Vec<u64>,
}

/// What the hardware did with it.
struct Row {
    mask: u64,
    /// Vector, error code and CR2.
    fault: Option<(u8, u32, u64)>,
    rip: u64,
    rflags: u64,
    gpr: [u64; GPRS],
    memory: Vec<(u64, &'static [u8])>,
}

fn draws(seed: u32, row: u32, target: u8) -> Rng {
    Rng((seed as u64) << 32 | (row as u64) << 8 | target as u64)
}

fn leb(r: &mut Reader) -> u64 {
    let mut value = 0;
    for shift in (0..).step_by(7) {
        let byte = r.u8();
        value |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            break;
        }
    }
    value
}

impl File {
    fn parse(bytes: &'static [u8]) -> File {
        let mut r = Reader { bytes, at: 0 };
        assert_eq!(r.take(4), b"HWI1", "not an integer corpus");
        r.take(HOST_BYTES);
        let mut memory = REGIONS.map(|(_, bytes)| vec![0; bytes as usize]);
        let mut rng = draws(r.u32(), 0, TARGET_MEMORY);
        let [scratch, stack, code] = &mut memory;
        for region in [&mut scratch[..DRAWN_SCRATCH_BYTES], &mut stack[..]] {
            for qword in region.as_chunks_mut::<8>().0 {
                *qword = rng.interesting().to_le_bytes();
            }
        }
        code.fill(HLT);
        let tables = (0..r.u32())
            .map(|_| {
                let width = r.u8() as usize;
                let len = r.u16() as usize;
                let bytes = r.take(width * len);
                Table { width, bytes }
            })
            .collect();
        let groups = (0..r.u32())
            .map(|_| {
                let len = r.u8() as usize;
                r.str(len)
            })
            .collect();
        let forms = (0..r.u32())
            .map(|_| {
                let group = r.u16() as usize;
                let mode = r.u8() as u64;
                let len = r.u8() as usize;
                Form {
                    group,
                    mode,
                    code: r.take(len),
                    seed: r.u32(),
                    first_row: r.u32(),
                    rows: r.u16(),
                    mask: r.u16(),
                    cells: (0..r.u8())
                        .map(|_| (r.u32() as u64, r.u8() as usize))
                        .collect(),
                    columns: (0..r.u8())
                        .map(|_| Column {
                            target: r.u8() as usize,
                            table: r.u16() as usize,
                            stride: r.u16() as usize,
                        })
                        .collect(),
                    record: {
                        let len = r.u32() as usize;
                        r.take(len)
                    },
                }
            })
            .collect();
        assert_eq!(r.at, bytes.len(), "trailing bytes in the corpus");
        File {
            memory,
            tables,
            groups,
            forms,
        }
    }

    fn input(&self, form: &Form, row: u32) -> Input {
        let draw = |target: usize| draws(form.seed, row, target as u8);
        let mut input = Input {
            gpr: std::array::from_fn(|register| draw(register).interesting()),
            rflags: draw(TARGET_RFLAGS).next() & ARITH,
            cells: (0..form.cells.len())
                .map(|cell| draw(TARGET_CELLS + cell).interesting())
                .collect(),
        };
        input.gpr[RSP] = STACK_TOP;
        for column in &form.columns {
            let value = self.tables[column.table].at(row as usize / column.stride);
            match column.target {
                0..GPRS => input.gpr[column.target] = value,
                TARGET_RFLAGS => input.rflags = value,
                _ => input.cells[column.target - TARGET_CELLS] = value,
            }
        }
        if form.mode == MODE_COMPAT32 {
            for register in &mut input.gpr {
                *register &= u32::MAX as u64;
            }
        }
        input.rflags |= RESERVED_ONE | IF;
        input
    }

    /// The names of the groups, each of which has a test.
    fn group_of(&self, name: &str) -> usize {
        self.groups
            .iter()
            .position(|group| *group == name)
            .unwrap_or_else(|| panic!("no group {name}"))
    }

    /// Replays the forms `selected` picks on `engine`. Returns the number of rows and a report for
    /// each that differs, or nothing if the host has no such engine.
    fn replay(
        &self,
        mode: u64,
        engine: Engine,
        selected: impl Fn(usize, &Form) -> bool,
    ) -> (usize, Vec<String>) {
        let mut rows = 0;
        let mut failures = Vec::new();
        let forms: Vec<&Form> = self
            .forms
            .iter()
            .enumerate()
            .filter(|(index, form)| form.mode == mode && selected(*index, form))
            .map(|(_, form)| form)
            .collect();
        if forms.is_empty() {
            return (rows, failures);
        }
        let Some(mut machine) = Machine::new(self, mode, engine) else {
            return (rows, failures);
        };
        for form in forms {
            rows += form.rows as usize;
            machine.replay(form, &mut failures);
        }
        (rows, failures)
    }
}

/// A process like the recorder's, between rows.
struct Machine<'a> {
    file: &'a File,
    h: Harness,
    engine: Engine,
    /// What memory holds before the row.
    memory: [Vec<u8>; 3],
}

/// The region of `address` and the offset in it.
fn locate(address: u64) -> (usize, usize) {
    let region = REGIONS
        .iter()
        .position(|&(base, bytes)| (base..base + bytes).contains(&address))
        .unwrap();
    (region, (address - REGIONS[region].0) as usize)
}

impl<'a> Machine<'a> {
    fn new(file: &'a File, mode: u64, engine: Engine) -> Option<Self> {
        let mut h = Harness::new(&[]);
        if engine == Engine::Jit && !h.enable_jit() {
            return None;
        }
        environment::enter_integer_process(&mut h, mode == MODE_COMPAT32, &REGIONS);
        for (contents, (base, _)) in file.memory.iter().zip(REGIONS) {
            h.write(base, contents);
        }
        Some(Machine {
            file,
            h,
            engine,
            memory: file.memory.clone(),
        })
    }

    fn write_code(&mut self, code: &[u8]) {
        let (region, offset) = locate(CODE_BASE);
        assert_eq!(region, CODE_REGION);
        self.memory[region][offset..offset + code.len()].copy_from_slice(code);
        self.h.write(CODE_BASE, code);
        self.h
            .cpu
            .code_written((CODE_BASE / COMPARE_BYTES as u64) as usize);
    }

    /// Writes a cell and returns what was there.
    fn write_cell(&mut self, address: u64, bytes: &[u8]) -> Vec<u8> {
        let (region, offset) = locate(address);
        let before = &mut self.memory[region][offset..offset + bytes.len()];
        let saved = before.to_vec();
        before.copy_from_slice(bytes);
        self.h.write(address, bytes);
        saved
    }

    fn replay(&mut self, form: &Form, failures: &mut Vec<String>) {
        self.write_code(form.code);
        let mut record = Reader {
            bytes: form.record,
            at: 0,
        };
        for row in form.first_row..form.first_row + form.rows as u32 {
            let input = self.file.input(form, row);
            let want = Row::read(&mut record, form, &input);
            let mut saved = Vec::with_capacity(form.cells.len());
            for (&(address, bytes), value) in form.cells.iter().zip(&input.cells) {
                saved.push(self.write_cell(address, &value.to_le_bytes()[..bytes]));
            }
            let differences = self.run(&input, &want);
            if !differences.is_empty() {
                failures.push(self.describe(form, row, &input, &differences));
            }
            for (&(address, _), bytes) in form.cells.iter().zip(&saved).rev() {
                self.write_cell(address, bytes);
            }
        }
        assert_eq!(record.at, form.record.len(), "rows of {:?}", form.code);
        self.write_code(&vec![HLT; form.code.len()]);
    }

    fn describe(&self, form: &Form, row: u32, input: &Input, differences: &[String]) -> String {
        let registers: Vec<String> = GPR_NAMES
            .iter()
            .zip(input.gpr)
            .map(|(name, value)| format!("{name}={value:#x}"))
            .collect();
        let cells: Vec<String> = form
            .cells
            .iter()
            .zip(&input.cells)
            .map(|(&(address, bytes), value)| format!("[{address:#x}] {bytes} bytes={value:#x}"))
            .collect();
        format!(
            "FAIL {} mode {} code {} seed {:#x} row {row} {:?}\n  {} rflags={:#x} {}\n    {}",
            self.file.groups[form.group],
            form.mode,
            hex(form.code),
            form.seed,
            self.engine,
            registers.join(" "),
            input.rflags,
            cells.join(" "),
            differences.join("\n    ")
        )
    }

    /// Runs one row, puts memory back and returns how the end differs from the hardware's.
    fn run(&mut self, input: &Input, want: &Row) -> Vec<String> {
        let cpu = &mut self.h.cpu;
        cpu.gpr = input.gpr;
        cpu.eflags = input.rflags;
        cpu.set_eflags_arith(input.rflags);
        cpu.rip = CODE_BASE;
        cpu.halted = false;
        let stop = self.h.run(INSTRUCTION_LIMIT);
        let cpu = &self.h.cpu;
        let fault = match stop {
            // The hlt after the instruction, which ring 3 may not execute.
            Stop::Fault { vector, .. }
                if vector == VECTOR_GENERAL_PROTECTION
                    && cpu.ram.get(cpu.rip as usize..cpu.rip as usize + 1) == Some(&[HLT]) =>
            {
                None
            }
            Stop::Fault {
                vector, error_code, ..
            } => {
                let mut error_code = error_code.unwrap_or(0);
                let mut address = 0;
                if vector == VECTOR_PAGE_FAULT {
                    address = cpu.cr2;
                    if address >= PROCESS_END {
                        error_code |= PAGE_FAULT_PRESENT;
                    }
                }
                Some((vector, error_code, address))
            }
            other => {
                self.restore_memory();
                return vec![format!("stop: {other:?}")];
            }
        };
        let mut differences = Vec::new();
        if fault != want.fault {
            differences.push(format!(
                "fault (vector, error code, cr2): hardware {:x?}, emulator {fault:x?}",
                want.fault
            ));
        }
        if cpu.rip != want.rip {
            differences.push(format!(
                "rip: hardware {:#x}, emulator {:#x}",
                want.rip, cpu.rip
            ));
        }
        // A fault ends the instruction before it leaves a flag undefined.
        let mask = if want.fault.is_some() {
            want.mask | ARITH
        } else {
            want.mask
        };
        let compared = !ARITH & !RF | mask & ARITH;
        let rflags = cpu.eflags_full();
        if (rflags ^ want.rflags) & compared != 0 {
            differences.push(format!(
                "rflags (of {:#x}): hardware {:#x}, emulator {rflags:#x}",
                compared & (ARITH | DF),
                want.rflags
            ));
        }
        let results = mask & MASK_RESULTS != 0;
        if results {
            for (register, name) in GPR_NAMES.iter().enumerate() {
                let compared =
                    if mask & MASK_UPPER_HALVES == 0 && STRING_REGISTERS.contains(&register) {
                        u32::MAX as u64
                    } else {
                        u64::MAX
                    };
                if (cpu.gpr[register] ^ want.gpr[register]) & compared != 0 {
                    differences.push(format!(
                        "{name}: hardware {:#x}, emulator {:#x}",
                        want.gpr[register], cpu.gpr[register]
                    ));
                }
            }
        }
        // The hardware's writes on top of the starting memory are what must be there now.
        let mut before = Vec::with_capacity(want.memory.len());
        for &(address, bytes) in &want.memory {
            let (region, offset) = locate(address);
            let place = &mut self.memory[region][offset..offset + bytes.len()];
            before.push(place.to_vec());
            place.copy_from_slice(bytes);
        }
        if results {
            for (expected, (base, _)) in self.memory.iter().zip(REGIONS) {
                let now = &self.h.cpu.ram[base as usize..base as usize + expected.len()];
                if now == &expected[..] {
                    continue;
                }
                let first = now.iter().zip(expected).position(|(a, b)| a != b).unwrap();
                let shown = first..(first + 16).min(now.len());
                differences.push(format!(
                    "memory {:#x}: hardware {}, emulator {}",
                    base + first as u64,
                    hex(&expected[shown.clone()]),
                    hex(&now[shown])
                ));
            }
        }
        for (&(address, _), bytes) in want.memory.iter().zip(&before).rev() {
            let (region, offset) = locate(address);
            self.memory[region][offset..offset + bytes.len()].copy_from_slice(bytes);
        }
        if differences.is_empty() && results {
            for (&(address, _), bytes) in want.memory.iter().zip(&before).rev() {
                self.h.write(address, bytes);
            }
        } else {
            self.restore_memory();
        }
        differences
    }

    fn restore_memory(&mut self) {
        for (contents, (base, _)) in self.memory.iter().zip(REGIONS) {
            self.h.write(base, contents);
        }
        self.h
            .cpu
            .code_written((CODE_BASE / COMPARE_BYTES as u64) as usize);
    }
}

impl Row {
    fn read(r: &mut Reader, form: &Form, input: &Input) -> Row {
        let header = r.u8();
        let mask = if header & ROW_MASK != 0 {
            r.u16()
        } else {
            form.mask
        } as u64;
        let mut rip = CODE_BASE + form.code.len() as u64;
        let fault = (header & ROW_FAULT != 0).then(|| {
            rip = CODE_BASE;
            let vector = r.u8();
            let error_code = leb(r) as u32;
            let address = if vector == VECTOR_PAGE_FAULT {
                leb(r)
            } else {
                0
            };
            (vector, error_code, address)
        });
        if header & ROW_RIP != 0 {
            rip ^= leb(r);
        }
        let mut rflags = input.rflags;
        if header & ROW_FLAGS != 0 {
            rflags ^= leb(r);
        }
        let mut gpr = input.gpr;
        let changed = match header & ROW_REGISTERS {
            ROW_REGISTERS => r.u8(),
            count => count,
        };
        for _ in 0..changed {
            let register = r.u8() as usize;
            let bytes = r.u8();
            let mut value = gpr[register].to_le_bytes();
            for (index, byte) in value.iter_mut().enumerate() {
                if bytes >> index & 1 != 0 {
                    *byte = r.u8();
                }
            }
            gpr[register] = u64::from_le_bytes(value);
        }
        let runs = if header & ROW_MEMORY != 0 { r.u8() } else { 0 };
        let memory = (0..runs)
            .map(|_| {
                let address = SCRATCH + leb(r);
                let len = leb(r) as usize;
                (address, r.take(len))
            })
            .collect();
        Row {
            mask,
            fault,
            rip,
            rflags,
            gpr,
            memory,
        }
    }
}

fn file() -> &'static File {
    static FILE: OnceLock<File> = OnceLock::new();
    FILE.get_or_init(|| File::parse(DATA))
}

/// The rows of a group, on both engines and in both modes.
#[track_caller]
fn check(name: &str) {
    let file = file();
    let group = file.group_of(name);
    let mut total = 0;
    let mut failures = Vec::new();
    for engine in [Engine::Interpreter, Engine::Jit] {
        for mode in [super::MODE_USER64, MODE_COMPAT32] {
            let (rows, reports) = file.replay(mode, engine, |_, form| form.group == group);
            total += rows;
            failures.extend(reports);
        }
    }
    assert!(total > 0, "{name} has no rows");
    if !failures.is_empty() {
        panic!(
            "{} of {total}:\n{}",
            failures.len(),
            failures[..failures.len().min(8)].join("\n")
        );
    }
}

/// A test for each group, and one that no group lacks a test.
macro_rules! groups {
    ($($name:ident)*) => {
        $(
            #[test]
            fn $name() {
                check(stringify!($name));
            }
        )*

        #[test]
        fn every_group_has_a_test() {
            assert_eq!(file().groups, [$(stringify!($name)),*]);
        }
    };
}

include!("integer_groups.rs");

/// `integer.py hunt`: replays the file `UEMULATOR_HWCORPUS_HUNT` names, on every core.
#[test]
#[ignore = "integer.py runs it"]
fn replay_file() {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    const FORMS_AT_ONCE: usize = 512;

    let path = std::env::var("UEMULATOR_HWCORPUS_HUNT").expect("a file to replay");
    let threads =
        std::env::var("UEMULATOR_HWCORPUS_THREADS").map_or(1, |threads| threads.parse().unwrap());
    let file = File::parse(Vec::leak(std::fs::read(path).unwrap()));
    let next = AtomicUsize::new(0);
    let results = Mutex::new((0, Vec::new()));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let first = next.fetch_add(FORMS_AT_ONCE, Ordering::Relaxed);
                    if first >= file.forms.len() {
                        return;
                    }
                    for engine in [Engine::Interpreter, Engine::Jit] {
                        for mode in [super::MODE_USER64, MODE_COMPAT32] {
                            let (rows, failures) = file.replay(mode, engine, |index, _| {
                                (first..first + FORMS_AT_ONCE).contains(&index)
                            });
                            let mut results = results.lock().unwrap();
                            results.0 += rows;
                            results.1.extend(failures);
                        }
                    }
                }
            });
        }
    });
    let (rows, failures) = results.into_inner().unwrap();
    for failure in &failures {
        println!("{failure}");
    }
    println!("{rows} rows replayed, {} failed", failures.len());
}
