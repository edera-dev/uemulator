//! Operation tables: one instruction over its whole input space where that is small and over a
//! dense grid where it is not, recorded by `hack/hwcorpus/tables.py`, which also describes them
//! (`docs/spec/hardware-corpus-format.md`, "Tables", has the format). A table's guest loop reads input
//! records from one buffer and stores the instruction's outputs in another; here it runs on the
//! interpreter and on the JIT, and the outputs must hash to what the host's did. Enumerating the
//! inputs, laying out the records and hashing them is duplicated from `tables.c`.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::OnceLock;

use super::{CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE, Engine, FCW_RESET, MXCSR_RESET, environment};
use crate::cpu::xsave::XCR0_SUPPORTED;
use crate::testkit::{CODE_BASE, HLT, Harness, RBP, RDI, RSI, RSP, SCRATCH, STACK_TOP, Stop};

static TEXT: &str = include_str!("data/tables.txt");
static RESULTS: &[u8] = include_bytes!("data/tables.bin");

const INPUT_BUFFER: u64 = SCRATCH;
/// Inside what `environment` maps as code, but in pages of its own.
const OUTPUT_BUFFER: u64 = 0x110_0000;
const BUFFER_BYTES: usize = 1 << 20;
const HASH_START: u64 = 0xcbf2_9ce4_8422_2325;
const HASH_FACTOR: u64 = 0x9e37_79b9_7f4a_7c15;
const HASH_BYTES: usize = 4;
/// Set in the fault byte beside the vector, so that #DE differs from no fault.
const FAULTED: u8 = 0x80;
/// Every table's loop gets a page of its own, so one harness runs many tables without having to
/// make it forget translated code.
const LOOP_SPACING: u64 = 0x1000;
const LOOPS_PER_HARNESS: u64 = 200;
const R13: usize = 13;
const R14: usize = 14;
const R15: usize = 15;
/// More than the longest loop retires for one record.
const INSTRUCTIONS_PER_RECORD: u64 = 64;
/// The tests replay this many inputs of a table, spread over it, or all if it has no more.
const REPLAYED_INPUTS: u64 = 1 << 18;
/// Replaces `REPLAYED_INPUTS`: 4294967296 replays everything, which takes hours.
const INPUTS_VARIABLE: &str = "UEMULATOR_TABLES_INPUTS";
/// The text file to use instead of the committed one; its results lie beside it (`tables.py`).
const FILE_VARIABLE: &str = "UEMULATOR_TABLES";
const DUMP_VARIABLE: &str = "UEMULATOR_TABLES_DUMP";
const ROWS_SHOWN: usize = 4;

enum Axis {
    Range { start: u128, step: u128, count: u64 },
    List(Vec<u128>),
}

impl Axis {
    fn count(&self) -> u64 {
        match self {
            Axis::Range { count, .. } => *count,
            Axis::List(values) => values.len() as u64,
        }
    }

    fn value(&self, digit: u64) -> u128 {
        match self {
            Axis::Range { start, step, .. } => start + step * digit as u128,
            Axis::List(values) => values[digit as usize],
        }
    }
}

struct Operand {
    place: &'static str,
    width: usize,
    /// One value for a whole record rather than one per lane.
    once: bool,
    axes: Vec<Axis>,
    /// The bits of an output that are compared.
    mask: u128,
    /// Bytes from the start of a record.
    offset: usize,
}

struct Table {
    name: &'static str,
    source: &'static str,
    compat32: bool,
    lanes: u64,
    inputs: Vec<Operand>,
    outputs: Vec<Operand>,
    input_bytes: usize,
    output_bytes: usize,
    total: u64,
    block: u64,
    hashes: &'static [u8],
    packed: Option<&'static [u8]>,
    code: Vec<u8>,
    op: u64,
    resume: u64,
}

fn from_hex(text: &str) -> u128 {
    u128::from_str_radix(text, 16).unwrap()
}

fn lay_out(operands: &mut [Operand], lanes: u64) -> usize {
    let mut offset = 0;
    for operand in operands {
        operand.offset = offset;
        offset += operand.width * if operand.once { 1 } else { lanes as usize };
    }
    offset
}

fn parse(text: &'static str, results: &'static [u8]) -> Vec<Table> {
    let mut sets = HashMap::new();
    let mut tables = Vec::new();
    for paragraph in text.split("\n\n").filter(|p| !p.trim().is_empty()) {
        let mut table = Table {
            name: "",
            source: "",
            compat32: false,
            lanes: 1,
            inputs: Vec::new(),
            outputs: Vec::new(),
            input_bytes: 0,
            output_bytes: 0,
            total: 0,
            block: 0,
            hashes: &[],
            packed: None,
            code: Vec::new(),
            op: 0,
            resume: 0,
        };
        for line in paragraph.lines() {
            let (key, rest) = line.split_once(' ').unwrap();
            let words: Vec<&'static str> = rest.split(' ').collect();
            let number = |n: usize| words[n].parse::<u64>().unwrap();
            match key {
                "set" => {
                    let values: Vec<u128> = words[1..].iter().map(|w| from_hex(w)).collect();
                    sets.insert(words[0], values);
                }
                "table" => table.name = rest,
                "asm" => table.source = rest,
                "host" | "code" | "note" => {}
                "mode" => table.compat32 = number(0) == 32,
                "lanes" => table.lanes = number(0),
                "in" | "out" => {
                    let input = key == "in";
                    let axis = |word: &&'static str| {
                        if let Some(name) = word.strip_prefix('@') {
                            return Axis::List(sets[name].clone());
                        }
                        let parts: Vec<&str> = word.split(':').collect();
                        Axis::Range {
                            start: from_hex(parts[0]),
                            step: from_hex(parts[1]),
                            count: parts[2].parse().unwrap(),
                        }
                    };
                    let operand = Operand {
                        place: words[0],
                        width: number(1) as usize,
                        once: words[2] == "once",
                        axes: if input {
                            words[3..].iter().map(axis).collect()
                        } else {
                            Vec::new()
                        },
                        mask: if input { 0 } else { from_hex(words[3]) },
                        offset: 0,
                    };
                    if input {
                        table.inputs.push(operand);
                    } else {
                        table.outputs.push(operand);
                    }
                }
                "inputs" => table.total = number(0),
                "block" => table.block = number(0),
                "hashes" => {
                    let count = (table.total / table.block) as usize;
                    table.hashes = &results[number(0) as usize..][..count * HASH_BYTES];
                }
                "results" => {
                    table.packed = Some(&results[number(0) as usize..][..number(1) as usize]);
                }
                "loop" => {
                    let digits = words[0].as_bytes().as_chunks::<2>().0;
                    table.code = digits
                        .iter()
                        .map(|pair| from_hex(std::str::from_utf8(pair).unwrap()) as u8)
                        .collect();
                    table.op = number(1);
                    table.resume = number(2);
                }
                other => panic!("unknown line {other:?}"),
            }
        }
        if table.name.is_empty() {
            continue;
        }
        table.input_bytes = lay_out(&mut table.inputs, table.lanes);
        table.output_bytes = lay_out(&mut table.outputs, table.lanes);
        let product: u64 = table
            .inputs
            .iter()
            .flat_map(|operand| &operand.axes)
            .map(Axis::count)
            .product();
        assert_eq!(product, table.total, "{}", table.name);
        tables.push(table);
    }
    tables
}

fn committed() -> &'static [Table] {
    static TABLES: OnceLock<Vec<Table>> = OnceLock::new();
    TABLES.get_or_init(|| parse(TEXT, RESULTS))
}

/// The value of every element of the operand from input `first` on, in order: input number n's
/// digits in the mixed radix of the axes' counts, the first axis fastest, pick a value per axis,
/// and an operand is the OR of its axes' values. `below` is the product of the counts of the
/// operands before it.
fn for_each_value(
    operand: &Operand,
    below: u64,
    first: u64,
    spacing: u64,
    count: u64,
    mut store: impl FnMut(usize, u128),
) {
    let fast = &operand.axes[0];
    let mut element = 0;
    let mut rest_of = u64::MAX;
    let mut rest = 0;
    while element < count {
        let index = first + element * spacing;
        let mut digits = index / below / fast.count();
        if digits != rest_of {
            rest_of = digits;
            rest = 0;
            for axis in &operand.axes[1..] {
                rest |= axis.value(digits % axis.count());
                digits /= axis.count();
            }
        }
        let value = fast.value(index / below % fast.count()) | rest;
        // The operand stands still until `below` inputs have passed.
        let run = (below - index % below).div_ceil(spacing);
        for _ in 0..run.min(count - element) {
            store(element as usize, value);
            element += 1;
        }
    }
}

struct Replayer {
    engine: Engine,
    compat32: bool,
    harness: Harness,
    loops: u64,
}

impl Replayer {
    /// `None` when `engine` is not available on this host.
    fn new(engine: Engine, compat32: bool) -> Option<Replayer> {
        let mut h = Harness::new(&[HLT]);
        if engine == Engine::Jit && !h.enable_jit() {
            return None;
        }
        h.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
        h.cpu.xcr0 = XCR0_SUPPORTED;
        h.cpu.mxcsr = MXCSR_RESET;
        h.cpu.fcw = FCW_RESET;
        if compat32 {
            environment::enter_user_process(&mut h, true);
        }
        Some(Replayer {
            engine,
            compat32,
            harness: h,
            loops: 0,
        })
    }

    /// Where the next table's loop goes.
    fn place(&mut self, table: &Table) -> u64 {
        assert_eq!(self.compat32, table.compat32);
        let base = CODE_BASE + self.loops * LOOP_SPACING;
        self.loops += 1;
        self.harness.write(base, &table.code);
        base
    }

    /// Runs the loop at `base` over `inputs` and returns the output records.
    fn run(&mut self, table: &Table, base: u64, inputs: &[u8], groups: u64) -> Vec<u8> {
        let h = &mut self.harness;
        let output_bytes = groups as usize * table.output_bytes;
        let fault = table.outputs.iter().find(|o| o.place == "fault");
        h.write(INPUT_BUFFER, inputs);
        if fault.is_some() {
            h.write(OUTPUT_BUFFER, &vec![0; output_bytes]);
        }
        let (source, target, count) = if table.compat32 {
            (RSI, RDI, RBP)
        } else {
            (R14, R15, R13)
        };
        h.cpu.gpr = [0; 16];
        h.cpu.gpr[RSP] = STACK_TOP;
        h.cpu.gpr[source] = INPUT_BUFFER;
        h.cpu.gpr[target] = OUTPUT_BUFFER;
        h.cpu.gpr[count] = groups;
        h.cpu.rip = base;
        h.cpu.halted = false;
        loop {
            match h.run(groups * INSTRUCTIONS_PER_RECORD) {
                Stop::Halted => break,
                // In ring 3 the closing hlt is a #GP.
                Stop::Fault { .. } if h.read(h.cpu.rip, 1) == [HLT] => break,
                Stop::Fault { vector, .. } if h.cpu.rip == base + table.op => {
                    let Some(fault) = fault else {
                        panic!("{}: unexpected fault {vector}", table.name);
                    };
                    let record = h.cpu.gpr[target];
                    h.write(record + fault.offset as u64, &[FAULTED | vector]);
                    h.cpu.rip = base + table.resume;
                }
                other => panic!(
                    "{} on the {:?} stopped at loop offset {:#x}: {other:?}",
                    table.name,
                    self.engine,
                    h.cpu.rip.wrapping_sub(base)
                ),
            }
        }
        h.read(OUTPUT_BUFFER, output_bytes)
    }
}

impl Table {
    fn blocks(&self) -> u64 {
        self.total / self.block
    }

    /// Records that fit both buffers: a multiple of eight, so that every buffer but a block's
    /// last fills whole 64-bit words of the hash.
    fn buffer_groups(&self) -> u64 {
        (BUFFER_BYTES / self.input_bytes.max(self.output_bytes)) as u64 & !7
    }

    /// The input records of `groups` records from input number `first` on.
    fn enumerate(&self, first: u64, groups: u64) -> Vec<u8> {
        let mut records = vec![0; groups as usize * self.input_bytes];
        let mut below = 1;
        for operand in &self.inputs {
            let (spacing, elements) = if operand.once {
                (self.lanes, 1)
            } else {
                (1, self.lanes as usize)
            };
            let width = operand.width;
            let count = groups * elements as u64;
            for_each_value(operand, below, first, spacing, count, |element, value| {
                let at = element / elements * self.input_bytes
                    + operand.offset
                    + element % elements * width;
                records[at..at + width].copy_from_slice(&value.to_le_bytes()[..width]);
            });
            below *= operand.axes.iter().map(Axis::count).product::<u64>();
        }
        records
    }

    /// One record's worth of comparison masks.
    fn record_mask(&self) -> Vec<u8> {
        let mut mask = Vec::new();
        for output in &self.outputs {
            for _ in 0..if output.once { 1 } else { self.lanes } {
                mask.extend_from_slice(&output.mask.to_le_bytes()[..output.width]);
            }
        }
        mask
    }

    /// Clears the bits that are not compared.
    fn mask(&self, records: &mut [u8]) {
        let mask = self.record_mask();
        if mask.iter().all(|&byte| byte == u8::MAX) {
            return;
        }
        for record in records.chunks_exact_mut(mask.len()) {
            for (byte, mask) in record.iter_mut().zip(&mask) {
                *byte &= mask;
            }
        }
    }

    fn hash(&self, block: u64) -> [u8; HASH_BYTES] {
        self.hashes.as_chunks().0[block as usize]
    }

    /// The bytes of output record values for one lane, as hexadecimal numbers.
    fn describe(operands: &[Operand], record: &[u8], lane: usize) -> String {
        let mut out = String::new();
        for operand in operands {
            let lane = if operand.once { 0 } else { lane };
            let at = operand.offset + lane * operand.width;
            let mut value = [0; 16];
            value[..operand.width].copy_from_slice(&record[at..at + operand.width]);
            let _ = write!(
                out,
                " {}={:02$x}",
                operand.place,
                u128::from_le_bytes(value),
                2 * operand.width
            );
        }
        out
    }

    /// The output records of the whole table as the host stored them, if they were kept.
    fn unpack(&self) -> Option<Vec<u8>> {
        let planes = unpack(self.packed?);
        let groups = (self.total / self.lanes) as usize;
        let mut records = vec![0; groups * self.output_bytes];
        assert_eq!(planes.len(), records.len(), "{}", self.name);
        let mut from = planes.into_iter();
        for output in &self.outputs {
            let elements = if output.once { 1 } else { self.lanes as usize };
            for byte in 0..output.width {
                for group in 0..groups {
                    for element in 0..elements {
                        records[group * self.output_bytes
                            + output.offset
                            + element * output.width
                            + byte] = from.next().unwrap();
                    }
                }
            }
        }
        Some(records)
    }

    /// Runs one block and returns its hash; `outputs`, if given, collects the output records.
    fn replay(
        &self,
        replayer: &mut Replayer,
        base: u64,
        block: u64,
        mut outputs: Option<&mut Vec<u8>>,
    ) -> [u8; HASH_BYTES] {
        let mut hash = HASH_START;
        let groups = self.block / self.lanes;
        let mut done = 0;
        while done < groups {
            let count = self.buffer_groups().min(groups - done);
            let inputs = self.enumerate(block * self.block + done * self.lanes, count);
            let mut records = replayer.run(self, base, &inputs, count);
            if let Some(outputs) = &mut outputs {
                outputs.extend_from_slice(&records);
            }
            self.mask(&mut records);
            hash = continue_hash(hash, &records);
            done += count;
        }
        finish_hash(hash)
    }

    /// Which blocks a test replays: all of a small table, else some spread over it, the first
    /// and the last among them, or one anywhere if a block is that large.
    fn chosen_blocks(&self) -> Vec<u64> {
        let blocks = self.blocks();
        let inputs = std::env::var(INPUTS_VARIABLE).map_or(REPLAYED_INPUTS, |n| n.parse().unwrap());
        let wanted = (inputs / self.block).max(1);
        if blocks <= wanted {
            return (0..blocks).collect();
        }
        // Each table its own, so that the tables of one shape do not all skip the same inputs.
        let salt = finish_hash(continue_hash(HASH_START, self.name.as_bytes()));
        let salt = u32::from_le_bytes(salt) as u64;
        let share = blocks / wanted;
        (0..wanted)
            .map(|n| match n {
                0 if wanted > 1 => 0,
                n if wanted > 1 && n == wanted - 1 => blocks - 1,
                n => n * share + (salt >> (n % 16)) % share,
            })
            .collect()
    }

    /// Describes the first rows of a block that differ from the host's.
    fn explain(&self, block: u64, ours: &[u8]) -> String {
        let mut out = String::new();
        let Some(host) = self.unpack() else {
            let _ = writeln!(
                out,
                "    python3 hack/hwcorpus/tables.py --diff {} --block {block} shows the rows",
                self.name
            );
            return out;
        };
        let bytes = self.output_bytes;
        let first_group = block * self.block / self.lanes;
        let mask = self.record_mask();
        let mut shown = 0;
        for (n, got) in ours.chunks_exact(bytes).enumerate() {
            let group = first_group + n as u64;
            let want = &host[group as usize * bytes..][..bytes];
            let same = |range: std::ops::Range<usize>| {
                range.clone().all(|i| (want[i] ^ got[i]) & mask[i] == 0)
            };
            if same(0..bytes) {
                continue;
            }
            let inputs = self.enumerate(group * self.lanes, 1);
            for lane in 0..self.lanes as usize {
                let differs = self.outputs.iter().any(|output| {
                    let at = output.offset + if output.once { 0 } else { lane * output.width };
                    !same(at..at + output.width)
                });
                if differs && shown < ROWS_SHOWN {
                    shown += 1;
                    let _ = writeln!(
                        out,
                        "    {}\n      hardware{}\n      emulator{}",
                        Self::describe(&self.inputs, &inputs, lane),
                        Self::describe(&self.outputs, want, lane),
                        Self::describe(&self.outputs, got, lane)
                    );
                }
            }
        }
        out
    }
}

fn continue_hash(hash: u64, bytes: &[u8]) -> u64 {
    let (words, tail) = bytes.as_chunks::<8>();
    let mut last = [0; 8];
    last[..tail.len()].copy_from_slice(tail);
    let step = |hash: u64, word: u64| {
        let mixed = (hash ^ word).wrapping_mul(HASH_FACTOR);
        mixed ^ mixed >> 32
    };
    let hash = words
        .iter()
        .fold(hash, |hash, word| step(hash, u64::from_le_bytes(*word)));
    if tail.is_empty() {
        hash
    } else {
        step(hash, u64::from_le_bytes(last))
    }
}

fn finish_hash(hash: u64) -> [u8; HASH_BYTES] {
    hash.to_le_bytes()[..HASH_BYTES].try_into().unwrap()
}

/// Undoes `pack` of `tables.c`: a count of literal bytes, those bytes, a match length and the
/// distance back to copy it from, over and over; a match length of zero ends the data.
fn unpack(packed: &[u8]) -> Vec<u8> {
    let mut rest = packed;
    let mut out = Vec::new();
    loop {
        let literals = varint(&mut rest);
        let (bytes, after) = rest.split_at(literals);
        out.extend_from_slice(bytes);
        rest = after;
        let length = varint(&mut rest);
        if length == 0 {
            return out;
        }
        let distance = varint(&mut rest);
        for _ in 0..length {
            out.push(out[out.len() - distance]);
        }
    }
}

/// Takes a LEB128 number off the front.
fn varint(bytes: &mut &[u8]) -> usize {
    let mut value = 0;
    let mut shift = 0;
    loop {
        let (&byte, rest) = bytes.split_first().unwrap();
        *bytes = rest;
        value |= ((byte & 0x7f) as usize) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            return value;
        }
    }
}

/// Replays `tables` on both engines and describes every block that differs from the host.
fn failures<'a>(tables: impl Iterator<Item = &'a Table> + Clone) -> Vec<String> {
    let mut failures = Vec::new();
    for engine in [Engine::Interpreter, Engine::Jit] {
        let mut replayers: [Option<Replayer>; 2] = [None, None];
        for table in tables.clone() {
            let slot = &mut replayers[table.compat32 as usize];
            if slot.as_ref().is_none_or(|r| r.loops == LOOPS_PER_HARNESS) {
                // The old one holds the lock a new JIT harness takes under Rosetta.
                *slot = None;
                *slot = Replayer::new(engine, table.compat32);
            }
            let Some(replayer) = slot else {
                break;
            };
            let base = replayer.place(table);
            let wrong: Vec<u64> = table
                .chosen_blocks()
                .into_iter()
                .filter(|&block| table.replay(replayer, base, block, None) != table.hash(block))
                .collect();
            if let Some(&block) = wrong.first() {
                let mut ours = Vec::new();
                table.replay(replayer, base, block, Some(&mut ours));
                failures.push(format!(
                    "{} ({}) on the {engine:?}: blocks {wrong:?} differ from the hardware\n{}",
                    table.name,
                    table.source,
                    table.explain(block, &ours)
                ));
            }
        }
    }
    failures
}

/// Checks part `part` of `parts` of the committed tables of a group.
#[track_caller]
fn check(group: &str, part: usize, parts: usize) {
    let tables = committed()
        .iter()
        .filter(|table| table.name.split('/').next() == Some(group))
        .enumerate()
        .filter(|(n, _)| n % parts == part)
        .map(|(_, table)| table);
    assert!(tables.clone().next().is_some(), "no tables in {group}");
    let failures = failures(tables);
    assert!(
        failures.is_empty(),
        "{} tables:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// One test per share of a group. `every_group_has_tests` checks the list against the data.
macro_rules! groups {
    ($($group:literal, $parts:literal: $($name:ident = $part:literal),+;)+) => {
        /// A group and the shares of it that have tests.
        const GROUPS: &[(&str, usize, &[usize])] = &[$(($group, $parts, &[$($part),+])),+];
        $($(
            #[test]
            fn $name() {
                check($group, $part, $parts);
            }
        )+)+
    };
}

groups! {
    "int", 4: integers_0 = 0, integers_1 = 1, integers_2 = 2, integers_3 = 3;
    "int32", 1: integers_in_32_bit_code = 0;
    "vector", 1: vector_integers = 0;
    "fp", 4: floats_0 = 0, floats_1 = 1, floats_2 = 2, floats_3 = 3;
    "every", 4: every_single_0 = 0, every_single_1 = 1, every_single_2 = 2, every_single_3 = 3;
    "x87", 1: x87 = 0;
}

#[test]
fn every_group_has_tests() {
    for (group, parts, shares) in GROUPS {
        assert!(shares.iter().copied().eq(0..*parts), "{group}");
    }
    for table in committed() {
        let group = table.name.split('/').next().unwrap();
        assert!(
            GROUPS.iter().any(|&(name, ..)| name == group),
            "{} is in no test",
            table.name
        );
    }
}

/// The kept results are the ones that were hashed.
#[test]
fn kept_results_match_their_hashes() {
    let mut kept = 0;
    for table in committed() {
        let Some(mut records) = table.unpack() else {
            continue;
        };
        kept += 1;
        table.mask(&mut records);
        let block_bytes = (table.block / table.lanes) as usize * table.output_bytes;
        for (block, records) in records.chunks_exact(block_bytes).enumerate() {
            assert_eq!(
                finish_hash(continue_hash(HASH_START, records)),
                table.hash(block as u64),
                "{} block {block}",
                table.name
            );
        }
    }
    assert!(kept > 0);
}

fn chosen_file() -> Vec<Table> {
    let Ok(path) = std::env::var(FILE_VARIABLE) else {
        panic!("set {FILE_VARIABLE} to a file hack/hwcorpus/tables.py wrote");
    };
    let text: &'static str = std::fs::read_to_string(&path).unwrap().leak();
    let results = std::fs::read(path.replace(".txt", ".bin")).unwrap().leak();
    parse(text, results)
}

/// Replays a file of tables that is not part of the repository.
#[test]
#[ignore = "hack/hwcorpus/tables.py runs it on freshly recorded tables"]
fn replay_file() {
    let tables = chosen_file();
    let failures = failures(tables.iter());
    for failure in &failures {
        println!("FAIL {failure}");
    }
    println!("{} tables, {} failures", tables.len(), failures.len());
    assert!(failures.is_empty());
}

/// Writes one engine's output records for a block to a file, for `tables.py --diff`.
#[test]
#[ignore = "hack/hwcorpus/tables.py runs it to show what differs"]
fn dump_block() {
    let request = std::env::var(DUMP_VARIABLE).expect(DUMP_VARIABLE);
    let words: Vec<&str> = request.splitn(4, ' ').collect();
    let tables = chosen_file();
    let table = tables.iter().find(|table| table.name == words[0]).unwrap();
    let engine = if words[2] == "jit" {
        Engine::Jit
    } else {
        Engine::Interpreter
    };
    let mut replayer = Replayer::new(engine, table.compat32).expect("no JIT on this host");
    let base = replayer.place(table);
    let mut records = Vec::new();
    table.replay(
        &mut replayer,
        base,
        words[1].parse().unwrap(),
        Some(&mut records),
    );
    std::fs::write(words[3], records).unwrap();
}
