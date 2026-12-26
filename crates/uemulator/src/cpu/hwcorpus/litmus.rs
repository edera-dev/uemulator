//! Litmus tests: small multiprocessor programs (`data/litmus.txt`), each with every outcome the
//! manuals allow and which of them a real machine showed. The emulator runs the same machine code,
//! with a host thread per vCPU, and may show any subset of what is allowed.
//!
//! What this checks depends on the host. x86 orders the memory accesses of generated code by
//! itself, which leaves atomicity and the fences; an aarch64 host can fail every test here.
//!
//! The allowed set used is the AMD manual's, since the emulator models an AMD processor. It is the
//! larger one: Intel also promises that a misaligned access within a cache line is atomic.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::OnceLock;

use crate::cpu::smp_tests::{assert_thread_shutdown, place, start_in_long_mode};
use crate::cpu::sys::{CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE};
use crate::cpu::xsave::XCR0_SUPPORTED;
use crate::testkit::{RAX, RDI, run_threads_with};

/// Guest RAM the harness leaves alone, for everything below.
const AREA: u64 = 0x110_0000;
const AREA_END: u64 = 0x1f0_0000;
const PAGE: u64 = 0x1000;
const STACK_BYTES: u64 = PAGE;
const MAX_VCPUS: u64 = 4;
/// `struct job` in `hack/hwcorpus/litmus_runner.c`.
const JOB_BYTES: u64 = 128;
const RESULT_BYTES: u64 = 64;
/// How often the vCPUs wait for each other: every instance costs time slices on a host with fewer
/// processors than vCPUs, and none lets them drift apart.
const INSTANCES_PER_BARRIER: u64 = 32;
const INSTANCES: u64 = 128;
/// Instances per test in `more_instances`.
const INSTANCES_VARIABLE: &str = "UEMULATOR_LITMUS_INSTANCES";
/// Which tests it runs, by the start of their name, and prints the outcomes of.
const ONLY_VARIABLE: &str = "UEMULATOR_LITMUS_ONLY";

struct File {
    driver: Vec<u8>,
    tests: Vec<Litmus>,
}

#[derive(Default)]
struct Litmus {
    name: &'static str,
    /// Bytes from one instance's memory to the next one's.
    stride: u64,
    initial: Vec<(u64, Vec<u8>)>,
    /// The operations, for failure reports.
    source: Vec<&'static str>,
    code: Vec<Vec<u8>>,
    observed: Vec<Observed>,
    allowed: Vec<&'static str>,
    /// It has an access of more than 8 bytes that the manuals let a processor split without saying
    /// where. `allowed` has the outcomes of a split into aligned quadwords.
    unit_unspecified: bool,
}

impl Litmus {
    fn allows(&self, outcome: &str) -> bool {
        self.allowed.contains(&outcome)
            || (self.unit_unspecified && self.allows_byte_by_byte(outcome))
    }

    /// Whether, whichever byte is looked at of each value, an allowed outcome has the same ones:
    /// what accesses made in pieces of any size can show.
    fn allows_byte_by_byte(&self, outcome: &str) -> bool {
        let values = |text: &str| -> Vec<Vec<u8>> {
            text.split(' ')
                .zip(&self.observed)
                .map(|(value, observed)| read_value(value, observed.size))
                .collect()
        };
        let outcome = values(outcome);
        let allowed: Vec<_> = self.allowed.iter().map(|text| values(text)).collect();
        let mut places = vec![0; outcome.len()];
        loop {
            let agrees = |other: &Vec<Vec<u8>>| {
                (places.iter().enumerate()).all(|(n, &at)| other[n][at] == outcome[n][at])
            };
            if !allowed.iter().any(agrees) {
                return false;
            }
            // The next choice of a byte from each value, counting up.
            let Some(n) = (0..places.len()).find(|&n| places[n] + 1 < outcome[n].len()) else {
                return true;
            };
            places[n] += 1;
            places[..n].fill(0);
        }
    }
}

/// One value of an outcome: where it is after an instance ran.
struct Observed {
    name: &'static str,
    /// The vCPU whose results it is in, or `None` for the instance's memory.
    vcpu: Option<u64>,
    offset: u64,
    size: usize,
}

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|n| u8::from_str_radix(&text[2 * n..2 * n + 2], 16).unwrap())
        .collect()
}

fn file() -> &'static File {
    static PARSED: OnceLock<File> = OnceLock::new();
    PARSED.get_or_init(|| parse(include_str!("data/litmus.txt")))
}

fn parse(text: &'static str) -> File {
    let mut driver = Vec::new();
    let mut tests: Vec<Litmus> = Vec::new();
    for line in text.lines() {
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        let fields: Vec<&str> = rest.split(' ').collect();
        if word == "driver" {
            driver = unhex(rest);
        } else if word == "test" {
            tests.push(Litmus {
                name: rest,
                ..Default::default()
            });
        }
        let Some(test) = tests.last_mut() else {
            continue;
        };
        match word {
            "" | "test" | "about" | "runs" | "forbidden" | "forbidden-count" => {}
            "unit-unspecified" => test.unit_unspecified = true,
            "memory" => test.stride = fields[0].parse().unwrap(),
            "init" => test
                .initial
                .push((fields[0].parse().unwrap(), unhex(fields[1]))),
            "code" => test.code.push(unhex(rest)),
            "observe" => test.observed.push(Observed {
                name: fields[0],
                vcpu: fields[1].strip_prefix('P').map(|n| n.parse().unwrap()),
                offset: fields[2].parse().unwrap(),
                size: fields[3].parse().unwrap(),
            }),
            "outcome" => {
                let (verdict, rest) = rest.split_once(' ').unwrap();
                let (_seen, values) = rest.split_once(' ').unwrap();
                match verdict {
                    "sequential" | "allowed" | "apm" => test.allowed.push(values),
                    "sdm" => {}
                    _ => panic!("{line}"),
                }
            }
            _ if word.starts_with('P') => test.source.push(line),
            _ => panic!("{line}"),
        }
    }
    File { driver, tests }
}

/// A value as the file writes it: `*1` for the byte 1 all over, else the number in hexadecimal.
fn write_value(out: &mut String, bytes: &[u8]) {
    if bytes.len() > 1 && bytes[0] != 0 && bytes.iter().all(|&byte| byte == bytes[0]) {
        write!(out, "*{:x}", bytes[0]).unwrap();
        return;
    }
    let digits: String = bytes.iter().rev().map(|b| format!("{b:02x}")).collect();
    let digits = digits.trim_start_matches('0');
    out.push_str(if digits.is_empty() { "0" } else { digits });
}

/// The bytes of a value that `write_value` wrote.
fn read_value(text: &str, size: usize) -> Vec<u8> {
    if let Some(byte) = text.strip_prefix('*') {
        return vec![u8::from_str_radix(byte, 16).unwrap(); size];
    }
    let mut bytes = unhex(&format!("{text:0>width$}", width = 2 * size));
    bytes.reverse();
    bytes
}

/// Where one test of a run has its things in guest RAM.
struct Placed<'a> {
    test: &'a Litmus,
    memory: u64,
    /// The first vCPU's results; the others' follow.
    results: u64,
}

/// Bump allocation in `AREA`.
struct Allocator(u64);

impl Allocator {
    fn take(&mut self, bytes: u64) -> u64 {
        let at = self.0;
        self.0 = (at + bytes).next_multiple_of(PAGE);
        at
    }
}

type Outcomes = BTreeMap<String, u64>;

/// Runs `tests`, which all have the same number of vCPUs, one after the other on one machine.
fn run_on_one_machine(tests: &[&Litmus], instances: u64, jit: bool) -> Vec<Outcomes> {
    let vcpus = tests[0].code.len() as u64;
    let mut area = Allocator(AREA);
    let driver = area.take(file().driver.len() as u64);
    let stacks = area.take(STACK_BYTES * MAX_VCPUS);
    let jobs_bytes = JOB_BYTES * (tests.len() as u64 + 1);
    let jobs: Vec<u64> = (0..vcpus).map(|_| area.take(jobs_bytes)).collect();
    // A cache line pair of its own for every counter.
    let counters = area.take(jobs_bytes);
    // The vCPUs start an instance up to this many turns of a loop apart, differently each time.
    const SPREAD: u64 = 16;
    let delays = area.take(instances * vcpus);
    let mut contents: Vec<(u64, Vec<u8>)> = vec![(driver, file().driver.clone())];
    contents.push((
        delays,
        (0..instances * vcpus)
            .map(|n| (n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as u8 % SPREAD as u8)
            .collect(),
    ));
    let mut placed = Vec::new();
    for (index, &test) in tests.iter().enumerate() {
        let memory = area.take(test.stride * instances);
        let results = area.take(RESULT_BYTES * instances * vcpus);
        for (at, bytes) in &test.initial {
            for instance in 0..instances {
                contents.push((memory + instance * test.stride + at, bytes.clone()));
            }
        }
        for (vcpu, code) in test.code.iter().enumerate() {
            let body = area.take(code.len() as u64);
            contents.push((body, code.clone()));
            let job = [
                body,
                memory,
                test.stride,
                instances,
                results + vcpu as u64 * RESULT_BYTES * instances,
                delays + vcpu as u64 * instances,
                counters + JOB_BYTES * index as u64,
                vcpus,
                INSTANCES_PER_BARRIER - 1,
                vcpus,
            ];
            contents.push((jobs[vcpu] + JOB_BYTES * index as u64, words(&job)));
        }
        placed.push(Placed {
            test,
            memory,
            results,
        });
    }
    let done = counters + JOB_BYTES * tests.len() as u64;
    let end = [0, 0, 0, 0, 0, 0, 0, vcpus, 0, 0, done];
    for list in &jobs {
        contents.push((list + JOB_BYTES * tests.len() as u64, words(&end)));
    }
    assert!(area.0 <= AREA_END, "the tests do not fit");

    // call rax; cli; hlt
    const CALL_THE_DRIVER: [u8; 4] = [0xff, 0xd0, 0xfa, 0xf4];
    let run = run_threads_with(
        &CALL_THE_DRIVER,
        vcpus as usize,
        jit,
        |cpu| {
            cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
            for (at, bytes) in &contents {
                place(cpu, *at, bytes);
            }
        },
        |cpus| {
            let (bsp, others) = cpus.split_first_mut().unwrap();
            for (index, cpu) in others.iter_mut().enumerate() {
                let stack = stacks + STACK_BYTES * (index as u64 + 1);
                start_in_long_mode(cpu, bsp, bsp.rip, stack);
            }
            for (cpu, &list) in cpus.iter_mut().zip(&jobs) {
                cpu.xcr0 = XCR0_SUPPORTED;
                cpu.gpr[RAX] = driver;
                cpu.gpr[RDI] = list;
            }
        },
    );
    assert_thread_shutdown(&run);
    placed
        .iter()
        .map(|placed| {
            let mut outcomes = Outcomes::new();
            for instance in 0..instances {
                let mut text = String::new();
                for observed in &placed.test.observed {
                    let at = match observed.vcpu {
                        None => placed.memory + instance * placed.test.stride,
                        Some(n) => placed.results + (n * instances + instance) * RESULT_BYTES,
                    };
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    write_value(&mut text, &run.read(at + observed.offset, observed.size));
                }
                *outcomes.entry(text).or_default() += 1;
            }
            outcomes
        })
        .collect()
}

fn words(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Splits `tests` into runs that fit in `AREA`, by their number of vCPUs.
fn run(tests: &[&'static Litmus], instances: u64, jit: bool) -> Vec<(&'static Litmus, Outcomes)> {
    let mut finished = Vec::new();
    for vcpus in 1..=MAX_VCPUS {
        let mut batch: Vec<&'static Litmus> = Vec::new();
        let mut bytes = 0;
        // More than the driver, the stacks, the job lists and the delays need.
        let room = AREA_END - AREA - (64 * PAGE + 2 * vcpus * instances);
        let mut flush = |batch: &mut Vec<&'static Litmus>| {
            if !batch.is_empty() {
                let outcomes = run_on_one_machine(batch, instances, jit);
                finished.extend(batch.drain(..).zip(outcomes));
            }
        };
        for &test in tests.iter().filter(|t| t.code.len() as u64 == vcpus) {
            let needed = (test.stride * instances).next_multiple_of(PAGE)
                + (RESULT_BYTES * instances * vcpus).next_multiple_of(PAGE)
                + vcpus * PAGE
                + JOB_BYTES * (vcpus + 1);
            if bytes + needed > room {
                flush(&mut batch);
                bytes = 0;
            }
            bytes += needed;
            batch.push(test);
        }
        flush(&mut batch);
    }
    finished
}

/// The outcomes in `outcomes` that `test` does not allow, as a report.
fn failure(test: &Litmus, outcomes: &Outcomes, jit: bool) -> Option<String> {
    let forbidden: Vec<_> = outcomes
        .iter()
        .filter(|(text, _)| !test.allows(text))
        .collect();
    if forbidden.is_empty() {
        return None;
    }
    let names: Vec<_> = test.observed.iter().map(|o| o.name).collect();
    let mut report = format!(
        "{} (jit {jit}): an outcome x86 rules out\n{}\n{}\n",
        test.name,
        test.source.join("\n"),
        names.join(" ")
    );
    for (text, count) in forbidden {
        writeln!(report, "  {text}: {count} times").unwrap();
    }
    Some(report)
}

fn check(select: impl Fn(&str) -> bool) {
    let tests: Vec<_> = file().tests.iter().filter(|t| select(t.name)).collect();
    assert!(!tests.is_empty(), "no such tests");
    let failures: Vec<String> = [false, true]
        .into_iter()
        .flat_map(|jit| {
            run(&tests, INSTANCES, jit)
                .into_iter()
                .filter_map(move |(test, outcomes)| failure(test, &outcomes, jit))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The families that have tests of their own below; `the_cycles` runs all others.
const STRINGS: [&str; 3] = ["rep-", "store-then-rep-", "SB+rep-"];
const ATOMIC: [&str; 2] = ["atomic", "last-store"];
const LOCKED: [&str; 4] = ["lock-", "xchg", "xadd", "cmpxchg"];
const TWO_BY_TWO: [&str; 1] = ["2x2/"];

fn in_family(name: &str, family: &[&str]) -> bool {
    family.iter().any(|prefix| name.starts_with(prefix))
}

#[test]
fn every_program_of_two_processors_and_two_accesses() {
    check(|name| in_family(name, &TWO_BY_TWO));
}

#[test]
fn store_buffering_message_passing_and_the_other_cycles_with_every_barrier() {
    check(|name| {
        ![&STRINGS[..], &ATOMIC, &LOCKED, &TWO_BY_TWO]
            .iter()
            .any(|family| in_family(name, family))
    });
}

#[test]
fn string_instructions_store_in_order_with_other_stores() {
    check(|name| in_family(name, &STRINGS));
}

#[test]
fn aligned_accesses_are_atomic() {
    check(|name| in_family(name, &ATOMIC));
}

#[test]
fn locked_instructions_are_atomic_wherever_the_operand_lies() {
    check(|name| in_family(name, &LOCKED));
}

/// Taking an outcome that did happen away from what is allowed must be reported, or the tests
/// above check nothing.
#[test]
fn an_outcome_that_is_not_allowed_is_reported() {
    let test = file()
        .tests
        .iter()
        .find(|t| t.name == "2x2/WxRy+WyRx")
        .unwrap();
    let outcomes = &run_on_one_machine(&[test], INSTANCES, false)[0];
    assert_eq!(outcomes.values().sum::<u64>(), INSTANCES);
    let happened = outcomes.keys().next().unwrap();
    let mut stricter = Litmus {
        name: test.name,
        allowed: test.allowed.clone(),
        ..Default::default()
    };
    assert!(failure(&stricter, outcomes, false).is_none());
    stricter.allowed.retain(|allowed| allowed != happened);
    assert!(failure(&stricter, outcomes, false).is_some());
}

#[test]
fn only_an_access_of_unspecified_pieces_may_tear_anywhere() {
    let named = |name| file().tests.iter().find(|t| t.name == name).unwrap();
    let unaligned = named("atomic16.ups/over-16-odd");
    let torn_in_a_quadword = "1010101010101010000000000000000";
    assert!(unaligned.allows(torn_in_a_quadword));
    assert!(!unaligned.allows("2"));
    assert!(!named("atomic16.zdqa/aligned").allows(torn_in_a_quadword));
    // The flag with none of the data: an order the split does not explain.
    let in_order = named("MP+zmm-data");
    assert!(!in_order.allows("1 *1 0"));
    assert!(in_order.allows("0 1 0"));
}

/// For a long run, on an aarch64 host above all:
/// `UEMULATOR_LITMUS_INSTANCES=100000 cargo test --release -p uemulator --lib litmus::more --
/// --ignored --nocapture`, with `UEMULATOR_LITMUS_ONLY=SB` for some tests and their outcomes.
#[test]
#[ignore = "as many instances as asked for"]
fn more_instances() {
    /// What fits a machine even with a page or two per instance.
    const PER_RUN: u64 = 512;
    let wanted: u64 = std::env::var(INSTANCES_VARIABLE).map_or(10_000, |n| n.parse().unwrap());
    let only = std::env::var(ONLY_VARIABLE).unwrap_or_default();
    let tests: Vec<_> = file()
        .tests
        .iter()
        .filter(|test| test.name.starts_with(&only))
        .collect();
    let mut failed = false;
    for jit in [false, true] {
        let mut totals: BTreeMap<&str, (&Litmus, Outcomes)> = BTreeMap::new();
        for _ in 0..wanted.div_ceil(PER_RUN) {
            for (test, outcomes) in run(&tests, PER_RUN, jit) {
                let total = &mut totals.entry(test.name).or_insert((test, Outcomes::new())).1;
                for (text, count) in outcomes {
                    *total.entry(text).or_default() += count;
                }
            }
        }
        for (name, (test, outcomes)) in &totals {
            if let Some(report) = failure(test, outcomes, jit) {
                println!("{report}");
                failed = true;
            }
            if !only.is_empty() {
                println!("{name} (jit {jit}):");
                for text in &test.allowed {
                    println!("  {text}: {}", outcomes.get(*text).unwrap_or(&0));
                }
            }
        }
    }
    assert!(!failed);
}
