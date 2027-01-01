//! Replays millions of random programs from files that `hack/hwcorpus/sequences.py hunt` records
//! and deletes again. Making a machine takes much longer than running such a program, so each
//! thread keeps one per engine and mode and puts program after program into it: its translations,
//! links and decoded instructions are those of a processor that has run other code at the same
//! addresses. What fails is run again on a machine of its own, to say which of the two it takes.

use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{Case, Corpus, Engine, Parsed, State, X87_REGISTERS, parse, set_zmm};
use super::{STACK_MAP, STACK_MAP_END};
use crate::cpu::flags::{ARITH, DF};
use crate::testkit::{CODE_BASE, Harness, SCRATCH};

/// The file to replay, and how many threads to use.
const FILE_VARIABLE: &str = "UEMULATOR_SEQUENCES";
const THREADS_VARIABLE: &str = "UEMULATOR_SEQUENCES_THREADS";
const PAGE: usize = 0x1000;

struct Machines {
    /// By engine and by the mode override.
    kept: [[Option<Harness>; 3]; 2],
}

fn write_code(h: &mut Harness, address: u64, code: &[u8]) {
    h.write(address, code);
    let first = address as usize / PAGE;
    for page in first..=(address as usize + code.len()) / PAGE {
        if h.cpu.page_has_code[page] != 0 {
            h.cpu.code_written(page);
        }
    }
    h.cpu.block_exit_requested = false;
}

/// What `Corpus::harness` sets, on a machine that has run something else.
fn reset(h: &mut Harness, parsed: &Parsed, case: &Case, state: &State) {
    static ZEROS: [u8; (STACK_MAP_END - STACK_MAP) as usize] =
        [0; (STACK_MAP_END - STACK_MAP) as usize];
    write_code(h, CODE_BASE, parsed.blobs[case.blob]);
    h.write(SCRATCH, &state.scratch);
    h.write(STACK_MAP, &ZEROS);
    let cpu = &mut h.cpu;
    cpu.halted = false;
    cpu.gpr = state.gpr;
    cpu.rip = CODE_BASE + case.entry as u64;
    cpu.eflags &= !DF;
    cpu.set_eflags_arith(state.rflags & ARITH);
    cpu.opmask = state.opmask;
    cpu.mxcsr = state.mxcsr;
    cpu.fcw = state.fcw;
    cpu.fsw = 0;
    cpu.ftw = 0;
    cpu.st = [[0; 10]; X87_REGISTERS];
    for (register, bytes) in state.zmm.iter().enumerate() {
        set_zmm(h, register, bytes);
    }
}

impl Machines {
    fn differences(
        &mut self,
        parsed: &Parsed,
        case: &Case,
        state: &State,
        engine: Engine,
    ) -> Vec<String> {
        let slot = &mut self.kept[engine as usize][state.mode.unwrap_or(0) as usize];
        match slot {
            Some(h) => reset(h, parsed, case, state),
            None => {
                *slot = Corpus::harness(parsed, case, state, engine);
            }
        }
        let Some(h) = slot else { return Vec::new() };
        Corpus::run_and_compare(parsed, case, state, h)
    }
}

/// Replays every program of a file and prints, for each that differs from the hardware, `FAILED`,
/// its index and name, the engines that got it wrong, and how; then a line of totals.
#[test]
#[ignore = "hunting: hack/hwcorpus/sequences.py runs it on freshly recorded programs"]
fn replay() {
    let path = std::env::var(FILE_VARIABLE).expect("the file sequences.py recorded");
    let threads = std::env::var(THREADS_VARIABLE).map_or(1, |n| n.parse().unwrap());
    let bytes: &'static [u8] = std::fs::read(path).unwrap().leak();
    let parsed = parse(bytes);
    let next = AtomicUsize::new(0);
    let failures = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut machines = Machines {
                    kept: Default::default(),
                };
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(case) = parsed.cases.get(index) else {
                        return;
                    };
                    let state = State::derive(case.seed, &case.overrides);
                    let report = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        failure(&mut machines, &parsed, case, &state)
                    }))
                    .unwrap_or_else(|_| {
                        machines.kept = Default::default();
                        Some("panicked\n".to_string())
                    });
                    if let Some(report) = report {
                        failures.lock().unwrap().push((index, report));
                    }
                }
            });
        }
    });
    let mut failures = failures.into_inner().unwrap();
    failures.sort();
    for (index, report) in &failures {
        print!("FAILED {index} {} {report}", parsed.cases[*index].name);
    }
    println!("REPLAYED {} FAILED {}", parsed.cases.len(), failures.len());
}

fn failure(machines: &mut Machines, parsed: &Parsed, case: &Case, state: &State) -> Option<String> {
    let mut engines = Vec::new();
    let mut details = String::new();
    for engine in [Engine::Interpreter, Engine::Jit] {
        let kept = machines.differences(parsed, case, state, engine);
        if kept.is_empty() {
            continue;
        }
        let alone = Corpus::harness(parsed, case, state, engine)
            .map(|mut h| Corpus::run_and_compare(parsed, case, state, &mut h))
            .unwrap_or_default();
        engines.push(match alone.is_empty() {
            true => format!("{engine:?}-reused"),
            false => format!("{engine:?}"),
        });
        for line in if alone.is_empty() { &kept } else { &alone } {
            let _ = writeln!(details, "    {engine:?} {line}");
        }
    }
    if engines.is_empty() {
        return None;
    }
    Some(format!("{}\n{details}", engines.join(",")))
}
