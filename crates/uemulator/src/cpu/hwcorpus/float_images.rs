//! x87 instructions on whole register stacks, most with an exception unmasked: which registers and
//! memory are written, what is pushed or popped and what is pending. `hack/hwcorpus/float_images.py`
//! records the file and describes it; the format (HWI1) is in
//! `docs/spec/hardware-corpus-format.md`.

use super::hunt::FILE_VARIABLE;
use super::{CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE, Engine, FSW_TOP_SHIFT, Reader, hex};
use crate::testkit::{CODE_BASE, Harness, RDI, RDX, RSI, SCRATCH, Stop};

static DATA: &[u8] = include_bytes!("data/float_images.bin");
/// Results scaled for an unmasked overflow or underflow, in every precision and rounding mode.
static WRAPPED: &[u8] = include_bytes!("data/float_wrapped.bin");

const REGISTERS: usize = 8;
const EXTENDED_BYTES: usize = 10;
/// The index that says a value follows.
const VALUE_FOLLOWS: u8 = 0xff;
const OPERANDS: u64 = SCRATCH + 0x2_0000;
const RESULTS: u64 = SCRATCH + 0x6_0000;
/// An fnsave image, in and out, and after it the memory operand and the flags.
const SLOT: usize = 128;
const OPERAND_SLOT: usize = 16;
const STATUS_AT: usize = 4;
const TAGS_AT: usize = 8;
const REGISTERS_AT: usize = 28;
const MEMORY_AT: usize = 112;
const FLAGS_AT: usize = 124;
const CHUNK: usize = 1024;
const RUN_LIMIT: u64 = 1_000_000;

/// FSW's IE, and with DE and ZE.
const INVALID: u16 = 1;
const STOPPING: u16 = 7;

type Extended = [u8; EXTENDED_BYTES];

#[derive(PartialEq)]
struct Image {
    fcw: u16,
    fsw: u16,
    tags: u16,
    /// By physical number, not from the top of the stack.
    registers: [Extended; REGISTERS],
    memory: Extended,
    /// OF, then what lahf stores.
    flags: [u8; 2],
}

impl Image {
    fn parse(slot: &[u8]) -> Self {
        let word = |at: usize| u16::from_le_bytes([slot[at], slot[at + 1]]);
        let extended = |at: usize| slot[at..at + EXTENDED_BYTES].try_into().unwrap();
        let fsw = word(STATUS_AT);
        Image {
            fcw: word(0),
            fsw,
            tags: word(TAGS_AT),
            registers: std::array::from_fn(|physical| {
                let position = physical.wrapping_sub(top(fsw)) % REGISTERS;
                extended(REGISTERS_AT + EXTENDED_BYTES * position)
            }),
            memory: extended(MEMORY_AT),
            flags: slot[FLAGS_AT..FLAGS_AT + 2].try_into().unwrap(),
        }
    }

    /// The index into `Group::compared`.
    fn outcome(&self) -> usize {
        if self.fsw & !self.fcw & STOPPING != 0 {
            2
        } else {
            (self.fsw & INVALID != 0 || is_nan(&self.registers[top(self.fsw)])) as usize
        }
    }

    /// What frstor reads.
    fn stored(&self) -> Vec<u8> {
        let mut out = vec![0; SLOT];
        out[..2].copy_from_slice(&self.fcw.to_le_bytes());
        out[STATUS_AT..STATUS_AT + 2].copy_from_slice(&self.fsw.to_le_bytes());
        out[TAGS_AT..TAGS_AT + 2].copy_from_slice(&self.tags.to_le_bytes());
        for position in 0..REGISTERS {
            out[REGISTERS_AT + EXTENDED_BYTES * position..][..EXTENDED_BYTES]
                .copy_from_slice(&self.registers[(top(self.fsw) + position) % REGISTERS]);
        }
        out
    }

    fn describe(&self) -> String {
        let registers: Vec<String> = self
            .registers
            .iter()
            .map(|register| hex(&register.iter().rev().copied().collect::<Vec<_>>()))
            .collect();
        format!(
            "fcw {:#x} fsw {:#06x} tags {:#06x} r0-r7 {} memory {} flags {}",
            self.fcw,
            self.fsw,
            self.tags,
            registers.join(" "),
            hex(&self.memory),
            hex(&self.flags)
        )
    }
}

fn is_nan(register: &Extended) -> bool {
    const QUIET_BYTE: u8 = 0xc0;
    register[9] | 0x80 == 0xff && register[8] == 0xff && register[7] >= QUIET_BYTE
}

fn top(fsw: u16) -> usize {
    (fsw >> FSW_TOP_SHIFT) as usize % REGISTERS
}

struct Group {
    name: &'static str,
    /// The FSW bits and those of lahf's byte that both vendors define: usually, after an invalid
    /// operation or with a quiet NaN in ST(0), and after an unmasked exception that stopped the instruction.
    compared: [(u16, u8); 3],
    code: &'static [u8],
    cases: Vec<(Image, Image)>,
}

fn extended(r: &mut Reader) -> Extended {
    r.take(EXTENDED_BYTES).try_into().unwrap()
}

fn parse(bytes: &'static [u8]) -> Vec<Group> {
    let mut r = Reader { bytes, at: 0 };
    assert_eq!(r.take(4), b"HWI1");
    let mut list = || -> Vec<Extended> { (0..r.u16()).map(|_| extended(&mut r)).collect() };
    let (values, operands) = (list(), list());
    let groups = (0..r.u16())
        .map(|_| {
            let len = r.u8() as usize;
            let name = r.str(len);
            let compared = std::array::from_fn(|_| (r.u16(), r.u8()));
            let (len, count) = (r.u16() as usize, r.u16());
            let code = r.take(len);
            let cases = (0..count)
                .map(|_| parse_case(&mut r, &values, &operands))
                .collect();
            Group {
                name,
                compared,
                code,
                cases,
            }
        })
        .collect();
    assert_eq!(r.at, bytes.len());
    groups
}

fn parse_case(r: &mut Reader, values: &[Extended], operands: &[Extended]) -> (Image, Image) {
    const TAG_EMPTY: u16 = 3;
    let (fcw, fsw, used) = (r.u16(), r.u16(), r.u8());
    let tags = (0..REGISTERS)
        .filter(|n| used >> n & 1 == 0)
        .fold(0, |tags, n| tags | TAG_EMPTY << (2 * n));
    let before = Image {
        fcw,
        fsw,
        tags,
        registers: std::array::from_fn(|_| values[r.u8() as usize]),
        memory: operands[r.u8() as usize],
        flags: [0; 2],
    };
    let (fsw, tags, changed) = (r.u16(), r.u16(), r.u8());
    let mut registers = before.registers;
    for (n, register) in registers.iter_mut().enumerate() {
        if changed >> n & 1 != 0 {
            *register = match r.u8() {
                VALUE_FOLLOWS => extended(r),
                index => values[index as usize],
            };
        }
    }
    let flags = r.take(2).try_into().unwrap();
    let memory = if r.u8() != 0 {
        extended(r)
    } else {
        before.memory
    };
    let after = Image {
        fcw,
        fsw,
        tags,
        registers,
        memory,
        flags,
    };
    (before, after)
}

/// Runs every case of a group on both engines; returns how many were checked and what differed.
fn replay(group: &Group) -> (usize, Vec<String>) {
    let mut failures = Vec::new();
    let mut checked = 0;
    for engine in [Engine::Interpreter, Engine::Jit] {
        let mut h = Harness::new(group.code);
        if engine == Engine::Jit && !h.enable_jit() {
            continue;
        }
        h.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
        for cases in group.cases.chunks(CHUNK) {
            for (n, (before, _)) in cases.iter().enumerate() {
                h.write(SCRATCH + (n * SLOT) as u64, &before.stored());
                h.write(OPERANDS + (n * OPERAND_SLOT) as u64, &before.memory);
            }
            h.cpu.gpr[RSI] = SCRATCH;
            h.cpu.gpr[RDX] = OPERANDS;
            h.cpu.gpr[RDI] = RESULTS;
            const R9: usize = 9;
            h.cpu.gpr[R9] = cases.len() as u64;
            h.cpu.rip = CODE_BASE;
            h.cpu.halted = false;
            let stop = h.run(RUN_LIMIT);
            assert_eq!(stop, Stop::Halted, "{}", group.name);
            for (n, (before, after)) in cases.iter().enumerate() {
                let mut have = Image::parse(&h.read(RESULTS + (n * SLOT) as u64, SLOT));
                let (status, flags) = group.compared[after.outcome()];
                have.fsw = after.fsw & !status | have.fsw & status;
                have.flags[1] = after.flags[1] & !flags | have.flags[1] & flags;
                checked += 1;
                if have != *after {
                    failures.push(format!(
                        "{} {engine:?}\n  before   {}\n  hardware {}\n  emulator {}",
                        group.name,
                        before.describe(),
                        after.describe(),
                        have.describe()
                    ));
                }
            }
        }
    }
    (checked, failures)
}

#[test]
fn register_stacks_and_unmasked_exceptions() {
    check(DATA);
}

#[test]
fn unmasked_overflow_and_underflow_scale_a_register_and_leave_memory() {
    check(WRAPPED);
}

fn check(data: &'static [u8]) {
    let mut shown = Vec::new();
    let mut failed = 0;
    for group in parse(data) {
        let (_, failures) = replay(&group);
        failed += failures.len();
        shown.extend(failures.into_iter().take(1));
    }
    assert!(failed == 0, "{failed} differ:\n{}", shown.join("\n"));
}

/// Replays a file `float_images.py hunt` wrote.
#[test]
#[ignore = "hunting: hack/hwcorpus/float_images.py runs it on freshly recorded cases"]
fn replay_file() {
    let path = std::env::var(FILE_VARIABLE).expect("a file float_images.py hunt wrote");
    let bytes: &'static [u8] = std::fs::read(path).unwrap().leak();
    let (mut total, mut wrong) = (0, 0);
    for group in parse(bytes) {
        let (checked, failures) = replay(&group);
        total += checked;
        wrong += failures.len();
        if !failures.is_empty() {
            println!("FAIL {}: {} of {checked}", group.name, failures.len());
            for failure in failures.iter().take(2) {
                println!("{failure}");
            }
        }
    }
    println!("{total} cases checked, {wrong} wrong");
}
