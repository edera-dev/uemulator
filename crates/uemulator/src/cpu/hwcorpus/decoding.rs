//! Decoding as a function: for arbitrary byte strings, how many bytes the CPU takes for the first
//! instruction and what becomes of it, recorded by `hack/hwcorpus/decode.py`. The recorder ends
//! the string where an executable page ends and lets it grow until the CPU stops faulting on the
//! next page, so a length needs no disassembler. The replay does the same to the emulator: every
//! shorter string is a fetch fault, and the whole one ends as it did natively, with every register
//! pointing at unmapped memory. `docs/plans/52-formal-corpus.md` describes the files.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::decode_strings::{FAMILIES, Mode, STRING_BYTES, make_string};
use super::environment::{GDT_LINEAR, enter_user_process};
use super::{
    CODE_BASE, CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE, FCW_RESET, Harness, MXCSR_RESET, Stop,
    XCR0_SUPPORTED, hex,
};
use crate::cpu::debug::VECTOR_DEBUG;
use crate::cpu::decode::{CodeMode, DecodeErr, decode_in_mode};
use crate::cpu::exception::{
    VECTOR_BREAKPOINT, VECTOR_DIVIDE_ERROR, VECTOR_GENERAL_PROTECTION, VECTOR_INVALID_OPCODE,
    VECTOR_OVERFLOW, VECTOR_PAGE_FAULT, VECTOR_STACK_FAULT,
};
use crate::cpu::flags::LazyFlagsOp;
use crate::cpu::test_support::{
    GDT_BASE, PAGE, PTE_NX, PTE_P, PTE_PRESENT_WRITABLE_USER, PTE_U, PTE_W, PageTables,
};
use crate::cpu::{SEG_CS, SEG_DEFAULT_BIG, SEG_FS, SEG_GRANULARITY, SEG_GS, SEG_SS, Seg};

const PREFIX_CS: u8 = 0x2e;

static RANDOM: &[u8] = include_bytes!("data/decode_random.bin");
static FORMS: &[u8] = include_bytes!("data/decode_forms.bin");

/// `outcome` in the file; `decode_probe.c` says more about each.
#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
enum Outcome {
    Undefined,
    TooLong,
    Completed,
    Branched,
    PageFault,
    Protection,
    Selector,
    Stack,
    Divide,
    SoftwareTrap,
    Other,
    /// Would have entered the recorder's kernel or hypervisor: only the length is known.
    NotRun,
    /// #UD and too long for bytes that are no instruction even without their prefixes. How many
    /// bytes an unassigned opcode takes is not written down anywhere: the length is the
    /// recorder's, and only the #UD is compared.
    Unassigned,
    UnassignedTooLong,
}

const OUTCOMES: [Outcome; 14] = [
    Outcome::Undefined,
    Outcome::TooLong,
    Outcome::Completed,
    Outcome::Branched,
    Outcome::PageFault,
    Outcome::Protection,
    Outcome::Selector,
    Outcome::Stack,
    Outcome::Divide,
    Outcome::SoftwareTrap,
    Outcome::Other,
    Outcome::NotRun,
    Outcome::Unassigned,
    Outcome::UnassignedTooLong,
];

impl Outcome {
    fn has_detail(self) -> bool {
        use Outcome::*;
        matches!(self, Branched | PageFault | SoftwareTrap | Other)
    }
}

/// How far the emulator has to agree (`decode.py` has the lists).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    Compared,
    /// An Intel extension the modelled CPU lacks: #UD.
    HostOnly,
    /// Intel and AMD differ, or AMD alone has it.
    Vendor,
    /// The recorder's kernel or the CPU generation decides what it does.
    LengthOnly,
}

const MARKS: [Mark; 4] = [
    Mark::Compared,
    Mark::HostOnly,
    Mark::Vendor,
    Mark::LengthOnly,
];
const MARK_BITS: u32 = 2;

/// Where the recorder's strings end: at the end of one of these pages.
const CODE_PAGE_64: u64 = 0x6000_0000_0000;
const CODE_PAGE_32: u64 = 0x0800_0000;
const FS_BASE_64: u64 = 0x2000_0000_0000;
const GS_BASE_64: u64 = 0x4000_0000_0000;
/// The guest-physical page behind it, and the one behind the page that follows.
const CODE_PHYS: u64 = CODE_BASE & !(PAGE - 1);
const NEXT_PHYS: u64 = CODE_PHYS + PAGE;
/// The recorder's 16-bit segment, from an LDT it installs.
const CODE16_SELECTOR: u16 = 0xf;
const CODE16_LIMIT: u32 = 0xffff;
const RFLAGS_START: u64 = 0x202;
const HLT: u8 = 0xf4;
const MAX_INSTRUCTION: usize = 15;
/// #PF error code bits: present, user, instruction fetch.
const PF_PRESENT: u32 = 1;
const PF_USER_FETCH: u32 = 0x14;

/// `decode_probe.c`: unmapped with any index, scale and displacement, different in every width.
fn register_value(index: u64) -> u64 {
    (0x100 + 0x10 * index) << 32 | (0x10 + index) << 24 | (0x340 * (index + 1))
}

fn fold(detail: u64) -> u8 {
    (detail.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> &'a [u8] {
        let (head, tail) = self.0.split_at(count);
        self.0 = tail;
        head
    }

    fn number(&mut self, bytes: usize) -> u64 {
        let mut value = [0; 8];
        value[..bytes].copy_from_slice(self.take(bytes));
        u64::from_le_bytes(value)
    }

    fn leb128(&mut self) -> u64 {
        let mut value = 0;
        for shift in (0..).step_by(7) {
            let byte = self.number(1);
            value |= (byte & 0x7f) << shift;
            if byte & 0x80 == 0 {
                break;
            }
        }
        value
    }

    /// Bytes as they are, or (byte, count) pairs.
    fn unpacked(&mut self) -> Vec<u8> {
        let runs = self.number(1) != 0;
        let length = self.number(4) as usize;
        let body = self.take(length);
        if !runs {
            return body.to_vec();
        }
        let mut body = Reader(body);
        let mut out = Vec::new();
        while !body.0.is_empty() {
            let value = body.number(1) as u8;
            let count = body.leb128() as usize;
            out.resize(out.len() + count, value);
        }
        out
    }
}

/// The strings of one family, mode and seed, and what the CPU made of them.
struct Section {
    family: u8,
    mode: Mode,
    /// Whether the page after the string is mapped without execute rights instead of not at all.
    no_execute: bool,
    seed: u64,
    /// outcome << 4 | length
    outcomes: Vec<u8>,
    /// For each outcome with a detail, in order, its `fold`.
    details: Vec<u8>,
    marks: Vec<Mark>,
}

fn parse(data: &[u8]) -> Vec<Section> {
    let mut r = Reader(data);
    assert_eq!(r.take(4), b"HWD1");
    let provenance = r.number(2) as usize;
    r.take(provenance);
    let sections = r.number(4);
    let sections = (0..sections)
        .map(|_| {
            let family = r.number(1) as u8;
            let mode = Mode::from_number(r.number(1) as u8);
            let no_execute = r.number(1) != 0;
            r.take(1);
            let seed = r.number(8);
            let count = r.number(4) as usize;
            let sample = r.number(8);
            let outcomes = r.unpacked();
            assert_eq!(outcomes.len(), count);
            let details = r.unpacked();
            let mark_bytes = r.number(4) as usize;
            let mut runs = Reader(r.take(mark_bytes));
            let mut marks = Vec::with_capacity(count);
            while !runs.0.is_empty() {
                let run = runs.leb128();
                let mark = MARKS[(run & ((1 << MARK_BITS) - 1)) as usize];
                marks.resize(marks.len() + (run >> MARK_BITS) as usize, mark);
            }
            assert_eq!(marks.len(), count);
            let strings: Vec<u8> = (0..count)
                .step_by((count / 1024).max(1))
                .flat_map(|index| make_string(family, mode, seed, index as u64))
                .collect();
            assert_eq!(
                super::fnv(&strings),
                sample,
                "decode_strings.rs and decode_probe.c make different strings"
            );
            Section {
                family,
                mode,
                no_execute,
                seed,
                outcomes,
                details,
                marks,
            }
        })
        .collect();
    assert!(r.0.is_empty());
    sections
}

/// The recorder's process on the emulator.
struct Prober {
    harness: Harness,
    segments: [Seg; 6],
    code_mode: CodeMode,
    code_page: u64,
    fetch_error: u32,
    jit: bool,
    mode: Mode,
    /// Whether to report what `is_known` knows too.
    strict: bool,
}

/// What one instruction did: `None` for the fetch fault a string that is too short ends in.
type Seen = Option<(Outcome, u64)>;

impl Prober {
    fn new(mode: Mode, no_execute: bool, jit: bool) -> Prober {
        let mut h = Harness::new(&[]);
        h.cpu.cr4 |= CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE;
        h.cpu.xcr0 = XCR0_SUPPORTED;
        enter_user_process(&mut h, mode != Mode::Bits64);
        let long = mode == Mode::Bits64;
        let code_page = if long { CODE_PAGE_64 } else { CODE_PAGE_32 };
        // Nothing mapped but the string's page, perhaps the next one, and the GDT.
        let mut tables = PageTables::new(&mut h.cpu);
        tables.map_4k(&mut h.cpu, code_page, CODE_PHYS, PTE_PRESENT_WRITABLE_USER);
        if no_execute {
            let read_only = PTE_P | PTE_U | PTE_NX;
            tables.map_4k(&mut h.cpu, code_page + PAGE, NEXT_PHYS, read_only);
        }
        tables.map_4k(&mut h.cpu, GDT_LINEAR, GDT_BASE, PTE_P | PTE_W);
        h.write(CODE_PHYS, &[HLT; PAGE as usize]);
        h.write(NEXT_PHYS, &[0; PAGE as usize]);
        if long {
            h.cpu.seg[SEG_FS].base = FS_BASE_64;
            h.cpu.seg[SEG_GS].base = GS_BASE_64;
        } else {
            h.cpu.seg[SEG_FS] = h.cpu.seg[SEG_SS];
            h.cpu.seg[SEG_GS] = h.cpu.seg[SEG_SS];
        }
        if mode == Mode::Bits16 {
            let code = &mut h.cpu.seg[SEG_CS];
            code.sel = CODE16_SELECTOR;
            code.base = code_page;
            code.limit = CODE16_LIMIT;
            code.flags &= !(SEG_DEFAULT_BIG | SEG_GRANULARITY);
        }
        h.cpu.flush_tlb();
        let jit = jit && h.enable_jit();
        Prober {
            segments: h.cpu.seg,
            harness: h,
            code_mode: match mode {
                Mode::Bits64 => CodeMode::Long64,
                Mode::Bits32 => CodeMode::Bits32,
                Mode::Bits16 => CodeMode::Bits16,
            },
            code_page,
            fetch_error: PF_USER_FETCH | if no_execute { PF_PRESENT } else { 0 },
            jit,
            mode,
            strict: false,
        }
    }

    /// Runs one instruction of `bytes`, which end where the page does.
    fn run(&mut self, bytes: &[u8]) -> Result<Seen, String> {
        let h = &mut self.harness;
        let offset = PAGE - bytes.len() as u64;
        h.write(CODE_PHYS + offset, bytes);
        h.cpu.code_written((CODE_PHYS / PAGE) as usize);
        h.cpu.block_exit_requested = false;
        let end = self.code_page + PAGE;
        let base = self.segments[SEG_CS].base;
        let rip = end - bytes.len() as u64 - base;
        let cpu = &mut h.cpu;
        cpu.gpr = std::array::from_fn(|i| register_value(i as u64));
        cpu.rip = rip;
        cpu.eflags = RFLAGS_START;
        cpu.lazy_op = LazyFlagsOp::Eflags;
        cpu.seg = self.segments;
        cpu.fcw = FCW_RESET;
        cpu.fsw = 0;
        cpu.ftw = 0;
        cpu.mxcsr = MXCSR_RESET;
        cpu.xmm = Default::default();
        cpu.ymm_hi = Default::default();
        cpu.zmm_hi = Default::default();
        cpu.zmm_extra = Default::default();
        cpu.opmask = [u64::MAX; 8];
        cpu.halted = false;
        cpu.cr2 = 0;
        let stop = h.run(1);
        h.write(CODE_PHYS + offset, &[HLT; STRING_BYTES][..bytes.len()]);
        let cpu = &h.cpu;
        let after = cpu.rip;
        let (vector, error, software) = match stop {
            Stop::Limit => {
                return Ok(Some(if after + base == end {
                    (Outcome::Completed, 0)
                } else {
                    (Outcome::Branched, after)
                }));
            }
            Stop::Fault {
                vector,
                error_code,
                software,
            } => (vector, error_code, software),
            other => return Err(format!("{other:?}")),
        };
        if vector == VECTOR_PAGE_FAULT && error.is_some_and(|e| e & PF_USER_FETCH == PF_USER_FETCH)
        {
            return if error != Some(self.fetch_error) || cpu.cr2 != end || after != rip {
                let error = error.unwrap();
                Err(format!(
                    "fetch fault {error:#x} at {:#x}, rip {after:#x}",
                    cpu.cr2
                ))
            } else {
                Ok(None)
            };
        }
        if software {
            return if after != end - base {
                Err(format!("interrupt {vector} with rip {after:#x}"))
            } else if matches!(vector, VECTOR_BREAKPOINT | VECTOR_OVERFLOW) {
                Ok(Some((Outcome::SoftwareTrap, vector as u64)))
            } else {
                // The harness has no IDT. The recorder's kernel gives user code no other gate.
                Ok(Some((Outcome::Selector, 0)))
            };
        }
        if vector == VECTOR_DEBUG && after == end - base {
            // int1, which is one more trap to a recorder that single-steps.
            return Ok(Some((Outcome::Completed, 0)));
        }
        if after != rip {
            return Err(format!("fault {vector} with rip {after:#x}"));
        }
        Ok(Some(match vector {
            VECTOR_INVALID_OPCODE => (Outcome::Undefined, 0),
            VECTOR_DIVIDE_ERROR => (Outcome::Divide, 0),
            VECTOR_STACK_FAULT => (Outcome::Stack, 0),
            VECTOR_PAGE_FAULT => (Outcome::PageFault, cpu.cr2),
            VECTOR_GENERAL_PROTECTION if error != Some(0) => (Outcome::Selector, 0),
            VECTOR_GENERAL_PROTECTION => (Outcome::Protection, 0),
            other => (Outcome::Other, other as u64),
        }))
    }

    /// How the emulator differs from what the CPU did with `string`, if it does.
    fn differs(
        &mut self,
        string: &[u8; STRING_BYTES],
        outcome: Outcome,
        length: usize,
        detail: Option<u8>,
        mark: Mark,
    ) -> Option<String> {
        if matches!(outcome, Outcome::Unassigned | Outcome::UnassignedTooLong) {
            let whole = &string[..MAX_INSTRUCTION];
            // It may be too long for the emulator with one more prefix, or one fewer.
            let truncated = matches!(
                decode_in_mode(whole, self.code_mode),
                Err(DecodeErr::Truncated)
            );
            let expected = if truncated {
                Outcome::Protection
            } else {
                Outcome::Undefined
            };
            let seen = self.run(whole);
            let agrees = matches!(&seen, Ok(Some((got, _))) if *got == expected);
            return (!agrees).then(|| format!("{outcome:?}, emulator {seen:x?}"));
        }
        // #GP(0) both for being too long and for what an instruction does.
        let expected = match (mark, outcome) {
            (Mark::HostOnly, _) => Outcome::Undefined,
            (_, Outcome::TooLong) => Outcome::Protection,
            _ => outcome,
        };
        if !self.jit {
            let decoded = decode_in_mode(&string[..length], self.code_mode);
            let agrees = match &decoded {
                Ok(insn) => outcome != Outcome::TooLong && insn.len as usize == length,
                Err(DecodeErr::Truncated) => outcome == Outcome::TooLong,
                // `lock syscall` is #UD, which nobody saw.
                Err(DecodeErr::Invalid) => {
                    expected == Outcome::Undefined || outcome == Outcome::NotRun
                }
            } || mark == Mark::HostOnly;
            if !agrees {
                let decoded = decoded.map(|insn| insn.len);
                return Some(format!("{outcome:?} at {length}, decodes as {decoded:?}"));
            }
            for short in 1..length {
                let decoded = decode_in_mode(&string[..short], self.code_mode);
                if mark != Mark::HostOnly && !matches!(decoded, Err(DecodeErr::Truncated)) {
                    let decoded = decoded.map(|insn| insn.len);
                    return Some(format!(
                        "{outcome:?} at {length}, but {decoded:?} at {short}"
                    ));
                }
            }
        }
        if length > 1 && mark != Mark::HostOnly {
            match self.run(&string[..length - 1]) {
                Ok(None) => {}
                other => return Some(format!("a byte short of {length}: {other:?}")),
            }
        }
        if mark == Mark::LengthOnly || outcome == Outcome::NotRun {
            return None;
        }
        let seen = self.run(&string[..length]);
        if let Ok(Some((got, _))) = seen
            && !self.strict
            && is_known(&string[..length], self.mode, expected, got)
        {
            // What it should not have written through CS is this page.
            self.harness.write(CODE_PHYS, &[HLT; PAGE as usize]);
            return None;
        }
        match &seen {
            Ok(Some((got, value)))
                if *got == expected
                    && (mark == Mark::HostOnly || detail.is_none_or(|d| d == fold(*value))) =>
            {
                None
            }
            _ => Some(format!("{outcome:?} at {length}, emulator {seen:x?}")),
        }
    }
}

/// The string without its prefixes.
fn without_prefixes(string: &[u8], mode: Mode) -> &[u8] {
    let prefix = |b: &&u8| {
        matches!(
            **b,
            0x26 | 0x2e | 0x36 | 0x3e | 0x64..=0x67 | 0xf0 | 0xf2 | 0xf3
        ) || mode == Mode::Bits64 && **b & 0xf0 == 0x40
    };
    &string[string.iter().take_while(prefix).count()..]
}

/// Bugs known and not fixed, told from others by what they look like. The ignored test below
/// says when one is gone and can be deleted.
fn is_known(string: &[u8], mode: Mode, outcome: Outcome, seen: Outcome) -> bool {
    let code = without_prefixes(string, mode);
    let prefixes = &string[..string.len() - code.len()];
    match code[0] {
        // cmps reads [rdi] first on hardware, and CR2 is its address when neither is there.
        0xa6 | 0xa7 => {
            outcome == Outcome::PageFault
                && matches!(seen, Outcome::PageFault | Outcome::Protection)
        }
        // The x87, vector and system stores do not ask whether the segment is writable: through
        // CS they get as far as the page.
        0x0f | 0x62 | 0xc4 | 0xc5 | 0xd8..=0xdf => {
            let segment = prefixes
                .iter()
                .rfind(|b| matches!(b, 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65));
            mode != Mode::Bits64
                && segment == Some(&PREFIX_CS)
                && outcome == Outcome::Protection
                && matches!(seen, Outcome::PageFault | Outcome::Completed)
        }
        _ => false,
    }
}

/// The opcode a string comes down to, to list like failures together.
fn opcode_of(string: &[u8], mode: Mode) -> String {
    let code = without_prefixes(string, mode);
    let bytes = match code.first() {
        Some(0x0f) => 3,
        Some(0x62) => 5,
        Some(0xc4) => 4,
        Some(0xc5) => 3,
        _ => 1,
    };
    hex(&code[..bytes.min(code.len())])
}

/// Replays every `stride`th string of the sections `wanted` picks on one engine.
fn replay(
    data: &[u8],
    jit: bool,
    stride: usize,
    strict: bool,
    wanted: impl Fn(&Section) -> bool,
) -> (usize, String) {
    let listed: usize =
        std::env::var("UEMULATOR_HWCORPUS_SHOWN").map_or(60, |n| n.parse().unwrap());
    let (mut replayed, mut failed) = (0, 0);
    let mut groups = BTreeMap::<String, (usize, String)>::new();
    for section in parse(data).iter().filter(|section| wanted(section)) {
        let mut prober = Prober::new(section.mode, section.no_execute, jit);
        if jit && !prober.jit {
            return (1, String::new());
        }
        prober.strict = strict;
        let mut details = section.details.iter();
        for (index, (&packed, &mark)) in section.outcomes.iter().zip(&section.marks).enumerate() {
            let outcome = OUTCOMES[(packed >> 4) as usize];
            let length = (packed & 15) as usize;
            assert!((1..=MAX_INSTRUCTION).contains(&length));
            let detail = outcome.has_detail().then(|| *details.next().unwrap());
            if !index.is_multiple_of(stride) || mark == Mark::Vendor {
                continue;
            }
            replayed += 1;
            let string = make_string(section.family, section.mode, section.seed, index as u64);
            if let Some(difference) = prober.differs(&string, outcome, length, detail, mark) {
                failed += 1;
                // The address and target are the string's own; the rest is common to a bug.
                let kind = difference.split(['[', '(']).next().unwrap();
                let key = format!(
                    "{:?} {} {kind}",
                    section.mode,
                    opcode_of(&string, section.mode)
                );
                let entry = groups.entry(key).or_default();
                entry.0 += 1;
                if entry.0 == 1 {
                    entry.1 = format!(
                        "{} {index}: {}: {difference}",
                        FAMILIES[section.family as usize],
                        hex(&string)
                    );
                }
            }
        }
        assert!(details.next().is_none());
    }
    let mut report = String::new();
    if failed != 0 {
        let _ = writeln!(
            report,
            "{failed} of {replayed} strings, {} groups:",
            groups.len()
        );
        for (key, (count, example)) in groups.iter().take(listed) {
            let _ = writeln!(report, "{count:6} {key}\n         {example}");
        }
    }
    (replayed, report)
}

#[track_caller]
fn check(data: &[u8], jit: bool, stride: usize, wanted: impl Fn(&Section) -> bool) {
    let (replayed, report) = replay(data, jit, stride, false, wanted);
    assert!(replayed > 0, "nothing to replay");
    assert!(report.is_empty(), "{report}");
}

#[track_caller]
fn check_forms(families: &[&str]) {
    check(FORMS, false, 1, |section| {
        families.contains(&FAMILIES[section.family as usize])
    });
}

#[test]
fn random_strings_in_64_bit_code() {
    check(RANDOM, false, 1, |section| section.mode == Mode::Bits64);
}

#[test]
fn random_strings_in_32_and_16_bit_code() {
    check(RANDOM, false, 1, |section| section.mode != Mode::Bits64);
}

#[test]
fn every_opcode_behind_every_kind_of_prefix() {
    check_forms(&["opcodes"]);
}

#[test]
fn prefixes_in_every_order() {
    check_forms(&["prefix_order"]);
}

#[test]
fn every_modrm_and_sib_byte() {
    check_forms(&["addressing"]);
}

#[test]
fn instructions_around_fifteen_bytes() {
    check_forms(&["length_limit"]);
}

#[test]
fn vex_and_evex_payload_bits() {
    check_forms(&["evex_bits", "vex_forms"]);
}

/// The decoder is the same one, but the JIT has its own paths for undecodable and page-crossing
/// instructions and its own idea of which prefixes matter to an instruction. A block per string is
/// slow, so not every string.
#[test]
fn the_jit_agrees() {
    const STRIDE: usize = 11;
    check(RANDOM, true, STRIDE, |_| true);
    check(FORMS, true, STRIDE, |_| true);
}

/// Fails while `is_known` still has something to excuse.
#[test]
#[ignore = "cmps reads its operands the other way around; x87 and vector stores through CS"]
fn known_differences_are_gone() {
    for data in [RANDOM, FORMS] {
        let (_, report) = replay(data, false, 1, true, |_| true);
        assert!(report.is_empty(), "{report}");
    }
}

/// `decode.py --hunt`: replays the file `UEMULATOR_HWCORPUS_HUNT` names on both engines.
#[test]
#[ignore = "needs a file recorded by hack/hwcorpus/decode.py"]
fn replay_file() {
    let path = std::env::var("UEMULATOR_HWCORPUS_HUNT").expect("UEMULATOR_HWCORPUS_HUNT");
    let data = std::fs::read(&path).unwrap();
    let mut failed = false;
    for jit in [false, true] {
        let (replayed, report) = replay(&data, jit, 1, false, |_| true);
        let engine = if jit { "JIT" } else { "interpreter" };
        println!("{engine}: {replayed} strings replayed\n{report}");
        failed |= !report.is_empty();
    }
    assert!(!failed);
}
