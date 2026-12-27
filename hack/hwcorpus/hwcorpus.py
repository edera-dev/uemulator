"""Shared plumbing for gen.py: case records, flag bookkeeping, assembling, running cases on the
host CPU through runner.c, and writing the corpus files the Rust tests read."""

import itertools
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
BUILD = os.path.join(REPO, "target", "hwcorpus")
OUT = os.path.join(REPO, "crates", "uemulator", "src", "cpu", "hwcorpus")

CODE_BASE = 0x1000200
SCRATCH = 0x400000
STACK_TOP = 0x800000

CF, PF, AF, ZF, SF, OF = 0x1, 0x4, 0x10, 0x40, 0x80, 0x800
DF = 0x400
ARITH = CF | PF | AF | ZF | SF | OF
SZP = SF | ZF | PF

OVERRIDE_RFLAGS = 16
OVERRIDE_MXCSR = 17
OVERRIDE_FCW = 18
OVERRIDE_MODE = 19
# Labels only the replay reads: a general register whose value is undefined, and which of its bits.
OVERRIDE_UNDEFINED_REGISTER = 40
OVERRIDE_UNDEFINED_BITS = 41
# And the registers, a bit each, that another processor may leave differently.
OVERRIDE_PROCESSOR_REGISTERS = 42
OVERRIDE_CODE_ALIAS = 60
MODE_USER64 = 1
MODE_COMPAT32 = 2

# In place of a code length: the code of the case before (runner.c).
SAME_CODE = 0xFFFFFFFF

GPR = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
       "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"]
GPR_INDEX = {name: i for i, name in enumerate(GPR)}


class Reject(Exception):
    """A generated sequence would read a flag the hardware leaves undefined."""


class Case:
    def __init__(self, name, asm, seed, overrides=None, flags_mask=ARITH | DF, blob=None,
                 entry=0):
        self.name = name
        self.asm = asm
        self.seed = seed
        self.overrides = dict(overrides or {})
        self.flags_mask = flags_mask
        # Compiled programs share one blob; snippets are assembled from `asm`.
        self.blob = blob
        self.entry = entry
        self.code = None
        self.expected = None
        # What the data file says the case is, if not `asm`.
        self.source = None


class Flags:
    """Tracks which arithmetic flags are architecturally undefined after a sequence, so the
    comparison masks them (Intel and AMD disagree there, and the emulator models AMD)."""

    def __init__(self):
        self.undefined = 0

    def op(self, writes=0, undefined=0, reads=0):
        if reads & self.undefined:
            raise Reject()
        self.undefined = (self.undefined & ~writes) | undefined

    def mask(self):
        return (ARITH & ~self.undefined) | DF


class Rng:
    """splitmix64, as in runner.c; only used for choosing what to generate."""

    def __init__(self, seed):
        self.state = seed & (2**64 - 1)

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & (2**64 - 1)
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & (2**64 - 1)
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & (2**64 - 1)
        return z ^ (z >> 31)

    def below(self, n):
        return self.next() % n

    def choice(self, items):
        return items[self.below(len(items))]

    def chance(self, numerator, denominator):
        return self.below(denominator) < numerator


def _elf_sections(data):
    """Section name -> bytes for an ELF64 relocatable object."""
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    headers = []
    for i in range(shnum):
        name, kind, _flags, _addr, offset, size = struct.unpack_from(
            "<IIQQQQ", data, shoff + i * shentsize)
        headers.append((name, kind, offset, size))
    strtab = headers[shstrndx]
    names = data[strtab[2]:strtab[2] + strtab[3]]
    result = {}
    for name, kind, offset, size in headers:
        label = names[name:names.index(b"\0", name)].decode()
        result[label] = (kind, data[offset:offset + size])
    return result


def assemble(cases, extra_flags=()):
    """Assembles each case's snippet (plus a final hlt) into case.code. Cases the assembler
    rejects are dropped and reported, so one bad form does not sink a category."""
    os.makedirs(BUILD, exist_ok=True)
    pending = [c for c in cases if c.blob is None]
    while True:
        lines = [".intel_syntax noprefix"]
        owner = {}
        for index, case in enumerate(pending):
            lines.append(f'.section .text.case{index},"ax",@progbits')
            lines.append(".code64")  # a 32-bit case may come before this one
            start = len(lines)
            body = case.asm.replace("{L}", f".Lc{index}_")
            for line in body.split("\n"):
                lines.append(line)
            lines.append("hlt")
            for n in range(start, len(lines) + 1):
                owner[n] = index
        with tempfile.TemporaryDirectory() as temporary:
            source = os.path.join(temporary, "cases.s")
            obj = os.path.join(temporary, "cases.o")
            with open(source, "w") as f:
                f.write("\n".join(lines) + "\n")
            result = subprocess.run(
                ["clang", "-target", "x86_64-unknown-none-elf", "-c", source, "-o", obj,
                 *extra_flags], capture_output=True, text=True)
            if result.returncode != 0:
                bad = set()
                for match in re.finditer(r"cases\.s:(\d+):\d+: error", result.stderr):
                    bad.add(owner.get(int(match.group(1)), -1))
                if not bad or -1 in bad:
                    sys.exit(result.stderr[:4000])
                for index in sorted(bad):
                    print(f"  dropped {pending[index].name}: {pending[index].asm!r}",
                          file=sys.stderr)
                dropped = {id(pending[i]) for i in bad}
                cases[:] = [c for c in cases if id(c) not in dropped]
                pending = [c for c in pending if id(c) not in dropped]
                continue
            with open(obj, "rb") as f:
                sections = _elf_sections(f.read())
            for index, case in enumerate(pending):
                kind, code = sections[f".text.case{index}"]
                if f".rela.text.case{index}" in sections:
                    sys.exit(f"{case.name} needs relocations: {case.asm!r}")
                case.code = code
            return


def runner_path():
    os.makedirs(BUILD, exist_ok=True)
    binary = os.path.join(BUILD, "runner")
    sources = [os.path.join(HERE, "runner.c"), os.path.join(HERE, "enter.S"),
               os.path.join(HERE, "segments.h")]
    if not os.path.exists(binary) or any(
            os.path.getmtime(s) > os.path.getmtime(binary) for s in sources):
        subprocess.run(["gcc", "-O2", "-mfsgsbase", "-fno-stack-protector", "-Wall", "-Wextra", "-fPIE", "-pie", "-mavx512f",
                        "-o", binary, *sources[:2]], check=True)
    return binary


def run_on_host(cases, blobs, *arguments):
    """Runs every case on the host CPU and stores the hardware's final state in case.expected.
    `arguments` go to the runner."""
    jobs = bytearray()
    before = None
    for case in cases:
        if case.blob is not None and case.blob == before:
            jobs += struct.pack("<I", SAME_CODE)
        else:
            code = blobs[case.blob] if case.blob is not None else case.code
            jobs += struct.pack("<I", len(code)) + code
        before = case.blob
        jobs += struct.pack("<IQB", case.entry, case.seed, len(case.overrides))
        for reg, value in sorted(case.overrides.items()):
            jobs += struct.pack("<BQ", reg, value & (2**64 - 1))
    result = subprocess.run([runner_path(), *arguments], input=bytes(jobs), capture_output=True)
    if result.returncode != 0:
        sys.exit(f"runner failed ({result.returncode}): {result.stderr.decode()}")
    data = result.stdout
    at = 0
    for case in cases:
        (length,) = struct.unpack_from("<I", data, at)
        case.expected = data[at + 4:at + 4 + length]
        at += 4 + length
    if at != len(data):
        sys.exit("runner output length mismatch")


def stop_of(case):
    return case.expected[0], case.expected[1]


def corpus_bytes(cases, blobs):
    """The file `Corpus` in hwcorpus/mod.rs parses."""
    # Snippet cases get their own blob after the shared ones.
    snippet_blobs = []
    records = bytearray()
    for case in cases:
        if case.blob is None:
            blob_index = len(blobs) + len(snippet_blobs)
            snippet_blobs.append(case.code)
        else:
            blob_index = case.blob
        name = case.name.encode()
        source = (case.source or case.asm).encode()
        records += struct.pack("<H", len(name)) + name
        records += struct.pack("<I", len(source)) + source
        records += struct.pack("<IIQB", blob_index, case.entry, case.seed, len(case.overrides))
        for reg, value in sorted(case.overrides.items()):
            records += struct.pack("<BQ", reg, value & (2**64 - 1))
        records += struct.pack("<I", case.flags_mask)
        records += struct.pack("<I", len(case.expected)) + case.expected
    out = bytearray(b"HWC1")
    all_blobs = list(blobs) + snippet_blobs
    out += struct.pack("<I", len(all_blobs))
    for blob in all_blobs:
        out += struct.pack("<I", len(blob)) + blob
    return out + struct.pack("<I", len(cases)) + records


def write_corpus(category, cases, blobs, doc, grouped=False):
    """Writes data/<category>.bin and the module of tests over it."""
    import provenance  # which imports this module

    provenance.claim([f"{category}.bin"])
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    with open(os.path.join(OUT, "data", f"{category}.bin"), "wb") as f:
        f.write(corpus_bytes(cases, blobs))
    write_tests(category, [case.name for case in cases], doc, grouped)


# Why a case is expected to fail, by the key known_failures.txt uses.
KNOWN_REASONS = {
    "branch-target": "a branch to a non-canonical address faults at the target, not at the branch",
}
KNOWN_FAILURES = os.path.join(HERE, "known_failures.txt")


def known_failures():
    """{"category::test": reason} from known_failures.txt."""
    known = {}
    with open(KNOWN_FAILURES) as f:
        for line in f:
            line = line.split("#", 1)[0].split()
            if line:
                test, key = line
                known[test] = KNOWN_REASONS[key]
    return known


def case_names(category):
    """The test names in an existing data/<category>.bin, in order."""
    with open(os.path.join(OUT, "data", f"{category}.bin"), "rb") as f:
        data = f.read()
    assert data[:4] == b"HWC1"
    at = 4
    (blob_count,) = struct.unpack_from("<I", data, at)
    at += 4
    for _ in range(blob_count):
        (length,) = struct.unpack_from("<I", data, at)
        at += 4 + length
    (case_count,) = struct.unpack_from("<I", data, at)
    at += 4
    names = []
    for _ in range(case_count):
        (length,) = struct.unpack_from("<H", data, at)
        names.append(data[at + 2:at + 2 + length].decode())
        at += 2 + length
        (length,) = struct.unpack_from("<I", data, at)
        at += 4 + length + struct.calcsize("<IIQ")
        (overrides,) = struct.unpack_from("<B", data, at)
        at += 1 + overrides * struct.calcsize("<BQ") + 4
        (length,) = struct.unpack_from("<I", data, at)
        at += 4 + length
    return names


def merged(tests, least):
    """`tests` with neighbours joined until each has at least `least` cases."""
    groups = [[]]
    for test in tests:
        if sum(count for _, _, count in groups[-1]) >= least:
            groups.append([])
        groups[-1].append(test)
    return [(group[0][0] if len(group) == 1 else f"{group[0][0]}_to_{group[-1][0]}", group[0][1],
             sum(count for _, _, count in group)) for group in groups]


def write_tests(category, names, doc, grouped=False):
    """Writes <category>.rs: one test per case, or with `grouped` per run of cases whose names
    differ only in their number, ignored when known_failures.txt lists it. `grouped` above 1 puts
    neighbouring runs together until a test has that many cases: a test is a process under nextest."""
    known = known_failures()
    lines = [
        f"//! {doc}",
        "//!",
        "//! Generated by `hack/hwcorpus/gen.py` from runs on real hardware; do not edit. Each test",
        *(["//! replays the cases of one instruction form on the interpreter and on the JIT and compares",
           "//! both with the state the host CPU left behind."] if grouped else
          ["//! replays one case on the interpreter and on the JIT and compares both with the state",
           "//! the host CPU left behind."]),
        "",
        "use super::Corpus;",
        "",
        f'pub(super) static CORPUS: Corpus = Corpus::new("{category}", include_bytes!("data/{category}.bin"));',
        "",
    ]
    tests = [(name, index, 1) for index, name in enumerate(names)]
    if grouped:
        tests, first = [], 0
        for base, run in itertools.groupby(names, lambda name: name.rsplit("_", 1)[0]):
            count = len(list(run))
            tests.append((base, first, count))
            first += count
        if grouped > 1:
            tests = merged(tests, grouped)
    for name, index, count in tests:
        lines.append("#[test]")
        reason = known.get(f"{category}::{name}")
        if reason:
            lines.append(f'#[ignore = "known: {reason}"]')
        lines.append(f"fn {name}() {{")
        lines.append(f"    CORPUS.check_range({index}, {count});" if grouped else
                     f"    CORPUS.check({index});")
        lines.append("}")
        lines.append("")
    with open(os.path.join(OUT, f"{category}.rs"), "w") as f:
        f.write("\n".join(lines))


# Mnemonics that cannot be the name of a test.
RUST_KEYWORDS = ("in", "loop")


def unique_names(cases, grouped=True):
    """Numbers the cases of each name. `grouped`: the bare name will be a test's too."""
    seen = {}
    for case in cases:
        base = re.sub(r"[^a-z0-9_]", "_", case.name.lower())
        base = re.sub(r"_+", "_", base).strip("_")
        if grouped and base in RUST_KEYWORDS:
            base += "_instruction"
        count = seen.get(base, 0)
        seen[base] = count + 1
        case.name = f"{base}_{count}"
