#!/usr/bin/env python3
"""Single-step traces: what each instruction of a corpus case changed on this host's CPU, one
transition at a time (trace.c, cpu/hwcorpus/trace.rs; docs/plans/52-formal-corpus.md has the
format and the reasons).

    python3 hack/hwcorpus/traces.py                 # rewrite the committed data/traces.bin
    python3 hack/hwcorpus/traces.py --check         # record it again and compare, writing nothing
    python3 hack/hwcorpus/traces.py --full programs --cases 0:100 [--cap STEPS] [--seed N]
    python3 hack/hwcorpus/traces.py --show stepping/0 [--file FILE]

--full records every step of whole cases under target/, checks that each trace ends in the state
the case ended in when it ran at full speed, and replays the steps on the emulator.
"""

import argparse
import hashlib
import os
import re
import struct
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import hwcorpus
import provenance
from hwcorpus import (BUILD, CODE_BASE, HERE, MODE_COMPAT32, MODE_USER64, OUT, OVERRIDE_MODE, REPO,
                      Rng, corpus_bytes, run_on_host, stop_of)
from categories_misc import FSW_IGNORE_SHIFT
from opcode_space import Disassembler
from sweep import (APPROXIMATE, C_DEFINED, C_UNDEFINED, NOT_REPRODUCIBLE, UNDEFINED_FLAGS,
                   mnemonic_of)

DATA = os.path.join(OUT, "data", "traces.bin")
FULL = os.path.join(BUILD, "traces")
JOBS = 4

OUTLINE, ALL, CHOSEN = range(3)
CAPPED, HALTED, FAULTED = range(3)
RESULT_UNDEFINED = 1 << 31
SHIFTS = {"shl": 1, "sal": 1, "sal6": 1, "shr": 1, "sar": 2, "rol": 3, "ror": 3, "rcl": 3,
          "rcr": 3, "shld": 4, "shrd": 4}
STRING_COMPARE = 5
COUNT_IN_CL = 0xFF
OUTLINE_LINE = struct.Struct("<6Ii")
ARITH_AND_DF = 0xCD5


class Case:
    """A case of an existing HWC1 file, to trace."""

    def __init__(self, category, index, name, source, code, entry, seed, overrides, expected):
        self.category, self.index, self.name, self.source = category, index, name, source
        self.code, self.entry, self.seed, self.overrides = code, entry, seed, overrides
        self.expected = expected

    def compat32(self):
        return dict(self.overrides).get(OVERRIDE_MODE) == MODE_COMPAT32

    def start(self):
        """What runner.c and trace.c read: everything the case depends on."""
        return (struct.pack("<I", len(self.code)) + self.code +
                struct.pack("<IQB", self.entry, self.seed, len(self.overrides)) +
                b"".join(struct.pack("<BQ", *override) for override in self.overrides))


def read_corpus(category, path=None):
    """The cases of data/<category>.bin, or of the same kind of file at `path`."""
    with open(path or os.path.join(OUT, "data", f"{category}.bin"), "rb") as f:
        data = f.read()
    assert data[:4] == b"HWC1"
    at = 4

    def take(format_):
        nonlocal at
        values = struct.unpack_from(format_, data, at)
        at += struct.calcsize(format_)
        return values

    def take_bytes(length):
        nonlocal at
        at += length
        return data[at - length:at]

    blobs = [take_bytes(take("<I")[0]) for _ in range(take("<I")[0])]
    cases = []
    for index in range(take("<I")[0]):
        name = take_bytes(take("<H")[0]).decode()
        source = take_bytes(take("<I")[0]).decode()
        blob, entry, seed, count = take("<IIQB")
        overrides = [take("<BQ") for _ in range(count)]
        take("<I")
        expected = take_bytes(take("<I")[0])
        cases.append(Case(category, index, name, source, blobs[blob], entry, seed, overrides,
                          expected))
    return cases


def recorder_path():
    os.makedirs(BUILD, exist_ok=True)
    binary = os.path.join(BUILD, "trace")
    sources = [os.path.join(HERE, name) for name in ("trace.c", "enter.S")]
    inputs = [*sources, os.path.join(HERE, "runner.c")]
    if not os.path.exists(binary) or any(
            os.path.getmtime(s) > os.path.getmtime(binary) for s in inputs):
        subprocess.run(["gcc", "-O2", "-mfsgsbase", "-fno-stack-protector", "-Wall", "-Wextra",
                        "-fPIE", "-pie", "-mavx512f", "-o", binary, *sources], check=True)
    return binary


class Recorded:
    def __init__(self, end, steps, records, stream):
        self.end, self.steps, self.records, self.stream = end, steps, records, stream


def record(jobs, options=()):
    """[Recorded] for (case, cap, what, rules, chosen steps) jobs."""
    recorder = recorder_path()

    def run(part):
        text = bytearray()
        for case, cap, what, rules, chosen in part:
            text += case.start() + struct.pack("<IBI", cap, what, len(rules)) + b"".join(rules)
            if what == CHOSEN:
                text += struct.pack(f"<I{len(chosen)}I", len(chosen), *chosen)
        done = subprocess.run([recorder, *options], input=bytes(text), capture_output=True)
        if done.returncode != 0:
            sys.exit(f"trace recorder failed ({done.returncode}): {done.stderr.decode()}")
        data, at, results = done.stdout, 0, []
        while at < len(data):
            length, end, steps, records = struct.unpack_from("<IBII", data, at)
            results.append(Recorded(end, steps, records, data[at + 13:at + 4 + length]))
            at += 4 + length
        assert len(results) == len(part)
        return results

    size = max(1, len(jobs) // (JOBS * 8))
    parts = [jobs[at:at + size] for at in range(0, len(jobs), size)]
    with ThreadPoolExecutor(JOBS) as pool:
        return [result for part in pool.map(run, parts) for result in part]


REGISTER = re.compile(r"\b(?:([re]?(?:ax|cx|dx|bx|sp|bp|si|di))|([abcd]l|[sd]il|[sb]pl)|([abcd]h)|"
                      r"(r(?:[89]|1[0-5]))([dwb]?)|([xyz]mm|mm|st|k)\(?\d+\)?|st\b|([c-gs]s))(?!\w)")
NUMBER = re.compile(r"\b(?:0x[0-9a-f]+|\d+)\b")


def register_class(match):
    legacy, low, high, _extended, suffix, bank, segment = match.groups()
    if legacy:
        return {"r": "r64", "e": "r32"}.get(legacy[0], "r16")
    if low:
        return "r8"
    if high:
        return "h8"
    if match.group(4):
        return {"": "r64", "d": "r32", "w": "r16", "b": "r8"}[suffix]
    return bank or segment and "sreg" or "st"


def form_of(text):
    """The instruction without its register numbers and constants: `add r64, qword ptr [r64 + n]`."""
    text = text.split("#")[0].strip()
    # An index scale and a masked or zeroed destination are part of the shape.
    text = re.sub(r"\{k\d\}", "{mask}", text)
    text = re.sub(r"\b([1248])\*", lambda m: "scale*" if m.group(1) != "1" else "", text)
    text = REGISTER.sub(register_class, text)
    return NUMBER.sub("n", text).replace("- n]", "+ n]").replace("-n", "n")


OPERAND_BITS = (("byte", 8), ("dword", 32), ("qword", 64), ("word", 16))


def shift_rule(text):
    """(undefined bits, shift kind, operand bits, count) of a shift: which flags it leaves
    undefined depends on the count, which trace.c knows when it is in cl."""
    operands = text.split(None, 1)[1].split(",")
    match = REGISTER.search(operands[0])
    bits = next((bits for name, bits in OPERAND_BITS if name in operands[0]), None) or {
        "r64": 64, "r32": 32, "r16": 16, "r8": 8, "h8": 8}[register_class(match)]
    count = operands[-1].strip()
    if len(operands) == 1:
        count = "1"
    return 0, SHIFTS[mnemonic_of(text)], bits, \
        COUNT_IN_CL if count == "cl" else int(count, 0) & 0xFF


def rule_of(text):
    """What of the instruction's result the manuals leave open, as a rule for trace.c, or None."""
    name = mnemonic_of(text)
    if name in SHIFTS:
        return shift_rule(text)
    if text.startswith("rep") and name.startswith(("cmps", "scas")):
        return 0, STRING_COMPARE, 0, 0
    undefined = UNDEFINED_FLAGS.get(name, 0)
    if name.startswith("f") and not C_DEFINED.match(name):
        undefined |= C_UNDEFINED << FSW_IGNORE_SHIFT
    if APPROXIMATE.match(name) or name in NOT_REPRODUCIBLE - {"int3", "into"}:
        undefined |= RESULT_UNDEFINED
    return (undefined, 0, 0, 0) if undefined else None


# Instructions whose result depends on the flags before them.
READS_FLAGS = re.compile(r"(j(?!mp|r|e?cxz)|set|cmov|adc|sbb|rc[lr]|loop[ne]|fcmov|adcx|adox|cmc|"
                         r"lahf|pushf)")


class Code:
    """The instructions of one case's code, by offset."""

    def __init__(self, code, compat32):
        self.code = code
        self.disassemble = Disassembler(MODE_COMPAT32 if compat32 else MODE_USER64)
        self.known = {}

    def at(self, offset):
        """(form, rule or None, whether it reads flags) of the instruction at `offset`."""
        if offset not in self.known:
            text, _size = self.disassemble(self.code[offset:offset + 15] + bytes(15),
                                           CODE_BASE + offset)
            if text is None:
                sys.exit(f"cannot disassemble {self.code[offset:offset + 15].hex()}")
            if mnemonic_of(text) in ("call", "j", "jmp") or text[0] == "j":
                text = re.sub(r" -?\d+$", " n", text)
            self.known[offset] = (form_of(text), rule_of(text),
                                  bool(READS_FLAGS.match(mnemonic_of(text))))
        return self.known[offset]


def codes_of(cases):
    """{(code, compat32): Code}, so that cases that share a program share its disassembly."""
    codes = {}
    for case in cases:
        codes.setdefault((case.code, case.compat32()), Code(case.code, case.compat32()))
    return codes


def rules_of(code):
    return [struct.pack("<IIBBB", offset, *rule)
            for offset, (_form, rule, _reads) in sorted(code.known.items()) if rule]


def outlines(cases, cap):
    """The distinct steps of each case's trace: [(Recorded, outline tuples)]."""
    return [(recorded, list(OUTLINE_LINE.iter_unpack(recorded.stream)))
            for recorded in record([(case, cap, OUTLINE, [], []) for case in cases])]


# What the committed file keeps. A step is worth keeping if its instruction form has few so far,
# or if it is the first of its form with that outcome: the flags read and written, exceptions
# raised, a branch taken or not, a string instruction going on or stopping.
STEPS_OF_A_FORM = 4
OUTCOMES_OF_A_FORM = 12
STEPS_OF_A_FORM_IN_A_TRACE = 2
SELECTION_CAP = 6000
# In the order they are gone through. The programs come first: they are what the committed set is
# for, and the snippets then only add the forms no compiler emitted. Every step of `stepping` is
# kept. `system`, `faults`, `addressing`, `state` and the sweeps are one instruction long already.
SELECTED = ["programs", "programs32", "flow", "strings", "x87", "mmx", "alu", "shifts", "muldiv",
            "bits", "bmi", "moves", "sse_int", "sse_fp", "crypto", "avx", "avx512", "lanes"]
KEPT_WHOLE = ["stepping"]


def choose(cases, traced, codes):
    """The step numbers of each case to keep."""
    kept = Counter()
    outcomes = defaultdict(set)
    chosen = []
    for case, (recorded, outline) in zip(cases, traced):
        code = codes[case.code, case.compat32()]
        steps, here = [], Counter()
        if recorded.steps == 1:
            # The case is a transition by itself.
            outline = []
        for step, offset, before, after, mxcsr, fsw, advance in outline:
            form, rule, reads_flags = code.at(offset)
            form = (case.compat32(), form)
            undefined = rule[0] if rule else 0
            outcome = ((before if reads_flags else 0) & ARITH_AND_DF,
                       after & ARITH_AND_DF & ~undefined, mxcsr,
                       fsw & ~(undefined >> FSW_IGNORE_SHIFT),
                       advance if form[1].startswith(("j", "rep", "loop")) else 0)
            if here[form] >= STEPS_OF_A_FORM_IN_A_TRACE:
                continue
            new = outcome not in outcomes[form] and len(outcomes[form]) < OUTCOMES_OF_A_FORM
            if kept[form] < STEPS_OF_A_FORM or new:
                kept[form] += 1
                here[form] += 1
                outcomes[form].add(outcome)
                steps.append(step)
        chosen.append(close_gaps(steps))
    return chosen, kept


# This many steps take about as many bytes one by one as in one skip.
SHORT_GAP = 6


def close_gaps(steps):
    out, last = [], 0
    for step in steps:
        out.extend(range(last + 1 if step - last <= SHORT_GAP else step, step + 1))
        last = step
    return out


def traces_bytes(cases, traced):
    """A file `trace.rs` parses."""
    categories = sorted({case.category for case in cases})
    out = bytearray(b"HWT1" + struct.pack("<B", len(categories)))
    for category in categories:
        out += struct.pack("<B", len(category)) + category.encode()
    out += struct.pack("<I", len(cases))
    for case, recorded in zip(cases, traced):
        fingerprint = hashlib.sha256(case.start()[4:]).digest()[:8]
        out += struct.pack("<BI", categories.index(case.category), case.index) + fingerprint
        out += struct.pack("<BII", recorded.end, recorded.records, len(recorded.stream))
        out += recorded.stream
    return bytes(out)


def lacks_an_instruction(case, recorded):
    """Whether this host stopped where the one that recorded the case went on: a #UD here is an
    instruction this CPU does not have, not a transition."""
    return recorded.end == FAULTED and stop_of(case)[0] == STOP_HALTED


def is_one_instruction(case, code):
    """Whether only `hlt` follows the first instruction. `choose` keeps nothing of such a case, so
    it does not matter that this host lacks the instruction."""
    window = code.code[case.entry:case.entry + 15]
    _text, length = code.disassemble(window + bytes(15), case.entry)
    return code.code[case.entry + length:][:1] == b"\xf4"


def committed(options=()):
    cases = [case for category in SELECTED for case in read_corpus(category)]
    codes = codes_of(cases)
    outlined = outlines(cases, SELECTION_CAP)
    lacking = [case.name for case, (recorded, _outline) in zip(cases, outlined)
               if lacks_an_instruction(case, recorded)
               and not is_one_instruction(case, codes[case.code, case.compat32()])]
    if lacking:
        sys.exit(f"this host lacks instructions of {len(lacking)} cases, {lacking[0]} the first")
    steps, _kept = choose(cases, outlined, codes)
    picked = [(case, chosen) for case, chosen in zip(cases, steps) if chosen]
    jobs = [(case, SELECTION_CAP, CHOSEN, rules_of(codes[case.code, case.compat32()]), chosen)
            for case, chosen in picked]
    for category in KEPT_WHOLE:
        jobs += whole(read_corpus(category), SELECTION_CAP)
    return traces_bytes([job[0] for job in jobs], record(jobs, options))


def whole(cases, cap):
    """The jobs that record every step of `cases`. The outline first, for which code runs: that is
    all the rules are needed for, and data does not disassemble."""
    codes = codes_of(cases)
    for case, (recorded, outline) in zip(cases, outlines(cases, cap)):
        for line in outline:
            codes[case.code, case.compat32()].at(line[1])
    return [(case, cap, ALL, rules_of(codes[case.code, case.compat32()]), []) for case in cases]


class Records:
    """Reads a trace's records; the plan's table is the specification."""

    def __init__(self, stream):
        self.stream, self.at = stream, 0

    def take(self, length):
        self.at += length
        return self.stream[self.at - length:self.at]

    def number(self, length):
        return int.from_bytes(self.take(length), "little")

    def varint(self):
        value = shift = 0
        while True:
            byte = self.number(1)
            value |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return value

    def signed(self):
        value = self.varint()
        return value >> 1 ^ -(value & 1)

    def next(self):
        """One record as {part: value}: differences for rip and the registers, else values."""
        parts = self.number(1)
        out = {"skip": bool(parts & 1), "rip": self.signed()}
        if parts & 2:
            mask = self.varint()
            out["gpr"] = {i: self.signed() for i in range(16) if mask >> i & 1}
        if parts & 4:
            out["rflags"] = self.varint()
        if parts & 8:
            out["memory"] = [(self.varint(), self.take(self.varint()))
                             for _ in range(self.varint())]
        if parts & 0x10:
            extended = self.number(1)
            if extended & 1:
                out["mxcsr"] = self.varint()
            if extended & 2:
                mask = self.number(1)
                out["k"] = {i: self.varint() for i in range(8) if mask >> i & 1}
            if extended & 4:
                mask, out["zmm"] = self.varint(), {}
                for i in range(32):
                    if mask >> i & 1:
                        lanes = self.number(1)
                        out["zmm"][i] = {q: self.number(8) for q in range(8) if lanes >> q & 1}
            if extended & 8:
                out["fcw"], out["fsw"], out["ftw"] = (self.number(n) for n in (2, 2, 1))
                mask = self.number(1)
                out["x87"] = {i: self.number(10) for i in range(8) if mask >> i & 1}
            if extended & 0x10:
                mask = self.number(1)
                out["selectors"] = {i: self.number(2) for i in range(6) if mask >> i & 1}
        if parts & 0x20:
            out["undefined"] = self.varint()
        if parts & 0x40:
            vector = self.number(1)
            out["fault"] = (vector, self.varint(), self.varint() if vector == 14 else None)
        return out


def read_traces(path):
    """[(category, case number, end, [records])] of a file."""
    with open(path, "rb") as f:
        r = Records(f.read())
    assert r.take(4) == b"HWT1"
    categories = [r.take(r.number(1)).decode() for _ in range(r.number(1))]
    traces = []
    for _ in range(r.number(4)):
        category, index = categories[r.number(1)], r.number(4)
        r.take(8)
        end, count, length = r.number(1), r.number(4), r.number(4)
        records = Records(r.take(length))
        traces.append((category, index, end, [records.next() for _ in range(count)]))
        assert records.at == length
    assert r.at == len(r.stream)
    return traces


def show(path, wanted):
    """Prints the traces of one case, `category/number`."""
    category, index = wanted.split("/")
    case = read_corpus(category)[int(index)]
    code = codes_of([case])[case.code, case.compat32()]
    print(f"{case.name}: {case.source}")
    for name, number, _end, records in read_traces(path):
        if (name, number) != (category, int(index)):
            continue
        rip = CODE_BASE + case.entry
        for record_ in records:
            at, rip = rip, rip + record_.pop("rip")
            text = "..." if record_["skip"] else \
                code.disassemble(case.code[at - CODE_BASE:][:15] + bytes(15), at)[0]
            del record_["skip"]
            print(f"{at:#x} {text}  ->  {rip:#x} {record_}")


RESEEDED = "reseeded"
STOP_HALTED = 0


def reseed(cases, seed, path):
    """The same programs from other starting states: other registers, flags and memory. Their
    corpus goes to `path`, for the replay."""
    rng = Rng(seed)
    blobs = list(dict.fromkeys(case.code for case in cases))
    index = {blob: number for number, blob in enumerate(blobs)}
    fresh = [hwcorpus.Case(case.name, case.source, rng.next(), case.overrides, ARITH_AND_DF,
                           blob=index[case.code], entry=case.entry) for case in cases]
    run_on_host(fresh, blobs)
    # From other values a program may run away or fault, on memory only this process has.
    fresh = [case for case in fresh if stop_of(case)[0] == STOP_HALTED]
    with open(path, "wb") as f:
        f.write(corpus_bytes(fresh, blobs))
    return read_corpus(RESEEDED, path)


def replay(path, test, corpus=""):
    command = [test] if test else ["cargo", "test", "--release", "-p", "uemulator", "--lib", "--"]
    return subprocess.run(command + ["--ignored", "--nocapture", "--exact",
                                     "cpu::hwcorpus::trace::replay_file"], cwd=REPO, check=False,
                          env={**os.environ, "UEMULATOR_HWCORPUS_TRACES": path,
                               "UEMULATOR_HWCORPUS_RESEEDED": corpus}).returncode


def full(category, first, last, cap, seed, test, options):
    """Records whole traces, a file at a time so that neither side holds many, and replays them."""
    os.makedirs(FULL, exist_ok=True)
    cases = read_corpus(category)[first:last]
    corpus = ""
    if seed is not None:
        corpus = os.path.join(FULL, f"{category}-seed{seed}-cases.bin")
        cases = reseed(cases, seed, corpus)
    failed = 0
    for at in range(0, len(cases), CASES_OF_A_FILE):
        jobs = whole(cases[at:at + CASES_OF_A_FILE], cap)
        traced = record(jobs, options)
        pairs = [(job, recorded) for job, recorded in zip(jobs, traced)
                 if not lacks_an_instruction(job[0], recorded)]
        if len(pairs) != len(jobs):
            print(f"{len(jobs) - len(pairs)} cases skipped: this host lacks their instructions")
        if not pairs:
            continue
        jobs, traced = zip(*pairs)
        path = os.path.join(FULL, f"{category}-{first + at}.bin" if seed is None else
                            f"{category}-seed{seed}-{first + at}.bin")
        with open(path, "wb") as f:
            f.write(traces_bytes([job[0] for job in jobs], traced))
        print(f"{path}: {len(jobs)} traces, {sum(t.steps for t in traced)} steps, "
              f"{os.path.getsize(path)} bytes, {sum(t.end == CAPPED for t in traced)} capped",
              flush=True)
        if test != "none":
            failed |= replay(path, test, corpus)
    return failed


CASES_OF_A_FILE = 64


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true",
                        help="record the committed file again and compare")
    parser.add_argument("--show", metavar="CATEGORY/NUMBER", help="print a case's trace")
    parser.add_argument("--file", default=DATA, help="the file --show reads")
    parser.add_argument("--full", metavar="CATEGORY", help="record and replay every step")
    parser.add_argument("--cases", default=":", help="FIRST:LAST of the category's cases")
    parser.add_argument("--cap", type=int, default=20000, help="the most steps of one trace")
    parser.add_argument("--seed", type=int,
                        help="with --full: start the cases from fresh states made from this")
    parser.add_argument("--test", help="a test binary to run instead of cargo test, or none")
    parser.add_argument("--compare-everything", action="store_true",
                        help="find writes by comparing all memory, not the pages written: slow")
    options = parser.parse_args()
    if options.show:
        show(options.file, options.show)
        return
    recorder = ["--compare-everything"] if options.compare_everything else []
    if options.full:
        first, last = (int(n) if n else None for n in options.cases.split(":"))
        sys.exit(full(options.full, first or 0, last, options.cap, options.seed,
                      options.test, recorder))
    if not options.check:
        provenance.claim([os.path.basename(DATA)])
    data = committed(recorder)
    if options.check:
        with open(DATA, "rb") as f:
            same = f.read() == data
        sys.exit(0 if same else f"{DATA} is not what this host records")
    with open(DATA, "wb") as f:
        f.write(data)
    print(f"{len(data)} bytes")


if __name__ == "__main__":
    main()
