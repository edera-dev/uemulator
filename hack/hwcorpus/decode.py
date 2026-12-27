#!/usr/bin/env python3
"""Decoding as a function: how long an arbitrary byte string is as an instruction and what becomes
of it, measured by decode_probe.c on the host CPU for strings no assembler would make.

    python3 hack/hwcorpus/decode.py [--check]                       the committed corpus
    python3 hack/hwcorpus/decode.py --hunt FAMILY [--mode 64|32|16] [--seed N] [--count N]
                                                                    record and replay fresh strings
    python3 hack/hwcorpus/decode.py --print FAMILY [...]            one line of text per string

docs/plans/52-formal-corpus.md has the file format."""

import argparse
import os
import re
import struct
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

from hwcorpus import BUILD, HERE, MODE_COMPAT32, MODE_USER64, OUT, REPO
from opcode_map import HINTS, ONLY_ON_AMD, run_lengths
from provenance import claim
from opcode_space import MAP_0F3A, Disassembler
from sweep import NOT_ON_AMD, mnemonic_of

FAMILIES = ["uniform", "prefixed", "opcodes", "prefix_order", "addressing", "length_limit",
            "evex_bits", "vex_forms"]
MODES = [64, 32, 16]
UNMAPPED, NO_EXECUTE = 0, 1
# The strings of a family that is an enumeration; the other two are random and endless.
ENUMERATED = {"opcodes": 1 << 18, "prefix_order": 1 << 16, "addressing": 1 << 17,
              "length_limit": 1 << 17, "evex_bits": 3 * 16 << 8, "vex_forms": 1 << 16}

OUTCOMES = ("undefined too_long completed branched page_fault protection selector stack divide "
            "software_trap other not_run unassigned unassigned_too_long").split()
# The last two are UNDEFINED and TOO_LONG of bytes that are no instruction even without their
# prefixes: nothing says how many bytes an unassigned opcode has, so the length is this CPU's.
(UNDEFINED, TOO_LONG, COMPLETED, BRANCHED, PAGE_FAULT, PROTECTION, SELECTOR, STACK, DIVIDE,
 SOFTWARE_TRAP, OTHER, NOT_RUN, UNASSIGNED, UNASSIGNED_TOO_LONG) = range(len(OUTCOMES))
HAS_DETAIL = (BRANCHED, PAGE_FAULT, SOFTWARE_TRAP, OTHER)

# How far the modelled AMD CPU has to agree with a row.
COMPARED = 0
HOST_ONLY = 1      # an Intel extension: #UD there
VENDOR = 2         # Intel and AMD define it differently, or AMD alone has it: not compared
LENGTH_ONLY = 3    # the recorder's kernel or CPU decides what happens then
MARKS = ["", "host-only", "vendor", "length-only"]

ROW = struct.Struct("<16sBBB?4xQ")
CHUNK = 1 << 14
LEGACY_PREFIXES = frozenset(b"\x26\x2e\x36\x3e\x64\x65\x66\x67\xf0\xf2\xf3")
# Linux emulates these under UMIP instead of letting the #GP through.
UMIP = re.compile(r"(sgdt|sidt|smsw|sldt|str)[dwlq]?")


def probe_path():
    os.makedirs(BUILD, exist_ok=True)
    binary, source = os.path.join(BUILD, "decode_probe"), os.path.join(HERE, "decode_probe.c")
    if not os.path.exists(binary) or os.path.getmtime(source) > os.path.getmtime(binary):
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-static-pie", "-o", binary, source],
                       check=True)
    return binary


class Prefixed:
    """A string split where its opcode starts: which prefixes are in effect, and the rest."""

    def __init__(self, string, mode):
        self.operand_size = self.lock = False
        self.repeat = self.rex = b""
        at = 0
        while at < len(string):
            byte = string[at:at + 1]
            if mode == 64 and byte[0] & 0xF0 == 0x40:
                self.rex = byte
            elif byte[0] in LEGACY_PREFIXES:
                self.rex = b""
                if byte == b"\x66":
                    self.operand_size = True
                elif byte in (b"\xf2", b"\xf3"):
                    self.repeat = byte
                elif byte == b"\xf0":
                    self.lock = True
            else:
                break
            at += 1
        self.rest = string[at:]

    def plain(self, operand_size=True):
        """The same instruction with each prefix once, where LLVM expects it."""
        size = b"\x66" if self.operand_size and operand_size else b""
        return size + self.repeat + self.rex + self.rest + b"\0" * 8


def near_branch(op):
    """Whether these bytes start a near branch, whose size 66 changes on AMD in 64-bit code."""
    return (0x70 <= op[0] <= 0x7F or 0xE0 <= op[0] <= 0xE3 or op[0] in (0xE8, 0xE9, 0xEB, 0xC2, 0xC3)
            or op[0] == 0x0F and 0x80 <= op[1] <= 0x8F
            or op[0] == 0xFF and op[1] >> 3 & 7 in (2, 4))


def half_precision(op, mode):
    """AVX512-FP16's EVEX maps, which the modelled CPU does not have at all."""
    map_, pp = op[1] & 7, op[2] & 3
    return (op[0] == 0x62 and (mode == 64 or op[1] >= 0xC0) and
            (map_ > MAP_0F3A or map_ == MAP_0F3A and pp == 0))


def outcome_of(string, mode, outcome, extent):
    """The recorder's outcome, with what is no instruction on the modelled CPU told apart."""
    if outcome in (UNDEFINED, TOO_LONG) and \
            (not extent or half_precision(Prefixed(string, mode).rest + b"\0\0\0", mode)):
        return UNASSIGNED if outcome == UNDEFINED else UNASSIGNED_TOO_LONG
    return outcome


STRING_OPCODES = frozenset((*range(0x6C, 0x70), *range(0xA4, 0xA8), *range(0xAA, 0xB0)))
MASKED_MOVES = frozenset((0x2C, 0x2D, 0x2E, 0x2F, 0x8C, 0x8E))  # vmaskmov, vpmaskmov


def has_several_accesses(op):
    """Instructions that touch their operand in an order no manual gives, or that may not touch it
    at all: which byte CR2 names is this CPU's."""
    if op[0] in (0xCA, 0xCB, 0xCF):  # retf reads CS first, iret the flags
        return True
    if (op[0] == 0xC5 and op[2] == 0xF7 or op[0] == 0xC4 and op[1] & 0x1F == 1 and op[3] == 0xF7 or
            op[:2] == b"\x0f\xf7"):
        return True  # maskmovdqu and maskmovq fault even with a mask of zeros
    digit = op[2] >> 3 & 7
    if op[2] >= 0xC0:
        return False
    return (op[:2] == b"\x0f\xae" and digit in (0, 1, 4, 5, 6) or
            op[:2] == b"\x0f\xc7" and digit in (3, 4, 5))  # the xsave family


def mark_of(string, mode, outcome, disassemble):
    """COMPARED or why not."""
    p = Prefixed(string, mode)
    op = p.rest + b"\0\0\0"
    if mode == 64 and p.operand_size and near_branch(op):
        return VENDOR
    if op[0] == 0x0F and op[1] in (0x20, 0x22) and p.lock:
        return VENDOR  # AMD's lock mov cr0 is mov cr8
    if mode == 64 and op[0] == 0xD5:
        return COMPARED  # aad, #UD here. LLVM reads APX's REX2 and crashes on some.
    if op[0] == 0x62 and op[1] & 7 == 2 and op[4] == 0x68:
        return VENDOR  # vp2intersect, which the recorder does not have
    text, _length = disassemble(p.plain())
    if text is None and p.repeat:
        text, _length = disassemble(p.plain(operand_size=False))
    name = mnemonic_of(text)
    if HINTS.fullmatch(name):
        return VENDOR
    if ONLY_ON_AMD.fullmatch(name):
        return VENDOR
    undefined = outcome in (UNDEFINED, UNASSIGNED)
    if MISSING and text is not None and outcome in (UNASSIGNED, UNASSIGNED_TOO_LONG):
        return VENDOR  # LLVM knows it, and this recorder may only be too old
    if op[:2] == b"\x0f\x07":
        # AMD's sysret works in compatibility mode too
        return VENDOR if undefined else COMPARED
    if undefined or outcome in (TOO_LONG, UNASSIGNED_TOO_LONG):
        return COMPARED
    if half_precision(op, mode):
        return HOST_ONLY
    if op[:3] == b"\x0f\x38\xf8" and (p.repeat or not p.operand_size):
        return HOST_ONLY  # enqcmd, enqcmds
    if NOT_ON_AMD.fullmatch(name):
        return HOST_ONLY
    if op[:2] == b"\x0f\x01" and op[2] in (0xC8, 0xC9):
        return LENGTH_ONLY  # monitor, mwait: an MSR can let ring 3 run them (it did on model 85)
    if p.repeat and op[0] in STRING_OPCODES and outcome in (COMPLETED, BRANCHED):
        return LENGTH_ONLY  # the recorder traps after the first of its iterations
    if op[0] == 0xC4 and op[1] & 0x1F == 2 and op[3] in MASKED_MOVES:
        return LENGTH_ONLY  # no element selected: whether the address still faults is open (APM)
    if UMIP.fullmatch(name) or outcome in (PAGE_FAULT, PROTECTION) and has_several_accesses(op):
        return LENGTH_ONLY
    return COMPARED


def cpuinfo():
    fields = {}
    with open("/proc/cpuinfo") as f:
        for line in f:
            if not line.strip():
                break
            key, _, value = line.partition(":")
            fields[key.strip()] = value.strip()
    return fields


# What the modelled CPU has and an older recorder does not: its #UD says nothing. (Under a
# hypervisor CPUID can also hide what the silicon runs, which does no harm here.)
FEATURES = frozenset("avx512_bf16 avx_vnni movdiri movdir64b".split())
MISSING = FEATURES - set(cpuinfo()["flags"].split())


def fold(value):
    """A 64-bit detail as one byte."""
    return value * 0x9E3779B97F4A7C15 >> 56 & 0xFF


def record_chunk(job):
    """(strings, outcome bytes, detail bytes, marks, rows) of a run of strings."""
    path, family, mode, boundary, seed, first, count = job
    done = subprocess.run([path, *map(str, (FAMILIES.index(family), MODES.index(mode), boundary,
                                            seed, first, count))], capture_output=True)
    if done.returncode != 0 or len(done.stdout) != count * ROW.size:
        raise SystemExit(f"{family} {mode}: {done.stderr.decode()} ({done.returncode})")
    disassemble = Disassembler(MODE_USER64 if mode == 64 else MODE_COMPAT32)
    rows = [(string, outcome_of(string, mode, outcome, extent), length, detail)
            for string, outcome, length, extent, _fetched, detail in ROW.iter_unpack(done.stdout)]
    marks = bytes(mark_of(string, mode, outcome, disassemble)
                  for string, outcome, _length, _detail in rows)
    return rows, marks


def record(family, mode, boundary, seed, count):
    """Every (string, outcome, length, detail) and the marks."""
    path = probe_path()
    jobs = [(path, family, mode, boundary, seed, first, min(CHUNK, count - first))
            for first in range(0, count, CHUNK)]
    rows, marks = [], bytearray()
    with ProcessPoolExecutor(int(os.environ.get("JOBS", "2"))) as pool:
        for part, part_marks in pool.map(record_chunk, jobs):
            rows += part
            marks += part_marks
    return rows, bytes(marks)


def leb128(number):
    out = bytearray()
    while number >= 0x80:
        out.append(number & 0x7F | 0x80)
        number >>= 7
    out.append(number)
    return bytes(out)


def packed(data):
    """u8 1 and (byte, run length) pairs, or u8 0 and the bytes, whichever is shorter."""
    runs = bytearray()
    at = 0
    while at < len(data):
        end = at
        while end < len(data) and data[end] == data[at]:
            end += 1
        runs += bytes([data[at]]) + leb128(end - at)
        at = end
    coding, body = (1, runs) if len(runs) < len(data) else (0, data)
    return struct.pack("<BI", coding, len(body)) + body


def fnv(data):
    value = 0xCBF29CE484222325
    for byte in data:
        value = (value ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return value


def section(family, mode, boundary, seed, count):
    rows, marks = record(family, mode, boundary, seed, count)
    outcomes = bytes(outcome << 4 | length for _string, outcome, length, _detail in rows)
    details = bytes(fold(detail) for _string, outcome, _length, detail in rows
                    if outcome in HAS_DETAIL)
    # A sample, to notice a generator that is not the recorder's any more.
    sample = b"".join(row[0] for row in rows[::max(1, len(rows) // 1024)])
    out = struct.pack("<BBBxQIQ", FAMILIES.index(family), MODES.index(mode), boundary, seed, count,
                      fnv(sample))
    out += packed(outcomes) + packed(details)
    runs = run_lengths(marks)
    out += struct.pack("<I", len(runs)) + runs
    lengths = sum(COMPLETED <= outcome <= NOT_RUN for _s, outcome, _l, _d in rows)
    print(f"{family} {mode}{' no-execute' if boundary else ''}: {count} strings, {lengths} "
          f"instructions, {sum(map(bool, marks))} marked, {len(out)} bytes", flush=True)
    return out


def provenance():
    """The recording CPU, from /proc/cpuinfo."""
    fields = cpuinfo()
    return " ".join([fields["vendor_id"], *(f"{key} {fields[name]}" for key, name in (
        ("family", "cpu family"), ("model", "model"), ("stepping", "stepping"),
        ("microcode", "microcode")))])


def corpus(sections):
    text = provenance().encode()
    return (b"HWD1" + struct.pack("<H", len(text)) + text + struct.pack("<I", len(sections)) +
            b"".join(section(*arguments) for arguments in sections))


SEED = 1
FILES = {
    "decode_random": [(family, mode, UNMAPPED, SEED, count) for family, mode, count in (
        ("uniform", 64, 60_000), ("uniform", 32, 30_000), ("uniform", 16, 30_000),
        ("prefixed", 64, 200_000), ("prefixed", 32, 100_000), ("prefixed", 16, 100_000))] +
        [("prefixed", mode, NO_EXECUTE, SEED + 1, 20_000) for mode in MODES],
    "decode_forms": [(family, mode, UNMAPPED, 0, count) for family, count in ENUMERATED.items()
                     for mode in MODES],
}


def data_path(name):
    return os.path.join(OUT, "data", f"{name}.bin")


class Recorded:
    """A committed file: the recorder's name, and (outcome, length, folded detail) by section."""

    def __init__(self, name):
        with open(data_path(name), "rb") as f:
            self.data = f.read()
        length, = struct.unpack_from("<H", self.data, 4)
        self.provenance = self.data[6:6 + length].decode()
        self.at = 6 + length

    def number(self, form):
        value, = struct.unpack_from(form, self.data, self.at)
        self.at += struct.calcsize(form)
        return value

    def unpacked(self):
        runs, length = self.number("B"), self.number("<I")
        body = self.data[self.at:self.at + length]
        self.at += length
        if not runs:
            return body
        out, at = bytearray(), 0
        while at < length:
            value, count, shift, at = body[at], 0, 0, at + 1
            while True:
                count |= (body[at] & 0x7F) << shift
                shift, at = shift + 7, at + 1
                if body[at - 1] < 0x80:
                    break
            out += bytes([value]) * count
        return bytes(out)

    def sections(self):
        for _ in range(self.number("<I")):
            self.at += struct.calcsize("<BBBxQIQ")
            outcomes, details = self.unpacked(), iter(self.unpacked())
            marks = self.number("<I")
            self.at += marks
            yield [(packed >> 4, packed & 15, next(details) if packed >> 4 in HAS_DETAIL else None)
                   for packed in outcomes]


def compare_hosts(name, sections):
    """What this CPU does with a file's strings that the one that recorded it did not."""
    differences = {}
    total = 0
    for arguments, before in zip(sections, Recorded(name).sections()):
        mode = arguments[1]
        rows, _marks = record(*arguments)
        disassemble = Disassembler(MODE_USER64 if mode == 64 else MODE_COMPAT32)
        for (string, outcome, length, detail), old in zip(rows, before):
            new = (outcome, length, fold(detail) if outcome in HAS_DETAIL else None)
            total += 1
            if new == old:
                continue
            code = Prefixed(string, mode)
            text = None
            if code.rest[:1] != b"\xd5":
                text, _length = disassemble(code.plain())
            what = "detail" if new[:2] == old[:2] else "length" if new[0] == old[0] else "outcome"
            key = (mnemonic_of(text) or code.rest[:3].hex(), OUTCOMES[old[0]], OUTCOMES[new[0]], what)
            entry = differences.setdefault(key, [0, f"{mode} {string.hex()} {old} {new}"])
            entry[0] += 1
    print(f"{name}: {sum(n for n, _ in differences.values())} of {total} strings differ")
    for key, (count, example) in sorted(differences.items()):
        print(f"{count:7} {' '.join(key)}: {example}")


def replay(path, test):
    command = [test] if test else ["cargo", "test", "--release", "-p", "uemulator", "--lib", "--"]
    return subprocess.run(command + ["--ignored", "--nocapture", "--exact",
                                     "cpu::hwcorpus::decoding::replay_file"], cwd=REPO, check=False,
                          env={**os.environ, "UEMULATOR_HWCORPUS_HUNT": path}).returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="record again and compare with the committed files; on another CPU, "
                        "list what it does differently")
    parser.add_argument("--hunt", choices=FAMILIES)
    parser.add_argument("--print", choices=FAMILIES)
    parser.add_argument("--mode", type=int, choices=MODES)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--count", type=int)
    parser.add_argument("--no-execute", action="store_true",
                        help="end the strings at a page that is mapped without execute rights")
    parser.add_argument("--test", help="a test binary to run instead of cargo test")
    options = parser.parse_args()
    family = options.hunt or options.print
    if not family:
        for name, sections in FILES.items():
            if os.path.exists(data_path(name)) and Recorded(name).provenance != provenance():
                # Which bytes are #UD is one CPU's answer: never two in a file, or one over another.
                if not options.check:
                    raise SystemExit(f"{name}.bin is from {Recorded(name).provenance}, and this is "
                                     f"{provenance()}: delete it first to replace it")
                compare_hosts(name, sections)
                continue
            if not options.check:
                claim([f"{name}.bin"])
            data = corpus(sections)
            if options.check:
                with open(data_path(name), "rb") as f:
                    if f.read() != data:
                        raise SystemExit(f"{name}.bin does not repeat")
                print(f"{name}.bin repeats")
            else:
                with open(data_path(name), "wb") as f:
                    f.write(data)
                print(f"{name}.bin: {len(data)} bytes")
        return
    count = options.count or ENUMERATED.get(family, 200_000)
    if family in ENUMERATED:
        count = min(count, ENUMERATED[family])
    boundary = NO_EXECUTE if options.no_execute else UNMAPPED
    wanted = [(family, mode, boundary, options.seed, count)
              for mode in ([options.mode] if options.mode else MODES)]
    if options.print:
        for arguments in wanted:
            rows, marks = record(*arguments)
            for (string, outcome, length, detail), mark in zip(rows, marks):
                shown = f" {detail:#x}" if outcome in HAS_DETAIL else ""
                print(arguments[1], string.hex(), length, OUTCOMES[outcome] + shown, MARKS[mark])
        return
    os.makedirs(os.path.join(BUILD, "hunt"), exist_ok=True)
    path = os.path.join(BUILD, "hunt", f"decode-{family}-{options.seed}.bin")
    with open(path, "wb") as f:
        f.write(corpus(wanted))
    sys.exit(replay(path, options.test))


if __name__ == "__main__":
    main()
