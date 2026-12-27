#!/usr/bin/env python3
"""The vector forms: every integer, logic, permute, shuffle, mask and memory-moving MMX, SSE, VEX
and EVEX encoding the recording host and the modelled CPU share, each with many operands. The
encodings come from the survey the sweeps use (sweep.py); what is different is the record, one
instruction and several starting states in a few dozen bytes each instead of a few hundred
(docs/spec/hardware-corpus-format.md, "Vector forms").

    python3 hack/hwcorpus/vector.py record              # rewrite data/vector_*.bin
    python3 hack/hwcorpus/vector.py record --hidden     # data/vector_hidden.bin: see HIDDEN_FEATURES
    python3 hack/hwcorpus/vector.py record --added      # data/vector_added.bin: see ADDED_FEATURES
    python3 hack/hwcorpus/vector.py check               # record again and compare with them
    python3 hack/hwcorpus/vector.py hunt [--seeds 1-20] [--rows N] [--states N] [--space evex32]
                                         [--only REGEX] [--immediates] [--test BINARY]

`hunt` records fresh rows, replays them on the interpreter and the JIT and keeps nothing but the
files with a failure. A row that found a bug goes in vector_found.txt, which `record` includes.
"""

import argparse
import collections
import math
import os
import re
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from hwcorpus import BUILD, HERE, MODE_COMPAT32, MODE_USER64, OUT, REPO, Rng
from opcode_space import (MAP_0F, MAP_0F38, MAP_BYTES, VSIB_OPCODES, Disassembler, evex_prefix,
                          evex_space, legacy_space, survey, vex_prefix, vex_space)
import provenance
from sweep import name_of, wanted

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = range(8)
MAGIC = b"HWV1"
HOST_END = len(MAGIC) + 3
RECORDERS = 4
HUNT = os.path.join(BUILD, "hunt")
FOUND = os.path.join(HERE, "vector_found.txt")

# As in vector_runner.c.
WINDOW, WINDOW_BYTES = 0x404E00, 0x400
MIDDLE = WINDOW + WINDOW_BYTES // 2
ROW_COMPAT32, ROW_X87, ROW_GPRS_SHIFT, ROW_SHAPED = 1, 2, 2, 0x10
SHAPE_SMALL, SHAPE_COUNT = 5, 6
SHAPE_DWORD_INDICES, SHAPE_QWORD_INDICES, SHAPE_QWORD_INDICES_WILD = 12, 13, 14
REJECTED = {6: "#UD", 14: "#PF", 0xF0: "another length", 0xF1: "a write outside the window",
            0xF2: "MXCSR changed", 0xF3: "too many results"}

SPACES = {
    "legacy64": (lambda: legacy_space(MODE_USER64), MODE_USER64),
    "legacy32": (lambda: legacy_space(MODE_COMPAT32), MODE_COMPAT32),
    "vex64": (vex_space, MODE_USER64),
    "vex32": (vex_space, MODE_COMPAT32),
    "evex64": (evex_space, MODE_USER64),
    "evex32": (evex_space, MODE_COMPAT32),
}

# Instructions that compute with floating-point numbers, which are another part of the corpus. What
# only moves, selects or combines the bits of singles and doubles stays.
FLOATING_POINT = re.compile(
    r"v?(add|sub|mul|div|sqrt|min|max|cmp\w*|hadd|hsub|addsub|dp|round|rndscale|range|reduce|getexp|"
    r"getmant|scalef|fixupimm|fpclass|u?comi|rcp(14)?|rsqrt(14)?)[ps][sd][xyz]?$|"
    r"v?cvt(?!ne2?ps2bf16)|vfn?m(add|sub)|vbcstne")
VECTOR_OPERAND = re.compile(r"\b([xyz]?mm\d+|k[0-7])\b|[xyz]mmword")
MMX_OPERAND = re.compile(r"\bmm[0-7]\b")
# A memory operand of 16 bytes does not make these vector instructions.
GENERAL = ("cmpxchg16b", "invpcid")
NO_OPERANDS = ("emms", "vzeroupper", "vzeroall")
# Everything whose operation depends on all eight bits of the immediate, or on out-of-range ones.
FULL_IMMEDIATE = re.compile(
    r"v?(pshuf[dhl]?w?|shufp[sd]|permilp[sd]|perm[qpd]+|p?blend(p[sd]|w|d)|p?alignr|align[dq]|perm2[fi]128|"
    r"pternlog[dq]|pclmul\w*|gf2p8affine\w*|pcmp[ei]str[im]|mpsadbw|dbpsadbw|shuf[fi]\d+x\d+|insertps|"
    r"ps[rl][al][wdqb]+|pro[lr][dq]|psh[lr]d[wdq]|aeskeygenassist|sha1rnds4|pinsr[bwdq]|pextr[bwdq]|"
    r"extractps|extract[fi]\d+x?\d*|insert[fi]\d+x?\d*|pcmpu?[bwdq]|kshift[lr][bwdq])$|kshift|vpcmp")
STRING_WITH_LENGTHS = re.compile(r"v?pcmpestr")
# The shift count is all of the low 64 bits of an xmm register for these opcodes of map 0F.
SHIFT_BY_REGISTER = {0xD1, 0xD2, 0xD3, 0xE1, 0xE2, 0xF1, 0xF2, 0xF3}
MASKMOV = 0xF7


# Features the processor that recorded the first files does not report in CPUID though it executes
# their instructions, by their names in /proc/cpuinfo. Their forms have a file of their own. Like
# all forms they are chosen by running them, so what a processor lacks is left out.
HIDDEN_FEATURES = [
    ("sha_ni", re.compile(r"sha\d")),
    ("gfni", re.compile(r"v?gf2p8")),
    ("avx512_vbmi", re.compile(r"vperm(i2|t2)?b$|vpmultishiftqb")),
    ("avx512_vbmi2", re.compile(r"vp(compress|expand)[bw]$|vpsh[lr]d[wdq]$|vpsh[lr]dv[wdq]$")),
    ("avx512ifma", re.compile(r"vpmadd52")),
    ("avx512_bitalg", re.compile(r"vpopcnt[bw]|vpshufbitqmb")),
    ("avx512_vpopcntdq", re.compile(r"vpopcnt[dq]")),
    ("vaes", re.compile(r"vaes(enc|dec)")),
    ("vpclmulqdq", re.compile(r"vpclmulqdq")),
]
# Features that processor really lacks, so another one recorded them, in a file of its own again. The
# BF16 instructions are the only arithmetic here: they round one way and never look at MXCSR.
ADDED_FEATURES = [
    ("avx_vnni", re.compile(r"vpdp(bu|ws)")),
    ("avx512_bf16", re.compile(r"vdpbf16ps|vcvtne2?ps2bf16")),
    ("avx512_vp2intersect", re.compile(r"vp2intersect")),
    ("movdir64b", re.compile(r"movdir64b")),
]
# Of these the 128-bit VEX forms are older than the feature.
WIDER_ONLY = ("vaes", "vpclmulqdq")


MAIN, HIDDEN, ADDED = "main", "hidden", "added"


def group_of(form):
    """Which of the files a form goes in."""
    e = form.first
    for feature, names in ADDED_FEATURES:
        # The EVEX forms of vpdpbusd and its kin are AVX512_VNNI, which is older.
        if names.match(form.name) and (feature != "avx_vnni" or e.space == "vex"):
            return ADDED
    for feature, names in HIDDEN_FEATURES:
        if names.match(form.name):
            older = feature in WIDER_ONLY and e.space == "vex" and e.length == 0
            return MAIN if older else HIDDEN
    return MAIN


def cpuinfo():
    """The first processor's fields of /proc/cpuinfo. Read for each run: the machine under the
    recorder has changed between two runs before."""
    fields = {}
    with open("/proc/cpuinfo") as f:
        for line in f:
            name, _, value = line.partition(":")
            fields.setdefault(name.strip(), value.strip())
    return fields


def processor():
    """Its name in provenance.json. The numbers are not enough: two processors that report the same
    ones have turned out to execute different instructions."""
    return provenance.host_name(provenance.describe())


def host():
    """(family, model, stepping), which a file starts with."""
    fields = cpuinfo()
    return tuple(int(fields[name]) for name in ("cpu family", "model", "stepping"))


class Form:
    """What may vary in the encodings of one opcode, prefix, W, length and kind of operand."""

    def __init__(self, first, name):
        self.first, self.name = first, name
        self.regs, self.rms = set(), set()
        self.vvvv = self.unmasked = self.masked = self.zeroing = False
        self.immediate_bytes = first.size - len(first.code)
        self.displacement_unit = 1
        e = first
        self.vsib = e.space != "legacy" and e.map == MAP_0F38 and e.op in VSIB_OPCODES and e.memory
        self.has_modrm = name not in NO_OPERANDS
        self.x87 = bool(MMX_OPERAND.search(e.text)) or name == "emms"


def in_part(e):
    if e.text is None or not wanted(e):
        return False
    name = name_of(e)
    return not FLOATING_POINT.match(name) and name not in GENERAL and (
        name in NO_OPERANDS or bool(VECTOR_OPERAND.search(e.text)))


def forms_of(space_name, group=MAIN):
    """The forms of a space that belong to a group."""
    space, mode = SPACES[space_name]
    forms = {}
    for e in survey(space(), mode):
        if not in_part(e):
            continue
        name = name_of(e)
        key = e.key() + (name,)
        if key not in forms:
            forms[key] = Form(e, name)
        form = forms[key]
        form.regs.add(e.reg)
        form.rms.add(e.rm)
        form.vvvv |= bool(e.vvvv)
        form.unmasked |= not e.mask
        form.masked |= bool(e.mask)
        form.zeroing |= bool(e.zero)
    disassemble = Disassembler(mode)
    for form in forms.values():
        e = form.first
        if e.space == "evex" and e.memory:
            # the probe's displacement is an uncompressed 0x40: LLVM prints it scaled
            text, _size = disassemble(e.code + b"\xf4" * 12)
            form.displacement_unit = int(re.search(r"\+ (\d+)\]", text).group(1)) // 0x40
    return [form for form in forms.values() if group_of(form) == group]


class Row:
    """One instruction, the registers it needs for its addresses, and a seed."""

    __slots__ = ("name", "compat", "code", "gprs", "shaped", "x87", "seed", "states", "results")

    def header(self):
        flags = (ROW_COMPAT32 if self.compat else 0) | (ROW_X87 if self.x87 else 0) | \
            len(self.gprs) << ROW_GPRS_SHIFT | (ROW_SHAPED if self.shaped else 0)
        out = bytes([len(self.code)]) + self.code + bytes([flags])
        for register, value in sorted(self.gprs.items()):
            out += struct.pack("<Bi", register, value)
        if self.shaped:
            out += bytes(self.shaped)
        return out + struct.pack("<IB", self.seed, self.states)


def related_registers(rng, limit):
    """reg, vvvv and rm: any, with each pair equal often enough to try every overlap."""
    def register():
        # half the time a low one, which is all an opmask or MMX operand can name
        return rng.below(limit) if rng.chance(1, 2) else rng.below(8)
    reg, vvvv, rm = register(), register(), register()
    relation = rng.below(12)
    if relation == 0:
        vvvv = reg
    elif relation == 1:
        rm = reg
    elif relation == 2:
        rm = vvvv
    elif relation == 3:
        rm = vvvv = reg
    return reg, vvvv, rm


def make_row(form, rng, compat, states, immediate=None):
    e = form.first
    evex = e.space == "evex"
    row = Row()
    row.name, row.compat, row.states = form.name, compat, states
    row.gprs, row.shaped, row.x87 = {}, None, form.x87
    limit = 8 if compat else 32 if evex else 16
    reg, vvvv, rm = related_registers(rng, limit)
    if len(form.regs) < 8 and (e.space != "evex" or len(form.regs) > 1 or
                               e.map == MAP_0F and e.op in (0x71, 0x72, 0x73)):
        reg = rng.choice(sorted(form.regs))
    if len(form.rms) > 1:
        rm = rng.choice(sorted(form.rms))
    x = b = index_high = 0
    if not form.has_modrm:
        tail = b""
    elif not e.memory:
        b, x = rm >> 3 & 1, rm >> 4 & 1
        tail = bytes([0xC0 | (reg & 7) << 3 | rm & 7])
        if e.map == MAP_0F and e.op in SHIFT_BY_REGISTER and rng.chance(1, 2):
            row.shaped = (rm, SHAPE_COUNT)
        elif rng.chance(1, 8):
            row.shaped = (rm, SHAPE_SMALL)
        if e.op == MASKMOV and e.map == MAP_0F:
            row.gprs[RDI] = WINDOW + rng.below(WINDOW_BYTES - 16)
    else:
        tail, x, b, index_high = memory_operand(form, row, reg, rng, compat)
    if form.name == "movdir64b":
        # reg is the address of the destination, a #GP unless it is aligned
        row.gprs[reg] = WINDOW + rng.below(WINDOW_BYTES // 64) * 64 + 8 * rng.chance(1, 8)
    if not form.vvvv:
        vvvv = 0
    # a row has room for three registers
    if STRING_WITH_LENGTHS.match(form.name) and len(row.gprs) < 2 and \
            not {RAX, RDX} & set(row.gprs) and rng.chance(3, 4):
        row.gprs[RAX] = rng.below(44) - 22
        row.gprs[RDX] = rng.below(44) - 22
    if e.space == "legacy":
        rex = 0x40 | e.w << 3 | (reg >> 3 & 1) << 2 | x << 1 | b
        head = e.pp + (bytes([rex]) if rex != 0x40 else b"") + MAP_BYTES[e.map] + bytes([e.op])
    elif e.space == "vex":
        if e.map == 1 and not e.w and not x and not b and rng.chance(1, 2):
            head = bytes([0xC5, (~(reg >> 3) & 1) << 7 | (~vvvv & 15) << 3 | e.length << 2 | e.pp,
                          e.op])
        else:
            head = vex_prefix(reg >> 3 & 1, x, b, e.map, e.w, vvvv, e.length, e.pp) + bytes([e.op])
    else:
        mask = zero = 0
        if form.masked and (not form.unmasked or rng.chance(2, 3)):
            mask = rng.below(7) + 1
            zero = int(form.zeroing and rng.chance(1, 2))
        if form.vsib:
            vvvv = index_high << 4
        head = evex_prefix(reg, x, b, e.map, e.w, vvvv, e.length, e.pp, mask, zero,
                           e.broadcast) + bytes([e.op])
    row.code = head + tail
    for at in range(form.immediate_bytes):
        row.code += bytes([rng.below(256) if immediate is None or at else immediate])
    row.seed = rng.next() & 0xFFFFFFFF
    return row


def memory_operand(form, row, reg, rng, compat):
    """(ModRM and the rest, X, B, bit 4 of a vector index) for an address in the window."""
    e = form.first
    registers = 8 if compat else 16
    displacement_size = rng.choice([0, 1, 1, 4])
    unit = form.displacement_unit
    if displacement_size == 1:
        encoded = rng.choice([-128, -1, 0, 1, 127, rng.below(256) - 128, rng.below(256) - 128])
        displacement = encoded * unit
    elif displacement_size == 4:
        encoded = displacement = rng.below(0x10000) - 0x8000
    else:
        encoded = displacement = 0
    encoded = (encoded % (1 << 8 * displacement_size)).to_bytes(displacement_size, "little")
    mod = {0: 0, 1: 1, 4: 2}[displacement_size]
    if form.vsib:
        address = MIDDLE + rng.below(120) - 60
        base = rng.below(registers)
        while base & 7 == RBP and displacement_size == 0:
            base = rng.below(registers)
        index = rng.below(8 if compat else 32 if e.space == "evex" else 16)
        quad = e.op & 1
        row.shaped = (index, SHAPE_DWORD_INDICES if not quad else
                      SHAPE_QWORD_INDICES_WILD if compat and rng.chance(1, 2) else
                      SHAPE_QWORD_INDICES)
        row.gprs[base] = address - displacement
        sib = rng.below(4) << 6 | (index & 7) << 3 | base & 7
        return bytes([mod << 6 | (reg & 7) << 3 | 4, sib]) + encoded, index >> 3 & 1, base >> 3, \
            index >> 4
    # mostly aligned: a misaligned legacy operand is only a #GP
    aligned = rng.chance(7, 8) if e.space == "legacy" else rng.chance(1, 2)
    if aligned:
        address = WINDOW + 16 * rng.below((WINDOW_BYTES - 64) // 16 + 1)
    elif rng.chance(1, 2):
        address = MIDDLE - rng.below(64)  # across the page boundary
    else:
        address = WINDOW + rng.below(WINDOW_BYTES - 64 + 1)
    shape = rng.below(10)
    if shape == 0:
        absolute = address.to_bytes(4, "little")
        if compat:
            return bytes([(reg & 7) << 3 | 5]) + absolute, 0, 0, 0
        return bytes([(reg & 7) << 3 | 4, 0x25]) + absolute, 0, 0, 0
    base = rng.below(registers)
    while base & 7 == RBP and displacement_size == 0:
        base = rng.below(registers)
    if shape < 6 and base & 7 != RSP:
        row.gprs[base] = address - displacement
        return bytes([mod << 6 | (reg & 7) << 3 | base & 7]) + encoded, 0, base >> 3, 0
    index = rng.below(registers)
    while index == base:
        index = rng.below(registers)
    scale = rng.below(4)
    if index != RSP:  # which means no index
        value = rng.choice([0, 1, -1, rng.below(0x2000) - 0x1000])
        row.gprs[index] = value
        displacement += value << scale
    row.gprs[base] = address - displacement
    sib = scale << 6 | (index & 7) << 3 | base & 7
    return bytes([mod << 6 | (reg & 7) << 3 | 4, sib]) + encoded, index >> 3, base >> 3, 0


def recorder_path():
    os.makedirs(BUILD, exist_ok=True)
    binary = os.path.join(BUILD, "vector_runner")
    sources = [os.path.join(HERE, "vector_runner.c"), os.path.join(HERE, "enter.S")]
    if not os.path.exists(binary) or any(
            os.path.getmtime(s) > os.path.getmtime(binary) for s in sources):
        subprocess.run(["gcc", "-O2", "-mavx512f", "-fno-stack-protector", "-Wall", "-Wextra",
                        "-fPIE", "-pie", "-o", binary, *sources], check=True)
    return binary


def run_rows(rows):
    """Records every row; returns the status of each and sets the results of the good ones."""
    recorder_path()

    def run(part):
        done = subprocess.run([recorder_path()], input=b"".join(row.header() for row in part),
                              capture_output=True)
        if done.returncode != 0:
            sys.exit(f"vector_runner failed ({done.returncode}): {done.stderr.decode()}")
        at, statuses = 0, []
        for row in part:
            status, length = struct.unpack_from("<BI", done.stdout, at)
            at += 5
            row.results = done.stdout[at:at + length]
            at += length
            statuses.append(status)
        if at != len(done.stdout):
            sys.exit("vector_runner output length mismatch")
        return statuses

    size = len(rows) // RECORDERS + 1
    with ThreadPoolExecutor(RECORDERS) as pool:
        parts = pool.map(run, [rows[at:at + size] for at in range(0, len(rows), size)])
        return [status for part in parts for status in part]


def fulfil(wishes, rng, compat, report=True):
    """A recorded row for each wish, a (form, states, immediate); operands the host refuses are
    drawn again."""
    made = [None] * len(wishes)
    pending = list(range(len(wishes)))
    refusals = {}
    for _round in range(60):
        if not pending:
            break
        rows = [make_row(wishes[at][0], rng, compat, *wishes[at][1:]) for at in pending]
        for at, row, status in zip(pending, rows, run_rows(rows)):
            if status == 0:
                made[at] = row
            else:
                refusals[at] = status
        pending = [at for at in pending if made[at] is None]
    if report:
        missing = collections.Counter((wishes[at][0].name, wishes[at][0].first.code.hex(),
                                       refusals[at]) for at in pending)
        for (name, code, status), count in sorted(missing.items()):
            print(f"  no operands for {name} ({code}): {REJECTED.get(status, status)}, {count} rows")
    return [row for row in made if row is not None]


def volume(forms, rng, compat, rows, states):
    return fulfil([(form, states, None) for form in forms for _ in range(rows)], rng, compat)


def immediates(forms, rng, compat, states, every_form):
    """All 256 immediates of each instruction that uses them all: for every form of it, or with the
    legacy, VEX and EVEX forms of one operation taking turns."""
    by_name = collections.OrderedDict()
    for form in forms:
        if form.immediate_bytes == 1 and FULL_IMMEDIATE.match(form.name):
            by_name.setdefault(form.name.removeprefix("v"), []).append(form)
    wishes = []
    for group in by_name.values():
        # Steps through the group by a number with no divisor in common, so that neighbouring
        # immediates get different lengths and operands.
        step = next(n for n in range(len(group) * 5 // 8 + 1, len(group) * 2 + 2)
                    if math.gcd(n, len(group)) == 1)
        for immediate in range(256):
            turns = group if every_form else [group[immediate * step % len(group)]]
            wishes.extend((form, states, immediate) for form in turns)
    return fulfil(wishes, rng, compat)


def file_bytes(rows):
    """The processor, and a section per mnemonic, in order."""
    sections = {}
    for row in rows:
        sections.setdefault(row.name, []).append(row)
    out = bytearray(MAGIC + bytes(host()) + struct.pack("<H", len(sections)))
    for name, group in sorted(sections.items()):
        body = b"".join(row.header() + row.results for row in group)
        out += bytes([len(name)]) + name.encode() + struct.pack("<II", len(group), len(body)) + body
    return bytes(out)


COMMITTED_SEED = 0x7EC7
# Rows for each form, by space; two states for each row.
COMMITTED_ROWS = {"legacy64": 5, "legacy32": 3, "vex64": 5, "vex32": 2, "evex64": 7, "evex32": 2}
COMMITTED_STATES = 2
# How many times that for the few forms of ADDED_FEATURES.
ADDED_MORE = 4


def found_rows():
    """The rows of vector_found.txt: the mnemonic and the row up to its results, in hexadecimal."""
    rows = []
    with open(FOUND) as f:
        for line in f:
            line = line.split("#", 1)[0].split()
            if line:
                rows.append(parse_header(line[0], bytes.fromhex(line[1])))
    for row, status in zip(rows, run_rows(rows)):
        if status:
            sys.exit(f"{row.name} {row.code.hex()} in {FOUND}: {REJECTED.get(status, status)}")
    return rows


def parse_header(name, data):
    row = Row()
    row.name = name
    length = data[0]
    row.code = data[1:1 + length]
    at = 1 + length
    flags = data[at]
    at += 1
    row.compat, row.x87 = bool(flags & ROW_COMPAT32), bool(flags & ROW_X87)
    row.gprs = {}
    for _ in range(flags >> ROW_GPRS_SHIFT & 3):
        register, value = struct.unpack_from("<Bi", data, at)
        row.gprs[register] = value
        at += 5
    row.shaped = None
    if flags & ROW_SHAPED:
        row.shaped = tuple(data[at:at + 2])
        at += 2
    row.seed, row.states = struct.unpack_from("<IB", data, at)
    if at + 5 != len(data):
        sys.exit(f"{name}: a row of {len(data)} bytes, expected {at + 5}")
    return row


SIZES = (0, 1, 2, 4, 8, 16, 32, 64)


def skip_result(data, at):
    """The offset after the result at `at`."""
    has = data[at + 1]
    at += 2
    if has & 1:
        count, at = data[at], at + 1
        for _ in range(count):
            form = data[at + 1]
            at += 2
            if form == 0x10:
                at += 2 + 4 * int.from_bytes(data[at:at + 2], "little").bit_count()
            else:
                at += SIZES[form & 7]
    for part in (2, 4):
        if has & part:
            count, at = data[at], at + 1
            for _ in range(count):
                at += 2 + SIZES[data[at + 1]]
    if has & 8:
        at += 2
    if has & 0x10:
        count, at = data[at], at + 1
        for _ in range(count):
            at += 3 + data[at + 2]
    if has & 0x20:
        at += 6 + 10 * data[at + 5].bit_count()
    return at


def rows_in(data):
    """(mnemonic, code, whether it is 32-bit code, number of cases) for each row of a file."""
    at = HOST_END
    (count,) = struct.unpack_from("<H", data, at)
    at += 2
    for _ in range(count):
        name = data[at + 1:at + 1 + data[at]].decode()
        at += 1 + data[at]
        rows, size = struct.unpack_from("<II", data, at)
        at += 8
        end = at + size
        for _ in range(rows):
            code = data[at + 1:at + 1 + data[at]]
            at += 1 + data[at]
            flags = data[at]
            at += 1 + 5 * (flags >> ROW_GPRS_SHIFT & 3) + (2 if flags & ROW_SHAPED else 0)
            states = data[at + 4]
            at += 5
            for _ in range(states):
                at = skip_result(data, at)
            yield name, code, bool(flags & ROW_COMPAT32), states
        if at != end:
            sys.exit(f"{name}: the rows do not fill their section")


def committed_files(group):
    one_file = None if group == MAIN else f"vector_{group}"
    files = {"vector_found": found_rows()} if group == MAIN else {}
    with_immediates = []
    for number, (name, count) in enumerate(COMMITTED_ROWS.items()):
        forms = forms_of(name, group)
        compat = SPACES[name][1] == MODE_COMPAT32
        if group == ADDED:
            count *= ADDED_MORE
        files.setdefault(one_file or "vector_" + name.rstrip("0123456789"), []).extend(
            volume(forms, Rng(COMMITTED_SEED + number), compat, count, COMMITTED_STATES))
        if not compat:
            with_immediates += forms
    files.setdefault(one_file or "vector_immediates", []).extend(
        immediates(with_immediates, Rng(COMMITTED_SEED - 1), False, 1, False))
    return {name: file_bytes(rows) for name, rows in files.items()}, files


def record(check, group):
    before = processor()
    print(f"on {before}")
    data, files = committed_files(group)
    if processor() != before:
        sys.exit("the processor changed during the recording")
    if not check:
        provenance.claim([f"{name}.bin" for name in data])
    recorded_on = provenance.load()["files"]
    different = []
    for name, contents in data.items():
        path = os.path.join(OUT, "data", f"{name}.bin")
        rows = files[name]
        print(f"{name}: {len(rows)} rows, {sum(row.states for row in rows)} cases, "
              f"{len({row.name for row in rows})} mnemonics, {len(contents)} bytes")
        if check:
            with open(path, "rb") as f:
                committed = f.read()
            if committed[HOST_END:] != contents[HOST_END:]:
                different.append(name)
            if recorded_on[f"{name}.bin"] != before:
                print(f"  recorded on {recorded_on[f'{name}.bin']}, which is another processor")
            continue
        with open(path, "wb") as f:
            f.write(contents)
    if different:
        sys.exit(f"differs from the committed file: {', '.join(different)}")


def hunt(options):
    first, _, last = options.seeds.partition("-")
    only = re.compile(options.only)
    spaces = {name: [form for form in forms_of(name, options.group) if only.match(form.name)]
              for name in options.space or SPACES}
    os.makedirs(HUNT, exist_ok=True)
    print(f"on {processor()}")
    cases = failed = 0
    for seed in range(int(first), int(last or first) + 1):
        for number, (name, forms) in enumerate(spaces.items()):
            compat = SPACES[name][1] == MODE_COMPAT32
            rng = Rng(seed << 32 | number)
            if options.immediates:
                rows = immediates(forms, rng, compat, options.states, True)
            else:
                rows = volume(forms, rng, compat, options.rows, options.states)
            path = os.path.join(HUNT, f"vector-{name}-{seed}.bin")
            with open(path, "wb") as f:
                f.write(file_bytes(rows))
            count = sum(row.states for row in rows)
            print(f"{name} seed {seed}: {len(rows)} rows, {count} cases", flush=True)
            cases += count
            command = [options.test] if options.test else \
                ["cargo", "test", "--release", "-p", "uemulator", "--lib", "--"]
            done = subprocess.run(
                command + ["--ignored", "--nocapture", "--exact",
                           "cpu::hwcorpus::vector::replay_file"], cwd=REPO, check=False,
                env={**os.environ, "UEMULATOR_HWCORPUS_HUNT": path,
                     "UEMULATOR_HWCORPUS_SHOWN": str(options.shown)}, capture_output=True, text=True)
            if done.returncode == 0 and "0 failed cases" in done.stdout:
                os.remove(path)
            else:
                failed += 1
                print(done.stdout, done.stderr[-2000:], path, flush=True)
    print(f"{cases} cases, {failed} files with a failure")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["record", "check", "hunt"])
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--rows", type=int, default=20, help="rows for each form")
    parser.add_argument("--states", type=int, default=4, help="starting states for each row")
    parser.add_argument("--space", action="append", choices=SPACES)
    parser.add_argument("--only", default="", help="regular expression over mnemonics")
    parser.add_argument("--immediates", action="store_true",
                        help="all 256 immediates of every form instead of random ones")
    parser.add_argument("--hidden", dest="group", action="store_const", const=HIDDEN, default=MAIN,
                        help="the forms that need a feature of HIDDEN_FEATURES")
    parser.add_argument("--added", dest="group", action="store_const", const=ADDED,
                        help="the forms that need a feature of ADDED_FEATURES")
    parser.add_argument("--shown", type=int, default=1, help="failures printed per mnemonic")
    parser.add_argument("--test", help="a test binary to run instead of cargo test")
    options = parser.parse_args()
    if options.command == "hunt":
        hunt(options)
    else:
        record(options.command == "check", options.group)


if __name__ == "__main__":
    main()
