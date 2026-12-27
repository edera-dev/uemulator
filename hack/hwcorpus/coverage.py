#!/usr/bin/env python3
"""What the corpus covers, form by form: every encoding opcode_space.py's survey finds on this host
against the instructions the recorded cases reach.

    python3 hack/hwcorpus/coverage.py            # the tables
    python3 hack/hwcorpus/coverage.py --missing  # and every form without a case, with the reason
    python3 hack/hwcorpus/coverage.py --counts   # what each data file holds; no survey

A form is one opcode with its mandatory prefix, W, vector length, broadcast, register or memory
operand, and ModRM.reg where that selects the instruction. An instruction counts for a case if it
can be reached from the entry by falling through and by direct branches, so what only an indirect
branch reaches is not counted, and an instruction a branch jumps over is. Compiled programs are
looked at in the same way but listed apart: they compare only their end, so their instructions are
exercised rather than tested.
"""

import collections
import glob
import os
import struct
import sys

from hwcorpus import (AF, CF, DF, MODE_COMPAT32, MODE_USER64, OF, OUT, OVERRIDE_MODE, PF, SF, ZF)
from opcode_space import (LOCK, MAP_0F, MAP_0F38, MAP_0F3A, MAP_1BYTE, Disassembler, evex_space,
                          exists, legacy_space, survey, vex_space)
import sweep
import vector

PROGRAMS = ("programs", "compiled64", "compiled32")
# Their code starts in a segment of the case's own, much of it 16-bit, which the survey has no
# space for and the case's mode does not say.
OWN_SEGMENTS = ("code16", "segments")
FLAG_NAMES = [("CF", CF), ("PF", PF), ("AF", AF), ("ZF", ZF), ("SF", SF), ("OF", OF)]
MODE_NAMES = {MODE_USER64: "64-bit", MODE_COMPAT32: "32-bit"}
MAX_INSN_BYTES = 15
OP_JMP, OP_JMP_SHORT, OP_CALL, OP_JCC, OP_LOOP, OP_JCC_NEAR = 0xE9, 0xEB, 0xE8, 0x70, 0xE0, 0x80
STOP_NAMES = {0: "halted", 1: "faulted"}
OUTCOMES = ["undefined", "defined", "not compared"]


class Record:
    __slots__ = ("name", "source", "code", "entry", "mode", "flags_mask", "stop")


def read_corpus(data):
    """(blobs, [Record]) of an HWC1 file (docs/spec/hardware-corpus-format.md)."""
    at = 4

    def number(form):
        nonlocal at
        values = struct.unpack_from("<" + form, data, at)
        at += struct.calcsize("<" + form)
        return values[0] if len(values) == 1 else values

    def take(size):
        nonlocal at
        at += size
        return data[at - size:at]

    blobs = [take(number("I")) for _ in range(number("I"))]
    records = []
    for _ in range(number("I")):
        r = Record()
        r.name = take(number("H")).decode()
        r.source = take(number("I")).decode()
        blob, r.entry, _seed, overrides = number("IIQB")
        r.code = blobs[blob]
        overrides = dict(number("BQ") for _ in range(overrides))
        # Without an override a case still ran as 64-bit user code.
        r.mode = overrides.get(OVERRIDE_MODE, MODE_USER64)
        r.flags_mask = number("I")
        r.stop = take(number("I"))[0]
        records.append(r)
    if at != len(data):
        raise SystemExit("trailing bytes")
    return blobs, records


def data_files():
    for path in sorted(glob.glob(os.path.join(OUT, "data", "*.bin"))):
        with open(path, "rb") as f:
            yield os.path.basename(path)[:-len(".bin")], f.read()


def is_corpus(data):
    return data[:4] == b"HWC1"


def run_length_counts(data):
    """How often each outcome of opcode_map.py occurs in a file."""
    counts, value, shift = [0, 0, 0], 0, 0
    for byte in data:
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            counts[value & 3] += value >> 2
            value = shift = 0
    return counts


def print_counts():
    """The lines `hwcorpus counts` of the Lean reader prints."""
    total = 0
    for name, data in data_files():
        if is_corpus(data):
            blobs, records = read_corpus(data)
            stops = collections.Counter(STOP_NAMES[r.stop] for r in records)
            total += len(records)
            print(f"{name}: {len(records)} cases, {stops['halted']} halted, "
                  f"{stops['faulted']} faulted, {len(blobs)} blobs")
        elif name.startswith("opcodes_"):
            print(f"{name}: " + ", ".join(
                f"{n} {outcome}" for n, outcome in zip(run_length_counts(data), OUTCOMES)))
        else:
            print(f"{name}: another format")
    print(f"total: {total} cases")


# Opcodes whose ModRM.reg selects the instruction, apart from the EVEX groups and VEX group 17.
GROUPS = {(MAP_1BYTE, op) for op in (*range(0x80, 0x84), 0x8F, 0xC0, 0xC1, 0xC6, 0xC7, *range(0xD0, 0xD4),
                                     *range(0xD8, 0xE0), 0xF6, 0xF7, 0xFE, 0xFF)} | {
    (MAP_0F, op) for op in (0x00, 0x01, 0x18, 0x71, 0x72, 0x73, 0xAE, 0xBA, 0xC7, 0x0D, 0x1E)}
VEX_GROUPS = {(MAP_0F, 0x71), (MAP_0F, 0x72), (MAP_0F, 0x73), (MAP_0F, 0xAE), (MAP_0F38, 0xF3)}


def no_modrm(space, map_, op):
    if space == "legacy":
        return not sweep.legacy_modrm(map_, op)
    return space == "vex" and (map_, op) == (MAP_0F, sweep.EMMS)


def digit_of(space, map_, op, reg):
    if space == "legacy":
        grouped = (map_, op) in GROUPS
    elif space == "vex":
        grouped = (map_, op) in VEX_GROUPS
    else:
        grouped = map_ == 1 and op in (0x71, 0x72, 0x73) or map_ == 2 and op in (0xC6, 0xC7)
    return reg & 7 if grouped else None


def form_of(code, mode):
    """The form of the instruction at the start of `code`, as `survey_form` makes them, or None."""
    compat = mode == MODE_COMPAT32
    at = 0
    pp66 = rep = lock = False
    last_rep = None
    rex = 0
    while at < len(code):
        byte = code[at]
        if byte == 0x66:
            pp66 = True
        elif byte in (0xF2, 0xF3):
            rep, last_rep = True, byte
        elif byte == 0xF0:
            lock = True
        elif not compat and 0x40 <= byte < 0x50:
            rex = byte
            at += 1
            continue
        elif byte not in (0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x67):
            break
        rex = 0
        at += 1
    code = code[at:]
    code += bytes(6)  # a short one never reads past itself
    vector = not compat or code[1] >= 0xC0
    if code[0] in (0xC4, 0xC5) and vector:
        if code[0] == 0xC5:
            map_, w, last, tail = 1, 0, code[1], code[2:]
        else:
            map_, w, last, tail = code[1] & 31, code[2] >> 7, code[2], code[3:]
        op = tail[0]
        modrm = tail[1]
        memory = None if no_modrm("vex", map_, op) else modrm < 0xC0
        return ("vex", map_, op, last & 3, w, last >> 2 & 1, memory, 0,
                digit_of("vex", map_, op, modrm >> 3))
    if code[0] == 0x62 and vector:
        op, modrm = code[4], code[5]
        return ("evex", code[1] & 7, op, code[2] & 3, code[2] >> 7, code[3] >> 5 & 3,
                modrm < 0xC0, code[3] >> 4 & 1,
                digit_of("evex", code[1] & 7, op, modrm >> 3))
    map_ = MAP_1BYTE
    if code[0] == 0x0F:
        map_, code = MAP_0F, code[1:]
        if code[0] in (0x38, 0x3A):
            map_, code = MAP_0F38 if code[0] == 0x38 else MAP_0F3A, code[1:]
    op = code[0]
    modrm = code[1]
    prefix = LOCK if lock else (b"\x66" if pp66 else b"") + (bytes([last_rep]) if rep else b"")
    if no_modrm("legacy", map_, op):
        return ("legacy", map_, op, prefix, rex >> 3 & 1, 0, None, 0, None)
    return ("legacy", map_, op, prefix, rex >> 3 & 1, 0, modrm < 0xC0, 0,
            digit_of("legacy", map_, op, modrm >> 3))


def survey_form(e):
    memory = e.memory
    if no_modrm(e.space, e.map, e.op):
        memory = None
    digit = None if memory is None else digit_of(e.space, e.map, e.op, e.reg)
    return (e.space, e.map, e.op, e.pp, e.w, e.length, memory, e.broadcast, digit)


LEGACY_PREFIX_BYTES = (0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3)


def prefix_bytes(code, compat):
    """How many bytes come before the opcode."""
    at = 0
    while at < len(code) and (code[at] in LEGACY_PREFIX_BYTES or
                              not compat and 0x40 <= code[at] < 0x50):
        at += 1
    return at


def length_of(code, compat, disassemble):
    """The length of the instruction at the start of `code`, or 0. LLVM gives some prefixes (lock,
    rep) as instructions of their own."""
    for at in range(prefix_bytes(code, compat) + 1):
        _text, size = disassemble(code[at:])
        if size > prefix_bytes(code[at:], compat):
            return at + size
    return 0


def branch_target(code, size, compat):
    """(target offset from the start of the instruction or None, whether the next is reached)."""
    at = prefix_bytes(code, compat)
    op = code[at]
    offset = None
    if op in (OP_JMP_SHORT, *range(OP_JCC, OP_JCC + 16), *range(OP_LOOP, OP_LOOP + 4)):
        offset = int.from_bytes(code[size - 1:size], "little", signed=True)
    elif op in (OP_JMP, OP_CALL) or op == 0x0F and OP_JCC_NEAR <= code[at + 1] < OP_JCC_NEAR + 16:
        width = 2 if b"\x66" in code[:at] and compat else 4
        offset = int.from_bytes(code[size - width:size], "little", signed=True)
    # jmp, ret, iret, far jmp, indirect jmp, hlt and ud2 do not go on
    ends = op in (OP_JMP, OP_JMP_SHORT, 0xC2, 0xC3, 0xCA, 0xCB, 0xCF, 0xEA, 0xF4) or \
        size > at + 1 and (op == 0xFF and code[at + 1] >> 3 & 7 in (4, 5) or
                           op == 0x0F and code[at + 1] == 0x0B)
    return None if offset is None else size + offset, not ends


def instructions(code, entry, mode, disassemble):
    """The bytes of each instruction reachable from `entry`."""
    seen, pending, found = set(), [entry], []
    compat = mode == MODE_COMPAT32
    while pending:
        at = pending.pop()
        while 0 <= at < len(code) and at not in seen:
            seen.add(at)
            window = code[at:at + MAX_INSN_BYTES]
            size = length_of(window, compat, disassemble)
            if size == 0:
                # what LLVM does not know is still a form; a case has at most one
                found.append(window)
                break
            found.append(window[:size])
            target, falls_through = branch_target(window, size, compat)
            if target is not None:
                pending.append(at + target)
            if not falls_through:
                break
            at += size
    return found


class Covered:
    """One form's cases."""

    def __init__(self):
        self.categories = collections.Counter()
        self.compared = 0


def corpus_forms():
    """{mode: {form: Covered}} over every HWC1 file."""
    forms = {mode: collections.defaultdict(Covered) for mode in MODE_NAMES}
    disassemblers = {mode: Disassembler(mode) for mode in MODE_NAMES}
    for category, data in data_files():
        if data[:4] == vector.MAGIC:
            for _name, code, compat, cases in vector.rows_in(data):
                mode = MODE_COMPAT32 if compat else MODE_USER64
                covered = forms[mode][form_of(code, mode)]
                covered.categories[category] += cases
                covered.compared |= sum(flag for _flag_name, flag in FLAG_NAMES)
        if not is_corpus(data) or category in OWN_SEGMENTS:
            continue
        seen_programs = set()
        for r in read_corpus(data)[1]:
            if category in PROGRAMS:
                # several cases share an entry
                if (id(r.code), r.entry) in seen_programs:
                    continue
                seen_programs.add((id(r.code), r.entry))
            reached = {form_of(code, r.mode)
                       for code in instructions(r.code, r.entry, r.mode, disassemblers[r.mode])}
            for form in reached:
                covered = forms[r.mode][form]
                covered.categories[category] += 1
                if category not in PROGRAMS:
                    covered.compared |= r.flags_mask
    return forms


INTEL_ONLY = "Intel only"
GAP = "no reason: a gap"


def reason_missing(e):
    """Why no category has a surveyed form, from the rules of sweep.py."""
    if sweep.half_precision(e):
        return INTEL_ONLY
    name = sweep.name_of(e)
    if sweep.NOT_ON_AMD.fullmatch(name):
        return INTEL_ONLY
    if name in sweep.CONTROL:
        return "control flow"
    if name in sweep.NOT_REPRODUCIBLE:
        return "not a function of the state"
    if sweep.STATE_IMAGES.match(name):
        return "state image"
    if sweep.APPROXIMATE.match(name):
        return "approximation"
    if sweep.vendor_specific(e, name):
        return "vendors differ"
    return GAP


SURVEYS = [("legacy", legacy_space, MODE_USER64), ("legacy", legacy_space, MODE_COMPAT32),
           ("VEX", vex_space, MODE_USER64), ("VEX", vex_space, MODE_COMPAT32),
           ("EVEX", evex_space, MODE_USER64), ("EVEX", evex_space, MODE_COMPAT32)]


def surveyed(space, mode):
    """{form: an Encoding the host has}."""
    encodings = space(mode) if space is legacy_space else space()
    forms = {}
    for e in survey(encodings, mode):
        if exists(e):
            forms.setdefault(survey_form(e), e)
    return forms


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    print()


def describe(form, e):
    space, map_, op, pp, w, length, memory, broadcast, digit = form
    prefix = pp.hex() if isinstance(pp, bytes) else ["", "66", "f3", "f2"][pp]
    operand = {None: "", True: " mem", False: " reg"}[memory]
    return (f"{space} {prefix or 'np'} map{map_} {op:02x}{'' if digit is None else f' /{digit}'} "
            f"w{w} l{length}{' b' if broadcast else ''}{operand}: {e.text or 'unnamed'}")


def main():
    if "--counts" in sys.argv[1:]:
        print_counts()
        return
    covered = corpus_forms()
    summary, reasons, by_category = [], {}, collections.defaultdict(collections.Counter)
    flag_rows = []
    missing = []
    never = collections.defaultdict(set)
    unmatched = {mode: set(covered[mode]) for mode in MODE_NAMES}
    for label, space, mode in SURVEYS:
        forms = surveyed(space, mode)
        unmatched[mode] -= set(forms)
        depth = collections.Counter()
        # sweep.py keeps one length and operand kind of each VEX and EVEX opcode in 32-bit code
        sampled = {form[:5] for form, entry in covered[mode].items() if form[0] != "legacy"}
        for form, e in forms.items():
            entry = covered[mode].get(form)
            tested = entry and sum(n for c, n in entry.categories.items() if c not in PROGRAMS)
            if entry:
                for category in entry.categories:
                    by_category[category][label, mode] += 1
            if not tested:
                kind = reason_missing(e)
                if entry:
                    kind = "only in programs"
                elif kind == GAP and form[:5] in sampled:
                    kind = "another length or operand has a case"
                reasons.setdefault(kind, collections.Counter())[label, mode] += 1
                missing.append((MODE_NAMES[mode], kind, describe(form, e)))
                depth["none"] += 1
                continue
            depth["one" if tested == 1 else "few" if tested < 10 else "many"] += 1
            for name, bit in FLAG_NAMES:
                if not entry.compared & bit:
                    never[name, MODE_NAMES[mode]].add(sweep.name_of(e))
        total = len(forms)
        summary.append((label, MODE_NAMES[mode], total, total - depth["none"], depth["none"],
                        depth["one"], depth["few"], depth["many"]))
    columns = [(label, mode) for label, _space, mode in SURVEYS]
    names = [f"{label} {MODE_NAMES[mode]}" for label, mode in columns]
    print("Forms the host has, by how many cases reach them:\n")
    table(["space", "mode", "forms", "covered", "none", "1 case", "2-9", "10 or more"], summary)
    print("Forms no case reaches, by reason:\n")
    table(["reason", *names], [(kind, *(counts[c] for c in columns))
                               for kind, counts in sorted(reasons.items())])
    print("Forms each category reaches:\n")
    table(["category", *names], [(category, *(counts[c] for c in columns))
                                 for category, counts in sorted(by_category.items())])
    print("Flags no case of a covered form compares, by mnemonic:\n")
    for flag, _bit in FLAG_NAMES:
        for mode in MODE_NAMES.values():
            flag_rows.append((flag, mode, len(never[flag, mode]),
                              " ".join(sorted(never[flag, mode])) or "none"))
    table(["flag", "mode", "mnemonics", "which"], flag_rows)
    print("Forms cases reach that the survey does not list, by mode:",
          ", ".join(f"{MODE_NAMES[m]} {len(forms)}" for m, forms in unmatched.items()))
    if "--missing" in sys.argv[1:]:
        print()
        for mode, kind, text in missing:
            print(f"{mode}\t{kind}\t{text}")


if __name__ == "__main__":
    main()
