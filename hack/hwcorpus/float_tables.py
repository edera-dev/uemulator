#!/usr/bin/env python3
"""Floating-point functions as tables: what one operation answers, with its flags, for a set of
operands in every rounding, DAZ and FTZ (or x87 precision) mode, and the instruction forms that
all gave exactly that on this host.

    python3 hack/hwcorpus/float_tables.py record            # write the committed files again
    python3 hack/hwcorpus/float_tables.py check             # record and compare with them
    python3 hack/hwcorpus/float_tables.py hunt --seed N [--scale K] [--only REGEX] [--test BINARY]

`hunt` records fresh random operands, K times as many, and replays them on the emulator. The file
format (HWO1) is in docs/spec/hardware-corpus-format.md; the replay is float_tables.rs.
"""

import argparse
import os
import re
import struct
import subprocess
import sys

import numpy as np

from hwcorpus import BUILD, HERE, OUT, REPO, Case, Rng, assemble
import provenance

AREA_BYTES = 0x20000
STRIDE = 64
BATCH, SINGLE = 0, 1
# Cases a stub handles in one run: a multiple of every number of lanes.
MAX_CHUNK = 8192

STATUS_NONE, STATUS_MXCSR, STATUS_FSW = 0, 1, 2
MXCSR_FLAGS = 0x3F
FSW_TOP = 0x3800

SINK_VECTOR, SINK_MASK, SINK_INTEGER, SINK_FLAGS = 0, 1, 2, 3
FAULTED = 0x40
NO_ROUNDING = 0xFF
# Kinds of literal in a stream.
RAW, VARINT = 0, 1
NO_REFERENCE = 0xFF

MASKED = 0x1F80
MASK_SHIFT = 7
ROUNDING_SHIFT = 13
FTZ, DAZ = 0x8000, 0x0040


def control(rounding=0, daz=0, ftz=0):
    return MASKED | rounding << ROUNDING_SHIFT | daz * DAZ | ftz * FTZ


ALL_MODES = [control(r, d, f) for r in range(4) for d in range(2) for f in range(2)]
# For what does not round: another rounding mode once, to see that it changes nothing.
FLAT_MODES = [control(0, d, f) for d in range(2) for f in range(2)] + [control(3), control(1, 1, 1)]


class Operands:
    """A product of value lists, then explicit tuples."""

    def __init__(self, sizes, product=(), explicit=()):
        self.sizes = sizes
        self.product = [list(values) for values in product]
        self.explicit = [tuple(row) for row in explicit]
        assert not self.product or len(self.product) == len(sizes)

    def rows(self):
        rows = []
        if self.product:
            rows = [()]
            for values in self.product:
                rows = [row + (value,) for row in rows for value in values]
        return rows + self.explicit

    def columns(self):
        """One (cases, size) byte array per operand."""
        rows = self.rows()
        return [np.frombuffer(b"".join(row[k].to_bytes(size, "little") for row in rows),
                              np.uint8).reshape(len(rows), size)
                for k, size in enumerate(self.sizes)]

    def encode(self):
        out = bytearray([len(self.sizes), *self.sizes])
        for k, size in enumerate(self.sizes):
            values = self.product[k] if self.product else []
            out += struct.pack("<H", len(values))
            for value in values:
                out += value.to_bytes(size, "little")
        out += struct.pack("<I", len(self.explicit))
        for row in self.explicit:
            for size, value in zip(self.sizes, row):
                out += value.to_bytes(size, "little")
        return bytes(out)


class Form:
    """One way to encode the operation. `load`, `body` and `store` are assembly; `lanes` cases go
    through it at once."""

    def __init__(self, name, load, body, store, lanes, sink=SINK_VECTOR, preloaded=None,
                 rounding=NO_ROUNDING, quiet=False, faults=False):
        self.name = name
        self.load, self.body, self.store = load, body, store
        self.lanes = lanes
        self.sink = sink
        # The operand the destination register holds before the instruction.
        self.preloaded = preloaded
        self.rounding = rounding
        self.quiet = quiet  # {sae} or {er}: MXCSR's flags do not change
        self.faults = faults
        self.code = self.single = None


class Table:
    def __init__(self, name, operands, result, forms, modes, status=STATUS_MXCSR,
                 compared=0xFFFF):
        self.name = name
        self.operands = operands
        self.result = result  # bytes per case
        self.forms = forms
        self.modes = modes
        self.status = status
        self.compared = compared
        self.values = self.flags = None
        self.fault_cases = []


def slot(size):
    """Bytes a value takes in memory: an 80-bit one is stored every 16."""
    return 16 if size == 10 else size


# --- running stubs on the host

def runner():
    os.makedirs(BUILD, exist_ok=True)
    source, binary = os.path.join(HERE, "float_runner.c"), os.path.join(BUILD, "float_runner")
    if not os.path.exists(binary) or os.path.getmtime(source) > os.path.getmtime(binary):
        subprocess.run(["gcc", "-O2", "-mavx512f", "-mavx512bw", "-fno-stack-protector", "-Wall",
                        "-Wextra", "-o", binary, source], check=True)
    return subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE)


class Host:
    def __init__(self):
        self.process = runner()

    def request(self, kind, code, count, control_word, arrays, result_bytes, status_bytes,
                extra=b"", reply=None):
        arrays = [bytes(a) for a in arrays] + [b""] * (3 - len(arrays))
        self.process.stdin.write(struct.pack(
            "<9I", kind, len(code), count, control_word, *map(len, arrays), result_bytes,
            status_bytes) + code + b"".join(arrays) + extra)
        self.process.stdin.flush()
        wanted = result_bytes + status_bytes if reply is None else reply
        data = self.process.stdout.read(wanted)
        if len(data) != wanted:
            sys.exit(f"float_runner stopped: {self.process.wait()}")
        return data


def in_slots(column, count):
    """The first `count` values, wrapping around, laid out as a stub reads them."""
    taken = np.take(column, range(count), axis=0, mode="wrap")
    size = column.shape[1]
    if slot(size) != size:
        taken = np.pad(taken, ((0, 0), (0, slot(size) - size)))
    return taken.tobytes()


def chunk_size(table):
    widest = max([slot(size) for size in table.operands.sizes] + [slot(table.result)])
    return min(MAX_CHUNK, AREA_BYTES // widest)


def run_form(host, table, form, columns, control_word):
    """(values, status) of every case; the status is per vector, spread to its cases."""
    cases = len(columns[0])
    values, status = [], []
    step = chunk_size(table)
    for start in range(0, cases, step):
        part = [column[start:start + step] for column in columns]
        count = len(part[0])
        runs = -(-count // form.lanes)
        width = slot(table.result)
        data = host.request(BATCH, form.code, runs, control_word,
                            [in_slots(column, runs * form.lanes) for column in part],
                            runs * form.lanes * width, runs * 4)
        results = np.frombuffer(data, np.uint8, runs * form.lanes * width)
        values.append(results.reshape(-1, width)[:count, :table.result] if width else
                      np.zeros((count, 0), np.uint8))
        status.append(np.frombuffer(data, np.uint32, runs, runs * form.lanes * width))
    return values, status


def lane_flags(flags, lanes, step):
    """What the status of each vector should be, given each case's flags."""
    out = []
    for start in range(0, len(flags), step):
        part = flags[start:start + step]
        runs = -(-len(part) // lanes)
        padded = np.take(part, range(runs * lanes), mode="wrap").reshape(runs, lanes)
        out.append(np.bitwise_or.reduce(padded, axis=1))
    return out


def normalized(table, status):
    if table.status == STATUS_MXCSR:
        return status & MXCSR_FLAGS
    if table.status == STATUS_FSW:
        return status & (0xFFFF ^ FSW_TOP)
    return status * 0


def record(host, table):
    """Fills in the table from its forms: one with a single lane gives the flags of each case, and
    every other has to agree with it."""
    columns = table.operands.columns()
    first = next(form for form in table.forms if form.lanes == 1 and not form.quiet)
    step = chunk_size(table)
    table.values, table.flags = [], []
    for control_word in table.modes:
        values, status = run_form(host, table, first, columns, control_word)
        table.values.append(np.concatenate(values))
        table.flags.append(normalized(table, np.concatenate(status)))
    problems = []
    for form in table.forms:
        for control_word in table.modes:
            mode = expected_mode(table, form, control_word)
            values, status = run_form(host, table, form, columns, control_word)
            values = np.concatenate(values)
            wrong = np.flatnonzero((values != table.values[mode]).any(axis=1))
            wanted = lane_flags(table.flags[mode] * (not form.quiet), form.lanes, step)
            wrong_flags = np.flatnonzero(np.concatenate(wanted)
                                         != normalized(table, np.concatenate(status)))
            if len(wrong) or len(wrong_flags):
                at = wrong[0] if len(wrong) else wrong_flags[0] * form.lanes
                problems.append(
                    f"{table.name}: {form.name} in mode {control_word:#x} is another function "
                    f"({len(wrong)} values, {len(wrong_flags)} flags), as at "
                    + " ".join(column[at][::-1].tobytes().hex() for column in columns)
                    + f": {values[at][::-1].tobytes().hex()} "
                    f"not {table.values[mode][at][::-1].tobytes().hex()}")
                break
    return problems


def expected_mode(table, form, control_word):
    if form.rounding != NO_ROUNDING:
        control_word = control_word & ~(3 << ROUNDING_SHIFT) | form.rounding << ROUNDING_SHIFT
    return table.modes.index(control_word)


def gather(column, indices):
    """One STRIDE-sized slot per run, holding its lanes."""
    runs, lanes = indices.shape
    size = column.shape[1]
    out = np.zeros((runs, STRIDE), np.uint8)
    out[:, :lanes * size] = column[indices].reshape(runs, lanes * size)
    return out.tobytes()


def record_faults(host, table, form, rng, count):
    """Runs the form with exceptions unmasked. A vector's lanes are cases `start`, `start +
    stride`, ... of the table; what is kept is the flags and whether it faulted, because the
    rest is known: the destination is as it was after a fault, and the table's value without."""
    columns = table.operands.columns()
    cases = len(columns[0])
    chosen = []
    for _ in range(count):
        pick = rng.below(4)
        unmasked = 0x3F if pick == 0 else rng.next() & 0x3F if pick == 1 else 1 << rng.below(6)
        chosen.append((rng.below(cases), rng.below(min(cases, 0xFFFF)), rng.below(len(table.modes)),
                       0x3F & ~unmasked))
    for at in range(0, count, AREA_BYTES // STRIDE):
        batch = chosen[at:at + AREA_BYTES // STRIDE]
        indices = np.array([[(start + lane * stride) % cases for lane in range(form.lanes)]
                            for start, stride, _, _ in batch])
        words = [table.modes[mode] & ~MASKED | masks << MASK_SHIFT for _, _, mode, masks in batch]
        data = host.request(SINGLE, form.single, len(batch), 0,
                            [gather(column, indices) for column in columns], 0, 0,
                            struct.pack(f"<{len(words)}I", *words), 96 * len(batch))
        for run, (start, stride, mode, masks) in enumerate(batch):
            vector, mxcsr = struct.unpack_from("<II", data, 96 * run)
            assert vector in (0, 19), (table.name, form.name, vector)
            after = data[96 * run + 8:96 * run + 96]
            if vector:
                want = unchanged(table, form, columns, indices[run])
            else:
                mode = expected_mode(table, form, table.modes[mode])
                want = result(table, form, mode, indices[run])
            have = sink(form, after, len(want))
            if have != want:
                sys.exit(f"{table.name}: {form.name} masks {masks:#x} mode {words[run]:#x} "
                         f"{'faulted' if vector else 'ran'}: {have.hex()} not {want.hex()}")
            table.fault_cases.append((form, start, stride, chosen[at + run][2], masks,
                                      mxcsr & MXCSR_FLAGS | (FAULTED if vector else 0)))


PATTERN = b"\xa5"


def unchanged(table, form, columns, indices):
    if form.sink == SINK_FLAGS:
        return b"\x00\x46"  # ZF, PF and the bit that is always set
    if form.sink != SINK_VECTOR:
        return PATTERN * 8
    if form.preloaded is None:
        return PATTERN * 64
    return columns[form.preloaded][indices].tobytes().ljust(64, b"\0")


def result(table, form, mode, indices):
    values = table.values[mode][indices]
    if form.sink == SINK_MASK:
        bits = sum(1 << lane for lane, value in enumerate(values) if value.any())
        return bits.to_bytes(8, "little")
    return values.tobytes()


def sink(form, after, size):
    if form.sink == SINK_VECTOR:
        return after[:size]
    rax, k1, rflags = struct.unpack_from("<QQQ", after, 64)
    if form.sink == SINK_MASK:
        return k1.to_bytes(8, "little")
    if form.sink == SINK_INTEGER:
        return rax.to_bytes(8, "little")[:size]
    return bytes([rflags >> 11 & 1, rflags & 0xFF])


# --- the file

def varint(value):
    out = bytearray()
    while value >= 0x80:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def zigzag(difference, size):
    """A difference modulo 2^(8 size), small ones of either sign first."""
    width = 8 * size
    difference &= (1 << width) - 1
    if difference >> width - 1:
        return ((1 << width) - difference << 1) - 1
    return difference << 1


def encode_stream(table, mode, reference):
    """The cases of one mode that differ from the reference mode's (from zero without one)."""
    values, flags = table.values[mode], table.flags[mode]
    if reference == NO_REFERENCE:
        old_values, old_flags = np.zeros_like(values), np.zeros_like(flags)
    else:
        old_values, old_flags = table.values[reference], table.flags[reference]
    differs = np.flatnonzero((values != old_values).any(axis=1) | (flags != old_flags))
    kinds = {}
    for kind in (RAW, VARINT):
        out = bytearray()
        last = 0
        for at in differs.tolist():
            out += varint(at - last)
            last = at + 1
            change = int(flags[at]) ^ int(old_flags[at])
            if kind == RAW:
                out += varint(change) + values[at].tobytes()
                continue
            new = int.from_bytes(values[at].tobytes(), "little")
            old = int.from_bytes(old_values[at].tobytes(), "little")
            difference = zigzag(new - old, table.result) if table.result else 0
            out += varint(difference << 1 | (change != 0))
            if change:
                out += varint(change)
        kinds[kind] = bytes(out)
    kind = min(kinds, key=lambda kind: len(kinds[kind]))
    return struct.pack("<BBII", reference, kind, len(differs), len(kinds[kind])) + kinds[kind]


def best_stream(table, mode):
    def distance(reference):
        return int(((table.values[mode] != table.values[reference]).any(axis=1)
                    | (table.flags[mode] != table.flags[reference])).sum())
    references = sorted(range(mode), key=distance)[:1] + ([NO_REFERENCE] if mode < 1 else [])
    return min((encode_stream(table, mode, r) for r in references), key=len)


def short(text):
    data = text.encode()
    return bytes([len(data)]) + data


def encode(tables):
    """The whole file. Operand sets are shared by the tables that use the same one."""
    sets, set_index = [], {}
    codes = bytearray()
    for table in tables:
        data = table.operands.encode()
        if data not in set_index:
            set_index[data] = len(sets)
            sets.append(data)
        body = bytearray()
        body += struct.pack("<HBBH", set_index[data], table.result, table.status, table.compared)
        body += struct.pack("<B", len(table.modes)) + struct.pack(f"<{len(table.modes)}I", *table.modes)
        body += struct.pack("<H", len(table.forms))
        for form in table.forms:
            body += short(form.name) + struct.pack("<H", len(form.code)) + form.code
            body += struct.pack("<BBB", form.lanes, form.rounding, form.quiet)
        for mode in range(len(table.modes)):
            body += best_stream(table, mode)
        groups = {}
        for form, *case in table.fault_cases:
            groups.setdefault(form.name, (form, []))[1].append(case)
        body += struct.pack("<H", len(groups))
        for form, cases in groups.values():
            preloaded = NO_REFERENCE if form.preloaded is None else form.preloaded
            body += struct.pack("<HBBH", table.forms.index(form), form.sink, preloaded,
                                len(form.single)) + form.single
            body += struct.pack("<H", len(cases))
            for case in cases:
                body += struct.pack("<HHBBB", *case)
        codes += short(table.name) + struct.pack("<I", len(body)) + body
    out = bytearray(b"HWO1") + struct.pack("<H", len(sets))
    for data in sets:
        out += struct.pack("<I", len(data)) + data
    return bytes(out + struct.pack("<H", len(tables)) + codes)


# --- stubs

POINTERS = ("rsi", "rdx", "rcx")


def assemble_forms(tables):
    snippets = []
    for table in tables:
        for form in table.forms:
            steps = [f"add {pointer}, {form.lanes * slot(size)}"
                     for pointer, size in zip(POINTERS, table.operands.sizes)]
            if table.result:
                steps.append(f"add rdi, {form.lanes * slot(table.result)}")
            if table.status == STATUS_FSW:
                # The body has fnstsw itself, before it stores the result.
                lines = ["{L}again:", "fninit", "fldcw word ptr [r8]", form.load, form.body, form.store]
            else:
                lines = ["{L}again:", form.load, "ldmxcsr dword ptr [r8]", form.body,
                         "stmxcsr dword ptr [rbx]", form.store]
            lines += [*steps, "add rbx, 4", "dec r9", "jnz {L}again"]
            batch = Case(form.name, "\n".join(line for line in lines if line), 0)
            snippets.append(batch)
            single = None
            if form.faults:
                single = Case(form.name, "\n".join(
                    [form.load, "ldmxcsr dword ptr [r8]", form.body]), 0)
                snippets.append(single)
            form.cases = batch, single
    before = len(snippets)
    assemble(snippets)
    assert len(snippets) == before, "the assembler refused a form"
    for table in tables:
        for form in table.forms:
            batch, single = form.cases
            form.code = batch.code
            form.single = single.code if single else None


def generate(tables, faults, seed=7):
    """Assembles, records and checks; `faults` cases for each form that has them."""
    assemble_forms(tables)
    host = Host()
    rng = Rng(seed)
    problems = []
    for table in tables:
        problems += record(host, table)
    if problems:
        sys.exit("\n".join(problems))
    for table in tables:
        for form in table.forms:
            if form.faults:
                record_faults(host, table, form, rng, faults)


def main():
    import float_operations
    import float_x87
    files = {**float_operations.FILES, **float_x87.FILES}
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["record", "check", "hunt"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--only", default="")
    parser.add_argument("--file", choices=files, action="append")
    parser.add_argument("--faults", type=int, default=2000, help="with exceptions unmasked, per form")
    parser.add_argument("--test", help="a test binary to run instead of cargo test")
    parser.add_argument("--output", help="write here, and replay nothing")
    options = parser.parse_args()
    hunting = options.command == "hunt"
    changed = False
    for name in options.file or files:
        make, faults = files[name]
        tables = make(options.seed, options.scale) if hunting else make()
        tables = [table for table in tables if re.match(options.only, table.name)]
        if not tables:
            continue
        generate(tables, options.faults if hunting else faults, options.seed if hunting else 7)
        data = encode(tables)
        cases = sum(table.values[0].shape[0] * len(table.modes) for table in tables)
        print(f"{name}: {len(tables)} tables, {sum(len(t.forms) for t in tables)} forms, "
              f"{cases} results, {sum(len(t.fault_cases) for t in tables)} unmasked, "
              f"{len(data)} bytes", flush=True)
        committed = os.path.join(OUT, "data", f"{name}.bin")
        if options.command == "check":
            with open(committed, "rb") as f:
                same = f.read() == data
            print(f"{name}: {'the same' if same else 'DIFFERENT'}")
            changed |= not same
            continue
        path = committed
        if hunting:
            path = os.path.join(options.output or os.path.join(BUILD, "hunt"),
                                f"{name}-{options.seed}.bin")
            os.makedirs(os.path.dirname(path), exist_ok=True)
        else:
            provenance.claim([f"{name}.bin"])
        with open(path, "wb") as f:
            f.write(data)
        if hunting and not options.output:
            command = [options.test] if options.test else \
                ["cargo", "test", "--release", "-p", "uemulator", "--lib", "--"]
            subprocess.run(command + ["--ignored", "--nocapture", "--exact",
                                      "cpu::hwcorpus::float_tables::replay_file"], cwd=REPO,
                           check=False, env={**os.environ, "UEMULATOR_HWCORPUS_HUNT": path})
            os.unlink(path)
    sys.exit(changed)


if __name__ == "__main__":
    main()
