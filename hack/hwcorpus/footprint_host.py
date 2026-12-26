"""Asks the host what one instruction does with its operand at many addresses, through
footprint.c: the plumbing footprint.py (which bytes are read and written, alignment checks) and
priority.py (which of several faults wins) share, and the file format they write.

An instruction is a `Form`: bytes and a starting state. It is run through `Sweep`s, each a page
layout and a list of positions, a position being a few more overrides of the state. What happened
at each position is an outcome (`describe` in footprint.c); a sweep's outcomes are kept as runs
of equal ones."""

import os
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor

from hwcorpus import BUILD, HERE, SCRATCH

WINDOW = SCRATCH + 0x40000
PAGE = 0x1000
WINDOW_PAGES = 8
BOUNDARY = WINDOW + 2 * PAGE
# A page that every layout maps read-write: where the operands that are not looked at are, and
# the stack.
OTHER = WINDOW + 4 * PAGE
STACK = OTHER + 0x800

NONE, READ, WRITE = 0, 1, 2
FILL_PATTERN, FILL_ZERO = 0, 1
OVERRIDE_K0, OVERRIDE_FSW, OVERRIDE_FTW, OVERRIDE_VECTOR = 30, 38, 39, 64
NO_SLIDE = 0xFF
COMPLETED = 0xFF
# What of an outcome the emulator is not held to, always with a reason: everything, the address a
# page fault reports, or what the instruction had changed when it faulted.
IGNORE_ALL, IGNORE_CR2, IGNORE_STATE, IGNORE_WRITTEN = 1, 2, 4, 8
RIP_ELSEWHERE = 2
CR2_NONE = 0
CR2_FROM_SLIDE, CR2_FROM_BOUNDARY, CR2_ABSOLUTE = 1, 2, 3
CHANGED_RFLAGS, CHANGED_MXCSR, CHANGED_X87, CHANGED_VECTORS, CHANGED_MASKS, CHANGED_MEMORY = \
    1, 2, 4, 8, 16, 32

# Every form is assembled into its own slot, so that a replay need not reload code.
SLOT_BYTES = 32
RECORDERS = 4
MAGIC = b"HWF1"


# The processor the committed files were recorded on. Another lacks some of the forms, has its own
# xsave layout, and answers differently where the manuals leave the choice open.
RECORDED_ON = {"cpu family": "6", "model": "207", "stepping": "2"}


def cpuinfo():
    with open("/proc/cpuinfo") as f:
        lines = f.read().split("\n\n")[0].splitlines()
    return dict((part.strip() for part in line.split(":", 1)) for line in lines if ":" in line)


def supported(forms):
    """The forms without those naming an instruction this processor lacks, which would record a #UD
    that says nothing about it. The surveyed opcode space has only what the processor has."""
    flags = cpuinfo()["flags"].split()
    forms = list(forms)
    kept = [form for form in forms
            if not form.source.startswith("movdir64b") or "movdir64b" in flags]
    if len(kept) != len(forms):
        print(f"skipped {len(forms) - len(kept)} forms this processor does not have")
    return kept


def check_host(path, committed):
    """Refuses to replace a committed file with another processor's answers."""
    here = cpuinfo()
    if os.path.realpath(path) == os.path.realpath(committed) and \
            any(here[key] != value for key, value in RECORDED_ON.items()):
        raise SystemExit(f"{committed} was recorded on {RECORDED_ON}; give --out another path")


class Sweep:
    """A page layout, a starting state and the positions to try. `slide` is the override that
    varies: start + i * step, or start << i when step is 0. Without one, `positions` lists the
    overrides of each position."""

    def __init__(self, layout, overrides=None, slide=NO_SLIDE, start=0, step=0, count=1,
                 positions=None):
        self.layout = tuple(layout)
        self.overrides = tuple(sorted((overrides or {}).items()))
        self.slide, self.start, self.step, self.count = slide, start, step, count
        self.positions = tuple(tuple(sorted(p.items())) for p in positions or ())
        if positions is not None:
            self.count = len(positions)

    def key(self):
        return (self.layout, self.overrides, self.slide, self.start, self.step, self.count,
                self.positions)

    def value(self, index):
        return self.start + index * self.step if self.step else self.start << index


class Form:
    """One instruction and the state it starts from."""

    def __init__(self, name, source, code, overrides, fill=FILL_PATTERN):
        self.name, self.source, self.code = name, source, code
        self.overrides, self.fill = dict(overrides), fill
        self.results = []
        # the bytes the instruction wrote, as (offset from the slide, length)
        self.written = []
        # IGNORE_* and why, for every result
        self.ignored, self.reason = 0, ""

    def run(self, sweep):
        """Adds a sweep, whose `runs` `record` fills in."""
        result = Result(sweep)
        self.results.append(result)
        return result


class Result:
    """What a form did in a sweep: [(count, outcome)]."""

    def __init__(self, sweep):
        self.sweep, self.runs = sweep, None
        self.ignored, self.reason = 0, ""

    def outcomes(self):
        return [Outcome(data) for count, data in self.runs for _ in range(count)]


def runner_path():
    os.makedirs(BUILD, exist_ok=True)
    binary = os.path.join(BUILD, "footprint")
    sources = [os.path.join(HERE, name) for name in
               ("footprint.c", "footprint_enter.S", "enter.S")]
    dependencies = [*sources, os.path.join(HERE, "runner.c")]
    if not os.path.exists(binary) or any(
            os.path.getmtime(s) > os.path.getmtime(binary) for s in dependencies):
        subprocess.run(["gcc", "-O2", "-mfsgsbase", "-fno-stack-protector", "-Wall", "-Wextra",
                        "-fPIE", "-pie", "-mavx512f", "-o", binary, *sources], check=True)
    return binary


def pack_overrides(overrides):
    return struct.pack("<B", len(overrides)) + b"".join(
        struct.pack("<BQ", number, value & (2**64 - 1)) for number, value in overrides)


def _commands(base, forms, slots):
    """The recorder's input for the sweeps of `forms` without results yet, and how many answers
    each will get."""
    out = bytearray()
    layout = fill = None
    for form, slot in zip(forms, slots):
        out += b"C" + struct.pack("<II", slot, len(form.code)) + form.code
        if form.fill != fill:
            fill = form.fill
            out += b"F" + struct.pack("<B", fill)
        for result in form.results:
            if result.runs is not None:
                continue
            sweep = result.sweep
            if sweep.layout != layout:
                layout = sweep.layout
                out += b"P" + bytes(layout)
            for position in sweep.positions or ((),):
                state = {**base, **form.overrides, **dict(sweep.overrides), **dict(position)}
                out += b"S" + pack_overrides(sorted(state.items()))
                out += b"R" + struct.pack(
                    "<IBBQQI", slot, len(form.code), sweep.slide, sweep.start & (2**64 - 1),
                    sweep.step & (2**64 - 1), 1 if sweep.positions else sweep.count)
    return bytes(out)


def _run(commands):
    done = subprocess.run([runner_path()], input=commands, capture_output=True)
    if done.returncode != 0:
        raise SystemExit(f"footprint failed ({done.returncode}): {done.stderr.decode()}")
    return done.stdout


def _parse_runs(data, at):
    (length,) = struct.unpack_from("<I", data, at)
    at += 4
    end = at + length
    runs = []
    while at < end:
        count, size = struct.unpack_from("<II", data, at)
        runs.append((count, data[at + 8:at + 8 + size]))
        at += 8 + size
    return runs, at


def record(base, forms):
    """Runs every sweep that has no results yet."""
    slots = [SLOT_BYTES * index for index in range(len(forms))]
    runner_path()
    size = len(forms) // (4 * RECORDERS) + 1

    def part(first):
        mine = forms[first:first + size]
        data = _run(_commands(base, mine, slots[first:first + size]))
        at = 0
        for form in mine:
            for result in form.results:
                if result.runs is not None:
                    continue
                merged = []
                for _position in result.sweep.positions or ((),):
                    runs, at = _parse_runs(data, at)
                    for count, outcome in runs:
                        if merged and merged[-1][1] == outcome:
                            merged[-1] = (merged[-1][0] + count, outcome)
                        else:
                            merged.append((count, outcome))
                result.runs = merged
        assert at == len(data)

    with ThreadPoolExecutor(RECORDERS) as pool:
        list(pool.map(part, range(0, len(forms), size)))


def record_written(base, forms, position):
    """Fills in `written`: which bytes a run with the slide register (`form.slide`) at `position`
    changes, over two runs from complementary memory contents."""
    all_writable = bytes([WRITE] * WINDOW_PAGES)
    commands = bytearray(b"P" + all_writable)
    for index, form in enumerate(forms):
        slot = SLOT_BYTES * index
        state = {**base, **form.overrides}
        commands += b"C" + struct.pack("<II", slot, len(form.code)) + form.code
        commands += b"F" + struct.pack("<B", form.fill)
        commands += b"S" + pack_overrides(sorted(state.items()))
        commands += b"W" + struct.pack("<IBQ", slot, form.slide, position)
    data = _run(bytes(commands))
    size = WINDOW_PAGES * PAGE // 8
    for index, form in enumerate(forms):
        bits = int.from_bytes(data[index * size:(index + 1) * size], "little")
        at = 0
        while bits:
            zeros = (bits & -bits).bit_length() - 1
            bits >>= zeros
            at += zeros
            ones = (~bits & (bits + 1)).bit_length() - 1
            form.written.append((WINDOW + at - position, ones))
            bits >>= ones
            at += ones


class Outcome:
    """An outcome decoded, for the generators' own decisions and the summaries they print."""

    def __init__(self, data):
        self.vector = data[0]
        self.completed = self.vector == COMPLETED
        self.error_code = self.cr2 = self.cr2_kind = None
        self.changed = b""
        if self.completed:
            return
        self.error_code, where = struct.unpack_from("<IB", data, 1)
        at = 6
        self.rip_kind, self.rip = where, None
        if where == RIP_ELSEWHERE:
            (self.rip,) = struct.unpack_from("<Q", data, at)
            at += 8
        self.cr2_kind = data[at]
        at += 1
        if self.cr2_kind != CR2_NONE:
            (self.cr2,) = struct.unpack_from("<q", data, at)
            at += 8
        self.changed = data[at:]

    def __str__(self):
        if self.completed:
            return "ok"
        text = f"#{self.vector}({self.error_code:#x})"
        if self.cr2_kind:
            text += f" cr2={['', 'S', 'B', ''][self.cr2_kind]}{self.cr2:+#x}"
        if self.rip_kind:
            text += " rip=" + ("next" if self.rip is None else f"{self.rip:#x}")
        if any(self.changed):
            text += f" changed[{self.changed[:40].hex()}]"
        return text


def show(runs):
    """Runs as text, a repeating pattern once with how often it comes."""
    parts = [f"{count}x {Outcome(outcome)}" for count, outcome in runs]
    for period in range(2, len(parts) // 2 + 1, 2):
        if all(part == parts[i % period] for i, part in enumerate(parts)):
            return f"{len(parts) // period} times ({'; '.join(parts[:period])})"
    return "; ".join(parts)


def number(value):
    """LEB128."""
    out = bytearray()
    while value >= 0x80:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def signed(value):
    """LEB128 of the zigzag form."""
    return number(value << 1 if value >= 0 else (-value << 1) - 1)


def text(value):
    data = value.encode()
    return number(len(data)) + data


class Table:
    """Things many forms share, written once and named by index."""

    def __init__(self):
        self.index = {}

    def add(self, data):
        return self.index.setdefault(bytes(data), len(self.index))

    def packed(self):
        return number(len(self.index)) + b"".join(self.index)


def pack_sweep(sweep):
    return bytes(sweep.layout) + pack_overrides(sweep.overrides) + struct.pack(
        "<BQQ", sweep.slide, sweep.start & (2**64 - 1), sweep.step & (2**64 - 1)) + \
        number(sweep.count) + number(len(sweep.positions)) + \
        b"".join(pack_overrides(position) for position in sweep.positions)


def write_file(path, base, groups):
    """`groups` is [(name, forms)]. The layout, all numbers LEB128 unless sized:

    "HWF1", the reasons (texts; index 0 is empty), the base state (overrides), and four tables,
    each a count and its entries: sweeps (`pack_sweep`), outcomes (length, bytes as `describe` in
    footprint.c lays them out), profiles (count of results, each: sweep, u8 ignored, reason, count
    of runs, each: count, outcome) and written sets (count, each: signed offset from the slide
    register, length). Then the groups: count, each: name, count of forms, each: name, source, code
    (length, bytes), overrides, u8 fill, u8 ignored, reason, written set, profile.
    Form i of a group has its code at CODE_BASE + i * SLOT_BYTES."""
    sweeps, outcomes, profiles, written, reasons = Table(), Table(), Table(), Table(), {"": 0}
    body = bytearray(number(len(groups)))
    for name, forms in groups:
        body += text(name) + number(len(forms))
        for form in forms:
            assert len(form.code) < SLOT_BYTES
            profile = bytearray(number(len(form.results)))
            for result in form.results:
                profile += number(sweeps.add(pack_sweep(result.sweep)))
                profile += bytes([result.ignored])
                profile += number(reasons.setdefault(result.reason, len(reasons)))
                profile += number(len(result.runs))
                for count, outcome in result.runs:
                    profile += number(count) + number(
                        outcomes.add(number(len(outcome)) + outcome))
            body += text(form.name) + text(form.source) + number(len(form.code)) + form.code
            body += pack_overrides(sorted(form.overrides.items()))
            body += bytes([form.fill, form.ignored])
            body += number(reasons.setdefault(form.reason, len(reasons)))
            body += number(written.add(number(len(form.written)) + b"".join(
                signed(offset) + number(length) for offset, length in form.written)))
            body += number(profiles.add(profile))
    data = MAGIC + number(len(reasons)) + b"".join(text(reason) for reason in reasons)
    data += pack_overrides(sorted(base.items()))
    data += sweeps.packed() + outcomes.packed() + profiles.packed() + written.packed() + body
    with open(path, "wb") as f:
        f.write(data)
    print(f"{path}: {sum(len(forms) for _name, forms in groups)} forms, {len(profiles.index)} "
          f"profiles, {len(sweeps.index)} sweeps, {len(outcomes.index)} outcomes, "
          f"{len(data)} bytes ({len(profiles.packed())} in profiles, {len(body)} in forms, "
          f"{len(outcomes.packed())} in outcomes)")


class _Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, size):
        self.at += size
        return self.data[self.at - size:self.at]

    def byte(self):
        return self.take(1)[0]

    def quadword(self):
        return struct.unpack("<Q", self.take(8))[0]

    def number(self):
        value = shift = 0
        while True:
            byte = self.byte()
            value |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return value

    def signed(self):
        value = self.number()
        return value >> 1 if value & 1 == 0 else -(value + 1 >> 1)

    def text(self):
        return self.take(self.number()).decode()

    def overrides(self):
        return {self.byte(): self.quadword() for _ in range(self.byte())}

    def table(self, entry):
        return [entry() for _ in range(self.number())]

    def sweep(self):
        layout, overrides = self.take(WINDOW_PAGES), self.overrides()
        slide, start, step = self.byte(), self.quadword(), self.quadword()
        count = self.number()
        positions = self.table(self.overrides)
        return Sweep(layout, overrides, slide, start, step, count, positions or None)


def read_file(path):
    """(base state, [(name, forms)]) of what `write_file` wrote."""
    with open(path, "rb") as f:
        r = _Reader(f.read())
    if r.take(len(MAGIC)) != MAGIC:
        raise SystemExit(f"{path} is not a footprint file")
    reasons, base = r.table(r.text), r.overrides()
    sweeps = r.table(r.sweep)
    outcomes = r.table(lambda: r.take(r.number()))

    def run():
        return r.number(), outcomes[r.number()]

    def result():
        made = Result(sweeps[r.number()])
        made.ignored, made.reason = r.byte(), reasons[r.number()]
        made.runs = r.table(run)
        return made

    profiles = r.table(lambda: r.table(result))
    written = r.table(lambda: r.table(lambda: (r.signed(), r.number())))

    def form():
        name, source, code = r.text(), r.text(), r.take(r.number())
        made = Form(name, source, code, r.overrides(), r.byte())
        made.ignored, made.reason = r.byte(), reasons[r.number()]
        made.written, made.results = written[r.number()], profiles[r.number()]
        return made

    groups = r.table(lambda: (r.text(), r.table(form)))
    assert r.at == len(r.data)
    return base, groups
