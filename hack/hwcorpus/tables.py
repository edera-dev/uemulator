"""Operation tables: one instruction over its whole input space where that is small, over a dense
grid where it is not, recorded on the host by tables.c. docs/plans/52-formal-corpus.md ("Tables")
specifies the format of data/tables.txt and data/tables.bin, which this writes.

    python3 hack/hwcorpus/tables.py                      # record every table
    python3 hack/hwcorpus/tables.py --only 'x87/.*' --check   # record again, compare with the data
    python3 hack/hwcorpus/tables.py --print int/add8 --at 513 --count 4
    python3 hack/hwcorpus/tables.py --diff fp/addsd --block 3  # host against the emulator
    python3 hack/hwcorpus/tables.py --hunt 7 --scale 2   # fresh, larger grids under target/
"""

import argparse
import hashlib
import itertools
import os
import re
import struct
import subprocess
import sys

from hwcorpus import ARITH, BUILD, Case, HERE, OUT, REPO, assemble

TEXT = os.path.join(OUT, "data", "tables.txt")
BINARY = os.path.join(OUT, "data", "tables.bin")
CACHE = os.path.join(BUILD, "tables")
# What /proc/cpuinfo calls the extensions some tables need beyond AVX-512 F, BW, DQ, VL and CD.
EXTENSIONS = [(r"vgf2p8", "gfni"), (r"vpsh[lr]dv", "avx512_vbmi2"), (r"vpmadd52", "avx512ifma"),
              (r"vpopcnt[bw]", "avx512_bitalg"), (r"vpopcntd", "avx512_vpopcntdq"),
              (r"vpdp", "avx512_vnni"), (r"vdpbf16ps|vcvtneps2bf16", "avx512_bf16")]
# Outputs are kept in full when they pack into this many bytes; otherwise only hashes are.
KEEP_BYTES = 6000
MIN_BLOCK, GOOD_BLOCK, MAX_BLOCK = 1 << 10, 1 << 13, 1 << 20
# Tables this large get the largest blocks, and the tests replay a few of them.
HUGE = 1 << 28
RANGE, LIST = 0, 1
HASH_BYTES = 4
NO_FAULT = 0xFFFFFFFF
HASHES, PACKED, RAW = 0, 1, 2

GPR8 = {"al", "ah", "bl", "bh", "cl", "ch", "dl", "dh"}
GPR16 = {"ax", "bx", "cx", "dx"}
GPR32 = {"eax", "ebx", "ecx", "edx"}
GPR64 = {"rax", "rbx", "rcx", "rdx"}


class Axis:
    def __init__(self, kind, count, start=0, step=0, values=(), name=None):
        self.kind, self.count, self.start, self.step = kind, count, start, step
        self.values, self.name = values, name

    def text(self):
        if self.kind == RANGE:
            return f"{self.start:x}:{self.step:x}:{self.count}"
        return f"@{self.name}"

    def job(self):
        out = struct.pack("<BQ", self.kind, self.count)
        if self.kind == RANGE:
            return out + self.start.to_bytes(16, "little") + self.step.to_bytes(16, "little")
        return out + b"".join(v.to_bytes(16, "little") for v in self.values)


def span(count, start=0, step=1):
    """The values start, start + step, ..."""
    return Axis(RANGE, count, start, step)


def one(value):
    return Axis(RANGE, 1, value, 0)


SETS = {}


def named(name, values):
    """A list of values, written out once in the text file."""
    values = list(dict.fromkeys(values))
    axis = Axis(LIST, len(values), values=values, name=name)
    assert name not in SETS or SETS[name].values == values, name
    SETS[name] = axis
    return axis


class Operand:
    """One input or output: where it lives, bytes per element, and for an input its axes (whose
    values are ORed), for an output the bits that are compared."""

    def __init__(self, where, width, axes=(), mask=None, once=None):
        self.where, self.width = where, width
        self.axes = list(axes) if isinstance(axes, (list, tuple)) else [axes]
        self.mask = (1 << 8 * width) - 1 if mask is None else mask
        self.vector = bool(re.fullmatch(r"[xyz]mm\d+", where))
        self.once = not self.vector if once is None else once


def i(where, width, *axes, **more):
    return Operand(where, width, axes, **more)


def o(where, width, mask=None, **more):
    return Operand(where, width, mask=mask, **more)


class Table:
    def __init__(self, name, asm, inputs, outputs, lanes=1, bits=64, block=None, faults=False,
                 note=None):
        self.name, self.asm, self.lanes, self.bits, self.note = name, asm, lanes, bits, note
        self.inputs, self.outputs = inputs, list(outputs)
        self.faults = faults
        if faults:
            self.outputs.append(Operand("fault", 1))
        self.total = 1
        for operand in inputs:
            for axis in operand.axes:
                self.total *= axis.count
        if block is None:
            block = self.default_block()
        self.block = block
        assert self.total % block == 0 and block % lanes == 0, name
        for operands in (self.inputs, self.outputs):
            offset = 0
            for operand in operands:
                operand.offset = offset
                offset += operand.width * (1 if operand.once else lanes)
        self.in_bytes = sum(x.width * (1 if x.once else lanes) for x in self.inputs)
        self.out_bytes = sum(x.width * (1 if x.once else lanes) for x in self.outputs)
        self.assemble_loop()

    def default_block(self):
        """As many of the leading axes as make a block of a sensible size, so that the inputs of
        one block share the values of the others (a rounding mode, say)."""
        best, product = self.total, 1
        for axis in (axis for x in self.inputs for axis in x.axes):
            product *= axis.count
            if MIN_BLOCK <= product <= MAX_BLOCK and product % self.lanes == 0:
                best = product
                if product >= GOOD_BLOCK and self.total < HUGE:
                    break
        return best

    def assemble_loop(self):
        """The guest loop: loads one input record, runs the instruction, stores the outputs."""
        wide = self.bits == 64
        source, target, count = ("r14", "r15", "r13") if wide else ("esi", "edi", "ebp")
        accumulator = "rax" if wide else "eax"
        fields = {f"in{n}": f"[{source} + {x.offset}]" for n, x in enumerate(self.inputs)}
        fields |= {f"out{n}": f"[{target} + {x.offset}]" for n, x in enumerate(self.outputs)}
        self.asm = self.asm.format(**fields)
        lines = [f".code{self.bits}", "{L}loop:"]
        # RFLAGS goes through rax, and nothing after it changes flags; fninit must come before
        # what it resets, and st(1) is pushed before st(0).
        order = {"rflags": 0, "fcw": 1, "st1": 2, "st0": 3}
        for operand in sorted(self.inputs, key=lambda x: order.get(x.where, 9)):
            at = f"[{source} + {operand.offset}]"
            where = operand.where
            size = operand.width * (1 if operand.once else self.lanes)
            if where == "rflags":
                assert operand.width == 2
                lines += [f"movzx eax, word ptr {at}", f"push {accumulator}",
                          "popfq" if wide else "popfd"]
            elif where == "fcw":
                lines += ["fninit", f"fldcw word ptr {at}"]
            elif where in ("st0", "st1"):
                lines.append(f"fld tbyte ptr {at}")
            elif where == "mxcsr":
                lines.append(f"ldmxcsr dword ptr {at}")
            elif where.startswith("k"):
                lines.append(f"kmov{ {1: 'b', 2: 'w', 4: 'd', 8: 'q'}[operand.width]} {where}, {at}")
            elif operand.vector:
                register = where[1:]
                lines.append({4: f"vmovd x{register}, dword ptr {at}",
                              8: f"vmovq x{register}, qword ptr {at}",
                              16: f"vmovdqu64 x{register}, xmmword ptr {at}",
                              32: f"vmovdqu64 y{register}, ymmword ptr {at}",
                              64: f"vmovdqu64 z{register}, zmmword ptr {at}"}[size])
            elif where != "memory":
                assert {1: GPR8, 2: GPR16, 4: GPR32, 8: GPR64}[operand.width] >= {where}
                lines.append(f"mov {where}, {at}")
        lines += ["{L}op:", self.asm, "{L}resume:"]
        order = {"fsw": -3, "st0": -2, "st1": -1, "rflags": 9}
        for operand in sorted(self.outputs, key=lambda x: order.get(x.where, 0)):
            at = f"[{target} + {operand.offset}]"
            where = operand.where
            size = operand.width * (1 if operand.once else self.lanes)
            if where == "rflags":
                lines += ["pushfq" if wide else "pushfd", f"pop {accumulator}", f"mov {at}, ax"]
            elif where == "fsw":
                lines.append(f"fnstsw word ptr {at}")
            elif where in ("st0", "st1"):
                lines.append(f"fstp tbyte ptr {at}")
            elif where == "mxcsr":
                lines.append(f"stmxcsr dword ptr {at}")
            elif where.startswith("k"):
                lines.append(f"kmov{ {1: 'b', 2: 'w', 4: 'd', 8: 'q'}[operand.width]} {at}, {where}")
            elif operand.vector:
                register = where[1:]
                lines.append({2: f"vpextrw word ptr {at}, x{register}, 0",
                              4: f"vmovd dword ptr {at}, x{register}",
                              8: f"vmovq qword ptr {at}, x{register}",
                              16: f"vmovdqu64 xmmword ptr {at}, x{register}",
                              32: f"vmovdqu64 ymmword ptr {at}, y{register}",
                              64: f"vmovdqu64 zmmword ptr {at}, z{register}"}[size])
            elif where not in ("memory", "fault"):
                lines.append(f"mov {at}, {where}")
        lines += [f"add {source}, {self.in_bytes}", f"add {target}, {self.out_bytes}",
                  f"dec {count}", "jnz {L}loop", "hlt",
                  ".long {L}op - {L}loop, {L}resume - {L}loop"]
        self.case = Case(self.name, "\n".join(lines), 0)

    def finish_assembly(self):
        code = self.case.code[:-1]  # without the hlt `assemble` appends
        self.op, self.resume = struct.unpack("<II", code[-8:])
        self.loop = code[:-8]
        self.code = self.loop[self.op:self.resume]

    def job(self, first, blocks, what, block=None):
        fault = next((x.offset for x in self.outputs if x.where == "fault"), NO_FAULT)
        out = struct.pack("<I", len(self.loop)) + self.loop
        out += struct.pack("<IIBII", self.op, self.resume, self.bits == 32, self.lanes, fault)
        out += struct.pack("<I", len(self.inputs))
        for x in self.inputs:
            out += struct.pack("<IBI", x.width, x.once, len(x.axes))
            out += b"".join(axis.job() for axis in x.axes)
        out += struct.pack("<I", len(self.outputs))
        for x in self.outputs:
            out += struct.pack("<IB", x.width, x.once) + x.mask.to_bytes(16, "little")
        return out + struct.pack("<QQQB", block or self.block, first, blocks, what)

    def location(self, operand, base):
        return f"[{base}+{operand.offset}]" if operand.where == "memory" else operand.where

    def text(self, hashes, packed):
        source, target = ("r14", "r15") if self.bits == 64 else ("esi", "edi")
        lines = [f"table {self.name}", "asm " + self.asm.replace("\n", "; "),
                 f"code {self.code.hex()}", f"mode {self.bits}", f"lanes {self.lanes}"]
        if self.note:
            lines.append(f"note {self.note}")
        for x in self.inputs:
            lines.append(f"in {self.location(x, source)} {x.width} {'once' if x.once else 'each'} "
                         + " ".join(axis.text() for axis in x.axes))
        for x in self.outputs:
            lines.append(f"out {self.location(x, target)} {x.width} "
                         f"{'once' if x.once else 'each'} {x.mask:x}")
        lines += [f"inputs {self.total}", f"block {self.block}", f"hashes {hashes}"]
        if packed:
            lines.append(f"results {packed[0]} {packed[1]}")
        lines.append(f"loop {self.loop.hex()} {self.op} {self.resume}")
        return "\n".join(lines) + "\n\n"


def cpu():
    """This host's description and the extensions it reports. They can change under a virtual
    machine between two runs, so nothing here is remembered in a file."""
    with open("/proc/cpuinfo") as f:
        fields = dict(line.split(":", 1) for line in f.read().split("\n\n")[0].splitlines())
    fields = {key.strip(): value.strip() for key, value in fields.items()}
    name = f"{fields['vendor_id']} family {fields['cpu family']} model {fields['model']} " \
           f"stepping {fields['stepping']}"
    return name, set(fields["flags"].split())


def missing(table, flags):
    """The extension `table` needs and this host does not report, if any."""
    for pattern, flag in EXTENSIONS:
        if re.match(pattern, table.asm) and flag not in flags:
            return flag
    return None


def recorder():
    os.makedirs(CACHE, exist_ok=True)
    binary = os.path.join(BUILD, "tables_recorder")
    sources = [os.path.join(HERE, "tables.c"), os.path.join(HERE, "enter.S")]
    if not os.path.exists(binary) or any(
            os.path.getmtime(s) > os.path.getmtime(binary) for s in sources):
        subprocess.run(["gcc", "-O3", "-Wall", "-Wextra", "-fno-stack-protector", "-o", binary,
                        *sources], check=True)
    return binary


def run(job):
    result = subprocess.run([recorder()], input=job, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"recorder failed ({result.returncode}): {result.stderr.decode()}")
    return result.stdout


def record(table):
    """(hashes, packed results or None), from the cache if this exact job ran before."""
    what = PACKED if table.total * table.out_bytes // table.lanes <= 1 << 22 else HASHES
    job = table.job(0, table.total // table.block, what)
    path = os.path.join(CACHE, hashlib.sha256(cpu()[0].encode() + job).hexdigest()[:32])
    if os.path.exists(path):
        with open(path, "rb") as f:
            data = f.read()
    else:
        try:
            data = run(job)
        except RuntimeError as error:
            sys.exit(f"{table.name}: {error}")
        with open(path + ".new", "wb") as f:
            f.write(data)
        os.replace(path + ".new", path)
    hashes = data[:HASH_BYTES * (table.total // table.block)]
    packed = data[len(hashes) + 8:] if what == PACKED else None
    return hashes, packed if packed is not None and len(packed) <= KEEP_BYTES else None


def write(tables, text_path, binary_path):
    """Records `tables` and writes the two files."""
    host, flags = cpu()
    lacking = {flag for flag in (missing(table, flags) for table in tables) if flag}
    if lacking:
        sys.exit(f"this host ({host}) does not report {', '.join(sorted(lacking))}")
    entries, binary = [], bytearray()
    used = {axis.name for t in tables for x in t.inputs for axis in x.axes if axis.kind == LIST}
    text = [f"set {name} " + " ".join(f"{v:x}" for v in axis.values) + "\n"
            for name, axis in SETS.items() if name in used]
    for table in tables:
        hashes, packed = record(table)
        at = len(binary)
        binary += hashes
        where = (len(binary), len(packed)) if packed else None
        binary += packed or b""
        binary += bytes(-len(binary) & 7)
        entries.append(table.text(at, where))
    os.makedirs(os.path.dirname(text_path), exist_ok=True)
    with open(text_path, "w") as f:
        f.write(f"host {host}\n" + "".join(text) + "\n" + "".join(entries))
    with open(binary_path, "wb") as f:
        f.write(binary)
    print(f"{len(tables)} tables, {sum(t.total for t in tables):,} inputs, "
          f"{os.path.getsize(text_path):,} + {len(binary):,} bytes")


def check(tables, try_all):
    """Records tables again, past the cache, and compares each with the committed files."""
    host, flags = cpu()
    with open(TEXT) as f:
        paragraphs = f.read().split("\n\n")
    with open(BINARY, "rb") as f:
        binary = f.read()
    print(f"recorded on {paragraphs[0].splitlines()[0][5:]}, checking on {host}")
    committed = {p.split("\n", 1)[0][6:]: p for p in paragraphs if p.startswith("table ")}
    same = different = 0
    skipped = []
    for table in tables:
        flag = missing(table, flags)
        if flag and not try_all:
            skipped.append(f"{table.name} ({flag})")
            continue
        lines = dict(line.split(" ", 1) for line in committed[table.name].splitlines())
        blocks = table.total // table.block
        at, length = int(lines["hashes"]), HASH_BYTES * blocks
        kept = [int(n) for n in lines.get("results", "0 0").split()]
        try:
            data = run(table.job(0, blocks, PACKED if kept[1] else HASHES))
        except RuntimeError as error:
            if not flag:
                sys.exit(f"{table.name}: {error}")
            skipped.append(f"{table.name} ({flag})")
            continue
        if data[:length] != binary[at:at + length]:
            different += 1
            print(f"{table.name}: DIFFERS")
        elif kept[1] and data[length + 8:] != binary[kept[0]:kept[0] + kept[1]]:
            different += 1
            print(f"{table.name}: differs in bits that are not compared")
        else:
            same += 1
    print(f"{same} identical, {different} different, {len(skipped)} this host cannot run: "
          f"{', '.join(skipped)}")
    return different


def rows(table, first, count):
    """(input values, output values) of inputs `first` on, from the host."""
    lanes = table.lanes
    group = first // lanes
    groups = (first + count - 1) // lanes - group + 1
    data = run(table.job(group, groups, RAW, block=lanes))
    at = 0
    for g in range(groups):
        in_len, out_len = struct.unpack_from("<QQ", data, at)
        inputs = data[at + 16:at + 16 + in_len]
        outputs = data[at + 16 + in_len:at + 16 + in_len + out_len]
        at += 16 + in_len + out_len
        for lane in range(lanes):
            index = (group + g) * lanes + lane
            if first <= index < first + count:
                yield index, values(table, table.inputs, inputs, lane), \
                    values(table, table.outputs, outputs, lane)


def values(table, operands, record_bytes, lane):
    out = []
    for x in operands:
        at = x.offset + (0 if x.once else lane * x.width)
        out.append(int.from_bytes(record_bytes[at:at + x.width], "little"))
    return out


def describe(operands, numbers):
    return " ".join(f"{x.where}={value:0{2 * x.width}x}" for x, value in zip(operands, numbers))


def show(table, first, count):
    print(f"{table.name}: {table.asm}")
    for index, inputs, outputs in rows(table, first, min(count, table.total - first)):
        print(f"{index:>8}: {describe(table.inputs, inputs)} -> {describe(table.outputs, outputs)}")


def replay(test, text_path, *arguments, **environment):
    command = [test] if test else ["cargo", "test", "--release", "-p", "uemulator", "--lib", "--"]
    return subprocess.run(command + ["--ignored", "--nocapture", "--exact", *arguments], cwd=REPO,
                          check=False, env={**os.environ, "UEMULATOR_TABLES": text_path,
                                            **environment}).returncode


def difference(table, block, test, text_path, shown):
    """Prints the inputs of a block for which the emulator does not do what the host does."""
    dump = os.path.join(BUILD, "tables_dump")
    for engine in ("interpreter", "jit"):
        if os.path.exists(dump):
            os.remove(dump)
        replay(test, text_path, "cpu::hwcorpus::tables::dump_block",
               UEMULATOR_TABLES_DUMP=f"{table.name} {block} {engine} {dump}")
        with open(dump, "rb") as f:
            emulated = f.read()
        host = run(table.job(block, 1, RAW))
        at, record_at, wrong = 0, 0, 0
        while at < len(host):
            in_len, out_len = struct.unpack_from("<QQ", host, at)
            inputs = host[at + 16:at + 16 + in_len]
            outputs = host[at + 16 + in_len:at + 16 + in_len + out_len]
            at += 16 + in_len + out_len
            for g in range(out_len // table.out_bytes):
                want = outputs[g * table.out_bytes:(g + 1) * table.out_bytes]
                got = emulated[record_at:record_at + table.out_bytes]
                record_at += table.out_bytes
                if want == got:
                    continue
                for lane in range(table.lanes):
                    wanted, gotten = (values(table, table.outputs, side, lane)
                                      for side in (want, got))
                    if all((a ^ b) & x.mask == 0
                           for a, b, x in zip(wanted, gotten, table.outputs)):
                        continue
                    wrong += 1
                    if wrong <= shown:
                        start = g * table.in_bytes
                        given = values(table, table.inputs,
                                       inputs[start:start + table.in_bytes], lane)
                        print(f"  {describe(table.inputs, given)}\n"
                              f"    hardware {describe(table.outputs, wanted)}\n"
                              f"    emulator {describe(table.outputs, gotten)}")
        print(f"{table.name} block {block} on the {engine}: {wrong} of {table.block} differ",
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="", help="regular expression of table names")
    parser.add_argument("--check", action="store_true",
                        help="record without the cache and compare with the committed data")
    parser.add_argument("--try-all", action="store_true",
                        help="with --check, also run what CPUID does not report: hypervisors hide "
                        "extensions, and one that is really missing is still skipped")
    parser.add_argument("--print", metavar="TABLE", help="print rows from the host")
    parser.add_argument("--at", type=int, default=0, help="first input for --print")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--diff", metavar="TABLE", help="compare a block with the emulator")
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--hunt", type=int, metavar="SEED",
                        help="add random values from this seed to every grid and replay the result")
    parser.add_argument("--scale", type=int, default=1, help="how many random values --hunt adds")
    parser.add_argument("--test", help="a test binary to use instead of `cargo test`")
    options = parser.parse_args()

    import tables_spec
    tables = tables_spec.tables(options.hunt, options.scale)
    single = options.print or options.diff
    if single:
        tables = [t for t in tables if t.name == single]
    tables = [t for t in tables if re.match(options.only, t.name)]
    if not tables:
        sys.exit("no such table")
    names = [t.name for t in tables]
    assert len(set(names)) == len(names), [n for n in names if names.count(n) > 1]
    cases = [t.case for t in tables]
    assemble(cases)
    if len(cases) != len(tables):
        sys.exit("a table was dropped")
    for table in tables:
        table.finish_assembly()

    scratch = os.path.join(CACHE, "selected.txt")
    if options.print:
        show(tables[0], options.at, options.count)
    elif options.diff:
        write(tables, scratch, scratch[:-3] + "bin")
        difference(tables[0], options.block, options.test, scratch, options.count)
    elif options.check:
        sys.exit(bool(check(tables, options.try_all)))
    elif options.hunt is not None or options.only:
        write(tables, scratch, scratch[:-3] + "bin")
        sys.exit(replay(options.test, scratch, "cpu::hwcorpus::tables::replay_file"))
    else:
        write(tables, TEXT, BINARY)


if __name__ == "__main__":
    # tables_spec imports this file as `tables`: use that copy, whose SETS it fills.
    import tables as shared
    shared.main()
