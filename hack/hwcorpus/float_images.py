#!/usr/bin/env python3
"""x87 instructions on whole register stacks, with exceptions unmasked: what is written, what is
popped or pushed, and what is pending afterwards. Each case is an fnsave image before and after.

    python3 hack/hwcorpus/float_images.py record|check [--file float_images|float_wrapped]
    python3 hack/hwcorpus/float_images.py hunt --seed N [--count CASES] [--test BINARY]

float_wrapped has the arithmetic and stores whose overflow or underflow is unmasked: the result scaled
by 2^24576 in a register, nothing in memory.

The file format (HWI1) is in docs/spec/hardware-corpus-format.md; float_images.rs replays it.
"""

import argparse
import os
import struct
import subprocess
import sys

from float_tables import AREA_BYTES, BATCH, MASKED, Host, short
from float_values import Chooser, FORMATS, points, special, unsupported
from float_x87 import ALL, ARITHMETIC, C0, C1, C2, C3
from hwcorpus import BUILD, OUT, REPO, Case, assemble
import provenance

IMAGE_BYTES = 108
SLOT = 128
KNOWN_LIMIT = 0xFF  # the index that says a value follows
TAG_EMPTY = 3
STATUS_AT, TAGS_AT, REGISTERS_AT = 4, 8, 28
MEMORY_AT, FLAGS_AT = 112, 124
CASES = 120


CONDITIONS = C0 | C2 | C3
COMPARED_FLAGS = 0x45  # ZF, PF and CF where lahf puts them


def compared(name, usual):
    """The FSW and lahf bits to compare: usually, after an invalid operation or with a NaN in
    ST(0), and after an unmasked exception that stops the instruction before it computes (IE, DE or ZE)."""
    flags = 0xFF
    if name.startswith("ffree"):
        # C1 is undefined; this processor clears it.
        usual &= ~C1
    if name.startswith(("fcomi", "fucomi")):
        # The SDM has C1 cleared; this processor leaves it as it was.
        usual &= ~C1
        flags &= ~COMPARED_FLAGS
    # An unmasked exception leaves the result of a comparison unset in the SDM. This processor sets
    # it to unordered, and after an unmasked DE to what the comparison gives.
    stopped = usual & ~CONDITIONS
    invalid = stopped if name.startswith("fprem") else usual
    return (usual, 0xFF), (invalid, 0xFF), (stopped, flags)


def memory_values(seed):
    """Memory operands by kind: 10 bytes each."""
    chooser = Chooser(seed + 2000)
    kinds = {"none": [0]}
    for size, kind in ((4, "single"), (8, "double"), (10, "extended")):
        kinds[kind] = special(size) + points(size)[:12] + [chooser.any(size) for _ in range(10)]
    kinds["integer"] = [0, 1, 0x7FFF, 0x8000, 0xFFFF, 1 << 31, (1 << 31) - 1, 1 << 63, (1 << 63) - 1,
                        (1 << 64) - 3, 12345678901234567]
    kinds["decimal"] = [0, 0x80 << 72, int("123456789012345678", 16), 0x80 << 72 | int("9" * 18, 16)]
    return kinds


def operations():
    """(name, assembly, kind of memory operand, FSW bits both vendors define)."""
    out = []

    def add(name, text, memory="none", compared=ARITHMETIC):
        out.append((name, text, memory, compared))

    for name in ("fadd", "fmul", "fsub", "fsubr", "fdiv", "fdivr"):
        add(f"{name}_st0", f"{name} st, st(1)")
        add(f"{name}_st3", f"{name} st(3), st")
        add(f"{name}p", f"{name}p st(1), st")
        add(f"{name}p_st0", f"{name}p st(0), st")
        add(f"{name}_m32", f"{name} dword ptr [rdx]", "single")
        add(f"{name}_m64", f"{name} qword ptr [rdx]", "double")
        add(f"fi{name[1:]}_m32", f"fi{name[1:]} dword ptr [rdx]", "integer")
    for name in ("fsqrt", "frndint", "fabs", "fchs", "fscale", "fxtract", "fld1", "fldz", "fxch st(1)",
                 "fxch st(5)", "fld st(0)", "fld st(4)", "fst st(1)", "fst st(6)", "fstp st(0)", "fstp st(3)",
                 "fdecstp", "fincstp", "ffree st(0)", "ffree st(3)", "fnop"):
        add(name.replace(" ", "_").replace("(", "").replace(")", ""), name)
    for name in ("fnclex", "fprem", "fprem1", "ftst", "fxam", "fcom st(1)", "fcomp st(2)", "fcompp",
                 "fucom st(1)", "fucomp st(1)", "fucompp"):
        add(name.replace(" ", "_").replace("(", "").replace(")", ""), name, compared=ALL)
    for name in ("fcomi", "fucomi", "fcomip", "fucomip"):
        add(name, f"{name} st, st(1)")
    for condition in ("b", "e", "be", "u", "nb", "ne", "nbe", "nu"):
        for setup in ("clear", "set"):
            # cmp of equal numbers sets ZF and PF; CF comes from stc.
            flags = {"clear": "xor eax, eax\ninc eax\nclc", "set": "cmp eax, eax\nstc"}[setup]
            if condition in ("u", "nu") and setup == "clear":
                flags = "mov eax, 1\ntest eax, eax\nclc"  # one bit: odd parity
            add(f"fcmov{condition}_{setup}", f"{flags}\nfcmov{condition} st, st(2)")
    for size, kind, keyword in ((32, "single", "dword"), (64, "double", "qword"), (80, "extended", "tbyte")):
        add(f"fld_m{size}", f"fld {keyword} ptr [rdx]", kind)
        add(f"fstp_m{size}", f"fstp {keyword} ptr [rdx]", kind)
        if size < 80:
            add(f"fst_m{size}", f"fst {keyword} ptr [rdx]", kind)
            add(f"fcom_m{size}", f"fcom {keyword} ptr [rdx]", kind, ALL)
            add(f"fcomp_m{size}", f"fcomp {keyword} ptr [rdx]", kind, ALL)
    for size, keyword in ((16, "word"), (32, "dword"), (64, "qword")):
        add(f"fild_m{size}", f"fild {keyword} ptr [rdx]", "integer")
        add(f"fistp_m{size}", f"fistp {keyword} ptr [rdx]", "integer")
        add(f"fisttp_m{size}", f"fisttp {keyword} ptr [rdx]", "integer")
        if size < 64:
            add(f"fist_m{size}", f"fist {keyword} ptr [rdx]", "integer")
            add(f"ficomp_m{size}", f"ficomp {keyword} ptr [rdx]", "integer", ALL)
    add("fbld", "fbld tbyte ptr [rdx]", "decimal")
    add("fbstp", "fbstp tbyte ptr [rdx]", "decimal")
    # Approximations otherwise, but an empty ST(0) has one answer.
    for name in ("f2xm1", "fsin", "fcos", "fsincos", "fptan", "fpatan", "fyl2x", "fyl2xp1"):
        add(f"{name}_empty", name)
    return out


def stub(text):
    return "\n".join([
        "{L}again:", "frstor [rsi]", "cmp r9, r9", text, "fnsave [rdi]", "lahf", "seto al",
        "movups xmm0, [rdx]", f"movups [rdi + {MEMORY_AT}], xmm0", f"mov [rdi + {FLAGS_AT}], ax",
        f"add rsi, {SLOT}", "add rdx, 16", f"add rdi, {SLOT}", "dec r9", "jnz {L}again"])


def initial(rng, name, count, known):
    """A stack on which the instruction mostly does something: FCW, FSW, the registers in use (by
    physical number) and an index into the values for each."""
    pick = rng.below(4)
    unmasked = 0 if pick == 0 else 0x3F if pick == 1 else 1 << rng.below(6)
    fcw = 0x40 | 0x3F & ~unmasked | rng.choice([0, 2, 3, 3]) << 8 | rng.below(4) << 10
    top = rng.below(8)
    # Flags already set; one that is unmasked would be pending, which is another test.
    sticky = rng.next() & 0x3F & ~unmasked if rng.chance(1, 4) else 0
    fsw = top << 11 | sticky | rng.next() & 0x4700
    used = 0
    pushes = name.startswith(("fld", "fild", "fbld"))
    for position in range(8):
        likely = 7 if position < 4 else 4
        if pushes and position == 7:
            likely = 2
        if name.endswith("_empty") and position == 0:
            likely = 0
        if rng.below(8) < likely:
            used |= 1 << (top + position & 7)
    registers = [rng.below(count) if rng.chance(3, 4) else rng.below(known) for _ in range(8)]
    return fcw, fsw, used, registers


def image(values, fcw, fsw, used, registers):
    tags = sum((0 if used >> n & 1 else TAG_EMPTY) << 2 * n for n in range(8))
    top = fsw >> 11 & 7
    out = struct.pack("<7I", fcw, fsw, tags, 0, 0, 0, 0)
    for position in range(8):
        out += values[registers[top + position & 7]].to_bytes(10, "little")
    return out


def generate(seed, count):
    """The bytes of a file."""
    chooser = Chooser(seed)
    rng = chooser.rng
    values = list(dict.fromkeys(points(10) + unsupported() + special(10)))
    classes = len(values)
    f = FORMATS[10]
    # Around the limits of the narrower formats, for the stores.
    for size in (4, 8):
        narrow = FORMATS[size]
        values += [f.make(rng.below(2), f.bias - narrow.bias + offset, rng.next())
                   for offset in (-narrow.fraction_bits - 1, -5, 0, 1, narrow.top - 1, narrow.top)]
    values += [chooser.any(10) for _ in range(250 - len(values))]
    kinds = memory_values(seed)
    memory, first = [], {}
    for kind, operands in kinds.items():
        first[kind] = len(memory), len(operands)
        memory += operands
    listed = operations()

    def rows_for(name, kind):
        start, length = first[kind]
        return [(*initial(rng, name, len(values), classes), start + rng.below(length)) for _ in range(count)]
    return encode(listed, values, memory, rows_for, lambda _name, rows, _after: rows)


def encode(listed, values, memory, rows_for, keep):
    """Runs the rows of each operation and returns the file's bytes and the number of cases. `keep`
    picks from them, given the images afterwards."""
    index = {value: n for n, value in reversed(list(enumerate(values)))}

    def reference(raw):
        value = int.from_bytes(raw, "little")
        return bytes([index[value]]) if value in index else bytes([KNOWN_LIMIT]) + raw

    host = Host()
    groups = bytearray()
    total = 0
    codes = [Case(name, stub(text), 0) for name, text, _, _ in listed]
    assemble(codes)
    assert len(codes) == len(listed), "the assembler refused a form"
    for case, (name, _, kind, usual) in zip(codes, listed):
        rows = rows_for(name, kind)
        after = {}
        for at in range(0, len(rows), AREA_BYTES // SLOT):
            part = rows[at:at + AREA_BYTES // SLOT]
            images = [image(values, *row[:4]) for row in part]
            operands = [memory[row[4]].to_bytes(10, "little") for row in part]
            data = host.request(BATCH, case.code, len(part), MASKED,
                                [b"".join(i.ljust(SLOT, b"\0") for i in images),
                                 b"".join(o.ljust(16, b"\0") for o in operands)], SLOT * len(part), 0)
            for n, row in enumerate(part):
                after[row_key(row)] = data[SLOT * n:SLOT * (n + 1)]
        rows = keep(name, rows, after)
        body = b"".join(outcome(row, values, memory[row[4]].to_bytes(10, "little"), after[row_key(row)], reference)
                        for row in rows)
        masks = [mask for pair in compared(name, usual) for mask in pair]
        groups += short(name) + struct.pack("<HBHBHBHH", *masks, len(case.code), len(rows)) + case.code + body
        total += len(rows)
    out = bytearray(b"HWI1")
    for table in (values, memory):
        out += struct.pack("<H", len(table)) + b"".join(v.to_bytes(10, "little") for v in table)
    return bytes(out + struct.pack("<H", len(listed)) + groups), total


def row_key(row):
    """What the outcome depends on."""
    return (*row[:3], *row[3], row[4])


OVERFLOW, UNDERFLOW = 8, 16
PRECISIONS = (0, 2, 3)
# Of each precision, rounding, exception and value of C1.
CASES_PER_CELL = 2
CASES_PER_STORE_CELL = 12
CANDIDATES = 150


def wrapped():
    """The bytes of float_wrapped.bin."""
    chooser = Chooser(7)
    rng = chooser.rng
    f = FORMATS[10]
    limit = (1 << 63) - 1
    huge = [f.make(0, f.top - 1, limit), f.make(1, f.top - 1, limit - 1), f.make(0, f.top - 1, 0)]
    huge += [chooser.normal(f, f.top - 1 - rng.below(4)) for _ in range(27)]
    tiny = [f.make(0, 1, 0), f.make(1, 1, 1), f.make(0, 1, limit), f.make(1, 0, 1), f.make(0, 0, limit)]
    tiny += [chooser.normal(f, rng.below(4)) for _ in range(28)]
    ordinary = [f.number(1), f.make(0, f.bias, 1), f.make(1, f.bias - 1, limit), f.number(2)]
    ordinary += [chooser.normal(f, f.bias + rng.below(5) - 2) for _ in range(20)]
    # fscale's: up to one wrap, just past it and far past it.
    counts = [f.number(sign * n) for sign in (1, -1)
              for n in (1, 2, 3, 63, 64, 65, 8192, 16383, 24575, 24576, 24577, 32767, 49152, 1 << 20)]
    narrow = {}
    for size in (4, 8):
        n = FORMATS[size]
        low = 1 - n.bias
        dropped = (1 << 63 - n.fraction_bits) - 1
        # The largest number and half a unit more, and what rounds up to the smallest normal one.
        edges = [f.make(rng.below(2), f.bias + e, fraction) for e, fraction in (
            (n.bias, limit), (n.bias, limit & ~dropped | dropped + 1 >> 1), (n.bias, limit & ~dropped | 1),
            (n.bias + 1, 0), (low - 1, limit), (low - 1, limit & ~dropped), (low - 1, 0),
            (low - n.fraction_bits, 0), (low - n.fraction_bits - 1, 0), (low - n.fraction_bits - 1, 1))]
        edges += [chooser.normal(f, f.bias + n.bias + 1 + rng.below(40)) for _ in range(10)]
        edges += [chooser.normal(f, f.bias + low - 1 - rng.below(n.fraction_bits + 4)) for _ in range(12)]
        narrow[8 * size] = edges
    sets = {"huge": huge, "tiny": tiny, "ordinary": ordinary, "counts": counts, **narrow}
    values = list(dict.fromkeys(value for part in sets.values() for value in part))
    assert len(values) <= KNOWN_LIMIT
    # ST(0) and ST(1) for the overflows, then for the underflows.
    sources = {
        "fadd": [("huge", "huge"), ("tiny", "tiny")],
        "fmul": [("huge", "huge ordinary"), ("tiny", "tiny ordinary")],
        "fdiv": [("huge", "tiny ordinary"), ("tiny", "huge ordinary")],
        "fdivr": [("tiny ordinary", "huge"), ("huge ordinary", "tiny")],
        "fscale": [("huge ordinary", "counts"), ("tiny ordinary", "counts")],
        # Neither can happen: the root of the largest and of the smallest number is a normal one.
        "fsqrt": [("huge", "ordinary"), ("tiny", "ordinary")],
    }
    sources["fsub"] = sources["fadd"]
    listed = [(name, text, memory, usual) for name, text, memory, usual in operations()
              if name in ("fscale", "fsqrt", "fst_m32", "fst_m64", "fstp_m32", "fstp_m64")
              or name.split("_")[0].rstrip("p") in sources and name.endswith(("_st0", "_st3", "p"))
              and not name.endswith("p_st0")]
    listed = [(name, text, "none", usual) for name, text, _memory, usual in listed]
    index = {value: n for n, value in enumerate(values)}

    def rows_for(name, _kind):
        base = name.split("_")[0]
        base = base if base in sources else base[:-1]
        rows = {}
        for precision in PRECISIONS:
            for rounding in range(4):
                for direction, exception in enumerate((OVERFLOW, UNDERFLOW)):
                    pair = (int(name[-2:]), "ordinary") if name.startswith("fst") else sources[base][direction]
                    from_sets = [[value for part in str(names).split()
                                  for value in sets.get(part) or sets[int(part)]] for names in pair]
                    for n in range(CANDIDATES):
                        operands = [rng.choice(chosen) for chosen in from_sets]
                        if name.endswith("_st3"):
                            operands = [operands[0], rng.choice(ordinary), rng.choice(ordinary), operands[1]]
                        top = rng.below(8)
                        registers = [index[rng.choice(ordinary)] for _ in range(8)]
                        used = 0
                        for position in range(4):
                            used |= 1 << (top + position & 7)
                        for position, value in enumerate(operands):
                            registers[top + position & 7] = index[value]
                        unmasked = exception if n % 3 else OVERFLOW | UNDERFLOW
                        fcw = 0x40 | 0x3F & ~unmasked | precision << 8 | rounding << 10
                        row = (fcw, top << 11 | rng.next() & 0x4700, used, registers, 0)
                        rows.setdefault(row_key(row), row)
        return list(rows.values())

    def keep(name, rows, after):
        """A few of each cell, and of each operation two that raised neither."""
        cells = {}
        for row in rows:
            status, = struct.unpack_from("<H", after[row_key(row)], STATUS_AT)
            raised = status & (OVERFLOW | UNDERFLOW) & ~row[0]
            precision = 0 if name.startswith("fst") else row[0] >> 8 & 3
            cell = (precision, row[0] >> 10 & 3, raised, status & C1) if raised or name == "fsqrt" else None
            cells.setdefault(cell, []).append(row)
        # A store that raises one clears C1, and there are fewer cells, but more edges.
        per_cell = CASES_PER_STORE_CELL if name.startswith("fst") else CASES_PER_CELL
        return [row for part in cells.values() for row in part[:per_cell]]
    return encode(listed, values, [0xA5A5A5A5A5A5A5A5A5A5], rows_for, keep)


def outcome(row, values, operand, after, reference):
    fcw, fsw, used, registers, memory = row
    out = struct.pack("<HHB8BB", fcw, fsw, used, *registers, memory)
    assert after[:2] == struct.pack("<H", fcw)
    status, = struct.unpack_from("<H", after, STATUS_AT)
    tags, = struct.unpack_from("<H", after, TAGS_AT)
    top = status >> 11 & 7
    changed, contents = 0, b""
    for physical in range(8):
        at = REGISTERS_AT + 10 * (physical - top & 7)
        register = after[at:at + 10]
        if register != values[registers[physical]].to_bytes(10, "little"):
            changed |= 1 << physical
            contents += reference(register)
    out += struct.pack("<HHB", status, tags, changed) + contents
    out += after[FLAGS_AT:FLAGS_AT + 2]
    now = after[MEMORY_AT:MEMORY_AT + 10]
    assert after[MEMORY_AT + 10:MEMORY_AT + 12] == b"\0\0"
    return out + (b"\0" if now == operand else b"\1" + now)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("command", choices=["record", "check", "hunt"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=5000, help="cases per instruction, in a hunt")
    parser.add_argument("--test", help="a test binary to run instead of cargo test")
    parser.add_argument("--file", choices=["float_images", "float_wrapped"], default="float_images",
                        help="for record and check")
    options = parser.parse_args()
    committed = os.path.join(OUT, "data", f"{options.file}.bin")
    if options.command == "hunt":
        data, cases = generate(options.seed + 1000, options.count)
        path = os.path.join(BUILD, "hunt", f"float_images-{options.seed}.bin")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        print(f"{cases} cases recorded in {path}", flush=True)
        command = [options.test] if options.test else \
            ["cargo", "test", "--release", "-p", "uemulator", "--lib", "--"]
        subprocess.run(command + ["--ignored", "--nocapture", "--exact",
                                  "cpu::hwcorpus::float_images::replay_file"], cwd=REPO, check=False,
                       env={**os.environ, "UEMULATOR_HWCORPUS_HUNT": path})
        os.unlink(path)
        return
    data, cases = wrapped() if options.file == "float_wrapped" else generate(0, CASES)
    if options.command == "check":
        with open(committed, "rb") as f:
            same = f.read() == data
        print(f"{options.file}: {'the same' if same else 'DIFFERENT'}")
        sys.exit(not same)
    provenance.claim([f"{options.file}.bin"])
    with open(committed, "wb") as f:
        f.write(data)
    print(f"{options.file}: {cases} cases, {len(data)} bytes")


if __name__ == "__main__":
    main()
