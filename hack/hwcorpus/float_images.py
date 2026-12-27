#!/usr/bin/env python3
"""x87 instructions on whole register stacks, with exceptions unmasked: what is written, what is
popped or pushed, and what is pending afterwards. Each case is an fnsave image before and after.

    python3 hack/hwcorpus/float_images.py record|check
    python3 hack/hwcorpus/float_images.py hunt --seed N [--count CASES] [--test BINARY]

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
    index = {value: n for n, value in reversed(list(enumerate(values)))}

    def reference(raw):
        value = int.from_bytes(raw, "little")
        return bytes([index[value]]) if value in index else bytes([KNOWN_LIMIT]) + raw

    host = Host()
    groups = bytearray()
    listed = operations()
    codes = [Case(name, stub(text), 0) for name, text, _, _ in listed]
    assemble(codes)
    assert len(codes) == len(listed), "the assembler refused a form"
    for case, (name, _, kind, usual) in zip(codes, listed):
        start, length = first[kind]
        rows = [(*initial(rng, name, len(values), classes), start + rng.below(length)) for _ in range(count)]
        body = bytearray()
        for at in range(0, count, AREA_BYTES // SLOT):
            part = rows[at:at + AREA_BYTES // SLOT]
            images = [image(values, *row[:4]) for row in part]
            operands = [memory[row[4]].to_bytes(10, "little") for row in part]
            data = host.request(BATCH, case.code, len(part), MASKED,
                                [b"".join(i.ljust(SLOT, b"\0") for i in images),
                                 b"".join(o.ljust(16, b"\0") for o in operands)], SLOT * len(part), 0)
            for n, (row, operand) in enumerate(zip(part, operands)):
                body += outcome(row, values, operand, data[SLOT * n:SLOT * (n + 1)], reference)
        masks = [mask for pair in compared(name, usual) for mask in pair]
        groups += short(name) + struct.pack("<HBHBHBHH", *masks, len(case.code), count) + case.code + body
    out = bytearray(b"HWI1")
    for table in (values, memory):
        out += struct.pack("<H", len(table)) + b"".join(v.to_bytes(10, "little") for v in table)
    return bytes(out + struct.pack("<H", len(listed)) + groups), len(listed) * count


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
    options = parser.parse_args()
    committed = os.path.join(OUT, "data", "float_images.bin")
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
    data, cases = generate(0, CASES)
    if options.command == "check":
        with open(committed, "rb") as f:
            same = f.read() == data
        print(f"float_images: {'the same' if same else 'DIFFERENT'}")
        sys.exit(not same)
    provenance.claim(["float_images.bin"])
    with open(committed, "wb") as f:
        f.write(data)
    print(f"float_images: {cases} cases, {len(data)} bytes")


if __name__ == "__main__":
    main()
