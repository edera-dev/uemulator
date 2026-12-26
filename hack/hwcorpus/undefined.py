#!/usr/bin/env python3
"""Undefined flags and results: measures what the recording host does with everything
undefined_table.py says a manual leaves open, and checks the generators' own lists against it.

    python3 hack/hwcorpus/undefined.py check              # the table against the generators
    python3 hack/hwcorpus/undefined.py measure [--samples N] [--seed N] [--only REGEX]
    python3 hack/hwcorpus/undefined.py verify --seed 2    # measure again, compare the rules with the file

`measure` writes undefined.json. For each row, operand size and undefined flag it says whether the
host's value is a function of the instruction's own inputs (the same over runs that differ in the
incoming flags, the unrelated registers and the instructions before) and, where one of RULES holds
for every sample, that rule. A rule that held is evidence, not proof; `samples` says how much.
"""

import argparse
import functools
import json
import os
import re
import sys

import provenance
import undefined_table as table
from hwcorpus import AF, ARITH, CF, HERE, OF, PF, SF, SZP, ZF, Case, Rng, assemble
from undefined_probe import pack, run, x87_image

OUTPUT = os.path.join(HERE, "undefined.json")
SIZE_NAMES = {8: ("al", "bl", "cl"), 16: ("ax", "bx", "cx"), 32: ("eax", "ebx", "ecx"),
              64: ("rax", "rbx", "rcx")}
RAX, RCX, RDX, RBX = range(4)
RUNS = 4

# Mnemonic: sizes and the forms measured, in terms of a (rax), b (rbx) and c (rcx).
SHIFTS = "shl sal6 shr sar rol ror rcl rcr".split()
ALL = (8, 16, 32, 64)
WIDE = (16, 32, 64)
BMI = (32, 64)
FORMS = {
    **{name: (ALL, ("{m} {a}, {b}",)) for name in ("and", "or", "xor", "test")},
    "test1": (ALL, ("group 0xf6 1 imm",)),
    **{name: (ALL, ("{m} {a}, cl", "{m} {a}, {i}")) for name in SHIFTS if name != "sal6"},
    "sal6": (ALL, ("group 0xd2 6",)),
    **{name: (WIDE, ("{m} {a}, {b}, cl", "{m} {a}, {b}, {i}")) for name in ("shld", "shrd")},
    "mul": (ALL, ("{m} {b}",)),
    "imul": (ALL, ("{m} {b}", "{m} {a}, {b}", "{m} {a}, {b}, 113")),
    "div": (ALL, ("{m} {b}",)),
    "idiv": (ALL, ("{m} {b}",)),
    **{name: (WIDE, ("{m} {a}, {b}", "{m} {a}, {i}")) for name in ("bt", "bts", "btr", "btc")},
    **{name: (WIDE, ("{m} {a}, {b}",)) for name in ("bsf", "bsr", "lzcnt", "tzcnt")},
    **{name: (BMI, ("{m} {a}, {b}, {c}",)) for name in ("andn", "bextr", "bzhi")},
    **{name: (BMI, ("{m} {a}, {b}",)) for name in ("blsi", "blsr", "blsmsk")},
    **{name: ((8,), ("{m}",)) for name in ("aaa", "aas", "daa", "das")},
    **{name: ((8,), ("{m} 10", "{m} 7", "{m} 255")) for name in ("aam", "aad")},
    "bswap": ((16,), (".byte 0x66, 0x0f, 0xc8",)),
}
IN_32_BIT_CODE = ("aaa", "aas", "daa", "das", "aam", "aad")
COUNTED = (*SHIFTS, "sal", "shld", "shrd")
IMMEDIATES = (0, 1, 2, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 63)


class Sample:
    """One vector's operands: a, b, c and d at the operand size, the masked count, and the flags that
    came in; after the run also r (the result: a's register), h (rdx) and the flags."""

    __slots__ = ("a", "b", "c", "d", "count", "bits", "before", "r", "h", "flags", "flag",
                 "wide", "immediate")


def parity(value):
    return not bin(value & 0xFF).count("1") & 1


def bit(value, index):
    return value >> index & 1 if index >= 0 else 0


def msb(s, value):
    return bit(value, s.bits - 1)


def signed(value, bits):
    return value - (1 << bits) if bit(value, bits - 1) else value


def last_out_left(s):
    """The last bit a left shift by the count moves out, 0 past the operand."""
    return bit(s.a, s.bits - s.count) if s.count <= s.bits else 0


def full_turn(s):
    """Whether rcl or rcr goes all the way round through CF, which leaves everything as it was."""
    return s.count % (s.bits + 1) == 0


def aad_sum(s):
    """What aad adds: al and ah times the immediate."""
    return s.a & 0xFF, (s.wide >> 8 & 0xFF) * s.immediate & 0xFF


def add_overflow(x, y):
    return bit((x ^ x + y) & (y ^ x + y), 7)


# What an undefined flag may turn out to be; the first that holds for every sample is reported.
# `s` is a Sample. The "first step" rules are what the flag is after a shift by one, whatever the
# count is.
RULES = {
    "0": lambda s: 0,
    "1": lambda s: 1,
    "unchanged": lambda s: bool(s.before & s.flag),
    "first step: msb(a) ^ msb-1(a)": lambda s: msb(s, s.a) ^ bit(s.a, s.bits - 2),
    "first step: msb(a)": lambda s: msb(s, s.a),
    "first step: msb(a) ^ bit 0 of b": lambda s: msb(s, s.a) ^ s.b & 1,
    "first step: msb(a) ^ CF before": lambda s: msb(s, s.a) ^ s.before & CF,
    "first step: msb(a) ^ bit 0 of a": lambda s: msb(s, s.a) ^ s.a & 1,
    "first step: msb(a) ^ msb-1(a), but unchanged if the count is a multiple of size + 1": lambda s:
        bool(s.before & OF) if full_turn(s) else msb(s, s.a) ^ bit(s.a, s.bits - 2),
    "first step: msb(a) ^ CF before, but unchanged if the count is a multiple of size + 1": lambda s:
        bool(s.before & OF) if full_turn(s) else msb(s, s.a) ^ s.before & CF,
    "msb(r) ^ msb-1(r)": lambda s: msb(s, s.r) ^ bit(s.r, s.bits - 2),
    "bit size - count of a, 0 past it": last_out_left,
    "bit count - 1 of a, 0 past it": lambda s: bit(s.a, s.count - 1),
    "bit 2 * size - count of b": lambda s: bit(s.b, 2 * s.bits - s.count),
    "bit count - size - 1 of b": lambda s: bit(s.b, s.count - s.bits - 1) if s.count > s.bits else 0,
    "msb(r)": lambda s: msb(s, s.r),
    "r == 0": lambda s: s.r == 0,
    "r != 0": lambda s: s.r != 0,
    "even parity of r[7:0]": lambda s: parity(s.r),
    "b == 0": lambda s: s.b == 0,
    "b != 0": lambda s: s.b != 0,
    "even parity of b[7:0]": lambda s: parity(s.b),
    "msb(b)": lambda s: msb(s, s.b),
    "carry of al + ah * imm8": lambda s: sum(aad_sum(s)) > 0xFF,
    "AF of al + ah * imm8": lambda s: sum(term & 15 for term in aad_sum(s)) > 15,
    "OF of al + ah * imm8": lambda s: add_overflow(*aad_sum(s)),
}


def form_code(mnemonic, form, bits, immediate):
    a, b, c = SIZE_NAMES[bits]
    if form.startswith("group"):
        words = form.split()
        opcode = int(words[1], 0) + (bits > 8)
        prefix = {16: b"\x66", 64: b"\x48"}.get(bits, b"")
        tail = b"\x5a" * min(bits // 8, 4) if "imm" in words else b""
        code = prefix + bytes([opcode, 0xC0 | int(words[2]) << 3]) + tail
        return ".byte " + ", ".join(f"{byte:#x}" for byte in code)
    return form.format(m=mnemonic, a=a, b=b, c=c, i=immediate)


def variants(mnemonic, bits):
    """(text, immediate count or None) for every form measured."""
    for form in FORMS[mnemonic][1]:
        for immediate in IMMEDIATES if "{i}" in form else (None,):
            yield form_code(mnemonic, form, bits, immediate), immediate


def interesting(rng, bits):
    pick = rng.below(8)
    if pick == 0:
        return rng.choice([0, 1, 2**bits - 1, 2**(bits - 1), 2**(bits - 1) - 1])
    if pick == 1:
        return 1 << rng.below(bits)
    if pick == 2:
        return (rng.next() & 2**bits - 1) >> rng.below(bits)
    return rng.next() & 2**bits - 1


def draw(rng, mnemonic, text, bits, immediate, when, samples):
    """`samples` operand sets for which the condition `when` holds."""
    out = []
    predicate = table.CONDITIONS[when]
    for _ in range(samples * 60):
        if len(out) == samples:
            break
        s = Sample()
        s.bits = bits
        s.immediate = int(text.split()[-1]) if text.startswith("aad") else immediate or 0
        s.a, s.b = interesting(rng, bits), interesting(rng, bits)
        s.c, s.d = interesting(rng, bits), interesting(rng, bits)
        s.count = 0
        if when == "source = 0":
            s.b = 0
        if mnemonic in COUNTED:
            if immediate is None:
                s.c = s.c & ~0xFF | rng.choice([rng.below(256), rng.below(bits + 2), bits])
            count = s.c & 0xFF if immediate is None else immediate
            s.count = count & (63 if bits == 64 else 31)
        elif mnemonic in ("bextr", "bzhi"):
            s.c = rng.below(72) | rng.below(72) << 8 if rng.chance(3, 4) else s.c
        elif mnemonic in ("div", "idiv"):
            if not divisible(s, mnemonic, rng):
                continue
        elif mnemonic in IN_32_BIT_CODE:
            s.a = rng.below(0x10000)
        if predicate(s):
            out.append(s)
    return out


def divisible(s, mnemonic, rng):
    """Whether the division gives no #DE, after making the dividend small enough for most."""
    half = 2**s.bits
    if s.b == 0:
        return False
    if mnemonic == "div":
        s.d %= s.b
    else:
        s.d = half - 1 if msb(s, s.a) and rng.chance(1, 2) else rng.below(2**min(s.bits - 1, 6))
    dividend = s.d << s.bits | s.a
    if mnemonic == "div":
        return dividend // s.b < half
    dividend, divisor = signed(dividend, 2 * s.bits), signed(s.b, s.bits)
    quotient = abs(dividend) // abs(divisor)
    return quotient < half // 2


def vector_of(s, mnemonic, rng, flags, noise):
    """The registers for one sample; what lies above the operands is junk that differs per run."""
    keep = 2**s.bits - 1

    def register(value):
        return rng.next() & ~keep | value if s.bits < 64 else value

    a = register(s.a)
    if mnemonic in IN_32_BIT_CODE:
        a = rng.next() & 0xFFFF0000 | s.a
    elif s.bits == 8 and mnemonic in ("div", "idiv"):
        a = rng.next() & ~0xFFFF | s.d << 8 | s.a
    s.before, s.wide = flags, a
    return pack((a, register(s.c), register(s.d), register(s.b), rng.next(), rng.next()), flags, noise)


@functools.cache
def codes():
    """{text: bytes} for every form of every mnemonic."""
    texts = {}
    for mnemonic, (sizes, _forms) in FORMS.items():
        for bits in sizes:
            for text, _immediate in variants(mnemonic, bits):
                texts[text] = (".code32\n" if mnemonic in IN_32_BIT_CODE else "") + text
    cases = [Case(text, asm, 0) for text, asm in texts.items()]
    assemble(cases)
    return {case.name: case.code[:-1] for case in cases}


def measure_form(text, mnemonic, bits, immediate, row, samples, rng):
    """(samples, runs) for one form. Each sample runs RUNS times: the first two with the same flags in,
    the rest with others, and every time with other junk above and beside the operands and other
    instructions before."""
    drawn = draw(rng, mnemonic, text, bits, immediate, row.when, samples)
    if not drawn:
        return [], []
    code32 = mnemonic in IN_32_BIT_CODE
    runs = []
    for turn in range(RUNS):
        vectors, befores = [], []
        for at, s in enumerate(drawn):
            flags = runs[0][0][at][0] if turn == 1 else rng.next() & ARITH
            vectors.append(vector_of(s, mnemonic, rng, flags, turn + 4 * rng.below(1 << 20)))
            befores.append((flags, s.wide))
        afters = run(codes()[text], vectors, 32 if code32 else 64)
        assert not any(after.fault for after in afters), text
        runs.append((befores, afters))
    return drawn, runs


def fill(s, before, after, flag=0):
    keep = 2**s.bits - 1
    s.before, s.wide = before
    s.r, s.h, s.flags, s.flag = after.gpr[RAX] & keep, after.gpr[RDX] & keep, after.rflags, flag
    if s.bits == 8:
        s.h = after.gpr[RAX] >> 8 & 0xFF


def describe(drawn, runs, flag):
    """(what kind of thing `flag` is, the rules of RULES that hold for every sample)."""
    first, second = runs[0][1], runs[1][1]
    if any((a.rflags ^ b.rflags) & flag for a, b in zip(first, second)):
        return "varies", []
    alive = dict(RULES)
    for befores, afters in runs:
        for s, before, after in zip(drawn, befores, afters):
            fill(s, before, after, flag)
            got = bool(after.rflags & flag)
            alive = {name: rule for name, rule in alive.items() if bool(rule(s)) == got}
        if not alive:
            break
    if any((a.rflags ^ b.rflags) & flag for _b, afters in runs[2:] for a, b in zip(first, afters)):
        return "function of the operands and the flags before", list(alive)
    return "function of the operands", list(alive)


def summary(found):
    """One rule for all forms if there is one, else one per kind of form. `found` is a list of
    (form, kind, rules)."""
    def common(entries):
        rules = [rule for rule in RULES if all(rule in alive for _f, _k, alive in entries)]
        if rules:
            return rules[0]
        kinds = {kind for _form, kind, _alive in entries}
        return "varies" if "varies" in kinds else "no rule found: " + max(kinds, key=len)

    everywhere = common(found)
    forms = list(dict.fromkeys(form for form, _k, _a in found))
    if everywhere in RULES or len(forms) == 1:
        return everywhere
    return {form: common([entry for entry in found if entry[0] == form]) for form in forms}


def contradictions(row, drawn, runs):
    """Claims of a constant or an unchanged flag, in either manual, that the host does not keep."""
    found = set()
    for vendor, claim in (("intel", row.intel), ("amd", row.amd)):
        for (name, flag), letter in zip(table.FLAG_ORDER, claim):
            for befores, afters in runs:
                for before, after in zip(befores, afters):
                    want = {"0": 0, "1": flag, "-": before[0] & flag}.get(letter)
                    if want is not None and after.rflags & flag != want:
                        found.add(f"{vendor} {name} {letter}")
    return sorted(found)


def result_of(mnemonic, row, drawn, runs):
    """Rules for a result a manual leaves undefined: `r` is a's register at its full width."""
    if not row.result:
        return None
    candidates = {
        "unchanged": lambda s, r: r == s.wide,
        "unchanged, bits 63:32 cleared": lambda s, r: r == s.wide & 0xFFFFFFFF,
        "zero, the rest of the register unchanged": lambda s, r: r == s.wide & ~0xFFFF,
        "a:b:a shifted left as one 48-bit value": lambda s, r:
            r & 0xFFFF == ((s.a << 32 | s.b << 16 | s.a) << s.count) >> 32 & 0xFFFF,
        "a:b:a shifted right as one 48-bit value": lambda s, r:
            r & 0xFFFF == (s.a << 32 | s.b << 16 | s.a) >> s.count & 0xFFFF,
    }
    for befores, afters in runs:
        for s, before, after in zip(drawn, befores, afters):
            fill(s, before, after)
            candidates = {name: rule for name, rule in candidates.items() if rule(s, after.gpr[RAX])}
    return next(iter(candidates), "no rule found")


def measure(samples, seed, only):
    out = []
    for row in table.ROWS:
        for mnemonic in row.mnemonics.split():
            undefined = table.mask_of(row.intel, "U") | table.mask_of(row.amd, "U")
            if mnemonic not in FORMS or not re.match(only, mnemonic):
                continue
            for bits in FORMS[mnemonic][0]:
                merged, total, broken, result = {}, 0, set(), set()
                rng = Rng(seed)
                for text, immediate in variants(mnemonic, bits):
                    if text not in codes():
                        continue  # imul has no two-operand form for bytes
                    drawn, runs = measure_form(text, mnemonic, bits, immediate, row, samples, rng)
                    total += len(drawn)
                    if not drawn:
                        continue
                    broken.update(contradictions(row, drawn, runs))
                    form = "by an immediate" if immediate is not None else \
                        "by cl" if text.endswith(", cl") else text
                    for name, flag in table.FLAG_ORDER:
                        if undefined & flag:
                            merged.setdefault(name, []).append((form, *describe(drawn, runs, flag)))
                    if row.result:
                        result.add(result_of(mnemonic, row, drawn, runs))
                if not total:
                    continue
                record = {"mnemonic": mnemonic, "bits": bits, "when": row.when, "intel": row.intel,
                          "amd": row.amd, "manuals_sure": row.sure, "samples": total * RUNS,
                          "host": {name: summary(found) for name, found in merged.items()}}
                if row.result:
                    record["host"]["result"] = " or ".join(sorted(result))
                    record["undefined_result"] = row.result
                if row.note:
                    record["note"] = row.note
                if broken:
                    record["host_contradicts"] = sorted(broken)
                out.append(record)
                print(mnemonic, bits, row.when, record["host"], record.get("host_contradicts", ""),
                      total, flush=True)
    return out


# How to write each x87 instruction without touching anything but the stack below rsp.
X87_FORMS = {
    **{name: f"{name} st, st(1)" for name in
       "fadd fsub fsubr fmul fdiv fdivr fcmovb fcmove fcmovbe fcmovu fcmovnb fcmovne fcmovnbe "
       "fcmovnu fcomi fcomip fucomi fucomip".split()},
    **{name: f"{name} st(1), st" for name in "faddp fsubp fsubrp fmulp fdivp fdivrp".split()},
    **{name: f"{name} st(1)" for name in "fld fst fstp fxch ffree fcom fcomp fucom fucomp".split()},
    **{name: f"{name} dword ptr [rsp - 64]" for name in
       "fiadd fisub fisubr fimul fidiv fidivr fild fist fistp fisttp ficom ficomp".split()},
    **{name: f"{name} tbyte ptr [rsp - 64]" for name in ("fbld", "fbstp")},
    "fldcw": "fnstcw word ptr [rsp - 64]\nfldcw word ptr [rsp - 64]",
    "fnstcw": "fnstcw word ptr [rsp - 64]", "fnstsw": "fnstsw ax", "fnstenv": "fnstenv [rsp - 64]",
}
CODE_BITS = 0x4500


def x87_operand(rng):
    """An 80-bit value: mostly within the range of the transcendentals, now and then special."""
    pick = rng.below(10)
    if pick == 0:
        return rng.choice([0, 1 << 79, 0x7FFF << 64 | 1 << 63, 0xFFFF << 64 | 3 << 62, 0x3FFF << 64 | 1 << 63])
    exponent = 0x3FFF + rng.below(12) - 10 if pick < 8 else 0x3FFF + rng.below(130)
    return (rng.below(2) << 15 | exponent) << 64 | rng.next() | 1 << 63


def measure_x87(samples, seed, only):
    out = []
    names = [(row, name) for row in table.X87_ROWS for name in row.mnemonics.split()
             if re.match(only, name)]
    cases = [Case(name, X87_FORMS.get(name, name), 0) for _row, name in names]
    assemble(cases)
    code = {case.name: case.code[:-1] for case in cases}
    for row, name in names:
        undefined = table.mask_of(row.intel, "U", table.CODE_ORDER) | \
            table.mask_of(row.amd, "U", table.CODE_ORDER)
        rng = Rng(seed)
        vectors, befores = [], []
        for _ in range(samples):
            registers = (x87_operand(rng), x87_operand(rng))
            for codes_in in (0, CODE_BITS, 0x4000, 0x400, 0x100):
                vectors.append(pack(noise=rng.below(1 << 20), x87=x87_image(registers, codes_in)))
                befores.append(codes_in)
        afters = run(code[name], vectors)
        host = {}
        for code_name, flag in table.CODE_ORDER:
            if not undefined & flag:
                continue
            if all(not (after.fsw() ^ before) & flag for before, after in zip(befores, afters)):
                host[code_name] = "unchanged"
            elif not any(after.fsw() & flag for after in afters):
                host[code_name] = "0"
            else:
                same = all(len({afters[at + n].fsw() & flag for n in range(5)}) == 1
                           for at in range(0, len(afters), 5))
                host[code_name] = "function of the operands" if same else "no rule found"
        contradicted = sorted(
            f"{vendor} {code_name} {letter}"
            for vendor, claim in (("intel", row.intel), ("amd", row.amd))
            for (code_name, flag), letter in zip(table.CODE_ORDER, claim)
            if letter in "0-" and any((after.fsw() ^ (before if letter == "-" else 0)) & flag
                                      for before, after in zip(befores, afters)))
        record = {"mnemonic": name, "when": row.when, "intel": row.intel, "amd": row.amd,
                  "manuals_sure": row.sure, "samples": len(vectors), "host": host}
        if row.note:
            record["note"] = row.note
        if contradicted:
            record["host_contradicts"] = contradicted
        print(name, host, contradicted or "")
        out.append(record)
    return out


SIZE_WORDS = {"byte": 8, "word": 16, "dword": 32, "qword": 64}
# Mnemonics a disassembler or an assembler writes in more than one way.
SHIFT_BY_CL = re.compile(r", cl$")


def operand_size(text):
    """The operand size of an instruction in Intel syntax, from its first operand."""
    operand = text.split(None, 1)[1].split(",")[0] if " " in text else ""
    first = operand.split()[0] if operand else ""
    if first in SIZE_WORDS:
        return SIZE_WORDS[first]
    if re.fullmatch(r"r(\d+|[a-ds][xip]|[sb]p|[sd]i)", first):
        return 64
    if re.fullmatch(r"e..|r\d+d", first):
        return 32
    if re.fullmatch(r"[abcd][lh]|(sp|bp|si|di)l|r\d+b", first):
        return 8
    return 16


def operands_of(case, text):
    """What the conditions need to know of a case's one instruction, or None if it is not known."""
    bits = operand_size(text)
    operands = table.Operands(bits=bits)
    mnemonic = text.split()[0]
    if mnemonic in COUNTED:
        last = text.rsplit(",", 1)[-1].strip()
        if SHIFT_BY_CL.search(text):
            if RCX not in case.overrides:
                return None
            count = case.overrides[RCX] & 0xFF
        else:
            count = int(last, 0) & 0xFF
        operands.count = count & (63 if bits == 64 else 31)
    elif mnemonic in ("bsf", "bsr"):
        operands.b = 0 if "zero" in case.name else 1
    return operands


# Where a generator's own list differs from the table, and why that stands: (what it does with the
# flags, mnemonics, flags) to the reason.
ACCEPTED = {
    ("compared", "bt btc btr bts", "ZF"):
        "only the APM's table, as remembered, calls it undefined; the SDM says it is unaffected",
    ("compared", "fld1 fnclex fnstsw", "C3+C2+C0"):
        "left as they were; the SDM's word for a value the instruction does not touch",
    ("compared", "shld shrd", "SF+ZF+PF"):
        "undefined only past a 16-bit operand's size: the sweep's few such cases follow the host",
    ("lost", "sar", "CF"): "the `undefined` category compares it by count",
    ("lost", "fcomi fcomip fucomi fucomip", "C3+C2+C0"): "the `x87` category compares them",
    ("lost", "fsin fcos fsincos fptan", "C2"): "no sweep has them; approx.py records C2",
}


def check():
    """Compares every flag mask the generators make with the table; returns the number of
    differences that nothing explains."""
    import categories_int
    import sweep
    found = {}
    for name in ("alu", "shifts", "muldiv", "bits", "bmi"):
        cases, _blobs = categories_int.CATEGORIES[name][1]()
        for case in cases:
            text = case.asm.split("\n")[0].removeprefix("lock ")
            mnemonic = text.split()[0]
            if "\n" in case.asm and "zero" not in case.name:
                continue  # a chain: Flags follows it one instruction at a time
            operands = operands_of(case, text)
            undefined = table.undefined_flags(mnemonic, operands) if operands else \
                table.undefined_by_either(mnemonic)
            compared = case.flags_mask & ARITH
            for kind, flags in (("compared", compared & undefined), ("lost", ARITH & ~compared & ~undefined)):
                if flags:
                    key = (kind, name, mnemonic, "+".join(n for n, f in table.FLAG_ORDER if flags & f))
                    found.setdefault(key, []).append(case.asm)
    for mnemonic in sorted(set(sweep.UNDEFINED_FLAGS) | {m for row in table.ROWS for m in row.mnemonics.split()}):
        if mnemonic in sweep.SHIFTS:
            continue  # by count, below
        masked, undefined = sweep.UNDEFINED_FLAGS.get(mnemonic, 0), table.undefined_by_either(mnemonic)
        for kind, flags in (("compared", undefined & ~masked), ("lost", masked & ~undefined)):
            if flags:
                names = "+".join(n for n, f in table.FLAG_ORDER if flags & f)
                found[kind, "sweep", mnemonic, names] = [mnemonic]
    for mnemonic in COUNTED:
        for bits in (16, 32, 64) if mnemonic in ("shld", "shrd") else (8, 16, 32, 64):
            for count in range(64 if bits == 64 else 32):
                masked = sweep.undefined_after_shift(mnemonic, bits, count)
                undefined = table.undefined_flags(mnemonic, table.Operands(count=count, bits=bits))
                for kind, flags in (("compared", undefined & ~masked), ("lost", masked & ~undefined)):
                    if flags:
                        names = "+".join(n for n, f in table.FLAG_ORDER if flags & f)
                        found.setdefault((kind, "sweep", mnemonic, names), []).append((bits, count))
    for row in table.X87_ROWS:
        for mnemonic in row.mnemonics.split():
            defined = bool(sweep.C_DEFINED.match(mnemonic))
            undefined = table.mask_of(row.intel, "U", table.CODE_ORDER) & sweep.C_UNDEFINED
            if defined and undefined:
                found["compared", "sweep", mnemonic, "C0+C2+C3"] = [mnemonic]
            if not defined and undefined != sweep.C_UNDEFINED:
                codes_lost = "+".join(n for n, f in table.CODE_ORDER
                                      if f & sweep.C_UNDEFINED & ~undefined)
                found["lost", "sweep", mnemonic, codes_lost] = [mnemonic]
    unexplained = 0
    for (kind, where, mnemonic, flags), examples in sorted(found.items()):
        reason = next((text for (k, names, f), text in ACCEPTED.items()
                       if k == kind and mnemonic in names.split() and set(flags.split("+")) <= set(f.split("+"))), None)
        what = "compares an undefined" if kind == "compared" else "does not compare a defined"
        print(f"{where}: {mnemonic} {what} {flags} ({len(examples)}, e.g. {examples[0]!r}): "
              f"{reason or 'UNEXPLAINED'}")
        unexplained += reason is None
    return unexplained


def record(options):
    integer = measure(options.samples, options.seed, options.only)
    x87 = measure_x87(options.samples, options.seed, options.only)
    return {"about": "Written by undefined.py; do not edit. `intel` and `amd` are what undefined_table.py "
                     "remembers of the manuals (flags in the order OF SF ZF AF PF CF, x87 codes C3 C2 C1 "
                     "C0; M defined, 0 and 1 constant, - unchanged, U undefined), `host` is what the "
                     "processor did: a rule that held for every sample. a is the destination's old value, "
                     "b the source, r the result, all at the operand size.",
            "processor": provenance.identity(), "seed": options.seed, "integer": integer, "x87": x87}


def write(measured):
    with open(OUTPUT, "w") as f:
        f.write("{\n")
        for key in ("about", "processor", "seed"):
            f.write(f" {json.dumps(key)}: {json.dumps(measured[key])},\n")
        for key in ("integer", "x87"):
            rows = ",\n".join("  " + json.dumps(row) for row in measured[key])
            f.write(f" {json.dumps(key)}: [\n{rows}\n ]" + (",\n" if key == "integer" else "\n"))
        f.write("}\n")


def verify(options):
    """Measures with another seed; the rules must be the ones in the file."""
    with open(OUTPUT) as f:
        recorded = json.load(f)
    if not provenance.same_processor(recorded["processor"]):
        print(f"recorded on another processor: {recorded['processor']}")
    fresh = record(options)

    def rules(measured):
        return {(row["mnemonic"], row.get("bits"), row["when"]): row["host"]
                for key in ("integer", "x87") for row in measured[key]
                if re.match(options.only, row["mnemonic"])}

    before, now = rules(recorded), rules(fresh)
    differences = [key for key in before if before[key] != now.get(key)]
    for key in differences:
        print(f"{key}: recorded {before[key]}, now {now.get(key)}")
    print(f"{len(before)} rows, {len(differences)} differ")
    return len(differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "measure", "verify"])
    parser.add_argument("--samples", type=int, default=2000, help="operand sets per form")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--only", default="")
    options = parser.parse_args()
    if options.command == "check":
        sys.exit(check() != 0)
    if options.command == "verify":
        sys.exit(verify(options) != 0)
    write(record(options))


if __name__ == "__main__":
    main()
