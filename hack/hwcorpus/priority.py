#!/usr/bin/env python3
"""Fault priority: every pair of things that can be wrong with one instruction, run on the host to
see which one it reports and what it had done by then. Each instruction runs with its memory
operand (or both of them, crossed) at every address in KINDS, with RFLAGS.AC and TF clear and set.

    python3 hack/hwcorpus/priority.py                 # record data/priority.bin
    python3 hack/hwcorpus/priority.py --only REGEX --print [--out F]
"""

import argparse
import os
import re

from hwcorpus import (MODE_COMPAT32, MODE_USER64, OUT, OVERRIDE_FCW, OVERRIDE_MODE,
                      OVERRIDE_MXCSR, OVERRIDE_RFLAGS)
from footprint import (ALIGNMENT_CHECK, AMD_POINTERS, BASE_STATE, GP_VECTOR, IMAGE_ALIGNMENT,
                       LONG_IMAGE, ONLY32, ONLY64, RBP, RBX, RCX, RDI, RDX, RSI, RSP, Implicit,
                       checks_alignment, mark)
from footprint_host import (FILL_PATTERN, FILL_ZERO, IGNORE_ALL, IGNORE_CR2, IGNORE_STATE, NONE,
                            OTHER, OVERRIDE_FSW, OVERRIDE_FTW, OVERRIDE_VECTOR, PAGE, READ, WINDOW,
                            WRITE, Sweep, check_host, record, supported, write_file)

TRAP_FLAG = 1 << 8

# Read-write, read-write, read-write, absent, read-write (OTHER), read-only, absent, read-write.
LAYOUT = [WRITE, WRITE, WRITE, NONE, WRITE, READ, NONE, WRITE]
WRITABLE, ABSENT, READ_ONLY = OTHER, WINDOW + 3 * PAGE, WINDOW + 5 * PAGE
MIDDLE = 0x400
FIRST_NON_CANONICAL = 1 << 47
FIRST_HIGH_CANONICAL = 0xFFFF_8000_0000_0000

# Where an operand can be. A name ending in _4 is aligned for 4 bytes and no more, in _1 not at
# all; the ones named for two pages straddle them, if they are longer than that.
KINDS = {
    "writable": WRITABLE + MIDDLE,
    "writable_4": WRITABLE + MIDDLE + 4,
    "writable_1": WRITABLE + MIDDLE + 1,
    "absent": ABSENT + MIDDLE,
    "absent_1": ABSENT + MIDDLE + 1,
    "read_only": READ_ONLY + MIDDLE,
    "read_only_1": READ_ONLY + MIDDLE + 1,
    "writable_absent_4": ABSENT - 4,
    "writable_absent_1": ABSENT - 1,
    "absent_writable_4": WINDOW + 7 * PAGE - 4,
    "absent_writable_1": WINDOW + 7 * PAGE - 1,
    "writable_read_only_4": READ_ONLY - 4,
    "writable_read_only_1": READ_ONLY - 1,
    "read_only_absent_4": READ_ONLY + PAGE - 4,
    "read_only_absent_1": READ_ONLY + PAGE - 1,
    "absent_page_end_1": WINDOW + 4 * PAGE - 1,
}
# 64-bit code only, and the ones that are misaligned besides.
KINDS64 = {"non_canonical": FIRST_NON_CANONICAL + PAGE}
MISALIGNED64 = {
    "non_canonical_1": FIRST_NON_CANONICAL + PAGE + 1,
    "into_high_half_1": FIRST_HIGH_CANONICAL - 1,
}
NO_FLAGS, AC, TF = 0, ALIGNMENT_CHECK, TRAP_FLAG


ALL_KINDS = {**KINDS, **KINDS64, **MISALIGNED64}


def one_operand(register, mode):
    """Every address, under every combination of AC and TF."""
    sets = [KINDS] if mode == MODE_COMPAT32 else [{**KINDS, **KINDS64}, MISALIGNED64]
    return [Sweep(LAYOUT, {OVERRIDE_RFLAGS: flags},
                  positions=[{register: address} for address in addresses.values()])
            for addresses in sets for flags in (NO_FLAGS, AC, TF, AC | TF)]


def two_operands(first, second, mode):
    """Every pair of addresses, `first` varying slowest."""
    addresses = (KINDS if mode == MODE_COMPAT32 else ALL_KINDS).values()
    return [Sweep(LAYOUT, {OVERRIDE_RFLAGS: flags},
                  positions=[{first: a, second: b} for a in addresses for b in addresses])
            for flags in (NO_FLAGS, AC)]


class Grid:
    """Forms and the sweeps each is to be run through."""

    def __init__(self):
        self.implicit = Implicit()
        self.sweeps = []

    def add(self, name, asm, sweeps, overrides=None, fill=FILL_PATTERN,
            modes=(MODE_USER64, MODE_COMPAT32)):
        for mode in modes:
            self.implicit.add(name, asm, None, overrides, fill, (mode,))
            self.sweeps.append(sweeps(mode))

    def one(self, name, asm, register=RBX, **options):
        self.add(name, asm, lambda mode: one_operand(register, mode), **options)

    def two(self, name, asm, first, second, **options):
        self.add(name, asm, lambda mode: two_operands(first, second, mode), **options)

    def forms(self):
        forms = self.implicit.assembled()
        for form, sweeps in zip(forms, self.sweeps):
            for sweep in sweeps:
                form.run(sweep)
        return forms


def accesses():
    """One operand of every size and kind of access, through DS and (in 64-bit code only the
    vector changes) through SS."""
    g = Grid()
    for name, base, register in (("ds", "{bx}", RBX), ("ss", "{bp}", RBP)):
        for size, a in (("byte", "al"), ("word", "ax"), ("dword", "eax")):
            g.one(f"load_{name}", f"mov {a}, {size} ptr [{base}]", register)
            g.one(f"store_{name}", f"mov {size} ptr [{base}], {a}", register)
            g.one(f"modify_{name}", f"add {size} ptr [{base}], {a}", register)
            g.one(f"locked_{name}", f"lock add {size} ptr [{base}], {a}", register)
        for text in ("mov rax, {0}", "mov {0}, rax", "add {0}, rax", "lock xadd {0}, rax"):
            g.one(f"quadword_{name}", text.format(f"qword ptr [{base}]"), register, modes=ONLY64)
        for text in ("movaps xmm1, [{0}]", "movaps [{0}], xmm1", "movups xmm1, [{0}]",
                     "movups [{0}], xmm1", "paddb xmm1, [{0}]", "movsd xmm1, [{0}]",
                     "movss [{0}], xmm1", "movq mm1, [{0}]", "movq [{0}], mm1",
                     "vmovaps ymm1, [{0}]", "vmovaps [{0}], ymm1", "vmovups ymm1, [{0}]",
                     "vmovups [{0}], ymm1", "vmovaps zmm1, [{0}]", "vmovups [{0}], zmm1",
                     "movntdq [{0}], xmm1", "movntdqa xmm1, [{0}]"):
            g.one(f"vector_{name}", text.format(base), register)
        for text in ("fld dword ptr [{0}]", "fld qword ptr [{0}]", "fld tbyte ptr [{0}]",
                     "fild word ptr [{0}]", "fstp dword ptr [{0}]", "fstp qword ptr [{0}]",
                     "fistp word ptr [{0}]", "fnstcw [{0}]", "fnstsw [{0}]", "fnstenv [{0}]",
                     "fstp tbyte ptr [{0}]", "fbstp [{0}]"):
            g.one(f"x87_{name}", text.format(base), register)
        for text in ("cmpxchg8b [{0}]", "fxsave [{0}]", "bts dword ptr [{0}], 3",
                     "bt dword ptr [{0}], 3", "xchg dword ptr [{0}], eax", "movnti [{0}], eax",
                     "movbe eax, [{0}]", "clflush [{0}]", "prefetcht0 [{0}]", "stmxcsr [{0}]"):
            g.one(f"other_{name}", text.format(base), register)
        g.one(f"other_{name}", f"cmpxchg16b [{base}]", register, modes=ONLY64)
        g.one(f"zeros_{name}", f"ldmxcsr [{base}]", register, fill=FILL_ZERO)
        g.one(f"zeros_{name}", f"fldcw [{base}]", register, fill=FILL_ZERO)
        g.one(f"zeros_{name}", f"fldenv [{base}]", register, fill=FILL_ZERO)
        g.one(f"zeros_{name}", f"fxrstor [{base}]", register, fill=FILL_ZERO)
        g.one(f"selector_{name}", f"mov es, word ptr [{base}]", register, fill=FILL_ZERO)
        # A reserved bit of MXCSR is #GP(0) too.
        g.one(f"reserved_{name}", f"ldmxcsr [{base}]", register)
        g.one(f"reserved_{name}", f"fxrstor [{base}]", register)
        g.one(f"selector_{name}", f"mov ds, word ptr [{base}]", register)
        # Divides that fail once they have their operand.
        for size in ("byte", "word", "dword"):
            for operation in ("div", "idiv"):
                g.one(f"divide_by_zero_{name}", f"{operation} {size} ptr [{base}]", register,
                      fill=FILL_ZERO)
        g.one(f"divide_overflow_{name}", f"div dword ptr [{base}]", register,
              overrides={RDX: 0xFFFFFFFF})
        g.one(f"bound_{name}", f"bound eax, [{base}]", register, modes=ONLY32)
    return g.forms()


def undefined():
    """Encodings that are #UD whatever their operand, and ones a user program may not use."""
    g = Grid()
    for name, asm in (
            ("lock_load", ".byte 0xf0, 0x03, 0x03 # lock add eax, [rbx]"),
            ("lock_store", ".byte 0xf0, 0x89, 0x03 # lock mov [rbx], eax"),
            ("lock_bt", ".byte 0xf0, 0x0f, 0xa3, 0x03 # lock bt [rbx], eax"),
            ("lock_movaps", ".byte 0xf0, 0x0f, 0x28, 0x03 # lock movaps xmm0, [rbx]"),
            ("ud1", ".byte 0x0f, 0xb9, 0x03 # ud1 eax, [rbx]"),
            ("mov_to_cs", ".byte 0x8e, 0x0b # mov cs, [rbx]"),
            ("mov_segment_6", ".byte 0x8e, 0x33 # mov ?, [rbx]"),
            ("group_4", ".byte 0xfe, 0x13 # fe /2 [rbx]"),
            ("group_5", ".byte 0xff, 0x3b # ff /7 [rbx]"),
            ("group_11", ".byte 0xc7, 0x0b, 0, 0, 0, 0 # c7 /1 [rbx]"),
            ("pop_group", ".byte 0x8f, 0x0b # 8f /1 [rbx], short XOP"),
            ("bit_group", ".byte 0x0f, 0xba, 0x03, 1 # 0f ba /0 [rbx]"),
            ("x87_d9_1", ".byte 0xd9, 0x0b # d9 /1 [rbx]"),
            ("x87_db_4", ".byte 0xdb, 0x23 # db /4 [rbx]"),
            ("x87_dd_5", ".byte 0xdd, 0x2b # dd /5 [rbx]"),
            ("vex_vvvv", ".byte 0xc5, 0xf0, 0x28, 0x03 # vmovaps xmm0, xmm1, [rbx]"),
            ("vex_after_66", ".byte 0x66, 0xc5, 0xf8, 0x28, 0x03 # 66 vmovaps xmm0, [rbx]"),
            ("evex_zero_store",
             ".byte 0x62, 0xf1, 0x7c, 0xc9, 0x29, 0x03 # vmovaps [rbx]{k1}{z}, zmm0"),
            ("evex_length_3", ".byte 0x62, 0xf1, 0x7c, 0x68, 0x28, 0x03 # EVEX length 3"),
            ("evex_broadcast", ".byte 0x62, 0xf1, 0x7c, 0x58, 0x28, 0x03 # vmovaps {1to16}")):
        g.one("undefined_" + name, asm)
    for name in ("lgdt", "lidt", "lldt", "ltr", "lmsw", "invlpg"):
        operand = "word ptr " if name in ("lldt", "ltr", "lmsw") else ""
        for base, register in (("{bx}", RBX), ("{bp}", RBP)):
            g.one("privileged_" + name, f"{name} {operand}[{base}]", register)
    for letter in "bwd":
        g.one("port_ins", f"ins{letter}", RDI)
        g.one("port_outs", f"outs{letter}", RSI)
        g.one("port_ins_zero", f"rep ins{letter}", RDI, overrides={RCX: 0})
        g.one("port_outs_zero", f"rep outs{letter}", RSI, overrides={RCX: 0})
    for mode, name in ((ONLY64, "xrstors"), (ONLY64, "xsaves")):
        g.one("privileged_" + name, f"{name} [rbx]", modes=mode)
    return g.forms()


def pairs():
    """Instructions with two memory operands: which side is looked at first."""
    g = Grid()
    for letter in "bwdq":
        modes = ONLY64 if letter == "q" else (MODE_USER64, MODE_COMPAT32)
        g.two("movs", "movs" + letter, RSI, RDI, modes=modes)
        g.two("cmps", "cmps" + letter, RSI, RDI, modes=modes)
        g.two("rep_movs", "rep movs" + letter, RSI, RDI, overrides={RCX: 2}, modes=modes)
    g.two("rep_cmps", "repe cmpsb", RSI, RDI, overrides={RCX: 2}, fill=FILL_ZERO)
    for size, modes in (("word", (MODE_USER64, MODE_COMPAT32)), ("qword", ONLY64),
                        ("dword", ONLY32)):
        g.two("push_memory", f"push {size} ptr [{{bx}}]", RBX, RSP, modes=modes)
        g.two("pop_memory", f"pop {size} ptr [{{bx}}]", RBX, RSP, modes=modes)
    # The target is 0, where nothing is mapped: a fetch after everything else has succeeded.
    g.two("call_memory", "call qword ptr [rbx]", RBX, RSP, fill=FILL_ZERO, modes=ONLY64)
    g.two("call_memory", "call dword ptr [ebx]", RBX, RSP, fill=FILL_ZERO, modes=ONLY32)
    g.two("enter_nested", "enter 8, 2", RBP, RSP)
    g.two("movdir64b", "movdir64b {bx}, [{bp}]", RBX, RBP)
    return g.forms()


SNAN, ONE_SINGLE, LARGEST, TINY, DENORMAL = 0x7F800001, 0x3F800000, 0x7F7FFFFF, 0x00800000, 1
SNAN_DOUBLE, ONE_DOUBLE = 0x7FF0000000000001, 0x3FF0000000000000
MXCSR_MASK_SHIFT = 7
XMM1, XMM2 = OVERRIDE_VECTOR + 8, OVERRIDE_VECTOR + 16


def quadwords(at, singles):
    return {at + i // 2: singles[i] | singles[i + 1] << 32 for i in range(0, len(singles), 2)}


def floating_point():
    """An unmasked exception of the operation against a fault of the operand; and, without
    memory, several exceptions in several elements under every set of masks."""
    g = Grid()
    unmasked = {OVERRIDE_MXCSR: 0, XMM1: SNAN_DOUBLE, XMM1 + 1: SNAN_DOUBLE}
    singles = {OVERRIDE_MXCSR: 0, **quadwords(XMM1, [SNAN] * 4)}
    for text, overrides in (("addsd xmm1, [{0}]", unmasked), ("addpd xmm1, [{0}]", unmasked),
                            ("addss xmm1, [{0}]", singles), ("ucomisd xmm1, [{0}]", unmasked),
                            ("vaddpd ymm2, ymm1, [{0}]", unmasked),
                            ("cmpps xmm1, [{0}], 1", singles)):
        for name, base, register in (("ds", "{bx}", RBX), ("ss", "{bp}", RBP)):
            g.one(f"unmasked_{name}", text.format(base), register, overrides=overrides)
    for text in ("divsd xmm1, [{0}]", "divps xmm1, [{0}]", "vdivpd ymm2, ymm1, [{0}]"):
        g.one("unmasked_by_zero", text.format("{bx}"), fill=FILL_ZERO,
              overrides={OVERRIDE_MXCSR: 0, XMM1: ONE_DOUBLE, XMM1 + 1: ONE_DOUBLE})

    masks = [Sweep(LAYOUT, positions=[{OVERRIDE_MXCSR: mask << MXCSR_MASK_SHIFT}
                                      for mask in range(64)])]
    left = [ONE_SINGLE, SNAN, LARGEST, DENORMAL]
    right = [0, ONE_SINGLE, LARGEST, TINY]
    for turn in range(4):
        overrides = {**quadwords(XMM1, left[turn:] + left[:turn]),
                     **quadwords(XMM2, right[turn:] + right[:turn])}
        for text in ("divps xmm1, xmm2", "mulps xmm1, xmm2", "addps xmm1, xmm2",
                     "sqrtps xmm1, xmm2",
                     "maxps xmm1, xmm2", "cmpltps xmm1, xmm2", "cvtps2dq xmm1, xmm2",
                     "cvtps2pd xmm1, xmm2", "divss xmm1, xmm2", "ucomiss xmm1, xmm2",
                     "vfmadd231ps xmm1, xmm2, xmm1", "vdivps zmm3, zmm1, zmm2"):
            g.add("elements", text, lambda mode: masks, overrides, modes=ONLY64)
    return g.forms()


FCW_UNMASKED, FCW_MASKED = 0x340, 0x37F
FSW_INVALID, FSW_ERROR_SUMMARY = 0x1, 0x8080


def x87_pending():
    """An x87 exception left pending by an earlier instruction, against whatever else is wrong with
    the one that would report it; and a stack fault against a fault of the operand."""
    g = Grid()
    pending = {OVERRIDE_FCW: FCW_UNMASKED, OVERRIDE_FSW: FSW_INVALID | FSW_ERROR_SUMMARY}
    for text in ("fld dword ptr [{0}]", "fld tbyte ptr [{0}]", "fadd qword ptr [{0}]",
                 "fstp qword ptr [{0}]", "fistp word ptr [{0}]", "fnstsw [{0}]", "fnstcw [{0}]",
                 "fnstenv [{0}]", "fnsave [{0}]", "fxsave [{0}]", "movq mm1, [{0}]",
                 "movq [{0}], mm1", "paddb mm1, [{0}]", "movaps xmm1, [{0}]",
                 "cvtpi2ps xmm1, [{0}]",
                 "cvtpi2pd xmm1, [{0}]", "cvtps2pi mm1, [{0}]"):
        for name, base, register in (("ds", "{bx}", RBX), ("ss", "{bp}", RBP)):
            g.one(f"pending_{name}", text.format(base), register, overrides=pending)
    for text in ("fldcw [{0}]", "fldenv [{0}]", "frstor [{0}]", "fxrstor [{0}]"):
        g.one("pending_zeros", text.format("{bx}"), overrides=pending, fill=FILL_ZERO)
    for asm in (".byte 0xdb, 0x23 # db /4 [rbx]", ".byte 0xd9, 0x0b # d9 /1 [rbx]",
                ".byte 0xf0, 0xd9, 0x03 # lock fld [rbx]",
                ".byte 0xf0, 0x0f, 0x6f, 0x03 # lock movq mm0, [rbx]"):
        g.one("pending_undefined", asm, overrides=pending)
    nothing = [Sweep(LAYOUT, {OVERRIDE_RFLAGS: flags}, positions=[{}]) for flags in (0, TF)]
    for asm in ("fwait", "fnclex", "fninit", "fnop", "fld1", "fnstsw ax", "emms", "fxam",
                "movq2dq xmm1, mm1", "movdq2q mm1, xmm1", "pmovmskb eax, mm1", "ffree st(0)",
                "maskmovq mm1, mm2", "cvtpi2ps xmm1, mm1", "cvtpi2pd xmm1, mm1", "pshufb mm1, mm2",
                ".byte 0xd9, 0xd1 # undefined d9 d1"):
        g.add("pending_register", asm, lambda mode: nothing, pending)
    full = {OVERRIDE_FTW: 0xFF}
    for control in (FCW_UNMASKED, FCW_MASKED):
        for text in ("fstp dword ptr [{0}]", "fstp qword ptr [{0}]", "fstp tbyte ptr [{0}]",
                     "fst dword ptr [{0}]", "fistp dword ptr [{0}]", "fisttp word ptr [{0}]",
                     "fbstp [{0}]", "fadd dword ptr [{0}]", "fcom qword ptr [{0}]"):
            g.one("stack_empty", text.format("{bx}"), overrides={OVERRIDE_FCW: control})
        for text in ("fld dword ptr [{0}]", "fld qword ptr [{0}]", "fld tbyte ptr [{0}]",
                     "fild dword ptr [{0}]", "fbld [{0}]"):
            g.one("stack_full", text.format("{bx}"), overrides={OVERRIDE_FCW: control, **full})
    return g.forms()


GROUPS = {"accesses": accesses, "undefined": undefined, "pairs": pairs,
          "floating_point": floating_point, "x87_pending": x87_pending}


def is_misaligned(sweep):
    return dict(sweep.positions[0]).get(RBP) == MISALIGNED64["non_canonical_1"]


def is_stepped(sweep):
    return dict(sweep.overrides).get(OVERRIDE_RFLAGS, 0) & TF != 0


def mark_priorities(forms):
    """`footprint.mark` for what only comes up here."""
    for form in forms:
        name = form.source.split()[0]
        if re.fullmatch(r"fx(save|rstor).*", name):
            mark([form], [(".*", checks_alignment, IGNORE_ALL, IMAGE_ALIGNMENT)])
        if name.startswith("fxsave"):
            mark([form], [(".*", is_stepped, IGNORE_STATE, AMD_POINTERS)])
        if re.fullmatch(LONG_IMAGE, name):
            mark([form], [(".*", lambda s: True, IGNORE_CR2, "as for the footprints")])
        for result in form.results:
            if not result.sweep.positions or result.ignored & IGNORE_ALL:
                continue
            outcomes = result.outcomes()
            if is_misaligned(result.sweep) and all(o.vector == GP_VECTOR for o in outcomes):
                result.ignored, result.reason = IGNORE_ALL, (
                    "#GP for the alignment or #SS for the address: two faults of one class")
        if name == "fcom" and form.name == "stack_empty" and \
                form.overrides[OVERRIDE_FCW] == FCW_UNMASKED:
            mark([form], [(".*", lambda s: True, IGNORE_STATE,
                           "the manual has an unmasked #IA leave the condition codes, which an "
                           "empty register changes on Intel")])


def describe(form):
    """What the form did, the positions with the same outcome together."""
    names = {address: name for name, address in ALL_KINDS.items()}
    lines = [f"{form.name}: {form.source} [{form.code.hex()}] mode {form.overrides[OVERRIDE_MODE]}"]
    for result in form.results:
        flags = dict(result.sweep.overrides).get(OVERRIDE_RFLAGS, 0)
        together = {}
        for position, outcome in zip(result.sweep.positions, result.outcomes()):
            where = "/".join(names.get(value, hex(value)) for _id, value in position)
            together.setdefault(str(outcome), []).append(where)
        for outcome, positions in together.items():
            lines.append("  " + ("AC " if flags & AC else "") + ("TF " if flags & TF else "") +
                         outcome + ": " + ", ".join(positions))
    return "\n".join(lines)


COMMITTED = os.path.join(OUT, "data", "priority.bin")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=COMMITTED)
    parser.add_argument("--groups", default="", help="regular expression over the groups")
    parser.add_argument("--only", default="", help="regular expression over form names")
    parser.add_argument("--print", action="store_true")
    options = parser.parse_args()
    check_host(options.out, COMMITTED)
    made = []
    for name, generate in GROUPS.items():
        if not re.match(options.groups, name):
            continue
        forms = supported(form for form in generate() if re.match(options.only, form.name))
        record(BASE_STATE, forms)
        mark_priorities(forms)
        made.append((name, forms))
        if options.print:
            for form in forms:
                print(describe(form))
    write_file(options.out, BASE_STATE, made)


if __name__ == "__main__":
    main()
