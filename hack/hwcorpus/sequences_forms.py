"""What sequences.py needs to know of every vector, mask, MMX, x87 and BMI encoding to put it in the
middle of a program: which register numbers each field takes, which fields are general registers,
what it does to the flags, and how it uses memory. All of it is asked of the recording host (and
LLVM's disassembler), then kept in target/hwcorpus."""

import os
import pickle
import re
import struct

import provenance
from hwcorpus import (ARITH, BUILD, CF, HERE, MODE_COMPAT32, MODE_USER64, OVERRIDE_MODE, PF, SCRATCH,
                      ZF, Case, run_on_host)
from opcode_space import (FILL, INVALID_OPCODE, MAP_0F, MAP_0F38, MAP_1BYTE, MAP_BYTES, VSIB_OPCODES,
                          Disassembler, evex_prefix, evex_space, legacy_space, probe, survey, vex_prefix,
                          vex_space)
from sweep import C2, C_DEFINED, C_UNDEFINED, UNDEFINED_FLAGS, forms_of, is_x87, legacy_modrm

# The x87 condition codes, above the arithmetic flags as in a case's flags mask.
C1 = 1 << 9
C1_CODE = C1 << 16
C2_CODE = C2 << 16
CODES = C_UNDEFINED << 16 | C1_CODE
# What the generator's own instructions need. On a processor without lzcnt or tzcnt those would run
# as bsr and bsf, and be recorded as something they are not; the forms below are probed instead.
NEEDED_FEATURES = ("abm adx avx avx2 avx512f avx512bw avx512dq avx512vl avx512cd bmi1 bmi2 cx16 fma "
                   "fsgsbase lahf_lm mmx movbe pclmulqdq popcnt sse4_1 sse4_2 ssse3 xsave").split()


def host_name():
    """What provenance.json calls the processor this runs on now. A virtual machine can move to
    another one between two runs, so nothing remembers it."""
    with open("/proc/cpuinfo") as f:
        flags = set(re.search(r"^flags\s*:(.*)$", f.read(), re.M).group(1).split())
    missing = [name for name in NEEDED_FEATURES if name not in flags]
    if missing:
        raise SystemExit(f"this processor lacks {' '.join(missing)}")
    return provenance.host_name(provenance.describe())


GPR_WORDS = {}
for number, names in enumerate((
        "rax eax ax al", "rcx ecx cx cl", "rdx edx dx dl", "rbx ebx bx bl", "rsp esp sp spl ah",
        "rbp ebp bp bpl ch", "rsi esi si sil dh", "rdi edi di dil bh")):
    for word in names.split():
        GPR_WORDS[word] = number
VECTOR_WORD = re.compile(r"\b([xyz]?mm\d+|k[0-7])\b")
# Written by the instruction whatever their old value; none of them reads a flag.
FLAG_WRITERS = re.compile(r"v?u?comis[sd]|v?ptest|vtestp[sd]|kortest[bwdq]|ktest[bwdq]|"
                          r"v?pcmp[ei]str[im]|fu?com(i|ip|pi)")
CARRY_READERS = {"fcmovb": CF, "fcmovnb": CF, "fcmove": ZF, "fcmovne": ZF, "fcmovbe": CF | ZF,
                 "fcmovnbe": CF | ZF, "fcmovu": PF, "fcmovnu": PF}
# sequences.py makes these itself, with operands that are valid.
OWN = re.compile(r"v?ldmxcsr|fldcw|v?stmxcsr|v?maskmov(q|dqu)|clflush.*|clwb|prefetch.*|[lms]fence|"
                 r"cl[ds]emote|movdir.*|nop.*|endbr.*|pause|fstsw|fwait|wait|movnti|vzeroall|"
                 r"extrq|insertq|movntss|movntsd|monitor.*|mwait.*|rdssp.*|incssp.*|wruss.*|wrss.*|"
                 r"set.?ssbsy|clrssbsy|clui|stui|testui|uiret|senduipi|umwait|tpause|umonitor|invlpg.*|"
                 r"cldemote|xgetbv|xsetbv|rdpkru|wrpkru|stac|clac|ptwrite|wbnoinvd|wbinvd|cmpxchg.*")
# Processors differ in the last bits of these; approx.py has the ones that can be compared.
TRANSCENDENTAL = re.compile(r"f2xm1|fyl2x(p1)?|fptan|fpatan|fsin|fcos|fsincos")
ALIGNED = re.compile(r"v?mova(ps|pd)|v?movdqa(32|64)?|v?movnt(ps|pd|dq|dqa)")
# An unaligned operand of any other legacy SSE instruction of 16 bytes is a #GP too.
UNALIGNED_LEGACY = re.compile(r"movu(ps|pd)|movdqu|lddqu|movup.|movdqu")
PROBED_REGISTERS = range(32)
# x87 opcodes and ModRM.reg where ModRM.rm is not a register but picks the instruction.
X87_BY_RM = {(0xD9, 2), (0xD9, 4), (0xD9, 5), (0xD9, 6), (0xD9, 7), (0xDA, 5), (0xDB, 4), (0xDE, 3),
             (0xDF, 4)}
PROBES_PER_CHUNK = 60_000


class VectorForm:
    __slots__ = ("name", "space", "map", "op", "pp", "w", "length", "memory", "broadcast", "regs", "rms",
                 "vvvvs", "immediate", "gpr_fields", "killed", "reads", "defines", "undefines",
                 "maskable", "mask_required", "zeroing", "vsib", "alignment", "modrm", "bytes")

    def encode(self, reg, rm, vvvv, mask, zero, tail, x, b, rex, immediate):
        """The instruction. `rm` is a register, or None with `tail` (ModRM without reg, then the
        rest), X and B from the address."""
        if rm is not None:
            tail = bytes((0xC0 | (reg & 7) << 3 | rm & 7,))
            b, x = rm >> 3 & 1, rm >> 4 & 1
        elif tail:
            tail = bytes((tail[0] | (reg & 7) << 3,)) + tail[1:]
        if self.space == "legacy":
            bits = 0x40 | self.w << 3 | (reg >> 3 & 1) << 2 | x << 1 | b
            head = self.pp + (bytes((bits,)) if bits != 0x40 or rex else b"") + MAP_BYTES[self.map]
            return head + bytes((self.op,)) + tail + immediate
        if self.space == "vex":
            if self.map == 1 and not (self.w or x or b or rex):
                head = bytes((0xC5, (~(reg >> 3) & 1) << 7 | (~vvvv & 15) << 3 | self.length << 2 |
                              self.pp, self.op))
            else:
                head = vex_prefix(reg >> 3 & 1, x, b, self.map, self.w, vvvv, self.length,
                                  self.pp) + bytes((self.op,))
            return head + tail + immediate
        return evex_prefix(reg, x, b, self.map, self.w, vvvv, self.length, self.pp, mask, zero,
                           self.broadcast) + bytes((self.op,)) + tail + immediate


def candidates(space, mode):
    """The surveyed forms that are vector, mask, MMX, x87 or BMI instructions."""
    for form in forms_of(survey(space, mode)):
        e, text = form.first, form.first.text or ""
        if OWN.fullmatch(form.name) or TRANSCENDENTAL.fullmatch(form.name) or \
                form.name.startswith("op_") or e.pp == b"\xf0":
            continue
        if e.space == "legacy" and not is_x87(e) and not VECTOR_WORD.search(text) and \
                form.name != "emms":
            continue
        if e.memory and not has_modrm(e):
            continue
        yield form


def has_modrm(e):
    if e.space == "legacy":
        return legacy_modrm(e.map, e.op)
    return (e.space, e.map, e.op) != ("vex", MAP_0F, 0x77)


def as_vector_form(form):
    e = form.first
    v = VectorForm()
    v.name, v.space, v.map, v.op, v.pp, v.w = form.name, e.space, e.map, e.op, e.pp, e.w
    v.length, v.memory, v.broadcast = e.length, e.memory, e.broadcast
    v.vsib = e.space != "legacy" and e.map == MAP_0F38 and e.op in VSIB_OPCODES and e.memory
    v.modrm = has_modrm(e)
    v.immediate = max(0, e.size - len(e.code)) if v.modrm else 0
    v.zeroing = form.zero_allowed
    # An opcode extension stays; a register is probed.
    v.regs = sorted(form.regs)
    v.rms = sorted(r for r in form.rms if r is not None) or [2]
    v.vvvvs, v.gpr_fields, v.killed = [0], (), 0
    name = form.name
    v.reads = CARRY_READERS.get(name, 0)
    v.defines = v.undefines = 0
    if FLAG_WRITERS.fullmatch(name):
        v.defines = ARITH
    elif name in UNDEFINED_FLAGS:
        v.undefines = UNDEFINED_FLAGS[name]
        v.defines = ARITH & ~v.undefines
    if is_x87(e):
        if re.fullmatch(r"fu?com(i|ip|pi)", name):
            # The manuals clear C1. The recording host leaves it.
            v.undefines |= C1_CODE
        elif name in ("fnstsw", "fnstenv", "fnsave"):
            v.reads |= CODES
        elif name.startswith("fprem"):
            # C0, C3 and C1 are bits of the quotient, and nothing in particular if there is none
            # (an operand that is a NaN or an empty register).
            v.undefines |= CODES & ~C2_CODE
            v.defines |= C2_CODE
        elif name in ("ffree", "ffreep", "fnclex"):
            v.undefines |= CODES
        elif C_DEFINED.match(name) and name != "fld1":
            v.defines |= CODES
        else:
            v.undefines |= CODES & ~C1_CODE
            if name.startswith(("fld", "fild", "fbld", "fst", "fist", "fbst", "fadd", "fsub", "fmul",
                                "fdiv", "fiadd", "fisub", "fimul", "fidiv", "fxch", "fabs", "fchs")) \
                    and name not in ("fldenv", "fldcw"):
                v.defines |= C1_CODE
    v.alignment = 1
    if v.memory:
        if ALIGNED.fullmatch(name):
            v.alignment = 16 if e.space == "legacy" else 16 << e.length
        elif e.space == "legacy" and "xmmword" in (e.text or "") and \
                not UNALIGNED_LEGACY.fullmatch(name):
            v.alignment = 16
    return v


def is_group(v):
    """Whether ModRM.reg is part of the opcode."""
    if v.space == "evex":
        return v.map == 1 and v.op in (0x71, 0x72, 0x73) or v.map == 2 and v.op in (0xC6, 0xC7)
    return len(v.regs) < 8


FIXED_TAIL = bytes((0x40 | 7, 0x40))      # [r15 + 0x40], or [edi + 0x40]
FIXED_VSIB = bytes((0x44, 4 << 3 | 7, 0x40))  # [r15 + mm4 + 0x40]


def sample(v, compat, reg=None, rm=None, vvvv=None, mask=None, zero=0):
    """An encoding with one field set and the others at values that work in most forms."""
    reg = (v.regs[0] if is_group(v) else 1) if reg is None else reg
    vvvv = (3 if v.vvvvs != [0] else 0) if vvvv is None else vvvv
    mask = (1 if v.vsib and v.space == "evex" else 0) if mask is None else mask
    b = 0 if compat else 1
    if v.memory:
        return v.encode(reg, None, vvvv, mask, zero, FIXED_VSIB if v.vsib else FIXED_TAIL, 0, b, 0, b"")
    if not v.modrm:
        return v.encode(0, None, 0, 0, 0, b"", 0, 0, 0, b"")
    return v.encode(reg, v.rms[-1] if rm is None else rm, vvvv, mask, zero, None, 0, 0, 0, b"")


def accepted(codes, mode):
    """Whether each instruction is not #UD on the host."""
    result = []
    for at in range(0, len(codes), PROBES_PER_CHUNK):
        for stop, vector, rip in probe([c + FILL for c in codes[at:at + PROBES_PER_CHUNK]], mode):
            result.append(not (stop == 1 and vector == INVALID_OPCODE and rip == 0))
    return result


def probe_fields(forms, mode):
    compat = mode == MODE_COMPAT32
    # vvvv first: whether the form has that operand decides what the other probes put there.
    asked, codes = [], []
    for v in forms:
        if v.space == "legacy":
            continue
        for number in PROBED_REGISTERS[:32 if v.space == "evex" and not compat else 8 if compat else 16]:
            asked.append((v, number))
            codes.append(sample(v, compat, vvvv=number))
    takes = {}
    for (v, number), good in zip(asked, accepted(codes, mode)):
        if good:
            takes.setdefault(id(v), []).append(number)
    for v in forms:
        if v.space != "legacy":
            v.vvvvs = [0] if v.vsib else takes.get(id(v), [0])
    asked, codes = [], []
    for v in forms:
        if not v.modrm:
            continue
        limit = 8 if compat else 32 if v.space == "evex" else 16
        if not is_group(v):
            for number in range(limit):
                asked.append((v, "regs", number))
                codes.append(sample(v, compat, reg=number))
        if not v.memory and len(v.rms) in (1, 8) and not (v.space == "legacy" and v.rms == [0]) and \
                not (is_x87_form(v) and (v.op, v.regs[0]) in X87_BY_RM):
            for number in range(8 if v.space == "legacy" and is_x87_form(v) else limit):
                asked.append((v, "rms", number))
                codes.append(sample(v, compat, rm=number))
        if v.space == "evex":
            asked.append((v, "mask", 0))
            codes.append(sample(v, compat, mask=0))
            asked.append((v, "mask", 1))
            codes.append(sample(v, compat, mask=1))
    found = {}
    for (v, field, number), good in zip(asked, accepted(codes, mode)):
        if good:
            found.setdefault((id(v), field), []).append(number)
    for v in forms:
        v.regs = found.get((id(v), "regs"), v.regs)
        v.rms = found.get((id(v), "rms"), v.rms)
        masks = found.get((id(v), "mask"), [0])
        v.maskable, v.mask_required = 1 in masks, 0 not in masks


def is_x87_form(v):
    return v.space == "legacy" and v.map == MAP_1BYTE and 0xD8 <= v.op <= 0xDF


def name_operands(forms, mode):
    """Which fields name general registers, by disassembling with a different number in each."""
    disassemble = Disassembler(mode)
    for v in forms:
        if not v.modrm:
            v.bytes = 0
            continue
        vvvv = 3 if 3 in v.vvvvs else v.vvvvs[0]
        reg = v.regs[0] if is_group(v) else 1
        rm = None if v.memory else 2 if 2 in v.rms else v.rms[0]
        text, _size = disassemble(sample(v, mode == MODE_COMPAT32, reg=reg, rm=rm, vvvv=vvvv) + FILL)
        text = text or ""
        inside = re.sub(r"\[[^\]]*\]", "", text)
        words = {GPR_WORDS[word] for word in re.findall(r"[a-z]+\d*", inside) if word in GPR_WORDS}
        fields = []
        if not is_group(v) and 1 in words:
            fields.append("reg")
        if rm == 2 and 2 in words and not is_x87_form(v):
            fields.append("rm")
        if vvvv == 3 and 3 in words:
            fields.append("vvvv")
        v.gpr_fields = tuple(fields)
        size = re.search(r"\b([a-z]*?)(word|byte) ptr", text)
        words = {"zmm": 64, "ymm": 32, "xmm": 16, "q": 8, "d": 4, "x": 10, "": 2}
        if not size:
            v.bytes = 64
        elif size.group(2) == "word":
            v.bytes = words.get(size.group(1), 64)
        else:
            v.bytes = 10 if size.group(1) else 1  # tbyte, byte


def measure(forms, mode):
    """Runs each form on a few states: which general registers change beyond the named ones, and
    whether the flags do what the tables say."""
    cases = []
    for v in forms:
        for seed in range(1, 5):
            code = sample(v, mode == MODE_COMPAT32) + bytes(v.immediate) + b"\xf4"
            case = Case(v.name, "", seed, {OVERRIDE_MODE: mode, 7: SCRATCH + 0x4000,
                                           15: SCRATCH + 0x4000})
            if v.vsib:
                continue
            case.code = code
            cases.append((v, case))
    run_on_host([case for _v, case in cases], [])
    for v, case in cases:
        if case.expected[0] != 0:
            continue
        (changed,) = struct.unpack_from("<H", case.expected, 14)
        at = 16 + 8 * bin(changed).count("1")
        (flags,) = struct.unpack_from("<Q", case.expected, at)
        named = 0
        for field, number in (("reg", 1), ("rm", v.rms[-1]), ("vvvv", 3)):
            if field in v.gpr_fields:
                named |= 1 << number
        v.killed |= changed & ~named
        if not v.defines & ARITH and not v.undefines & ARITH:
            start = start_flags(case.seed)
            if (flags ^ start) & ARITH:
                raise SystemExit(f"{v.name} changes the flags: {case.code.hex()}")


def start_flags(seed):
    """RFLAGS as derive_state in runner.c leaves them."""
    from hwcorpus import Rng
    rng = Rng(seed)
    for _ in range(16):
        interesting(rng)
    return rng.next() & ARITH


def interesting(rng):
    """The draws of runner.c's function of that name, for the number of them only."""
    pick = rng.next() % 16
    if pick == 7:
        rng.next()
        rng.next()
    elif pick > 2:
        rng.next()


SPACES = {"legacy": legacy_space, "vex": lambda _mode: vex_space(), "evex": lambda _mode: evex_space()}


def build(mode):
    forms = []
    for make in SPACES.values():
        forms += [as_vector_form(form) for form in candidates(make(mode), mode)]
    probe_fields(forms, mode)
    name_operands(forms, mode)
    measure(forms, mode)
    return forms


def vector_forms(mode):
    """Every form this processor has for one mode; made once for each processor and kept until the
    sources change."""
    path = os.path.join(BUILD, f"sequence-forms-{mode}-{host_name()}.pickle")
    sources = [os.path.join(HERE, name) for name in
               ("sequences_forms.py", "sweep.py", "opcode_space.py")]
    if os.path.exists(path) and all(os.path.getmtime(path) > os.path.getmtime(s) for s in sources):
        with open(path, "rb") as f:
            return [restore(state) for state in pickle.load(f)]
    forms = build(mode)
    with open(path + f".{os.getpid()}", "wb") as f:
        pickle.dump([{name: getattr(v, name) for name in v.__slots__} for v in forms], f)
    os.replace(path + f".{os.getpid()}", path)
    return forms


def restore(state):
    v = VectorForm()
    for name, value in state.items():
        setattr(v, name, value)
    return v


if __name__ == "__main__":
    for each in (MODE_USER64, MODE_COMPAT32):
        made = vector_forms(each)
        print(each, len(made), "forms", len({v.name for v in made}), "mnemonics")
