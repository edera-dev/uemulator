"""Chains of floating-point instructions, where the flags of one add to those of the ones before
and a result is the next operand; and what happens to a pending x87 exception at the instruction
after. Ordinary snippets (HWC1): gen.py writes the committed ones, hunt.py makes more."""

from hwcorpus import ARITH, DF, GPR_INDEX, OVERRIDE_FCW, OVERRIDE_MXCSR, SCRATCH, Case, Rng

BASE = GPR_INDEX["r15"]
SEEDED_BYTES = 0x10000
STORES = SEEDED_BYTES  # the displacement where a chain leaves what it saw on the way
C0, C2, C3 = 0x100, 0x400, 0x4000
FSW_IGNORE_SHIFT = 16
FSW_UNDEFINED = C0 | C2 | C3
REGISTER = {16: "xmm", 32: "ymm", 64: "zmm"}
POINTER = {4: "dword", 8: "qword", 16: "xmmword", 32: "ymmword", 64: "zmmword"}


class VectorChain:
    """Every register is loaded from seeded memory first, half of them from integers, so that sums
    and products of ordinary size are as common as the special classes."""

    def __init__(self, rng):
        self.rng = rng
        self.lines = []
        self.stored = 0

    def memory(self, size):
        return f"{POINTER[size]} ptr [r15 + {self.rng.below(SEEDED_BYTES // 64 - 1) * 64}]"

    def setup(self):
        for register in range(8):
            if self.rng.chance(1, 2):
                convert = self.rng.choice(["vcvtdq2ps", "vcvtdq2pd", "vcvtqq2pd"])
                source = 32 if convert == "vcvtdq2pd" else 64
                self.lines.append(f"{convert} zmm{register}, {self.memory(source)}")
            else:
                self.lines.append(f"vmovups zmm{register}, {self.memory(64)}")

    def register(self, size):
        return f"{REGISTER[size]}{self.rng.below(8)}"

    def arithmetic(self):
        rng = self.rng
        letter = rng.choice("sd")
        element = 4 if letter == "s" else 8
        encoding = rng.below(3)  # legacy, VEX, EVEX
        scalar = rng.chance(1, 3)
        width = 16 if encoding == 0 or scalar else rng.choice([16, 32] if encoding == 1 else [16, 32, 64])
        kind = "s" if scalar else "p"
        loaded = element if scalar else width
        a, b = self.register(width), self.register(width)
        source = self.memory(loaded) if rng.chance(1, 4) else self.register(width)
        masked = "" if encoding != 2 or rng.chance(1, 2) else \
            f"{{k{1 + rng.below(7)}}}" + rng.choice(["", "{z}"])
        prefix = "" if encoding == 0 else "{evex} v" if encoding == 2 and not masked else "v"
        pick = rng.below(10)
        if pick < 5:
            name = rng.choice(["add", "sub", "mul", "div", "min", "max"])
            sources = source if encoding == 0 else f"{b}, {source}"
        elif pick == 5:
            name = "sqrt"
            sources = source if encoding == 0 or not scalar else f"{b}, {source}"
        elif pick < 8 and encoding:
            name = rng.choice(["fmadd", "fmsub", "fnmadd", "fnmsub"]) + rng.choice(["132", "213", "231"])
            sources = f"{b}, {source}"
        else:
            return self.conversion(encoding, width, scalar)
        self.lines.append(f"{prefix}{name}{kind}{letter} {a}{masked}, {sources}")

    def conversion(self, encoding, width, scalar):
        rng = self.rng
        v = "" if encoding == 0 else "v"
        half = max(width // 2, 16)
        a, b = self.register(width), self.register(width)
        if scalar:
            name = rng.choice(["cvtss2sd", "cvtsd2ss"])
            middle = "" if encoding == 0 else f"{self.register(16)}, "
            self.lines.append(f"{v}{name} {self.register(16)}, {middle}{self.register(16)}")
            return
        pick = rng.below(5)
        if pick == 0:
            self.lines.append(f"{v}cvtps2dq {a}, {b}")
        elif pick == 1:
            self.lines.append(f"{v}cvttps2dq {a}, {b}")
        elif pick == 2:
            self.lines.append(f"{v}cvtps2pd {a}, {self.register(half)}")
        elif pick == 3:
            self.lines.append(f"{v}cvtpd2ps {self.register(half)}, {b}")
        else:
            self.lines.append(f"{v}cvtdq2ps {a}, {b}")

    def look(self):
        """Leaves the flags so far in memory, and sometimes clears them."""
        at = STORES + 4 * self.stored
        self.stored += 1
        self.lines.append(f"stmxcsr dword ptr [r15 + {at}]")
        if self.rng.chance(1, 3):
            self.lines += [f"mov eax, [r15 + {at}]", f"and eax, {0xFFC0 | self.rng.below(64)}",
                           "mov [r15 + 0x18000], eax", "ldmxcsr dword ptr [r15 + 0x18000]"]

    def build(self, length):
        self.setup()
        for n in range(length):
            self.arithmetic()
            if n % 3 == 2:
                self.look()
        self.lines.append("vzeroupper" if self.rng.chance(1, 8) else "nop")
        return "\n".join(self.lines)


def vector_control(rng):
    value = 0x1F80 | rng.below(4) << 13 | rng.below(2) << 6 | rng.below(2) << 15 | \
        (rng.below(64) if rng.chance(1, 4) else 0)
    if rng.chance(1, 5):
        value &= ~(1 << 7 + rng.below(6))
    return value


# Stack effect of what an x87 chain is made of; {m} is a memory operand of the size named.
X87_STEPS = [
    (1, "fld dword ptr [r15 + {m}]"), (1, "fld qword ptr [r15 + {m}]"), (1, "fild dword ptr [r15 + {m}]"),
    (1, "fild qword ptr [r15 + {m}]"), (1, "fild word ptr [r15 + {m}]"), (1, "fld st({i})"), (1, "fld1"),
    (1, "fldpi"), (1, "fld tbyte ptr [r15 + {m}]"),
    (0, "fadd st, st({i})"), (0, "fsub st, st({i})"), (0, "fmul st, st({i})"), (0, "fdiv st, st({i})"),
    (0, "fsubr st({i}), st"), (0, "fadd dword ptr [r15 + {m}]"), (0, "fmul qword ptr [r15 + {m}]"),
    (0, "fidiv dword ptr [r15 + {m}]"), (0, "fisub word ptr [r15 + {m}]"), (0, "fsqrt"), (0, "fabs"),
    (0, "fchs"), (0, "frndint"), (0, "fscale"), (0, "fprem"), (0, "fxch st({i})"), (0, "fst st({i})"),
    (0, "fcmovb st, st({i})"), (0, "fcmovne st, st({i})"),
    (-1, "faddp st({i}), st"), (-1, "fmulp st({i}), st"), (-1, "fsubp st({i}), st"), (-1, "fdivrp st({i}), st"),
    (-1, "fstp dword ptr [r15 + {s}]"), (-1, "fstp qword ptr [r15 + {s}]"), (-1, "fstp tbyte ptr [r15 + {s}]"),
    (-1, "fistp dword ptr [r15 + {s}]"), (-1, "fisttp qword ptr [r15 + {s}]"), (-1, "fbstp tbyte ptr [r15 + {s}]"),
    (0, "fst dword ptr [r15 + {s}]"), (0, "fist word ptr [r15 + {s}]"),
]


def x87_chain(rng, length):
    lines, depth, stores = [], 0, 0
    for n in range(length):
        # Now and then the stack runs over or under on purpose.
        effect, text = rng.choice(X87_STEPS)
        while not rng.chance(1, 12) and not (depth + min(effect, 0) >= 1 or effect > 0) or \
                depth + effect > 7 and not rng.chance(1, 4):
            effect, text = rng.choice(X87_STEPS)
        depth = max(0, min(8, depth + effect))
        lines.append(text.format(m=rng.below(SEEDED_BYTES // 8 - 2) * 8, s=STORES + 16 * stores,
                                 i=rng.below(max(depth, 1))))
        if "{s}" in text:
            stores += 1
        if n % 4 == 3:
            lines += ["fnstsw ax", f"and eax, {0xFFFF & ~FSW_UNDEFINED}",
                      f"mov word ptr [r15 + {STORES + 0x1000 + 2 * n}], ax"]
        if rng.chance(1, 12):
            lines += [f"mov word ptr [r15 + 0x18000], {0x7F | rng.choice([0, 2, 3]) << 8 | rng.below(4) << 10}",
                      "fldcw word ptr [r15 + 0x18000]"]
        if rng.chance(1, 16):
            lines.append("fnclex")
    return "\n".join(lines)


def sequences(seed=1, vector_chains=110, x87_chains=150):
    rng = Rng(seed * 7919 + 5)
    cases = []
    for _ in range(vector_chains):
        text = VectorChain(rng).build(6 + rng.below(10))
        cases.append(Case("vector_chain", text, rng.next(),
                          {BASE: SCRATCH, OVERRIDE_MXCSR: vector_control(rng)}, ARITH | DF))
    for _ in range(x87_chains):
        text = x87_chain(rng, 8 + rng.below(16))
        control = 0x7F | rng.choice([0, 2, 3]) << 8 | rng.below(4) << 10
        cases.append(Case("x87_chain", text, rng.next(), {BASE: SCRATCH, OVERRIDE_FCW: control},
                          ARITH | DF | FSW_UNDEFINED << FSW_IGNORE_SHIFT))
    return cases


# Ways to leave each unmasked exception pending: the FCW mask bit to clear, and the instructions.
PENDING = {
    "invalid": (0x01, "fldz\nfldz\nfdivp st(1), st"),
    "denormal": (0x02, "mov qword ptr [r15 + 0x18000], 1\nfld1\nfadd qword ptr [r15 + 0x18000]"),
    "zero": (0x04, "fld1\nfldz\nfdivp st(1), st"),
    "overflow": (0x08, "mov dword ptr [r15 + 0x18000], 20000\nfild dword ptr [r15 + 0x18000]\nfld1\nfscale"),
    "underflow": (0x10, "mov dword ptr [r15 + 0x18000], -20000\nfild dword ptr [r15 + 0x18000]\nfld1\nfscale"),
    "precision": (0x20, "fld1\nfldpi\nfdivp st(1), st"),
    "stack": (0x01, "fstp st(0)"),
    "store": (0x08, "mov dword ptr [r15 + 0x18000], 2000\nfild dword ptr [r15 + 0x18000]\nfld1\nfscale\n"
                    "fstp qword ptr [r15 + 0x18010]"),
}
# Instructions that wait for the x87 and those that do not, and MMX, which does.
AFTER = [
    "fwait", "fnop", "fld1", "cvtps2pi mm1, xmm1", "fxch st(1)", "fabs", "fadd st, st(1)", "fstp st(0)", "fincstp",
    "ffree st(1)", "fld dword ptr [r15]", "fstp qword ptr [r15 + 0x18020]", "fst dword ptr [r15 + 0x18020]",
    "fcomi st, st(1)", "fcom st(1)", "fxam", "fldcw word ptr [r15 + 0x18030]", "frstor [r15 + 0x18040]",
    "fldenv [r15 + 0x18040]", "fistp dword ptr [r15 + 0x18020]", "fcmovb st, st(1)",
    "paddb mm0, mm1", "movq mm0, qword ptr [r15]", "movd eax, mm3", "emms", "movq qword ptr [r15 + 0x18020], mm2",
    "fnstsw ax", "fnstcw word ptr [r15 + 0x18020]", "fnclex", "fninit", "fnclex\nfld1", "fninit\nfld1",
    "fnstsw word ptr [r15 + 0x18020]", "cvtpi2ps xmm1, qword ptr [r15]", "addps xmm0, xmm1", "cvtdq2ps xmm1, xmm2",
    "movdq2q mm1, xmm2", "movq2dq xmm3, mm1", "cvtpi2ps xmm1, mm2", "cvtpi2pd xmm1, qword ptr [r15]",
    "pshufb mm1, qword ptr [r15 + 8]",
]


def pending():
    rng = Rng(4242)
    cases = []
    for name, (mask, setup) in PENDING.items():
        for after in AFTER:
            text = f"mov word ptr [r15 + 0x18030], 0x37f\n{setup}\n{after}"
            # A #MF is an exception of the instruction that waits, so what follows has not run.
            cases.append(Case(f"pending_{name}", text, rng.next(),
                              {BASE: SCRATCH, OVERRIDE_FCW: 0x37F & ~mask},
                              ARITH | DF | FSW_UNDEFINED << FSW_IGNORE_SHIFT))
        # An exception that becomes unmasked by fldcw is pending from then on.
        text = (f"{setup}\nmov word ptr [r15 + 0x18030], {0x37F & ~mask}\n"
                "fldcw word ptr [r15 + 0x18030]\nmov eax, 1\n")
        for after in ("fnstsw ax", "fwait", "fld1", "fnclex\nfwait"):
            cases.append(Case(f"unmasked_later_{name}", text + after, rng.next(), {BASE: SCRATCH},
                              ARITH | DF | FSW_UNDEFINED << FSW_IGNORE_SHIFT))
    return cases


def float_sequence_cases():
    return sequences() + pending(), []


CATEGORIES = {
    "float_sequences": ("Chains of floating-point instructions with sticky flags, and pending x87 "
                        "exceptions.", float_sequence_cases),
}
