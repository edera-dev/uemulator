"""The operation tables `tables.py` records: which instructions, over which inputs, and which
output bits both vendors define. Written from the SDM and the APM."""

from hwcorpus import AF, ARITH, CF, OF, PF, SF, ZF, Rng
from tables import Table, i, named, o, one, span

GPR = {8: ("al", "bl", "cl", "dl"), 16: ("ax", "bx", "cx", "dx"),
       32: ("eax", "ebx", "ecx", "edx"), 64: ("rax", "rbx", "rcx", "rdx")}
SIZES = (8, 16, 32, 64)

MXCSR_MASKED, FTZ, DAZ = 0x1F80, 0x8000, 0x40
ROUNDING_SHIFT = 13
FCW_MASKED = 0x7F
C0, C1, C2, C3 = 0x100, 0x200, 0x400, 0x4000
FSW_ALL = 0xFFFF
FSW_ARITH = FSW_ALL & ~(C0 | C2 | C3)


def all_patterns(bits):
    """Every combination of the bits of a mask."""
    out = [0]
    for n in range(16):
        if bits >> n & 1:
            out += [value | 1 << n for value in out]
    return out


def boundaries(size, rng, extra):
    """Integers around every place where arithmetic of `size` bits changes behaviour."""
    top, half = 1 << size, 1 << size // 2
    fixed = [0, 1, 2, 3, 7, 10, 0x0F, 0x10, half // 2, half - 1, half, half + 1, top // 2 - 2,
             top // 2 - 1, top // 2, top // 2 + 1, top - half, top - half - 1, top - 0x10, top - 3,
             top - 2, top - 1, top // 3, top // 3 * 2, top // 0x11, 0x7F, 0x80, 0xFF]
    return [v % top for v in fixed] + [rng.next() % top for _ in range(extra)]


def runs(size):
    """0 and every run of ones."""
    return [0] + [(1 << high) - (1 << low) for high in range(1, size + 1) for low in range(high)]


class Float:
    def __init__(self, exponent_bits, fraction_bits):
        self.e, self.f = exponent_bits, fraction_bits
        self.width = (1 + exponent_bits + fraction_bits) // 8
        self.bias = (1 << exponent_bits - 1) - 1
        self.special = (1 << exponent_bits) - 1
        self.sign = 1 << exponent_bits + fraction_bits

    def at(self, exponent, fraction=0):
        """2^exponent * 1.fraction"""
        return exponent + self.bias << self.f | fraction

    def random(self, rng, spread):
        exponent = rng.below(2 * spread + 1) - spread
        return self.at(exponent, rng.next() % (1 << self.f)) | self.sign * rng.below(2)


SINGLE, DOUBLE = Float(8, 23), Float(11, 52)


def nans(t):
    """Quiet and signalling, with payloads that say which one came through."""
    infinity, quiet = t.special << t.f, 1 << t.f - 1
    return [infinity | quiet, infinity | quiet | 0x123 | t.sign, infinity | 1,
            infinity | 0x456 | t.sign, infinity | quiet - 1]


def core(t):
    """The values every pairing should have: about twenty."""
    one_ = t.at(0)
    return [0, t.sign, 1, t.sign | (1 << t.f) - 1, 1 << t.f, one_, one_ | t.sign, one_ + 1,
            t.at(1), t.at(-1), t.sign | t.at(0, 1 << t.f - 1), (t.special << t.f) - 1,
            t.special << t.f, t.special << t.f | t.sign, *nans(t)[:4]]


def pairing(t):
    """About sixty values for cross products of two."""
    full = (1 << t.f) - 1
    middle = 1 << t.f - 1
    tiny = 1 - t.bias
    out = core(t) + nans(t)
    out += [2, t.sign | 1, middle, middle | 1, full, t.sign | 1 << t.f, (1 << t.f) + 1,
            t.at(tiny + 1), t.at(tiny + 1, full),
            t.at(0) - 1, t.at(0, full), t.at(0, middle), t.at(0, middle + 1), t.at(1, middle),
            # one ulp and half an ulp of 1, and their neighbours: halfway cases of an addition
            t.at(-t.f), t.at(-t.f - 1), t.at(-t.f - 1, 1), t.at(-t.f - 1) - 1, t.at(-t.f - 2),
            t.sign | t.at(-t.f - 1), t.sign | t.at(-t.f - 2, 1),
            t.at(t.f), t.at(t.f, 1), t.at(t.f + 1), t.sign | t.at(t.f + 1, 1),
            # products near the smallest normal and the largest finite value
            t.at(tiny // 2), t.at(tiny // 2 - 1, 1), t.at(-t.f // 2, 3), t.at(-t.f - 5, middle | 1),
            t.at(t.bias), t.at(t.bias, full), t.sign | t.at(t.bias, full), t.at(t.bias // 2, full),
            t.at(t.bias // 2 + 1), t.at(-2, 1 << t.f - 2), t.at(3, middle >> 1), t.at(-1, full),
            t.sign | t.at(5, 0x5555555555555 & full), t.at(-4, 0x999999999999A >> 52 - t.f)]
    return out


def conversion(t):
    """Values around integer limits and narrower formats, for operations of one operand."""
    full = (1 << t.f) - 1
    out = pairing(t)
    for exponent in (0, 1, 2, 7, 8, 14, 15, 16, 23, 24, 30, 31, 32, 51, 52, 53, 62, 63, 64):
        whole = t.at(exponent)
        half = 1 << t.f - 1 - exponent if exponent < t.f else 1
        for value in (whole, whole - 1, whole + 1, whole - 2, whole + half, whole + half + 1,
                      whole + half - 1, whole + 2 * half, whole + 3 * half, t.at(exponent, full)):
            out += [value, value | t.sign]
    # Shift counts, exponents and significands that a narrower type keeps, halves or drops.
    for exponent in (-1, -2, -3, -13, -14, -15, -24, -25, -26, -125, -126, -127, -133, -134, -148, -149, -150,
                     -151, 126, 127, 128):
        if t.bias <= abs(exponent) + 1 and t is SINGLE:
            continue
        for kept in (7, 10, 23):
            if kept + 1 < t.f:
                half = 1 << t.f - kept - 1
                last = half << 1
                for fraction in (0, 1, half, half - 1, half + 1, last, last + half,
                                 full & ~(half - 1), full & ~(half - 1) | 1, full):
                    out += [t.at(exponent, fraction), t.at(exponent, fraction) | t.sign]
    return out


def extended(sign, exponent, significand):
    return (sign << 15 | exponent) << 64 | significand


def extended_values():
    """80-bit operands, with the encodings only the 8087 produced: pseudo-denormals, unnormals,
    pseudo-infinities and pseudo-NaNs."""
    integer, bias, full = 1 << 63, 16383, (1 << 64) - 1
    out = []
    for exponent, significand in [
            (0, 0), (0, 1), (0, integer - 1), (0, integer), (0, integer | 1), (1, integer),
            (1, full), (2, integer), (bias, integer), (bias, integer | 1), (bias - 1, full),
            (bias, 0xC000000000000000), (bias + 1, 0xC000000000000000), (bias - 1, integer),
            (bias - 64, integer), (bias - 64, integer | 1), (bias - 65, full), (bias - 63, integer),
            (bias - 24, integer), (bias - 53, integer), (bias - 53, integer | 1),
            (bias - 8191, integer), (bias - 8192, 0xB504F333F9DE6484), (bias + 8192, full),
            (bias + 63, integer), (bias + 63, integer | 1), (bias + 64, integer),
            (bias + 3, 0xAAAAAAAAAAAAAAAA), (bias - 4, 0xCCCCCCCCCCCCCCCD),
            (32766, full), (32766, integer), (32767, integer),
            (32767, 0xC000000000000000), (32767, 0xC000000000000123), (32767, integer | 1),
            (32767, integer | 0x456),
            # unnormals (normal exponent, integer bit clear), pseudo-NaN, pseudo-infinity
            (1, 1), (bias, integer - 1), (bias, 0), (32766, 1 << 62), (32767, 0), (32767, 1),
            (32767, 1 << 62)]:
        out.append(extended(0, exponent, significand))
        if len(out) % 2 or significand in (0, integer):
            out.append(extended(1, exponent, significand))
    return out


def extended_conversion():
    """80-bit values around integer limits and the narrower formats' last places."""
    integer, bias, full = 1 << 63, 16383, (1 << 64) - 1
    out = extended_values()
    for exponent in (-1, 0, 1, 14, 15, 16, 30, 31, 32, 58, 59, 60, 61, 62, 63, 64):
        significands = [integer, full, integer | 1]
        if 0 <= exponent < 62:
            half = 1 << 62 - exponent
            significands += [integer | half, integer | half | 1, integer | half - 1,
                             integer | 2 * half, integer | 3 * half]
        for significand in significands:
            for sign in (0, 1):
                out.append(extended(sign, bias + exponent, significand & full))
    for exponent in (0, -126, -127, -149, -150, 127, 128, -1022, -1023, -1074, -1075, 1023, 1024):
        for kept in (23, 52):
            half = 1 << 62 - kept
            for significand in (integer, integer | half, integer | half - 1, integer | half | 1,
                                integer | 3 * half, full & ~(half - 1), full & ~(2 * half - 1), full):
                out.append(extended(0, bias + exponent, significand))
        out.append(extended(1, bias + exponent, integer | 1 << 39))
    return out


ALU2 = {
    # mnemonic: (flags both vendors define, reads the carry, writes its first operand)
    "add": (ARITH, False), "or": (ARITH & ~AF, False), "adc": (ARITH, True),
    "sbb": (ARITH, True), "and": (ARITH & ~AF, False), "sub": (ARITH, False),
    "xor": (ARITH & ~AF, False), "cmp": (ARITH, False), "test": (ARITH & ~AF, False),
    "xadd": (ARITH, False),
}
CONDITIONS = "o no b ae e ne be a s ns p np l ge le g".split()


class Spec:
    def __init__(self, seed, scale):
        self.tables = []
        self.hunting = seed is not None
        # The committed grids hold a few random values, always the same ones.
        rng = Rng(seed if self.hunting else 0x7AB1E)
        extra = 16 * scale if self.hunting else 8
        self.b = {size: named(f"int{size}", boundaries(size, rng, extra)) for size in SIZES}
        self.few = {size: named(f"int{size}_few", boundaries(size, rng, 0)[:24:2] + [
            (1 << size) - 1, rng.next() % (1 << size)]) for size in SIZES}
        self.runs = {size: named(f"runs{size}", runs(size)) for size in (32, 64)}
        self.masks = {size: named(f"masks{size}", [
            0, 1, (1 << size) - 1, 1 << size - 1, *(rng.next() % (1 << size) for _ in range(12)),
            *(rng.next() & rng.next() & rng.next() & (1 << size) - 1 for _ in range(8)),
            (0xF0F0F0F0F0F0F0F0 >> 64 - size), 0x5555555555555555 >> 64 - size]) for size in (32, 64)}
        self.carry = named("flags_carry", [0, CF, ARITH & ~CF, ARITH])
        self.either = named("flags_two", [0, ARITH])
        self.every_flag = named("flags_all", all_patterns(ARITH))

        def floats(name, t, values, count, spread):
            return named(name, values + [t.random(rng, spread) for _ in range(count)])

        more = extra if self.hunting else 0
        self.core = {t: floats(f"core{8 * t.width}", t, core(t), more // 4, 3)
                     for t in (SINGLE, DOUBLE)}
        self.pairs = {t: floats(f"pairs{8 * t.width}", t, pairing(t), 6 + more, 6)
                      for t in (SINGLE, DOUBLE)}
        self.wide = {t: floats(f"values{8 * t.width}", t, conversion(t), 32 + 8 * more, 40)
                     for t in (SINGLE, DOUBLE)}
        self.extended = named("extended", extended_values() + [
            extended(rng.below(2), 16383 - 5 + rng.below(11), rng.next() | 1 << 63)
            for _ in range(6 + more)])
        self.extended_wide = named("extended_values", extended_conversion() + [
            extended(rng.below(2), 16383 - 5 + rng.below(80), rng.next() | 1 << 63)
            for _ in range(16 + 4 * more)])
        modes = [MXCSR_MASKED | rounding << ROUNDING_SHIFT | ftz | daz
                 for ftz in (0, FTZ) for daz in (0, DAZ) for rounding in range(4)]
        self.mxcsr = named("mxcsr_all", modes)
        self.mxcsr_flush = named("mxcsr_flush", modes[::4])
        self.mxcsr_rounding = named("mxcsr_rounding", modes[:4])
        self.mxcsr_daz = named("mxcsr_daz", [modes[0], modes[4]])
        # one exception unmasked at a time, all of them, and each flush mode with all of them
        self.mxcsr_unmasked = named("mxcsr_unmasked", [
            *(MXCSR_MASKED & ~(0x80 << n) for n in range(6)), 0, FTZ, DAZ, FTZ | DAZ,
            MXCSR_MASKED & ~0x800 | FTZ, MXCSR_MASKED & ~0x1000 | FTZ])
        self.fcw = named("fcw_all", [FCW_MASKED | precision << 8 | rounding << 10
                                     for precision in (3, 2, 0) for rounding in range(4)])
        self.fcw_rounding = named("fcw_rounding", [FCW_MASKED | 0x300 | rounding << 10
                                                   for rounding in range(4)])

    def add(self, name, asm, inputs, outputs, **more):
        table = Table(name, asm, inputs, outputs, **more)
        # Hunting is about new values, and a 2^32 table has none.
        if not self.hunting or table.total < 1 << 24:
            self.tables.append(table)

    # Integers

    def alu(self):
        for name, (defined, carry) in ALU2.items():
            for size in SIZES:
                a, b, *_ = GPR[size]
                width = size // 8
                if size == 8:
                    # The first operand runs fastest, so a row of results is a run of bytes.
                    first, second = span(256), span(256)
                else:
                    first = second = self.b[size]
                flags = self.carry if carry else self.either
                outputs = [o(a, width)] + ([o(b, width)] if name == "xadd" else [])
                self.add(f"int/{name}{size}", f"{name} {a}, {b}",
                         [i(a, width, first), i(b, width, second), i("rflags", 2, flags)],
                         outputs + [o("rflags", 2, defined)])
        for name, defined in (("inc", ARITH), ("dec", ARITH), ("neg", ARITH), ("not", ARITH)):
            for size in SIZES:
                a = GPR[size][0]
                values = span(256) if size == 8 else span(1 << 16) if size == 16 else \
                    self.runs[size]
                flags = self.every_flag if size == 8 else self.either
                self.add(f"int/{name}{size}", f"{name} {a}",
                         [i(a, size // 8, values), i("rflags", 2, flags)],
                         [o(a, size // 8), o("rflags", 2, defined)])
        for size in SIZES:
            a, b, c, _ = GPR[size]
            width = size // 8
            grid = [span(256), span(256), named("int8_three", [0, 0x5A, 0xFF])] if size == 8 else \
                [self.few[size]] * 3
            self.add(f"int/cmpxchg{size}", f"cmpxchg {b}, {c}",
                     [i(a, width, grid[0]), i(b, width, grid[1]), i(c, width, grid[2]),
                      i("rflags", 2, self.either)],
                     [o(a, width), o(b, width), o("rflags", 2, ARITH)])
        # All pairs of 16-bit operands. The top four bits of the second go fastest, so that every
        # block of 2^20 inputs has small and large ones.
        for name in ("add", "sub", "adc", "sbb", "mul", "imul"):
            defined = CF | OF if "mul" in name else ARITH
            one_operand = "mul" in name
            self.add(f"int/{name}16_every_pair", f"{name} bx" if one_operand else f"{name} ax, bx",
                     [i("ax", 2, span(1 << 16)),
                      i("bx", 2, span(16, 0, 1 << 12), span(1 << 12)),
                      i("rflags", 2, one(CF))],
                     [o("ax", 2)] + ([o("dx", 2)] if one_operand else [])
                     + [o("rflags", 2, defined)])

    def shifts(self):
        for name in ("shl", "shr", "sar", "rol", "ror", "rcl", "rcr"):
            rotate = name[0] == "r"
            for size in SIZES:
                a = GPR[size][0]
                limit = 64 if size == 64 else 32
                values = span(256) if size == 8 else self.b[size]
                # The count is taken modulo 32 or 64; bits above that must not matter.
                classes = [("0", named(f"cl_zero{limit}", [0, limit, 0x100 - limit]),
                            ARITH),
                           ("1", named(f"cl_one{limit}", [1, limit + 1, 0x101 - limit]),
                            ARITH if rotate else ARITH & ~AF)]
                defined = ARITH & ~OF if rotate else ARITH & ~(OF | AF)
                if name in ("shl", "shr") and size < 32:
                    # CF is undefined once every bit is out.
                    classes += [("", span(size - 2, 2), defined),
                                ("_past_the_end", span(limit - size, size), defined & ~CF)]
                else:
                    classes.append(("", span(limit - 2, 2), defined))
                for suffix, counts, mask in classes:
                    flags = self.every_flag if suffix == "0" and size == 8 else self.carry
                    label = f"_by{suffix}" if suffix in ("0", "1") else suffix
                    self.add(f"int/{name}{size}{label}", f"{name} {a}, cl",
                             [i(a, size // 8, values), i("cl", 1, counts), i("rflags", 2, flags)],
                             [o(a, size // 8), o("rflags", 2, mask)])
            defined = ARITH & ~OF if rotate else ARITH & ~(OF | AF)
            if name in ("shl", "shr"):
                counts, label = span(14, 2), "2_to_15"
            else:
                counts, label = span(30, 2), "2_to_31"
            self.add(f"int/{name}16_every_value_by{label}", f"{name} ax, cl",
                     [i("ax", 2, span(1 << 16)), i("cl", 1, counts), i("rflags", 2, self.carry)],
                     [o("ax", 2), o("rflags", 2, defined)])
        for name in ("shld", "shrd"):
            for size in (16, 32, 64):
                a, b, *_ = GPR[size]
                width = size // 8
                limit = 64 if size == 64 else 32
                for label, counts, defined in (
                        ("_by0", named(f"cl_zero{limit}", [0, limit, 0x100 - limit]), ARITH),
                        ("_by1", named(f"cl_one{limit}", [1, limit + 1, 0x101 - limit]), ARITH & ~AF),
                        # a 16-bit double shift by more than 16 has no defined result
                        ("", span(size - 1 if size == 16 else size - 2, 2), ARITH & ~(AF | OF))):
                    self.add(f"int/{name}{size}{label}", f"{name} {a}, {b}, cl",
                             [i(a, width, self.few[size] if label == "" else self.b[size]),
                              i(b, width, self.few[size] if label == "" else self.b[size]),
                              i("cl", 1, counts), i("rflags", 2, self.either)],
                             [o(a, width), o("rflags", 2, defined)])
        for name in ("shlx", "shrx", "sarx"):
            for size in (32, 64):
                a, b, c, _ = GPR[size]
                self.add(f"int/{name}{size}", f"{name} {a}, {b}, {c}",
                         [i(b, size // 8, self.b[size]), i(c, size // 8, span(256))],
                         [o(a, size // 8)])

    def multiply_and_divide(self):
        for name in ("mul", "imul"):
            self.add(f"int/{name}8", f"{name} bl",
                     [i("al", 1, span(256)), i("bl", 1, span(256)), i("rflags", 2, self.either)],
                     [o("ax", 2), o("rflags", 2, CF | OF)])
            for size in (16, 32, 64):
                a, b, _, d = GPR[size]
                width = size // 8
                self.add(f"int/{name}{size}", f"{name} {b}",
                         [i(a, width, self.b[size]), i(b, width, self.b[size]),
                          i("rflags", 2, self.either)],
                         [o(a, width), o(d, width), o("rflags", 2, CF | OF)])
        for size in (16, 32, 64):
            a, b, *_ = GPR[size]
            width = size // 8
            self.add(f"int/imul{size}_two_operands", f"imul {a}, {b}",
                     [i(a, width, self.b[size]), i(b, width, self.b[size])],
                     [o(a, width), o("rflags", 2, CF | OF)])
        for size in (32, 64):
            a, b, c, d = GPR[size]
            self.add(f"int/mulx{size}", f"mulx {a}, {c}, {b}",
                     [i(d, size // 8, self.b[size]), i(b, size // 8, self.b[size])],
                     [o(a, size // 8), o(c, size // 8)])
        for name in ("div", "idiv"):
            # Every dividend and divisor, those that are #DE among them.
            self.add(f"int/{name}8", f"{name} bl",
                     [i("ax", 2, span(1 << 16)), i("bl", 1, span(256))],
                     [o("ax", 2), o("rflags", 2, 0)], faults=True, block=1 << 16)
            for size in (16, 32, 64):
                a, b, _, d = GPR[size]
                width = size // 8
                # Dividends that fit are rare in a grid, so add small high halves.
                self.add(f"int/{name}{size}", f"{name} {b}",
                         [i(a, width, self.b[size]), i(d, width, self.b[size]),
                          i(b, width, self.b[size])],
                         [o(a, width), o(d, width), o("rflags", 2, 0)], faults=True)
        for text, source, target in (("cbw", "al", "ax"), ("cwde", "ax", "eax"),
                                     ("cwd", "ax", "dx")):
            width = 1 if source == "al" else 2
            self.add(f"int/{text}", text, [i(source, width, span(1 << 8 * width))],
                     [o(target, 4 if target == "eax" else 2)])
        for text, source, target, size in (("cdq", "eax", "edx", 32), ("cdqe", "eax", "rax", 32),
                                           ("cqo", "rax", "rdx", 64)):
            self.add(f"int/{text}", text, [i(source, size // 8, self.b[size])],
                     [o(target, 8 if target[0] == "r" else 4)])

    def bits(self):
        for name in ("bt", "bts", "btr", "btc"):
            for size in (16, 32, 64):
                a, b, *_ = GPR[size]
                self.add(f"int/{name}{size}", f"{name} {a}, {b}",
                         [i(a, size // 8, self.b[size]), i(b, size // 8, span(256)),
                          i("rflags", 2, self.either)],
                         [o(a, size // 8), o("rflags", 2, CF | ZF)])
        for name, defined in (("bsf", ZF), ("bsr", ZF), ("lzcnt", CF | ZF), ("tzcnt", CF | ZF),
                              ("popcnt", ARITH)):
            for size in (16, 32, 64):
                a, b, *_ = GPR[size]
                width = size // 8
                scan = name in ("bsf", "bsr")
                values = span((1 << 16) - scan, int(scan)) if size == 16 else \
                    named(f"runs{size}_nonzero", self.runs[size].values[1:]) if scan else \
                    self.runs[size]
                self.add(f"int/{name}{size}", f"{name} {a}, {b}",
                         [i(b, width, values), i("rflags", 2, self.either)],
                         [o(a, width), o("rflags", 2, defined)])
                if scan:
                    self.add(f"int/{name}{size}_of_zero", f"{name} {a}, {b}",
                             [i(a, width, self.few[size]), i(b, width, one(0)),
                              i("rflags", 2, self.either)],
                             [o(a, width, 0), o("rflags", 2, ZF)],
                             note="the destination is undefined in older manuals; not compared")
        for size in (32, 64):
            a, b, c, _ = GPR[size]
            width = size // 8
            self.add(f"int/bswap{size}", f"bswap {a}", [i(a, width, self.b[size])], [o(a, width)])
            for name in ("andn", "pdep", "pext"):
                self.add(f"int/{name}{size}", f"{name} {a}, {b}, {c}",
                         [i(b, width, self.b[size]),
                          i(c, width, self.b[size] if name == "andn" else self.masks[size]),
                          i("rflags", 2, self.either)],
                         [o(a, width), o("rflags", 2,
                                         SF | ZF | OF | CF if name == "andn" else ARITH)])
            for name in ("blsi", "blsmsk", "blsr"):
                self.add(f"int/{name}{size}", f"{name} {a}, {b}",
                         [i(b, width, self.runs[size]), i("rflags", 2, self.either)],
                         [o(a, width), o("rflags", 2, ARITH & ~(AF | PF))])
            lengths = named("bextr_lengths", [n << 8 for n in (0, 1, 5, 8, 31, 32, 33, 63, 64, 65,
                                                                128, 255)])
            self.add(f"int/bextr{size}", f"bextr {a}, {b}, {c}",
                     [i(b, width, self.b[size]), i(c, width, span(256), lengths),
                      i("rflags", 2, one(ARITH))],
                     [o(a, width), o("rflags", 2, ZF | CF | OF)])
            self.add(f"int/bzhi{size}", f"bzhi {a}, {b}, {c}",
                     [i(b, width, self.b[size]), i(c, width, span(256), span(2, 0, 0xFF00)),
                      i("rflags", 2, self.either)],
                     [o(a, width), o("rflags", 2, ARITH & ~(AF | PF))])
            for name in ("adcx", "adox"):
                flags = named(f"flags_{name}", [0, CF if name == "adcx" else OF, ARITH])
                self.add(f"int/{name}{size}", f"{name} {a}, {b}",
                         [i(a, width, self.b[size]), i(b, width, self.b[size]),
                          i("rflags", 2, flags)],
                         [o(a, width), o("rflags", 2, ARITH)])
        self.add("int/crc32_8", "crc32 eax, bl",
                 [i("eax", 4, self.runs[32]), i("bl", 1, span(256))], [o("eax", 4)])
        for size in (16, 32, 64):
            a = "rax" if size == 64 else "eax"
            self.add(f"int/crc32_{size}", f"crc32 {a}, {GPR[size][1]}",
                     [i("eax", 4, self.b[32]), i(GPR[size][1], size // 8, self.b[size])],
                     [o("eax", 4)])

    def flags_and_decimal(self):
        for condition in CONDITIONS:
            self.add(f"int/set{condition}", f"set{condition} cl",
                     [i("rflags", 2, self.every_flag)], [o("cl", 1), o("rflags", 2, ARITH)])
            self.add(f"int/cmov{condition}", f"cmov{condition} ecx, ebx",
                     [i("ecx", 4, one(0x11111111)), i("ebx", 4, one(0x22222222)),
                      i("rflags", 2, self.every_flag)], [o("ecx", 4), o("rflags", 2, ARITH)])
        for text in ("clc", "stc", "cmc"):
            self.add(f"int/{text}", text, [i("rflags", 2, self.every_flag)],
                     [o("rflags", 2, ARITH)])
        # In 32-bit code, some of them because they only exist there and lahf and sahf because
        # the loop's r14 and r15 rule out ah.
        self.add("int32/lahf", "lahf", [i("rflags", 2, self.every_flag)], [o("ah", 1)], bits=32)
        self.add("int32/sahf", "sahf", [i("ah", 1, span(256)), i("rflags", 2, self.either)],
                 [o("rflags", 2, ARITH)], bits=32)
        for name in ("daa", "das"):
            self.add(f"int32/{name}", name,
                     [i("al", 1, span(256)), i("rflags", 2, self.every_flag)],
                     [o("al", 1), o("rflags", 2, ARITH & ~OF)], bits=32)
        for name in ("aaa", "aas"):
            self.add(f"int32/{name}", name,
                     [i("ax", 2, span(1 << 16)),
                      i("rflags", 2, named("flags_adjust", [0, AF, ARITH & ~AF, ARITH]))],
                     [o("ax", 2), o("rflags", 2, AF | CF)], bits=32)
        for base in (0, 1, 2, 7, 10, 16, 100, 128, 255):
            self.add(f"int32/aam_{base}", f".byte 0xd4, {base}",
                     [i("ax", 2, span(1 << 16))],
                     [o("ax", 2), o("rflags", 2, SF | ZF | PF if base else 0)],
                     bits=32, faults=True)
            self.add(f"int32/aad_{base}", f".byte 0xd5, {base}",
                     [i("ax", 2, span(1 << 16))],
                     [o("ax", 2), o("rflags", 2, SF | ZF | PF)], bits=32)

    # Vector integers

    def vector_integers(self):
        def two(name, text, width, lanes, register, first, second, **more):
            self.add(f"vector/{name}", text, [i(f"{register}1", width, *first),
                                              i(f"{register}2", width, *second)],
                     [o(f"{register}0", width)], lanes=lanes, **more)

        every = [span(256)]
        for name in ("vpaddb vpsubb vpaddsb vpaddusb vpsubsb vpsubusb vpavgb vpmaxsb vpmaxub "
                     "vpminsb vpminub vgf2p8mulb").split():
            two(name, f"{name} zmm0, zmm1, zmm2", 1, 64, "zmm", every, every)
        two("vpsignb", "vpsignb ymm0, ymm1, ymm2", 1, 32, "ymm", every, every)
        for name, predicates in (("vpcmpb", range(8)), ("vpcmpub", range(8))):
            for predicate in predicates:
                self.add(f"vector/{name}_{predicate}", f"{name} k1, zmm1, zmm2, {predicate}",
                         [i("zmm1", 1, *every), i("zmm2", 1, *every)], [o("k1", 8)], lanes=64)
        for name in ("vptestmb", "vptestnmb"):
            self.add(f"vector/{name}", f"{name} k1, zmm1, zmm2",
                     [i("zmm1", 1, *every), i("zmm2", 1, *every)], [o("k1", 8)], lanes=64)
        for name in ("vpabsb", "vpopcntb"):
            self.add(f"vector/{name}", f"{name} zmm0, zmm1", [i("zmm1", 1, *every)],
                     [o("zmm0", 1)], lanes=64)
        # Matrices as eight copies of a row pattern or random ones, against every byte.
        matrices = named("gf2_matrices", [0x0102040810204080, 0x8040201008040201, 0, 2**64 - 1,
                                          0xF1E3C78F1F3E7CF8, 0x0123456789ABCDEF,
                                          0xFEDCBA9876543210, 0x5555AAAA3333CCCC])
        for name in ("vgf2p8affineqb", "vgf2p8affineinvqb"):
            for constant in (0, 0x63):
                self.add(f"vector/{name}_{constant:02x}",
                         f"{name} xmm0, xmm1, xmm2, {constant}",
                         [i("xmm1", 4, *every, once=True), i("xmm2", 8, matrices, once=True)],
                         [o("xmm0", 4, once=True)])
        words = [span(1 << 16)]
        for name in ("vpabsw", "vpopcntw"):
            self.add(f"vector/{name}", f"{name} zmm0, zmm1", [i("zmm1", 2, *words)],
                     [o("zmm0", 2)], lanes=32)
        for name in ("vpmovwb", "vpmovswb", "vpmovuswb"):
            self.add(f"vector/{name}", f"{name} ymm0, zmm1", [i("zmm1", 2, *words)],
                     [o("ymm0", 1)], lanes=32)
        for name in ("vpmovsxbw", "vpmovzxbw"):
            self.add(f"vector/{name}", f"{name} zmm0, ymm1", [i("ymm1", 1, *every)],
                     [o("zmm0", 2)], lanes=32)
        for name in ("vpmullw vpmulhw vpmulhuw vpmulhrsw vpaddsw vpaddusw vpsubsw vpsubusw "
                     "vpavgw").split():
            two(f"{name}_every_pair", f"{name} zmm0, zmm1, zmm2", 2, 32, "zmm", words,
                [span(16, 0, 1 << 12), span(1 << 12)])
        for letter, size in (("w", 16), ("d", 32), ("q", 64)):
            width, lanes = size // 8, 512 // size
            grid = named(f"int{size}_lanes", self.padded(self.b[size].values, lanes))
            names = [f"v{base}{letter}" for base in ("padd", "psub", "pmaxs", "pmaxu", "pmins",
                                                     "pminu")]
            names += {16: ["vpmullw", "vpmulhw", "vpmulhuw", "vpmulhrsw", "vpmaddubsw"],
                      32: ["vpmulld", "vpmaddwd", "vpdpbusd", "vpdpbusds", "vpdpwssd", "vpdpwssds"],
                      64: ["vpmullq", "vpmuldq", "vpmuludq", "vpmadd52luq", "vpmadd52huq"]}[size]
            for name in names:
                inputs = [i("zmm1", width, grid), i("zmm2", width, grid)]
                if "madd52" in name:
                    inputs.append(i("zmm0", width, one(0x000FFFFFFFFFFFFF)))
                if "vpdp" in name:
                    # near both ends, for the forms that saturate
                    inputs.append(i("zmm0", width, named("dot_sums", [0, 0x7FFFFF00, 0x80000100])))
                self.add(f"vector/{name}", f"{name} zmm0, zmm1, zmm2", inputs, [o("zmm0", width)],
                         lanes=lanes)
            # Counts past the element's size are the interesting ones.
            counts = named(f"counts{size}", [*range(size + 2), 0xFF, 0x100, 1 << size - 1,
                                             (1 << size) - 1])
            for base in ("psllv", "psrlv", "psrav", "prolv", "prorv"):
                if size == 16 and base.startswith("pro"):
                    continue
                self.add(f"vector/v{base}{letter}", f"v{base}{letter} zmm0, zmm1, zmm2",
                         [i("zmm1", width, grid), i("zmm2", width, counts)], [o("zmm0", width)],
                         lanes=lanes)
            for base in ("pshldv", "pshrdv"):
                few = named(f"int{size}_shift_lanes", self.padded(self.few[size].values, lanes))
                self.add(f"vector/v{base}{letter}", f"v{base}{letter} zmm0, zmm1, zmm2",
                         [i("zmm0", width, few), i("zmm1", width, few), i("zmm2", width, counts)],
                         [o("zmm0", width)], lanes=lanes)
        for name in ("vpmovdb vpmovsdb vpmovusdb vpmovdw vpmovsdw vpmovusdw vpmovqd vpmovsqd "
                     "vpmovusqd vpmovqb vpmovsqb vpmovusqb vpmovqw vpmovsqw vpmovusqw").split():
            size = 32 if name[-2] == "d" else 64
            lanes, narrow = 512 // size, {"b": 1, "w": 2, "d": 4}[name[-1]]
            register = {8: "xmm", 16: "xmm", 32: "ymm"}[max(lanes * narrow, 8)]
            grid = named(f"around{size}_lanes", self.padded(
                [(v + d) % (1 << size) for n in (7, 8, 15, 16, 31, 32, 63) if n < size
                 for v in (1 << n, -(1 << n)) for d in (-1, 0, 1)] + [0, 1, (1 << size) - 1], lanes))
            self.add(f"vector/{name}", f"{name} {register}0, zmm1", [i("zmm1", size // 8, grid)],
                     [o(f"{register}0", narrow)], lanes=lanes)
        whole = [span(1 << 20, 0, 1 << 12), span(1 << 12)]
        for name in ("vplzcntd", "vpopcntd"):
            self.add(f"vector/{name}_every_value", f"{name} zmm0, zmm1", [i("zmm1", 4, *whole)],
                     [o("zmm0", 4)], lanes=16)

    def cryptography(self):
        # Two bytes of one column of the state after ShiftRows (or its inverse) and their
        # products through MixColumns; the other bytes are zero.
        key = one(0x00112233445566778899AABBCCDDEEFF)
        for name in ("aesenc", "aesenclast", "aesdec", "aesdeclast"):
            other = 13 if "dec" in name else 5
            self.add(f"vector/{name}", f"v{name} xmm0, xmm1, xmm2",
                     [i("xmm1", 16, span(256), span(256, 0, 1 << 8 * other), once=True),
                      i("xmm2", 16, key, once=True)], [o("xmm0", 16, once=True)])
        self.add("vector/aesimc", "vaesimc xmm0, xmm1",
                 [i("xmm1", 16, span(256), span(256, 0, 1 << 8), once=True)],
                 [o("xmm0", 16, once=True)])
        self.add("vector/aeskeygenassist", "vaeskeygenassist xmm0, xmm1, 0x1b",
                 [i("xmm1", 16, span(256, 0, 1 << 32), span(256, 0, 1 << 104), once=True)],
                 [o("xmm0", 16, once=True)])
        for control in (0x00, 0x01, 0x10, 0x11):
            shift = [64 * (control >> n & 1) for n in (0, 4)]
            grids = [named(f"clmul{bits}", [v << bits for v in self.b[64].values])
                     for bits in shift]
            self.add(f"vector/pclmulqdq_{control:02x}",
                     f"vpclmulqdq xmm0, xmm1, xmm2, {control}",
                     [i("xmm1", 16, grids[0], once=True), i("xmm2", 16, grids[1], once=True)],
                     [o("xmm0", 16, once=True)])

    @staticmethod
    def padded(values, lanes):
        """Repeats values until a vector is full, so that the fastest operand fills whole groups."""
        values = list(dict.fromkeys(values))
        filler = 0x1234
        while len(values) % lanes:
            if filler not in values:
                values.append(filler)
            filler += 0x1111
        return values

    # Floating point

    def scalar(self, name, text, t, operands, modes, outputs, before=None, **more):
        """An instruction on element 0; the elements above are zero. `before` is what its
        destination holds first."""
        destination = [] if before is None else [
            i("xmm0", outputs[0].width, one(before), once=True)]
        self.add(f"fp/{name}", text,
                 destination + [i(f"xmm{n + 1}", t.width, values, once=True)
                                for n, values in enumerate(operands)] + [i("mxcsr", 4, modes)],
                 [*outputs, o("mxcsr", 4)], **more)

    def floats(self):
        for letter, t in (("s", SINGLE), ("d", DOUBLE)):
            s = f"s{letter}"
            pairs, wide, few = self.pairs[t], self.wide[t], self.core[t]
            result = [o("xmm0", t.width, once=True)]
            for name in ("add", "sub", "mul", "div", "min", "max"):
                self.scalar(f"{name}{s}", f"v{name}{s} xmm0, xmm1, xmm2", t, [pairs, pairs],
                            self.mxcsr, result)
            self.scalar(f"sqrt{s}", f"vsqrt{s} xmm0, xmm0, xmm1", t, [wide], self.mxcsr, result)
            for name in ("add", "mul", "div", "sqrt", "min"):
                source = "xmm1, xmm1" if name == "sqrt" else "xmm1, xmm2"
                operands = [wide] if name == "sqrt" else [pairs, pairs]
                self.scalar(f"{name}{s}_unmasked", f"v{name}{s} xmm0, {source}", t, operands,
                            self.mxcsr_unmasked, [o("xmm0", t.width, once=True)],
                            before=t.at(3, 0x5A), faults=True)
            for predicate in range(32):
                self.scalar(f"cmp{s}_{predicate:02x}", f"vcmp{s} k1, xmm1, xmm2, {predicate}", t,
                            [pairs, pairs], self.mxcsr_flush, [o("k1", 1)])
            for name in (f"comi{s}", f"ucomi{s}"):
                self.scalar(name, f"{name} xmm1, xmm2", t, [pairs, pairs], self.mxcsr_flush,
                            [o("rflags", 2, ARITH)])
            for product in ("madd", "msub", "nmadd", "nmsub"):
                for order in ("132", "213", "231"):
                    self.scalar(f"f{product}{order}{s}",
                                f"vf{product}{order}{s} xmm1, xmm2, xmm3", t, [few, few, few],
                                self.mxcsr, [o("xmm1", t.width, once=True)])
            # AVX-512
            self.scalar(f"scalef{s}", f"vscalef{s} xmm0, xmm1, xmm2", t, [pairs, pairs],
                        self.mxcsr, result)
            self.scalar(f"getexp{s}", f"vgetexp{s} xmm0, xmm0, xmm1", t, [wide], self.mxcsr_flush,
                        result)
            for control in range(16):
                self.scalar(f"getmant{s}_{control:x}", f"vgetmant{s} xmm0, xmm0, xmm1, {control}",
                            t, [wide], self.mxcsr_flush, result)
                self.scalar(f"range{s}_{control:x}", f"vrange{s} xmm0, xmm1, xmm2, {control}", t,
                            [pairs, pairs], self.mxcsr_flush, result)
            for control in [m << 4 | rounding for m in (0, 1, 7, 15) for rounding in (0, 1, 2, 3)] + [
                    0x04, 0x08, 0x0C, 0x14, 0x1C, 0xF4]:
                for name in ("rndscale", "reduce"):
                    self.scalar(f"{name}{s}_{control:02x}",
                                f"v{name}{s} xmm0, xmm0, xmm1, {control}", t, [wide],
                                self.mxcsr if control & 4 else self.mxcsr_flush, result)
            for control in (0, 1, 2, 3, 4, 8, 12):
                self.scalar(f"round{s}_{control:x}", f"round{s} xmm0, xmm1, {control}", t, [wide],
                            self.mxcsr if control & 4 else self.mxcsr_flush, result)
            for bit in range(8):
                self.scalar(f"fpclass{s}_{1 << bit:02x}", f"vfpclass{s} k1, xmm1, {1 << bit}", t,
                            [wide], self.mxcsr_flush, [o("k1", 1)])
            # One response for all eight classes of the source, in turn each of the sixteen.
            for control in (0, 0xFF):
                self.add(f"fp/fixupimm{s}_{control:02x}",
                         f"vfixupimm{s} xmm0, xmm1, xmm2, {control}",
                         [i("xmm0", t.width, few, once=True), i("xmm1", t.width, few, once=True),
                          i("xmm2", t.width, span(16, 0, 0x11111111), once=True),
                          i("mxcsr", 4, self.mxcsr_flush)],
                         [o("xmm0", t.width, once=True), o("mxcsr", 4)])
            # The embedded rounding modes override MXCSR's.
            for rounding in ("rn", "rd", "ru", "rz"):
                for name in ("add", "mul"):
                    self.scalar(f"{name}{s}_{rounding}",
                                f"v{name}{s} xmm0, xmm1, xmm2, {{{{{rounding}-sae}}}}", t, [few, few],
                                self.mxcsr, result)

    def conversions(self):
        both = (("ss", SINGLE), ("sd", DOUBLE))
        for s, t in both:
            for size in (32, 64):
                a = GPR[size][0]
                for name, modes in ((f"cvt{s}2si", self.mxcsr), (f"cvtt{s}2si", self.mxcsr_flush),
                                    (f"vcvt{s}2usi", self.mxcsr), (f"vcvtt{s}2usi", self.mxcsr_flush)):
                    self.scalar(f"{name}{size}", f"{name} {a}, xmm1", t, [self.wide[t]], modes,
                                [o(a, size // 8)])
                for name in (f"vcvtsi2{s}", f"vcvtusi2{s}"):
                    if size == 32 and t is DOUBLE:
                        name, modes = name, one(MXCSR_MASKED)
                    else:
                        modes = self.mxcsr
                    values = named(f"to_float{size}", self.runs[size].values + self.b[size].values)
                    self.add(f"fp/{name}{size}", f"{name} xmm0, xmm0, {a}",
                             [i(a, size // 8, values), i("mxcsr", 4, modes)],
                             [o("xmm0", t.width, once=True), o("mxcsr", 4)])
        self.scalar("cvtss2sd", "vcvtss2sd xmm0, xmm0, xmm1", SINGLE, [self.wide[SINGLE]],
                    self.mxcsr_flush, [o("xmm0", 8, once=True)])
        self.scalar("cvtsd2ss", "vcvtsd2ss xmm0, xmm0, xmm1", DOUBLE, [self.wide[DOUBLE]],
                    self.mxcsr, [o("xmm0", 4, once=True)])
        self.scalar("cvtsd2ss_unmasked", "vcvtsd2ss xmm0, xmm0, xmm1", DOUBLE,
                    [self.wide[DOUBLE]], self.mxcsr_unmasked, [o("xmm0", 4, once=True)],
                    before=SINGLE.at(3, 0x5A), faults=True)
        packed = [(name, DOUBLE, 8 if name.endswith("qq") else 4) for name in (
            "vcvtpd2qq vcvttpd2qq vcvtpd2uqq vcvttpd2uqq vcvtpd2dq vcvttpd2dq vcvtpd2udq "
            "vcvttpd2udq").split()]
        packed += [(name, SINGLE, 8) for name in
                   "vcvtps2qq vcvttps2qq vcvtps2uqq vcvttps2uqq".split()]
        for name, t, width in packed:
            self.scalar(name[1:], f"{name} xmm0, xmm1", t, [self.wide[t]],
                        self.mxcsr_flush if "tt" in name else self.mxcsr,
                        [o("xmm0", width, once=True)])
        integers = named("to_float64", self.runs[64].values + self.b[64].values)
        for name, width in (("vcvtqq2pd", 8), ("vcvtuqq2pd", 8), ("vcvtqq2ps", 4),
                            ("vcvtuqq2ps", 4)):
            self.add(f"fp/{name[1:]}", f"{name} xmm0, xmm1",
                     [i("xmm1", 8, integers, once=True), i("mxcsr", 4, self.mxcsr_rounding)],
                     [o("xmm0", width, once=True), o("mxcsr", 4)])
        self.add("fp/cvtph2ps", "vcvtph2ps xmm0, xmm1",
                 [i("xmm1", 4, span(1 << 16), once=True), i("mxcsr", 4, self.mxcsr_flush)],
                 [o("xmm0", 4, once=True), o("mxcsr", 4)])
        # bfloat16: every pair of a small set, as the two halves of each source.
        halves = [v >> 16 for v in core(SINGLE)] + [0x0001, 0x007F, 0x0080, 0x3F81, 0x7F7F, 0x1A3C]
        low = named("bf16_low", halves)
        high = named("bf16_high", [v << 16 for v in halves[::3]])
        self.add("fp/dpbf16ps", "vdpbf16ps xmm0, xmm1, xmm2",
                 [i("xmm0", 4, self.core[SINGLE], once=True), i("xmm1", 4, low, high, once=True),
                  i("xmm2", 4, low, high, once=True), i("mxcsr", 4, one(MXCSR_MASKED))],
                 [o("xmm0", 4, once=True), o("mxcsr", 4)])

    def every_single(self):
        """All 2^32 single-precision or integer operands, sixteen at a time. The low twelve bits
        vary slowest, so that each block of 2^20 has every sign and exponent."""
        whole = [span(1 << 20, 0, 1 << 12), span(1 << 12)]

        def table(name, text, modes, width=4, lanes=16, once=False, output=None):
            source = {16: "zmm1", 8: "ymm1"}[lanes]
            target = output or {64: "zmm0", 32: "ymm0"}[width * lanes]
            for label, mxcsr in modes:
                self.add(f"every/{name}{label}", text.format(s=source, t=target),
                         [i(source, 4, *whole), i("mxcsr", 4, one(mxcsr))],
                         [o(target, width), o("mxcsr", 4)], lanes=lanes)

        plain = [("", MXCSR_MASKED)]
        daz = [("", MXCSR_MASKED), ("_daz", MXCSR_MASKED | DAZ)]
        rounded = [(f"_{name}", MXCSR_MASKED | n << ROUNDING_SHIFT)
                   for n, name in enumerate(("nearest", "down", "up", "zero"))]
        with_daz = rounded + [("_nearest_daz", MXCSR_MASKED | DAZ)]
        table("sqrtps", "vsqrtps {t}, {s}", with_daz)
        table("cvtps2dq", "vcvtps2dq {t}, {s}", with_daz)
        table("cvttps2dq", "vcvttps2dq {t}, {s}", plain)
        table("cvtps2udq", "vcvtps2udq {t}, {s}", rounded)
        table("cvttps2udq", "vcvttps2udq {t}, {s}", plain)
        table("cvtdq2ps", "vcvtdq2ps {t}, {s}", rounded)
        table("cvtudq2ps", "vcvtudq2ps {t}, {s}", rounded)
        table("cvtps2pd", "vcvtps2pd {t}, {s}", daz, width=8, lanes=8)
        for n, name in enumerate(("nearest", "down", "up", "zero")):
            table(f"cvtps2ph_{name}", f"vcvtps2ph {{t}}, {{s}}, {n}", daz if n == 0 else plain,
                  width=2)
        table("cvtneps2bf16", "vcvtneps2bf16 {t}, {s}", plain, width=2)
        table("getexpps", "vgetexpps {t}, {s}", plain)
        table("getmantps_0", "vgetmantps {t}, {s}, 0", plain)
        table("rndscaleps_00", "vrndscaleps {t}, {s}, 0", plain)
        table("reduceps_00", "vreduceps {t}, {s}, 0", plain)

    # x87

    def x87(self):
        def add(name, text, inputs, outputs, fcw=None, fsw=FSW_ARITH, **more):
            self.add(f"x87/{name}", text, [*inputs, i("fcw", 2, fcw or self.fcw)],
                     [*outputs, o("fsw", 2, fsw)], **more)

        st0, st1 = i("st0", 10, self.extended), i("st1", 10, self.extended)
        for name in ("fadd", "fsub", "fsubr", "fmul", "fdiv", "fdivr"):
            add(name, f"{name} st, st(1)", [st0, st1], [o("st0", 10), o("st1", 10)])
        wide = i("st0", 10, self.extended_wide)
        for name in ("fsqrt", "frndint", "fabs", "fchs"):
            add(name, name, [wide], [o("st0", 10)],
                fcw=self.fcw_rounding if name == "frndint" else None)
        add("fxtract", "fxtract", [wide], [o("st0", 10), o("st1", 10)], fcw=self.fcw_rounding)
        for name in ("fxam", "ftst"):
            add(name, name, [wide], [o("st0", 10)], fcw=one(FCW_MASKED | 0x300), fsw=FSW_ALL)
        add("fscale", "fscale", [st0, st1], [o("st0", 10), o("st1", 10)])
        # While the exponents differ by less than 64 the reduction completes; past that each
        # processor picks how far to go (SDM vol. 2A, FPREM).
        def exponent(value):
            return value >> 64 & 0x7FFF

        near = named("extended_near", [v for v in self.extended.values
                                       if exponent(v) == 32767 or abs(exponent(v) - 16383) < 27
                                       or v << 1 & (1 << 80) - 1 == 0])
        for name in ("fprem", "fprem1"):
            add(name, name, [i("st0", 10, near), i("st1", 10, near)],
                [o("st0", 10), o("st1", 10)], fcw=self.fcw_rounding, fsw=FSW_ALL)
            add(f"{name}_partial", name, [st0, st1], [o("st0", 10, 0)],
                fcw=one(FCW_MASKED | 0x300), fsw=0,
                note="how far a partial reduction goes is up to the processor; not compared")
        for name in ("fcom", "fucom"):
            add(name, f"{name} st(1)", [st0, st1], [o("st0", 10)], fcw=one(FCW_MASKED | 0x300),
                fsw=FSW_ALL)
        for name in ("fcomi", "fucomi"):
            add(name, f"{name} st, st(1)", [st0, st1], [o("rflags", 2, ARITH)],
                fcw=one(FCW_MASKED | 0x300))
        for name, pointer, width, values in (
                ("fld32", "fld dword", 4, self.wide[SINGLE]),
                ("fld64", "fld qword", 8, self.wide[DOUBLE]),
                ("fild16", "fild word", 2, span(1 << 16)),
                ("fild32", "fild dword", 4, self.runs[32]),
                ("fild64", "fild qword", 8, self.runs[64])):
            add(name, f"{pointer} ptr {{in0}}", [i("memory", width, values)], [o("st0", 10)],
                fcw=named("fcw_single", [FCW_MASKED | 0x300, FCW_MASKED]))
        for name, pointer, width in (
                ("fst32", "fst dword", 4), ("fst64", "fst qword", 8), ("fist16", "fist word", 2),
                ("fist32", "fist dword", 4), ("fistp64", "fistp qword", 8),
                ("fisttp16", "fisttp word", 2), ("fisttp32", "fisttp dword", 4),
                ("fisttp64", "fisttp qword", 8), ("fbstp", "fbstp tbyte", 10)):
            add(name, f"{pointer} ptr {{out0}}", [wide], [o("memory", width)],
                fcw=self.fcw_rounding)
        digits = named("bcd", [int(text, 16) for text in (
            "0", "1", "9", "10", "99", "100", "12345678", "999999999999999999",
            "123456789012345678", "100000000000000000", "500000000000000000")] + [
                int(text, 16) | 0x80 << 72 for text in ("0", "1", "99", "999999999999999999")])
        add("fbld", "fbld tbyte ptr {in0}", [i("memory", 10, digits)], [o("st0", 10)])


def tables(seed=None, scale=1):
    spec = Spec(seed, scale)
    for part in (spec.alu, spec.shifts, spec.multiply_and_divide, spec.bits,
                 spec.flags_and_decimal, spec.vector_integers, spec.cryptography, spec.floats, spec.conversions,
                 spec.every_single, spec.x87):
        part()
    return spec.tables
