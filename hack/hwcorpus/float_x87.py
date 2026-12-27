"""The x87 operations as tables for float_tables.py, with every exception masked. float_images.py
has the unmasked ones and the register stack. Operand 0 is what ST(0) holds, or the value loaded or
stored; operand 1 is ST(1), or the memory operand."""

from float_operations import Sets
from float_tables import STATUS_FSW, Form, Operands, Table
from float_values import FORMATS, integers, negate, points, special, unary, unsupported

C0, C1, C2, C3 = 0x100, 0x200, 0x400, 0x4000
ALL = 0xFFFF
# C0, C2 and C3 are undefined after arithmetic, loads and stores (SDM vol. 1, 8.1.3.1).
ARITHMETIC = ALL & ~(C0 | C2 | C3)

SINGLE, DOUBLE, EXTENDED = 0, 2, 3


def control(precision, rounding):
    return 0x7F | precision << 8 | rounding << 10


ALL_MODES = [control(p, r) for p in (EXTENDED, DOUBLE, SINGLE) for r in range(4)]
ROUNDED_MODES = [control(EXTENDED, r) for r in range(4)] + [control(SINGLE, 0)]
SOME_MODES = [control(EXTENDED, 0), control(EXTENDED, 1), control(DOUBLE, 0), control(SINGLE, 2)]
FLAT_MODES = [control(EXTENDED, 0), control(SINGLE, 3)]
A, B = "fld tbyte ptr [rsi]", "fld tbyte ptr [rdx]"
STATUS = "fnstsw word ptr [rbx]"
STORE = "fstp tbyte ptr [rdi]"


def form(name, load, body, store=STORE):
    return Form(name, load, f"{body}\n{STATUS}", store, 1)


class ExtendedSets(Sets):
    def pairs(self, kind, explicit):
        def make():
            chooser = self.chooser(len(kind) + 1000)
            choose = {"sum": chooser.sum, "product": chooser.product, "quotient": chooser.quotient,
                      "any": lambda size: (chooser.any(size), chooser.any(size)),
                      "remainder": lambda size: remainder(chooser)}[kind]
            if self.hunting:
                return Operands((10, 10), explicit=[
                    choose(10) if n % 4 else (chooser.any(10), chooser.any(10))
                    for n in range(6000 * self.scale)])
            values = points(10) + unsupported()
            return Operands((10, 10), [values] * 2, [choose(10) for _ in range(explicit)])
        return self.get((kind, explicit), make)

    def extended(self):
        def make():
            chooser = self.chooser(1010)
            if self.hunting:
                return Operands((10,), explicit=[(chooser.any(10),) for _ in range(6000 * self.scale)])
            return Operands((10,), [unary(10, 99, 200) + unsupported()])
        return self.get("extended", make)

    def with_memory(self, size, integer):
        def make():
            chooser = self.chooser(1020 + size + integer)

            def operand():
                return chooser.rng.next() & (1 << 8 * size) - 1 if integer else chooser.any(size)
            if self.hunting:
                return Operands((10, size), explicit=[(chooser.any(10), operand())
                                                      for _ in range(3000 * self.scale)])
            f = FORMATS[10]
            ours = [f.number(n) for n in (0, 1, -3, 0.5)] + [f.make(1, 0, 0), f.make(0, 0, 5),
                    f.make(0, 1, 0), f.make(1, f.top - 1, (1 << 63) - 1), f.make(0, f.bias, 0, integer=False),
                    *special(10)]
            other = [0, 1, 1 << 8 * size - 1, (1 << 8 * size) - 1, 3, (1 << 8 * size - 1) - 1] if integer \
                else [v for n, v in enumerate(points(size)) if n % 3 == 0] + special(size)
            return Operands((10, size), [ours, list(dict.fromkeys(other))],
                            [(chooser.any(10), operand()) for _ in range(40)])
        return self.get(("memory", size, integer), make)

    def one_or_all(self, size):
        def make():
            if not self.hunting and size == 4:
                return Operands((4,), [unary(4, 5, 150)])
            return None
        return self.get(("memory one", size), make) or self.one(size, 150)


def remainder(chooser):
    """A dividend up to 200 binary orders above the divisor, a multiple of it at times."""
    f = FORMATS[10]
    rng = chooser.rng
    divisor = chooser.normal(f, 1 + rng.below(f.top - 400))
    exponent = divisor >> 64 & 0x7FFF
    pick = rng.below(5)
    if pick == 0:  # the same significand, or half of it more: a tie for fprem1
        return divisor + (rng.below(70) << 64) ^ rng.below(2) << 79, divisor
    if pick == 1:
        return chooser.normal(f, exponent + rng.below(6) - 2), divisor
    return chooser.normal(f, exponent + rng.below(200)), divisor


def tables(seed=None, scale=1):
    sets = ExtendedSets(seed, scale)
    out = []

    def add(name, operands, result, forms, modes, compared=ARITHMETIC):
        out.append(Table(name, operands, result, forms, modes, STATUS_FSW, compared))

    both, swapped = f"{B}\n{A}", f"{A}\n{B}"
    second = "fstp st(0)\n" + STORE  # the result is in ST(1)
    for name, kind in (("add", "sum"), ("mul", "product")):
        add(f"f{name}", sets.pairs(kind, 500), 10, [
            form("st0_st1", both, f"f{name} st, st(1)"),
            form("st1_st0", both, f"f{name} st(1), st", second),
            form("pop", both, f"f{name}p st(1), st"),
            form("swapped", swapped, f"f{name} st, st(1)"),
        ], ALL_MODES)
    for name, kind in (("sub", "sum"), ("div", "quotient")):
        add(f"f{name}", sets.pairs(kind, 500), 10, [
            form("st0_st1", both, f"f{name} st, st(1)"),
            form("reversed_st1_st0", both, f"f{name}r st(1), st", second),
            form("reversed_pop", both, f"f{name}rp st(1), st"),
            form("reversed_st0_st1", swapped, f"f{name}r st, st(1)"),
            form("st1_st0", swapped, f"f{name} st(1), st", second),
            form("pop", swapped, f"f{name}p st(1), st"),
        ], ALL_MODES)
    for size, integer, keyword in ((4, 0, "dword"), (8, 0, "qword"), (2, 1, "word"), (4, 1, "dword")):
        operands = sets.with_memory(size, integer)
        for name in ("add", "mul", "sub", "subr", "div", "divr"):
            mnemonic = f"fi{name}" if integer else f"f{name}"
            add(f"{mnemonic}_m{8 * size}", operands, 10,
                [form("memory", A, f"{mnemonic} {keyword} ptr [rdx]")], SOME_MODES)
        for name in ("com", "comp"):
            mnemonic = f"fi{name}" if integer else f"f{name}"
            add(f"{mnemonic}_m{8 * size}", operands, 0,
                [form("memory", A, f"{mnemonic} {keyword} ptr [rdx]", "")], FLAT_MODES[:1], ALL)
    ordered = sets.pairs("any", 0)
    for name in ("com", "ucom"):
        add(f"f{name}", ordered, 0, [form("st1", both, f"f{name} st(1)", ""),
                                     form("pop", both, f"f{name}p st(1)", ""),
                                     form("pop_two", both, f"f{name}pp", "")], FLAT_MODES[:1], ALL)
        add(f"f{name}i", ordered, 2,
            [form("st1", both, f"f{name}i st, st(1)", "lahf\nseto al\nmov [rdi], ax"),
             form("pop", both, f"f{name}ip st, st(1)", "lahf\nseto al\nmov [rdi], ax")],
            FLAT_MODES[:1])
    remainders = sets.pairs("remainder", 1200)
    for name in ("fprem", "fprem1"):
        add(name, remainders, 10, [form("st0", both, name)], FLAT_MODES, ALL)
    add("fscale", counts(sets), 10, [form("st0", both, "fscale")], ALL_MODES)

    ext = sets.extended()
    for name, modes, compared in (("fsqrt", ALL_MODES, ARITHMETIC), ("frndint", ROUNDED_MODES, ARITHMETIC),
                                  ("fabs", FLAT_MODES, ARITHMETIC), ("fchs", FLAT_MODES, ARITHMETIC)):
        add(name, ext, 10, [form("st0", A, name)], modes, compared)
    add("fxtract_significand", ext, 10, [form("st0", A, "fxtract")], FLAT_MODES)
    add("fxtract_exponent", ext, 10, [form("st1", A, "fxtract", second)], FLAT_MODES)
    for name in ("ftst", "fxam"):
        add(name, ext, 0, [form("st0", A, name, "")], FLAT_MODES[:1], ALL)
    add("fstp_m80", ext, 10, [form("memory", A, STORE, "")], FLAT_MODES)
    for size, keyword in ((4, "dword"), (8, "qword")):
        add(f"fst_m{8 * size}", ext, size,
            [form("memory", A, f"fst {keyword} ptr [rdi]", ""), form("pop", A, f"fstp {keyword} ptr [rdi]", "")],
            ROUNDED_MODES)
        add(f"fld_m{8 * size}", sets.one_or_all(size), 10,
            [form("memory", "", f"fld {keyword} ptr [rsi]")], FLAT_MODES)
    for size, keyword in ((2, "word"), (4, "dword"), (8, "qword")):
        forms = [form("pop", A, f"fistp {keyword} ptr [rdi]", "")]
        if size < 8:
            forms.append(form("memory", A, f"fist {keyword} ptr [rdi]", ""))
        add(f"fist_m{8 * size}", ext, size, forms, ROUNDED_MODES)
        add(f"fisttp_m{8 * size}", ext, size, [form("pop", A, f"fisttp {keyword} ptr [rdi]", "")], FLAT_MODES)
        add(f"fild_m{8 * size}", sets.whole(size), 10, [form("memory", "", f"fild {keyword} ptr [rsi]")], FLAT_MODES)
    add("fbstp", decimal_sources(sets), 10, [form("memory", A, "fbstp tbyte ptr [rdi]", "")], ROUNDED_MODES)
    add("fbld", decimals(sets), 10, [form("memory", "", "fbld tbyte ptr [rsi]")], FLAT_MODES)
    one = Operands((1,), [[0]])
    for name in ("fld1", "fldz", "fldpi", "fldl2e", "fldl2t", "fldlg2", "fldln2"):
        add(name, one, 10, [form("st0", "", name)], ALL_MODES)
    return out


def counts(sets):
    def make():
        f = FORMATS[10]
        chooser = sets.chooser(1031)
        limits = [f.bias - 1, f.bias, 2 * f.bias, 2 * f.bias + 60, 32768, 65536, 1 << 20]
        chosen = [f.number(sign * (n + part)) for sign in (1, -1) for part in (0, 0.5) for n in (0, 1, 5, 63, *limits)]
        chosen += [f.make(s, f.bias + e, 5) for s in (0, 1) for e in (30, 62, 63, 64, 5000)]
        if sets.hunting:
            return Operands((10, 10), explicit=[
                (chooser.any(10), chooser.rng.choice(chosen) if n % 3 else chooser.any(10))
                for n in range(6000 * sets.scale)])
        values = points(10) + unsupported()
        return Operands((10, 10), [values, list(dict.fromkeys(chosen)) + special(10) + unsupported() + [1]],
                        [(chooser.normal(f, chooser.target(f)), chooser.rng.choice(chosen)) for _ in range(300)])
    return sets.get("counts", make)


def decimal_sources(sets):
    """Around the largest number 18 digits hold, and halves."""
    def make():
        f = FORMATS[10]
        chooser = sets.chooser(1041)
        values = list(sets.extended().rows()) if not sets.hunting else []
        for _ in range(3000 * sets.scale if sets.hunting else 150):
            digits = chooser.rng.below(20)
            number = f.number(chooser.rng.below(10 ** digits) + chooser.rng.choice([0, 0.5, 0.25]))
            values.append((number | chooser.rng.below(2) << 79,))
        limit = f.number(10 ** 18 - 1)
        values += [(v,) for near in range(-8, 24) for v in (limit + near, negate(10, limit + near))]
        return Operands((10,), explicit=list(dict.fromkeys(values)))
    return sets.get("decimal sources", make)


def decimals(sets):
    """Packed decimals, some with digits above nine: the manuals say nothing of those, so they are
    left out."""
    def make():
        chooser = sets.chooser(1051)
        values = [0, 0x80 << 72, 1, int("9" * 18, 16), 0x80 << 72 | int("9" * 18, 16), 0x7F << 72 | 5]
        for _ in range(3000 * sets.scale if sets.hunting else 150):
            text = str(chooser.rng.below(10 ** (1 + chooser.rng.below(18))))
            values.append(int(text, 16) | chooser.rng.below(256) << 72)
        return Operands((10,), explicit=[(v,) for v in dict.fromkeys(values)])
    return sets.get("decimals", make)


FILES = {"float_x87": (tables, 0)}
