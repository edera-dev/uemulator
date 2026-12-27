"""The SSE, AVX and AVX-512 floating-point operations float_tables.py records, with the forms of
each. Operand 0 of a table is the first source, 1 the second, 2 the third (the addend of a fused
operation), whatever register each one is in."""

from float_tables import (ALL_MODES, FLAT_MODES, NO_ROUNDING, SINK_FLAGS, SINK_INTEGER, SINK_MASK,
                          STATUS_NONE, Form, Operands, Table)
from float_values import (Chooser, FORMATS, few_points, integers, negate, points, special, unary)

SUFFIX = {4: "s", 8: "d"}
REGISTER = {16: "xmm", 32: "ymm", 64: "zmm"}
POINTERS = ("rsi", "rdx", "rcx")
ROUNDINGS = ("rn", "rd", "ru", "rz")
INTEGER_REGISTER = {4: "eax", 8: "rax"}


def load(register, operand, size):
    """`register` is a number; what is above the bytes loaded becomes zero."""
    at = f"[{POINTERS[operand]}]"
    if size in (4, 8):
        return f"vmov{'d' if size == 4 else 'q'} xmm{register}, {at}"
    return f"vmovdqu{'64' if register > 15 or size == 64 else ''} {REGISTER[size]}{register}, {at}"


def store(register, size):
    if size == 2:
        return f"vpextrw word ptr [rdi], xmm{register}, 0"
    if size in (4, 8):
        return f"vmov{'d' if size == 4 else 'q'} [rdi], xmm{register}"
    return f"vmovdqu{'64' if size == 64 else ''} [rdi], {REGISTER[size]}{register}"


def named(size, register):
    return f"{REGISTER[max(size, 16)]}{register}"


class Shape:
    """The sizes of one operation: bytes of each source element and of a result element."""

    def __init__(self, sources, result):
        self.sources, self.result = sources, result


def operation(mnemonic, sources, result, legacy=True, vex=True, evex=True, scalar=None,
              rounding=None, immediate=None, legacy_name=None, vex_name=None, mask=False,
              scalar_first=True, widths=(16, 32, 64), faults=True):
    """Forms of an operation on one, two or three sources. `scalar` is the suffix pair (packed,
    scalar) to replace, `rounding` "er" or "sae" for the embedded forms. `mask`: EVEX compares
    into k1."""
    forms = []
    count = len(sources)
    imm = "" if immediate is None else f", {immediate}"
    vex_mnemonic = vex_name or "v" + mnemonic
    legacy_mnemonic = legacy_name or mnemonic
    widest = max(*sources, result)

    def lanes_of(width):
        return width // widest

    def add(name, registers, line, lanes, preloaded=None, sink=0, store_text=None, **options):
        loads = "\n".join(load(register, operand, max(sources[operand] * lanes, 4))
                          for operand, register in registers)
        text = store_text or store(0, result * lanes)
        forms.append(Form(name, loads, line, text, lanes, sink, preloaded, **options))

    def evex_store(lanes):
        element = {4: "d", 8: "q"}[result]
        width = max(result * lanes, 16)
        return f"vpmovm2{element} {REGISTER[width]}0, k1\n" + store(0, result * lanes)

    def scalar_name(name):
        packed, single = scalar
        head, _, tail = name.rpartition(packed)
        return head + single + tail

    if legacy:
        lanes = lanes_of(16)
        if count == 1:
            add("sse", [(0, 1)], f"{legacy_mnemonic} xmm0, xmm1{imm}", lanes, faults=faults)
        elif count == 2:
            add("sse", [(0, 0), (1, 1)], f"{legacy_mnemonic} xmm0, xmm1{imm}", lanes, 0, faults=faults)
            if sources[1] * lanes == 16:
                add("sse_memory", [(0, 0)], f"{legacy_mnemonic} xmm0, xmmword ptr [rdx]{imm}", lanes, 0)
        if scalar:
            size = "dword" if sources[-1] == 4 else "qword"
            name = scalar_name(legacy_mnemonic)
            if count == 1:
                add("sse_scalar", [(0, 1)], f"{name} xmm0, xmm1{imm}", 1)
                add("sse_scalar_memory", [], f"{name} xmm0, {size} ptr [rsi]{imm}", 1)
            else:
                add("sse_scalar", [(0, 0), (1, 1)], f"{name} xmm0, xmm1{imm}", 1, 0, faults=faults)
                add("sse_scalar_memory", [(0, 0)], f"{name} xmm0, {size} ptr [rdx]{imm}", 1, 0)

    def three(prefix, width_list, base, extra="", suffix="", **options):
        for width in width_list:
            lanes = lanes_of(width)
            registers = [(k, base + 1 + k) for k in range(count)]
            operands = [named(sources[k] * lanes, base + 1 + k) for k in range(count)]
            to_mask = mask and base
            destination = "k1" if to_mask else named(result * lanes, 0)
            line = f"{vex_mnemonic} {destination}, {', '.join(operands)}{extra}{imm}"
            add(f"{prefix}{width * 8}{suffix}", registers, line, lanes,
                sink=SINK_MASK if to_mask else 0,
                store_text=evex_store(lanes) if to_mask else None,
                faults=faults and (width != 16 or not legacy), **options)

    if vex:
        three("vex", [w for w in widths if w < 64], 0)
    if evex:
        three("evex", widths, 16)
        if rounding == "er":
            for code, name in enumerate(ROUNDINGS):
                three("evex", widths[-1:], 16, f", {{{name}-sae}}", f"_{name}", rounding=code, quiet=True)
        elif rounding == "sae":
            three("evex", widths[-1:], 16, ", {sae}", "_sae", quiet=True)
    if scalar and (vex or evex):
        def one(prefix, base, extra="", **options):
            registers = [(k, base + 1 + k) for k in range(count)]
            operands = [f"xmm{base + 1 + k}" for k in range(count)]
            if count == 1:
                operands.insert(0, "xmm5")
            to_mask = mask and base
            line = (f"{scalar_name(vex_mnemonic)} {'k1' if to_mask else 'xmm0'}, "
                    f"{', '.join(operands)}{extra}{imm}")
            add(prefix, registers, line, 1, sink=SINK_MASK if to_mask else 0,
                store_text=evex_store(1) if to_mask else None, **options)
        if vex:
            one("vex_scalar", 0)
        if evex:
            one("evex_scalar", 16, faults=faults and not legacy)
            if rounding == "er":
                for code, name in enumerate(ROUNDINGS):
                    one(f"evex_scalar_{name}", 16, f", {{{name}-sae}}", rounding=code, quiet=True)
            elif rounding == "sae":
                one("evex_scalar_sae", 16, ", {sae}", quiet=True)
    if not any(form.lanes == 1 for form in forms):
        # The flags of each case: the 128-bit form on its value in every lane.
        forms.append(repeated(forms, sources, result, count, vex_mnemonic, imm, mask, evex and not vex))
    return forms


def repeated(forms, sources, result, count, mnemonic, imm, mask, evex):
    """A one-lane form of an instruction that has no scalar one: the value in all lanes."""
    base = 16 if evex else 0
    widest = max(*sources, result)
    lines = []
    lanes = 16 // widest
    for k in range(count):
        size = sources[k]
        register = base + 1 + k
        if size * lanes == 16 and size == 16:
            lines.append(load(register, k, 16))
            continue
        lines.append(f"vpbroadcast{ {2: 'w', 4: 'd', 8: 'q'}[size]} xmm{register}, "
                     f"{ {2: 'word', 4: 'dword', 8: 'qword'}[size]} ptr [{POINTERS[k]}]")
    destination = "k1" if mask and evex else "xmm0"
    operands = ", ".join(f"xmm{base + 1 + k}" for k in range(count))
    body = f"{mnemonic} {destination}, {operands}{imm}"
    text = store(0, result)
    if mask and evex:
        text = f"vpmovm2{'d' if result == 4 else 'q'} xmm0, k1\n" + text
    return Form("repeated", "\n".join(lines), body, text, 1)


def fused(name, size):
    """132, 213 and 231 forms of a*b + c: which operand is in the destination differs."""
    forms = []
    # The operand in the destination, the second and the third register.
    roles = {"132": (0, 2, 1), "213": (1, 0, 2), "231": (2, 0, 1)}
    s = SUFFIX[size]
    for order, (destination, second, third) in roles.items():
        def add(prefix, width, base, extra="", scalar=False, memory=False, **options):
            lanes = 1 if scalar else width // size
            source = f"[{POINTERS[third]}]" if memory else named(size * lanes, base + 3)
            if memory:
                source = f"{ {4: 'dword', 8: 'qword', 32: 'ymmword'}[size * lanes]} ptr {source}"
            loads = [load(0, destination, size * lanes), load(base + 2, second, size * lanes)]
            if not memory:
                loads.append(load(base + 3, third, size * lanes))
            text = (f"v{name}{order}{'s' if scalar else 'p'}{s} {named(size * lanes, 0)}, "
                    f"{named(size * lanes, base + 2)}, {source}{extra}")
            forms.append(Form(f"{prefix}_{order}", "\n".join(loads), text, store(0, size * lanes),
                              lanes, preloaded=destination, **options))
        add("vex_scalar", 16, 0, scalar=True, faults=order == "213")
        add("vex_scalar_memory", 16, 0, scalar=True, memory=True)
        add("vex256", 32, 0, faults=order == "231")
        add("vex256_memory", 32, 0, memory=True)
        add("evex512", 64, 16, faults=order == "132")
        for code, rounding in enumerate(ROUNDINGS):
            if code == {"132": 1, "213": 2, "231": 3}[order] or code == 0:
                add(f"evex512_{rounding}", 64, 16, f", {{{rounding}-sae}}", rounding=code, quiet=True)
                add(f"evex_scalar_{rounding}", 16, 16, f", {{{rounding}-sae}}", scalar=True,
                    rounding=code, quiet=True)
    return forms


def integer_result(mnemonic, size, width, legacy, rounding):
    """A scalar conversion to a general register."""
    register = INTEGER_REGISTER[width]
    text = f"mov [rdi], {register}"
    forms = []
    if legacy:
        forms += [Form("sse", load(1, 0, size), f"{mnemonic} {register}, xmm1", text, 1, SINK_INTEGER,
                       faults=True),
                  Form("vex", load(1, 0, size), f"v{mnemonic} {register}, xmm1", text, 1, SINK_INTEGER)]
    forms.append(Form("evex", load(17, 0, size), f"v{mnemonic} {register}, xmm17", text, 1,
                      SINK_INTEGER, faults=not legacy))
    if rounding == "er":
        for code, name in enumerate(ROUNDINGS):
            forms.append(Form(f"evex_{name}", load(17, 0, size),
                              f"v{mnemonic} {register}, xmm17, {{{name}-sae}}", text, 1, SINK_INTEGER,
                              rounding=code, quiet=True))
    else:
        forms.append(Form("evex_sae", load(17, 0, size), f"v{mnemonic} {register}, xmm17, {{sae}}",
                          text, 1, SINK_INTEGER, quiet=True))
    return forms


def integer_source(mnemonic, width, size, legacy, rounded):
    """A scalar conversion from a general register."""
    register = INTEGER_REGISTER[width]
    pointer = "dword" if width == 4 else "qword"
    loads = f"mov {register}, [rsi]"
    text = store(0, size)
    forms = []
    if legacy:
        forms += [Form("sse", loads, f"{mnemonic} xmm0, {register}", text, 1, faults=rounded),
                  Form("sse_memory", "", f"{mnemonic} xmm0, {pointer} ptr [rsi]", text, 1),
                  Form("vex", loads, f"v{mnemonic} xmm0, xmm5, {register}", text, 1)]
    forms.append(Form("evex", loads, f"v{mnemonic} xmm0, xmm17, {register}", text, 1,
                      faults=rounded and not legacy))
    if rounded:
        for code, name in enumerate(ROUNDINGS):
            forms.append(Form(f"evex_{name}", loads,
                              f"v{mnemonic} xmm0, xmm17, {{{name}-sae}}, {register}", text, 1,
                              rounding=code, quiet=True))
    return forms


class Sets:
    """Operand sets: the committed ones, or random ones for a hunt."""

    def __init__(self, seed=None, scale=1):
        self.hunting = seed is not None
        self.seed = seed if self.hunting else 0
        self.scale = scale
        self.cache = {}

    def chooser(self, salt):
        return Chooser(self.seed * 1000003 + salt)

    def get(self, key, make):
        if key not in self.cache:
            self.cache[key] = make()
        return self.cache[key]

    def binary(self, kind, size, explicit):
        def make():
            chooser = self.chooser(size * 16 + len(kind))
            choose = {"sum": chooser.sum, "product": chooser.product, "quotient": chooser.quotient,
                      "any": lambda size: (chooser.any(size), chooser.any(size))}
            if self.hunting:
                pairs = [choose[kind](size) if n % 3 else choose["any"](size)
                         for n in range(6000 * self.scale)]
                return Operands((size, size), explicit=pairs)
            return Operands((size, size), [points(size)] * 2,
                            [choose[kind](size) for _ in range(explicit)])
        return self.get((kind, size, explicit), make)

    def few_pairs(self, size):
        """For what comes in many variants: compares and the immediates of vrange."""
        if self.hunting:
            return self.binary("any", size, 0)

        def make():
            chooser = self.chooser(size + 5)
            values = few_points(size) + [special(size)[5], negate(size, FORMATS[size].number(1)),
                                         FORMATS[size].number(1.5)]
            near = [(a, a ^ 1) for a in (chooser.normal(FORMATS[size], 40) for _ in range(12))]
            return Operands((size, size), [values] * 2, near)
        return self.get(("few", size), make)

    def triple(self, size):
        def make():
            chooser = self.chooser(size + 9)
            if self.hunting:
                rows = [chooser.fused(size) if n % 3 else tuple(chooser.any(size) for _ in range(3))
                        for n in range(6000 * self.scale)]
                return Operands((size,) * 3, explicit=rows)
            return Operands((size,) * 3, [few_points(size)] * 3,
                            [chooser.fused(size) for _ in range(1000)])
        return self.get(("fused", size), make)

    def one(self, size, count=250, all_points=True):
        def make():
            chooser = self.chooser(size + 77)
            if self.hunting:
                return Operands((size,), explicit=[(chooser.any(size),) for _ in range(6000 * self.scale)])
            values = unary(size, 1234 + size, count) if all_points else \
                points(size) + [FORMATS[size].number(sign * (n + 0.5)) for n in range(5)
                                for sign in (1, -1)] + [chooser.any(size) for _ in range(count)]
            return Operands((size,), [values])
        return self.get(("one", size, count, all_points), make)

    def whole(self, size):
        """Integers."""
        def make():
            chooser = self.chooser(size + 99)
            values = [] if self.hunting else integers(size)
            for _ in range(6000 * self.scale if self.hunting else 200):
                value = chooser.rng.next() & (1 << 8 * size) - 1
                values.append(value >> chooser.rng.below(8 * size))
            return Operands((size,), [values]) if not self.hunting else \
                Operands((size,), explicit=[(v,) for v in values])
        return self.get(("whole", size), make)

    def vectors(self, size, arity, count):
        """128-bit vectors of floats."""
        def make():
            chooser = self.chooser(size * 3 + arity)
            rows = []
            for _ in range(4000 * self.scale if self.hunting else count):
                row = []
                exponent = chooser.exponent_for(FORMATS[size]) // 2 + FORMATS[size].top // 4
                for _ in range(arity):
                    lanes = []
                    for _ in range(16 // size):
                        pick = chooser.rng.below(3)
                        lanes.append(chooser.rng.choice(points(size)) if pick == 0 else
                                     chooser.normal(FORMATS[size], exponent + chooser.rng.below(6)))
                    if chooser.rng.chance(1, 8):
                        lanes[chooser.rng.below(len(lanes))] = chooser.rng.choice(special(size))
                    row.append(sum(lane << 8 * size * n for n, lane in enumerate(lanes)))
                rows.append(tuple(row))
            return Operands((16,) * arity, explicit=rows)
        return self.get(("vectors", size, arity, count), make)


def arithmetic(sets):
    tables = []
    for size in (4, 8):
        s = SUFFIX[size]
        pair = ("p" + s, "s" + s)
        for name, kind, explicit in (("add", "sum", 900), ("sub", "sum", 900),
                                     ("mul", "product", 900), ("div", "quotient", 900)):
            tables.append(Table(f"{name}_p{s}", sets.binary(kind, size, explicit), size,
                                operation(f"{name}p{s}", (size, size), size, scalar=pair, rounding="er"),
                                ALL_MODES))
        for name in ("min", "max"):
            tables.append(Table(f"{name}_p{s}", sets.binary("any", size, 100), size,
                                operation(f"{name}p{s}", (size, size), size, scalar=pair, rounding="sae"),
                                FLAT_MODES))
        tables.append(Table(f"sqrt_p{s}", sets.one(size), size,
                            operation(f"sqrtp{s}", (size,), size, scalar=pair, rounding="er"), ALL_MODES))
        for name in ("fmadd", "fmsub", "fnmadd", "fnmsub"):
            tables.append(Table(f"{name}_p{s}", sets.triple(size), size, fused(name, size), ALL_MODES))
    return tables


# Legacy and VEX names of the first eight predicates; every one can also be given as a number.
def compares(sets):
    tables = []
    for size in (4, 8):
        s = SUFFIX[size]
        pair = ("p" + s, "s" + s)
        for predicate in range(32):
            tables.append(Table(
                f"cmp{predicate}_p{s}", sets.few_pairs(size), size,
                operation(f"cmpp{s}", (size, size), size, legacy=predicate < 8, scalar=pair,
                          rounding="sae", immediate=predicate, mask=True), FLAT_MODES[:5]))
        for name in ("comis", "ucomis"):
            text = "lahf\nseto al\nmov [rdi], ax"
            loads = load(1, 0, size) + "\n" + load(2, 1, size)
            high = load(17, 0, size) + "\n" + load(18, 1, size)
            forms = [
                Form("sse", loads, f"{name}{s} xmm1, xmm2", text, 1, SINK_FLAGS, faults=True),
                Form("vex", loads, f"v{name}{s} xmm1, xmm2", text, 1, SINK_FLAGS),
                Form("evex", high, f"v{name}{s} xmm17, xmm18", text, 1, SINK_FLAGS),
                Form("evex_sae", high, f"v{name}{s} xmm17, xmm18, {{sae}}", text, 1, SINK_FLAGS, quiet=True),
            ]
            tables.append(Table(f"{name}{s}", sets.few_pairs(size), 2, forms, FLAT_MODES))
    return tables


def conversions(sets):
    tables = []

    def packed(mnemonic, source, result, operands, modes, **options):
        tables.append(Table(mnemonic, operands, result,
                            operation(mnemonic, (source,), result, **options), modes))

    ps, pd = sets.one(4), sets.one(8)
    packed("cvtps2pd", 4, 8, ps, FLAT_MODES, scalar=("ps2pd", "ss2sd"), rounding="sae")
    packed("cvtpd2ps", 8, 4, pd, ALL_MODES, scalar=("pd2ps", "sd2ss"), rounding="er")
    for name, source, operands in (("cvtps2dq", 4, ps), ("cvtpd2dq", 8, pd)):
        packed(name, source, 4, operands, ALL_MODES, rounding="er")
        packed(name.replace("cvt", "cvtt"), source, 4, operands, FLAT_MODES, rounding="sae")
    new = {"legacy": False, "vex": False}
    for source, letter, operands in ((4, "s", ps), (8, "d", pd)):
        for target, result in (("udq", 4), ("qq", 8), ("uqq", 8)):
            packed(f"cvtp{letter}2{target}", source, result, operands, ALL_MODES, rounding="er", **new)
            packed(f"cvttp{letter}2{target}", source, result, operands, FLAT_MODES, rounding="sae", **new)
        for width in (4, 8):
            for unsigned in ("", "u"):
                name = f"s{letter}2{unsigned}si"
                tables.append(Table(f"cvt{name}{8 * width}", operands, width,
                                    integer_result("cvt" + name, source, width, not unsigned, "er"),
                                    ALL_MODES))
                tables.append(Table(f"cvtt{name}{8 * width}", operands, width,
                                    integer_result("cvtt" + name, source, width, not unsigned, "sae"),
                                    FLAT_MODES))
    int32, int64 = sets.whole(4), sets.whole(8)
    packed("cvtdq2ps", 4, 4, int32, ALL_MODES, rounding="er")
    packed("cvtdq2pd", 4, 8, int32, FLAT_MODES, faults=False)
    packed("cvtudq2ps", 4, 4, int32, ALL_MODES, rounding="er", **new)
    packed("cvtudq2pd", 4, 8, int32, FLAT_MODES, faults=False, **new)
    for source in ("qq", "uqq"):
        for result, letter in ((4, "s"), (8, "d")):
            packed(f"cvt{source}2p{letter}", 8, result, int64, ALL_MODES, rounding="er", **new)
    for width, operands in ((4, int32), (8, int64)):
        for unsigned in ("", "u"):
            for size, letter in ((4, "s"), (8, "d")):
                rounded = width == 8 or size == 4
                tables.append(Table(f"cvt{unsigned}si2s{letter}{8 * width}", operands, size,
                                    integer_source(f"cvt{unsigned}si2s{letter}", width, size,
                                                   not unsigned, rounded),
                                    ALL_MODES if rounded else FLAT_MODES))
    packed("cvtph2ps", 2, 4, sets.one(2, 400), FLAT_MODES, legacy=False, rounding="sae")
    for immediate in (0, 1, 2, 3, 4):
        # vcvtps2ph takes its destination first, and its result is half as wide.
        forms = half_forms(immediate)
        tables.append(Table(f"cvtps2ph_{immediate}", ps, 2, forms, ALL_MODES))
    return tables


def half_forms(immediate):
    forms = []
    for name, base, width in (("vex128", 0, 16), ("vex256", 0, 32), ("evex512", 16, 64)):
        lanes = width // 4
        forms.append(Form(name, load(base + 1, 0, width),
                          f"vcvtps2ph {named(2 * lanes, 0)}, {named(width, base + 1)}, {immediate}",
                          store(0, 2 * lanes), lanes, faults=name != "vex128"))
    forms.append(Form("evex512_sae", load(17, 0, 64), f"vcvtps2ph ymm0, zmm17, {{sae}}, {immediate}",
                      store(0, 32), 16, quiet=True))
    forms.append(Form("repeated", "vpbroadcastd xmm1, dword ptr [rsi]",
                      f"vcvtps2ph xmm0, xmm1, {immediate}", store(0, 2), 1))
    return forms


def rounding_functions(sets):
    tables = []
    for size in (4, 8):
        s = SUFFIX[size]
        pair = ("p" + s, "s" + s)
        values = sets.one(size, 60, all_points=False)
        for immediate in (0, 1, 2, 3, 4, 8, 9, 10, 11, 12):
            forms = operation(f"roundp{s}", (size,), size, evex=False, scalar=pair, immediate=immediate)
            forms += [form for form in operation(f"rndscalep{s}", (size,), size, legacy=False, vex=False,
                                                 scalar=pair, rounding="sae", immediate=immediate)]
            tables.append(Table(f"round{immediate}_p{s}", values, size, forms, ALL_MODES))
        new = {"legacy": False, "vex": False, "scalar": pair, "rounding": "sae"}
        for name in ("rndscale", "reduce"):
            immediates = [0x10, 0x14, 0x51, 0x5A, 0xF3, 0xF4, 0xFB, 0xFC]
            if name == "reduce":
                immediates += [0, 1, 2, 3, 4, 8, 12]
            for immediate in immediates:
                tables.append(Table(f"{name}{immediate}_p{s}", values, size,
                                    operation(f"{name}p{s}", (size,), size, immediate=immediate, **new),
                                    ALL_MODES))
        tables.append(Table(f"getexp_p{s}", sets.one(size), size,
                            operation(f"getexpp{s}", (size,), size, **new), FLAT_MODES))
        for immediate in range(16):
            tables.append(Table(f"getmant{immediate}_p{s}", values, size,
                                operation(f"getmantp{s}", (size,), size, immediate=immediate, **new),
                                FLAT_MODES))
        for immediate in range(16):
            tables.append(Table(f"range{immediate}_p{s}", sets.few_pairs(size), size,
                                operation(f"rangep{s}", (size, size), size, immediate=immediate, **new),
                                FLAT_MODES))
        tables.append(Table(f"scalef_p{s}", scale_pairs(sets, size), size,
                            operation(f"scalefp{s}", (size, size), size, legacy=False, vex=False,
                                      scalar=pair, rounding="er"), ALL_MODES))
        for immediate in (1, 2, 4, 8, 16, 32, 64, 128, 0, 255):
            tables.append(Table(f"fpclass{immediate}_p{s}", values, size,
                                class_forms(size, immediate), FLAT_MODES[:4], STATUS_NONE))
        for immediate in (0, 0xFF):
            tables.append(Table(f"fixupimm{immediate}_p{s}", fixups(sets, size), size,
                                fixup_forms(size, immediate), FLAT_MODES[:5]))
    return tables


def scale_pairs(sets, size):
    """Counts that matter: small ones, their fractions, and the ones that just reach the limits."""
    if sets.hunting:
        return sets.binary("any", size, 0)

    def make():
        f = FORMATS[size]
        chooser = sets.chooser(size + 31)
        limits = [f.bias, f.bias + f.fraction_bits, 2 * f.bias, 2 * f.bias + f.fraction_bits + 1]
        counts = [f.number(sign * (n + part)) for sign in (1, -1) for part in (0, 0.5)
                  for n in (1, 3, *limits)]
        pairs = [(chooser.normal(f, chooser.target(f)), chooser.rng.choice(counts)) for _ in range(500)]
        return Operands((size, size), [points(size), points(size)], pairs)
    return sets.get(("scale", size), make)


def class_forms(size, immediate):
    s = SUFFIX[size]
    element = {4: "d", 8: "q"}[size]
    forms = [Form("evex_scalar", load(17, 0, size), f"vfpclasss{s} k1, xmm17, {immediate}",
                  f"vpmovm2{element} xmm0, k1\n" + store(0, size), 1)]
    for width in (16, 32, 64):
        lanes = width // size
        forms.append(Form(f"evex{8 * width}", load(17, 0, width),
                          f"vfpclassp{s} k1, {named(width, 17)}, {immediate}",
                          f"vpmovm2{element} {named(width, 0)}, k1\n" + store(0, width), lanes))
    return forms


def fixups(sets, size):
    """The destination, the source and the table: every response for every class of source."""
    def make():
        f = FORMATS[size]
        chooser = sets.chooser(size + 63)
        s = special(size)
        width = 8 * size
        responses = [response * 0x11111111 for response in range(16)] + [0x76543210, 0xFEDCBA98]
        sources = [f.make(0, 0, 0), f.make(1, 0, 0), f.make(0, 0, 1), f.make(1, 0, 5), f.number(1),
                   f.number(-1), f.number(2), f.make(0, f.top - 1, 3), *s]
        if sets.hunting:
            rows = [(chooser.any(size), chooser.any(size), chooser.rng.next() & (1 << width) - 1)
                    for _ in range(6000 * sets.scale)]
            return Operands((size,) * 3, explicit=rows)
        rows = [(chooser.any(size), chooser.any(size), chooser.rng.next() & (1 << width) - 1)
                for _ in range(100)]
        return Operands((size,) * 3, [[f.number(3), s[4]], sources, responses], rows)
    return sets.get(("fixup", size), make)


def fixup_forms(size, immediate):
    s = SUFFIX[size]
    forms = []
    for name, width, scalar, extra in (("evex_scalar", 16, True, ""), ("evex_scalar_sae", 16, True, ", {sae}"),
                                       ("evex128", 16, False, ""), ("evex256", 32, False, ""),
                                       ("evex512", 64, False, ""), ("evex512_sae", 64, False, ", {sae}")):
        lanes = 1 if scalar else width // size
        loads = "\n".join([load(0, 0, size * lanes), load(17, 1, size * lanes), load(18, 2, size * lanes)])
        body = (f"vfixupimm{'s' if scalar else 'p'}{s} {named(width, 0)}, {named(width, 17)}, "
                f"{named(width, 18)}{extra}, {immediate}")
        forms.append(Form(name, loads, body, store(0, size * lanes), lanes, preloaded=0,
                          quiet=bool(extra), faults=name in ("evex_scalar", "evex512")))
    return forms


def horizontal(sets):
    """What works on several elements of a 128-bit lane; the lane is the case."""
    tables = []
    for size in (4, 8):
        s = SUFFIX[size]
        pairs, triples = sets.vectors(size, 2, 500), sets.vectors(size, 3, 400)
        for name in ("addsub", "hadd", "hsub"):
            tables.append(Table(f"{name}_p{s}", pairs, 16,
                                operation(f"{name}p{s}", (16, 16), 16, evex=False, widths=(16, 32)),
                                ALL_MODES))
        immediates = (0xFF, 0x71, 0xBD, 0x5A, 0xE2, 0x0F, 0xF0) if size == 4 else (0x33, 0x31, 0x12, 0x23, 0x30)
        for immediate in immediates:
            tables.append(Table(f"dp{immediate}_p{s}", pairs, 16,
                                operation(f"dpp{s}", (16, 16), 16, evex=False, immediate=immediate,
                                          widths=(16, 32) if size == 4 else (16,)), ALL_MODES))
        for name in ("fmaddsub", "fmsubadd"):
            tables.append(Table(f"{name}_p{s}", triples, 16, alternating(name, s), ALL_MODES))
    return tables


def alternating(name, s):
    forms = []
    for order, (destination, second, third) in {"132": (0, 2, 1), "213": (1, 0, 2), "231": (2, 0, 1)}.items():
        for prefix, base, width in (("vex128", 0, 16), ("vex256", 0, 32), ("evex512", 16, 64)):
            loads = [load(0, destination, width), load(base + 2, second, width), load(base + 3, third, width)]
            forms.append(Form(f"{prefix}_{order}", "\n".join(loads),
                              f"v{name}{order}p{s} {named(width, 0)}, {named(width, base + 2)}, "
                              f"{named(width, base + 3)}", store(0, width), width // 16,
                              preloaded=destination, faults=order == "213"))
    return forms


def sse(seed=None, scale=1):
    sets = Sets(seed, scale)
    return arithmetic(sets) + horizontal(sets)


def conversion(seed=None, scale=1):
    sets = Sets(seed, scale)
    return conversions(sets) + compares(sets)


def functions(seed=None, scale=1):
    return rounding_functions(Sets(seed, scale))


# Name of the data file: what makes its tables, and how many cases with unmasked exceptions a form
# that has them gets.
FILES = {
    "float_arithmetic": (sse, 60),
    "float_conversions": (conversion, 40),
    "float_functions": (functions, 30),
}
