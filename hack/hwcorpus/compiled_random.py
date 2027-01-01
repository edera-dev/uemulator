"""Random C programs without undefined behaviour, for compiled.py, in the manner of Csmith: typed
expressions over locals, arrays, structures, bit-fields and vectors, bounded loops, switches and
calls. The same seed always gives the same program.

What keeps a program defined:
- signed arithmetic is done in an unsigned type at least as wide as int and converted back
  (both compilers define the conversion), shift counts are masked, divisors checked;
- every variable is initialised, array indices are masked to the power-of-two sizes;
- floating point becomes an integer only after a range check, and NaNs, whose sign and payload
  depend on the order of operands, are made canonical before they are stored as bits;
- expressions have no side effects (calls and assignments are statements), so their order of
  evaluation cannot matter;
- structures are written out member by member, never with their padding.
compiled.py checks it: all builds of a program must give one result.
"""

from hwcorpus import Rng

INTEGERS = [("i8", 8, 1), ("u8", 8, 0), ("i16", 16, 1), ("u16", 16, 0), ("i32", 32, 1), ("u32", 32, 0),
            ("i64", 64, 1), ("u64", 64, 0)]
WIDTH = {name: width for name, width, _ in INTEGERS}
SIGNED = {name for name, _, signed in INTEGERS if signed}
FLOATS = ("f32", "f64")
# element type and lanes of each vector type
VECTORS = {"v16u8": ("u8", 16), "v8i16": ("i16", 8), "v4u32": ("u32", 4), "v2u64": ("u64", 2), "v4i32": ("i32", 4),
           "v8u32": ("u32", 8), "v4i64": ("i64", 4), "v16i16": ("i16", 16), "v16u32": ("u32", 16), "v8u64": ("u64", 8)}
CONSTANTS = [0, 1, 2, 3, 5, 7, 8, 10, 15, 16, 31, 32, 63, 64, 100, 127, 128, 255, 256, 1000, 0x7FFF, 0x8000, 0xFFFF,
             0x10000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x100000000, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000,
             0xFFFFFFFFFFFFFFFF, 0x0101010101010101, 0xAAAAAAAAAAAAAAAA, 0xFF00FF00FF00FF]
FLOAT_CONSTANTS = ["0.0", "1.0", "-1.0", "0.5", "2.0", "3.0", "-0.25", "1e10", "1e-10", "255.0", "65536.0", "0.1", "-7.75"]
PRELUDE = """#include "compiled.h"
#define TO_I64(x) ((x) > -9e18 && (x) < 9e18 ? (i64)(x) : 77)
#define TO_I32(x) ((x) > -2e9 && (x) < 2e9 ? (i32)(x) : -5)
#define TO_U64(x) ((x) > 0 && (x) < 18e18 ? (u64)(x) : 9)
#define TO_U32(x) ((x) > 0 && (x) < 4e9 ? (u32)(x) : 3)
"""
MOST_WORK = 3000
FLOATING_ONE_IN = 3


def floating(seed):
    """Whether a program has floating point: x87 builds are not held to those."""
    return Rng(seed * 2 + 1).below(FLOATING_ONE_IN) == 0


def wide(type_):
    """The unsigned type arithmetic of an integer type is done in."""
    return "u64" if WIDTH[type_] == 64 else "u32"


class Function:
    def __init__(self, name, result, parameters, work):
        self.name, self.result, self.parameters, self.work = name, result, parameters, work


class Program:
    def __init__(self, seed):
        self.rng = Rng(seed * 0x9E3779B1 + 7)
        self.name = f"k_random_{'f' if floating(seed) else 'i'}{seed}"
        self.floats = floating(seed)
        # programs differ in what they are made of, not only in the order of it
        self.likes_vectors = self.rng.chance(1, 4)
        self.likes_narrow = self.rng.chance(1, 3)
        self.likes_wide = self.rng.chance(1, 3)
        self.count = 0
        self.functions = []
        self.scopes = []
        self.lines = []
        self.indent = 1
        self.loops = 0
        self.multiplier = 1
        self.work = 0
        self.fields = []
        self.tables = []

    def integer_type(self):
        if self.likes_narrow and self.rng.chance(1, 2):
            return self.rng.choice(["i8", "u8", "i16", "u16"])
        if self.likes_wide and self.rng.chance(1, 2):
            return self.rng.choice(["i64", "u64"])
        return self.rng.choice(INTEGERS)[0]

    def scalar_type(self):
        if self.floats and self.rng.chance(2, 5):
            return self.rng.choice(FLOATS)
        return self.integer_type()

    def fresh(self, prefix):
        self.count += 1
        return f"{prefix}{self.count}"

    def line(self, text):
        self.lines.append("    " * self.indent + text)

    def variables(self, wanted):
        """Names in scope with `wanted(type, kind)`: kind is scalar, constant, array or vector."""
        return [(name, type_, kind, size) for scope in self.scopes for name, type_, kind, size in scope
                if wanted(type_, kind)]

    # Expressions. Each returns text of the asked type and has no side effect.

    def leaf(self, type_):
        rng = self.rng
        choice = rng.below(12)
        if type_ in FLOATS:
            names = self.variables(lambda t, k: t in FLOATS and k in ("scalar", "constant"))
            if names and choice < 7:
                return f"({type_}){rng.choice(names)[0]}"
            arrays = self.variables(lambda t, k: t in FLOATS and k == "array")
            if arrays and choice < 9:
                return f"({type_}){self.element(rng.choice(arrays))}"
            if choice < 10:
                source = self.integer_type()
                return f"({type_}){self.leaf(source)}"
            return f"({type_}){rng.choice(FLOAT_CONSTANTS)}"
        names = self.variables(lambda t, k: t in WIDTH and k in ("scalar", "constant"))
        same = [n for n in names if n[1] == type_]
        if same and choice < 5:
            return rng.choice(same)[0]
        if names and choice < 7:
            return f"({type_}){rng.choice(names)[0]}"
        arrays = self.variables(lambda t, k: t in WIDTH and k == "array")
        if arrays and choice < 9:
            return f"({type_}){self.element(rng.choice(arrays))}"
        if self.fields and choice < 10:
            return f"({type_})s->{rng.choice(self.fields)[0]}"
        value = rng.choice(CONSTANTS) if rng.chance(2, 3) else rng.next() >> rng.below(64)
        return f"({type_}){value & (2**WIDTH[type_] - 1):#x}{'ull' if WIDTH[type_] == 64 else 'u'}"

    def element(self, array):
        name, _type, _kind, size = array
        names = self.variables(lambda t, k: t in WIDTH and k in ("scalar", "constant"))
        if names and self.rng.chance(4, 5):
            # unsigned, for an i64 plus an unsigned constant is a signed sum
            index = f"(u32){self.rng.choice(names)[0]}"
            if self.rng.chance(1, 3):
                index = f"{index} + {self.rng.below(size)}u"
            elif self.rng.chance(1, 5):
                index = f"{index} >> {self.rng.below(5)}"
            return f"{name}[({index}) & {size - 1}]"
        return f"{name}[{self.rng.below(size)}]"

    def condition(self, depth):
        rng = self.rng
        choice = rng.below(8)
        if depth <= 0 or choice < 5:
            type_ = self.scalar_type()
            a = self.expression(type_, depth - 1)
            b = self.expression(type_, 0) if rng.chance(2, 3) else f"({type_}){rng.choice([0, 0, 1, 7, 100])}"
            return f"{a} {rng.choice(['<', '>', '<=', '>=', '==', '!='])} {b}"
        if choice == 5:
            return f"({self.condition(depth - 1)}) && ({self.condition(depth - 1)})"
        if choice == 6:
            return f"({self.condition(depth - 1)}) || ({self.condition(depth - 1)})"
        return f"(({self.expression('u32', depth - 1)}) & {1 << rng.below(32):#x}u) {rng.choice(['==', '!='])} 0"

    def expression(self, type_, depth):
        if depth <= 0 or self.rng.chance(1, 6):
            return self.leaf(type_)
        if type_ in FLOATS:
            return self.float_expression(type_, depth)
        rng = self.rng
        u, bits = wide(type_), WIDTH[type_]
        a = self.expression(type_, depth - 1)
        choice = rng.below(24)
        if choice < 9:
            b = self.expression(type_, depth - 1)
            operator = rng.choice(["+", "-", "*", "&", "|", "^", "+", "-", "^"])
            return f"({type_})(({u}){a} {operator} ({u}){b})"
        if choice < 11:
            count = f"{rng.below(bits)}" if rng.chance(1, 2) else f"(({self.expression('u32', depth - 1)}) & {bits - 1})"
            return f"({type_})(({u}){a} << {count})" if rng.chance(1, 2) else f"({type_})({a} >> {count})"
        if choice == 11:
            unsigned = f"u{bits}"
            count = rng.below(bits - 1) + 1
            return f"({type_})(({unsigned}){a} << {count} | ({unsigned}){a} >> {bits - count})"
        if choice < 14:
            operator = rng.choice(["/", "%"])
            if rng.chance(1, 2):
                return f"({type_})({a} {operator} ({type_}){rng.choice([3, 5, 7, 10, 12, 16, 100, 127])})"
            divisor = self.leaf(type_)
            # neither zero nor minus one
            safe = f"({type_})({divisor} | 2)"
            if type_ in SIGNED:
                safe = f"({type_})({divisor} & {2**(bits - 1) - 1:#x}{'ll' if bits == 64 else ''} | 2)"
            return f"({type_})({a} {operator} {safe})"
        if choice < 17:
            b = self.expression(type_, depth - 1)
            return f"({self.condition(depth - 1)} ? {a} : {b})"
        if choice == 17:
            return rng.choice([f"({type_})-({u}){a}", f"({type_})~{a}", f"({type_})!{a}"])
        if choice == 18:
            other = self.integer_type()
            return f"({type_}){self.expression(other, depth - 1)}"
        if choice == 19:
            return f"({type_})({self.condition(depth - 1)})"
        if choice == 20:
            q = self.expression("u64", depth - 1)
            d = self.expression("u32", depth - 1)
            return rng.choice([f"({type_})__builtin_popcountll({q})", f"({type_})__builtin_popcount({d})",
                               f"({type_})__builtin_clz({d} | 1)", f"({type_})__builtin_ctzll({q} | 1ull << 63)",
                               f"({type_})__builtin_bswap32({d})", f"({type_})__builtin_bswap64({q})",
                               f"({type_})__builtin_parity({d})", f"({type_})__builtin_ffsll((i64){q})",
                               f"({type_})__builtin_clzll({q} | 1)", f"({type_})__builtin_bswap16((u16){d})"])
        if choice == 21:
            # the high half of a product
            x, y = self.leaf("u32"), self.leaf("u32")
            if rng.chance(1, 2):
                return f"({type_})((i64)(i32){x} * (i32){y} >> {rng.choice([32, 16, 35])})"
            return f"({type_})((u64){x} * {y} >> {rng.choice([32, 31, 40])})"
        if choice == 22 and self.floats:
            x = self.expression("f64", depth - 1)
            macro = rng.choice(["TO_I64", "TO_I32", "TO_U64", "TO_U32"])
            return f"({type_}){macro}({x})"
        b = self.leaf(type_)
        return f"({a} {rng.choice(['<', '>'])} {b} ? {a} : {b})"

    def float_expression(self, type_, depth):
        rng = self.rng
        a = self.expression(type_, depth - 1)
        choice = rng.below(16)
        suffix = "f" if type_ == "f32" else ""
        if choice < 9:
            b = self.expression(type_, depth - 1)
            return f"({type_})({a} {rng.choice(['+', '-', '*', '/', '+', '*'])} {b})"
        if choice == 9:
            return f"({type_})__builtin_sqrt{suffix}({a} < 0 ? -{a} : {a})"
        if choice == 10:
            return f"(-{a})"
        if choice == 11:
            return f"__builtin_fabs{suffix}({a})"
        if choice == 12:
            return f"({self.condition(depth - 1)} ? {a} : {self.leaf(type_)})"
        if choice == 13:
            return f"({type_}){self.expression(self.integer_type(), depth - 1)}"
        if choice == 14:
            return f"({type_}){self.expression(rng.choice(FLOATS), depth - 1)}"
        b = self.leaf(type_)
        return f"({a} {rng.choice(['<', '>'])} {b} ? {a} : {b})"

    def vector_expression(self, type_, depth):
        rng = self.rng
        element, lanes = VECTORS[type_]
        names = [n[0] for n in self.variables(lambda t, k: k == "vector" and t == type_)]
        if depth <= 0 or rng.chance(1, 5):
            if names and rng.chance(4, 5):
                return rng.choice(names)
            return "((" + type_ + "){" + ", ".join(self.leaf(element) if i < 4 else str(rng.below(100))
                                                   for i in range(lanes)) + "})"
        a = self.vector_expression(type_, depth - 1)
        choice = rng.below(12)
        # arithmetic in the unsigned lanes of the same size
        u = "un_" + type_
        if choice < 6:
            b = self.vector_expression(type_, depth - 1)
            return f"({type_})(({u}){a} {rng.choice(['+', '-', '*', '&', '|', '^'])} ({u}){b})"
        if choice == 6:
            return f"({type_})(({u}){a} << {rng.below(WIDTH[element])})"
        if choice == 7:
            return f"({a} >> {rng.below(WIDTH[element])})"
        if choice == 8:
            b = self.vector_expression(type_, 0)
            return f"({type_})({a} {rng.choice(['<', '>', '=='])} {b})"
        if choice == 9:
            b = self.vector_expression(type_, 0)
            order = ", ".join(str(rng.below(2 * lanes)) for _ in range(lanes))
            return f"__builtin_shufflevector({a}, {b}, {order})"
        if choice == 10:
            count = self.vector_expression(type_, 0)
            return f"({type_})(({u}){a} {rng.choice(['<<', '>>'])} (({u}){count} & {WIDTH[element] - 1}))"
        others = [t for t in VECTORS if WIDTH[VECTORS[t][0]] * VECTORS[t][1] == WIDTH[element] * lanes and t != type_]
        return f"({type_}){self.vector_expression(rng.choice(others), depth - 1)}" if others else a

    # Statements

    def declare(self):
        rng = self.rng
        choice = rng.below(10)
        if choice < 6:
            type_ = self.scalar_type()
            value = self.expression(type_, 2)
            name = self.fresh("v")
            qualifier = "volatile " if rng.chance(1, 25) else ""
            self.line(f"{qualifier}{type_} {name} = {value};")
            self.scopes[-1].append((name, type_, "scalar", 0))
        elif choice < 8 or not self.likes_vectors:
            self.declare_array()
        else:
            self.declare_vector()

    def declare_array(self):
        type_ = self.scalar_type()
        size = self.rng.choice([2, 4, 8, 16])
        name = self.fresh("a")
        self.line(f"{type_} {name}[{size}];")
        if type_ in FLOATS:
            load = "small_f32" if type_ == "f32" else "small_f64"
            self.line(f"for (u32 k = 0; k < {size}; k++) {name}[k] = {load}(in + {self.rng.below(4000)} + 4 * k);")
        elif self.rng.chance(1, 3):
            self.line(f"for (u32 k = 0; k < {size}; k++) {name}[k] = ({type_})(k * {self.rng.below(1000)}u + (u32)arg);")
        else:
            self.line(f"memcpy({name}, in + {self.rng.below(4000)}, sizeof {name});")
        self.scopes[-1].append((name, type_, "array", size))

    def declare_vector(self):
        type_ = self.rng.choice(list(VECTORS))
        name = self.fresh("x")
        self.line(f"{type_} {name};")
        self.line(f"memcpy(&{name}, in + {self.rng.below(4000)}, sizeof {name});")
        self.scopes[-1].append((name, type_, "vector", 0))

    def target(self):
        """(an lvalue, its type)."""
        rng = self.rng
        scalars = self.variables(lambda t, k: k == "scalar")
        arrays = self.variables(lambda t, k: k == "array")
        fields = [(f"s->{name}", type_) for name, type_, _bits in self.fields]
        choice = rng.below(10)
        if arrays and choice < 3:
            array = rng.choice(arrays)
            return self.element(array), array[1]
        if fields and choice < 5 or not scalars:
            return rng.choice(fields)
        name, type_, _kind, _size = rng.choice(scalars)
        return name, type_

    def assign(self):
        rng = self.rng
        name, type_ = self.target()
        if type_ in FLOATS:
            if rng.chance(1, 3):
                self.line(f"{name} {rng.choice(['+=', '-=', '*='])} {self.expression(type_, 2)};")
            else:
                self.line(f"{name} = {self.expression(type_, 3)};")
            return
        choice = rng.below(10)
        if choice < 5:
            self.line(f"{name} = {self.expression(type_, 3)};")
        elif choice < 8 and type_ not in SIGNED:
            self.line(f"{name} {rng.choice(['+=', '-=', '^=', '|=', '&='])} {self.expression(type_, 2)};")
        elif choice == 8 and type_ not in SIGNED:
            self.line(f"{name}{rng.choice(['++', '--'])};")
        elif choice == 9:
            result = self.fresh("r")
            call = rng.choice(["add", "sub", "mul"])
            self.line(f"{type_} {result};")
            self.line(f"if (__builtin_{call}_overflow({self.expression(type_, 1)}, {self.leaf(type_)}, &{result})) "
                      f"{result} = {self.leaf(type_)};")
            self.line(f"{name} = {result};")
        else:
            self.line(f"{name} {rng.choice(['^=', '|=', '&='])} {self.expression(type_, 2)};")

    def block(self, statements, depth):
        self.indent += 1
        self.scopes.append([])
        for _ in range(statements):
            self.statement(depth)
        self.scopes.pop()
        self.indent -= 1

    def loop(self, depth):
        rng = self.rng
        times = rng.choice([2, 3, 4, 5, 8, 16, 20])
        if self.multiplier * times > 200:
            return self.assign()
        index = self.fresh("index")
        self.multiplier *= times
        kind = rng.below(4)
        step = rng.choice([1, 1, 1, 2, 3])
        if kind < 2:
            type_ = rng.choice(["u32", "u32", "i32", "u8", "u64"])
            if rng.chance(1, 4):
                self.line(f"for ({type_} {index} = {times}; {index}; {index}--) {{")
            else:
                self.line(f"for ({type_} {index} = 0; {index} < {times * step}; {index} += {step}) {{")
        else:
            type_ = "u32"
            self.line("{")
            self.indent += 1
            self.line(f"u32 {index} = 0;")
            self.line("do {" if kind == 2 else f"while ({index} < {times}) {{")
        self.scopes.append([(index, type_, "constant", 0)])
        if kind >= 2:
            # first, so that no `continue` skips it
            self.indent += 1
            self.line(f"{index}++;")
            self.indent -= 1
        self.loops += 1
        self.block(1 + rng.below(4), depth - 1)
        self.loops -= 1
        self.scopes.pop()
        self.line(f"}} while ({index} < {times});" if kind == 2 else "}")
        if kind >= 2:
            self.indent -= 1
            self.line("}")
        self.multiplier //= times

    def switch(self, depth):
        rng = self.rng
        cases = rng.choice([3, 5, 9, 12])
        spread = rng.choice([1, 1, 1, 7, 1000])
        self.line(f"switch (({self.expression('u32', 2)}) % {cases + 2} * {spread}u) {{")
        loops, self.loops = self.loops, 0  # a break here leaves the switch
        for value in range(cases):
            self.line(f"case {value * spread}: {{")
            self.block(1, 0 if cases > 5 else depth - 1)
            self.line("}")
            if rng.chance(5, 6):
                self.line("break;")
        self.line("default: {")
        self.block(1, 0)
        self.line("}")
        self.line("}")
        self.loops = loops

    def call(self):
        rng = self.rng
        able = [f for f in self.functions if f.work * self.multiplier + self.work < MOST_WORK]
        if not able:
            return self.assign()
        function = rng.choice(able)
        self.work += function.work * self.multiplier
        arguments = "".join(", " + self.expression(t, 1) for t in function.parameters)
        name = self.fresh("v")
        self.line(f"{function.result} {name} = {function.name}(in, s, arg{arguments});")
        self.scopes[-1].append((name, function.result, "scalar", 0))
        return None

    def vector_statement(self):
        rng = self.rng
        names = self.variables(lambda t, k: k == "vector")
        if not names:
            return self.assign()
        name, type_, _kind, _size = rng.choice(names)
        element, lanes = VECTORS[type_]
        choice = rng.below(6)
        if choice < 4:
            self.line(f"{name} = {self.vector_expression(type_, 2)};")
        elif choice == 4:
            self.line(f"{name}[({self.leaf('u32')}) & {lanes - 1}] = {self.expression(element, 1)};")
        else:
            into = self.fresh("v")
            self.line(f"{element} {into} = {name}[{rng.below(lanes)}];")
            self.scopes[-1].append((into, element, "scalar", 0))
        return None

    def statement(self, depth):
        rng = self.rng
        self.work += self.multiplier
        choice = rng.below(22)
        if depth <= 0 or choice < 7:
            if self.likes_vectors and rng.chance(1, 3):
                self.vector_statement()
            else:
                self.assign()
        elif choice < 10:
            self.declare()
        elif choice < 13:
            self.line(f"if ({self.condition(2)}) {{")
            self.block(1 + rng.below(3), depth - 1)
            if rng.chance(1, 2):
                self.line("} else {")
                self.block(1 + rng.below(3), depth - 1)
            self.line("}")
        elif choice < 17:
            self.loop(depth)
        elif choice == 17:
            self.switch(depth)
        elif choice < 20:
            self.call()
        elif self.loops and rng.chance(1, 2):
            self.line(f"if ({self.condition(1)}) {rng.choice(['break', 'continue'])};")
        else:
            arrays = self.variables(lambda t, k: k == "array" and t in WIDTH)
            if len(arrays) > 1:
                a, b = rng.choice(arrays), rng.choice(arrays)
                size = min(a[3] * WIDTH[a[1]], b[3] * WIDTH[b[1]]) // 8
                self.line(rng.choice([f"memmove({a[0]}, {b[0]}, {size});", f"memset({a[0]}, {rng.below(256)}, {size});",
                                      f"if (memcmp({a[0]}, {b[0]}, {size}) > 0) s->total++;"]))
            else:
                self.assign()

    def hash_scope(self):
        for name, type_, kind, size in self.scopes[-1]:
            if kind == "constant" or name in ("in", "arg"):
                continue
            if kind == "vector":
                element, lanes = VECTORS[type_]
                self.line(f"for (u32 k = 0; k < {lanes}; k++) h = mix(h, (u64){name}[k]);")
                continue
            hashed = {"f32": "mix_f32(h, {})", "f64": "mix_f64(h, {})"}.get(type_, "mix(h, (u64){})")
            if kind == "array":
                self.line(f"for (u32 k = 0; k < {size}; k++) h = {hashed.format(name + '[k]')};")
            else:
                self.line(f"h = {hashed.format(name)};")

    def function(self, number):
        rng = self.rng
        result = self.scalar_type()
        parameters = [self.scalar_type() for _ in range(rng.below(8))]
        names = [self.fresh("p") for _ in parameters]
        name = f"{self.name[2:]}_{number}"
        attribute = rng.choice(["NOINLINE ", "NOINLINE ", "", "", "inline __attribute__((always_inline)) "])
        self.line(f"static {attribute}{result} {name}(const u8 *in, struct state *s, u64 arg"
                  + "".join(f", {t} {n}" for t, n in zip(parameters, names)) + ") {")
        self.indent = 1
        self.work, self.multiplier = 1, 1
        self.scopes = [[(n, t, "scalar", 0) for n, t in zip(names, parameters)] + [("arg", "u64", "constant", 0)]
                       + self.tables]
        for _ in range(3 + rng.below(6)):
            self.statement(3)
        self.line("(void)in;")
        self.line(f"return {self.expression(result, 2)};")
        self.scopes = []
        self.indent = 0
        self.line("}")
        self.functions.append(Function(name, result, parameters, self.work + 5))

    def generate(self):
        rng = self.rng
        self.indent = 0
        if self.likes_vectors:
            for type_, (element, lanes) in VECTORS.items():
                size = WIDTH[element] // 8 * lanes
                self.line(f"typedef {element} {type_} __attribute__((vector_size({size})));")
                self.line(f"typedef u{WIDTH[element]} un_{type_} __attribute__((vector_size({size})));")
        fields = [("total", "u32", None)]
        for _ in range(2 + rng.below(7)):
            type_ = self.scalar_type()
            bits = 1 + rng.below(WIDTH[type_]) if type_ in WIDTH and rng.chance(1, 3) else None
            fields.append((self.fresh("m"), type_, bits))
        self.fields = fields
        packed = " __attribute__((packed))" if rng.chance(1, 5) else ""
        self.line(f"struct{packed} state {{")
        for name, type_, bits in fields:
            self.line(f"    {type_} {name}{'' if bits is None else f' : {bits}'};")
        self.line("};")
        if rng.chance(1, 2):
            type_, size = self.integer_type(), rng.choice([4, 8, 16])
            values = ", ".join(f"({type_}){rng.next() & (2**WIDTH[type_] - 1):#x}ull" for _ in range(size))
            self.line(f"static const {type_} table[{size}] = {{{values}}};")
            self.tables = [("table", type_, "array", size)]
        integer_fields = [f for f in fields if f[1] in WIDTH]
        # leaf() reads fields as integers, target() takes any
        all_fields, tables = self.fields, self.tables
        self.fields = integer_fields
        # constant tables are read and never written
        self.tables = []
        for number in range(rng.below(5)):
            self.function(number)
        self.line(f"KERNEL {self.name}(PARAMS) {{")
        self.indent = 1
        self.line("UNUSED;")
        self.line("struct state state, *s = &state;")
        for name, type_, _bits in all_fields:
            self.line(f"state.{name} = ({type_}){self.rng.below(100)};")
        for name, type_, _kind, size in tables:
            self.line(f"{type_} copy[{size}];")
            self.line(f"for (u32 k = 0; k < {size}; k++) copy[k] = {name}[(k + n) & {size - 1}];")
        self.scopes = [[("arg", "u64", "constant", 0), ("n", "u32", "constant", 0)]
                       + [("copy", type_, "array", size) for _name, type_, _kind, size in tables]]
        self.work, self.multiplier = 0, 1
        for _ in range(2 + rng.below(3)):
            self.declare()
        for _ in range(4 + rng.below(9)):
            self.statement(3)
        self.line("u64 h = 0;")
        self.hash_scope()
        for name, type_, _bits in all_fields:
            hashed = {"f32": "mix_f32", "f64": "mix_f64"}.get(type_)
            self.line(f"h = {hashed}(h, state.{name});" if hashed else f"h = mix(h, (u64)state.{name});")
        self.line("STORE(out, h);")
        self.line("return h;")
        self.indent = 0
        self.line("}")
        return PRELUDE + "\n".join(self.lines) + "\n"


def program(seed):
    return Program(seed).generate()
