"""Operands for float_tables.py and float_x87.py: every class of number, and operands chosen for
where their result lands (around the overflow and underflow limits, on ties, next to a cancelled
sum). Values are integers holding the encoding."""

from hwcorpus import Rng

SINGLE, DOUBLE, EXTENDED = "single", "double", "extended"


class Format:
    """A binary format; `integer_bit` is the one the extended format spells out."""

    def __init__(self, size, exponent_bits, fraction_bits, integer_bit=False):
        self.size = size
        self.exponent_bits = exponent_bits
        self.fraction_bits = fraction_bits
        self.integer_bit = integer_bit
        self.bias = (1 << exponent_bits - 1) - 1
        self.top = (1 << exponent_bits) - 1
        self.sign_shift = 8 * size - 1

    def make(self, sign, exponent, fraction, integer=None):
        """From the biased exponent and the fraction bits below the integer bit."""
        fraction &= (1 << self.fraction_bits) - 1
        if self.integer_bit:
            if integer is None:
                integer = exponent != 0
            fraction |= int(integer) << self.fraction_bits
        width = self.fraction_bits + self.integer_bit
        return sign << self.sign_shift | (exponent & self.top) << width | fraction

    def number(self, value):
        """A small number that is exact in the format, from a Python float or int."""
        import fractions
        sign, value = int(value < 0), abs(fractions.Fraction(value))
        if value == 0:
            return self.make(sign, 0, 0)
        exponent = 0
        while value >= 2:
            value, exponent = value / 2, exponent + 1
        while value < 1:
            value, exponent = value * 2, exponent - 1
        fraction = (value - 1) * (1 << self.fraction_bits)
        return self.make(sign, exponent + self.bias, int(fraction))


FORMATS = {
    2: Format(2, 5, 10),
    4: Format(4, 8, 23),
    8: Format(8, 11, 52),
    10: Format(10, 15, 63, integer_bit=True),
}


def negate(size, value):
    return value ^ 1 << 8 * size - 1


def points(size):
    """One or more of every class, with the values next to each limit."""
    f = FORMATS[size]
    ones = (1 << f.fraction_bits) - 1
    half = 1 << f.fraction_bits - 1
    one = f.number(1)
    values = [
        f.make(0, 0, 0), f.make(1, 0, 0),
        f.make(0, 0, 1), f.make(1, 0, 1), f.make(0, 0, half), f.make(1, 0, ones),
        f.make(0, 1, 0), f.make(1, 1, 0), f.make(0, 1, 1), f.make(0, 2, 0),
        one, negate(size, one), one + 1, f.make(0, f.bias - 1, ones),
        f.number(1.5), f.number(-2), f.number(3), f.number(0.5), f.number(-2.5),
        f.make(0, f.bias - 2, 0x5555555555555555 >> 64 - f.fraction_bits),
        f.make(0, f.bias + f.fraction_bits, 1), f.make(1, f.bias + f.fraction_bits + 1, 0),
        f.make(0, f.bias // 2 + 1, 0), f.make(1, f.bias // 2, 1),
        f.make(0, f.bias + f.bias // 2 + 1, 0),
        f.make(0, f.top - 1, ones), f.make(1, f.top - 1, ones), f.make(1, f.top - 1, 0),
        *special(size),
    ]
    return list(dict.fromkeys(values))


def special(size):
    """Infinities, and NaNs whose payloads and signs tell them apart."""
    f = FORMATS[size]
    quiet = 1 << f.fraction_bits - 1
    return [
        f.make(0, f.top, 0), f.make(1, f.top, 0),
        f.make(1, f.top, quiet), f.make(0, f.top, quiet | 0x123),
        f.make(0, f.top, 1), f.make(1, f.top, quiet - 1 & ~0xf),
    ]


def few_points(size):
    """The classes once each, for products of three operands."""
    f = FORMATS[size]
    ones = (1 << f.fraction_bits) - 1
    s = special(size)
    return [f.make(0, 0, 0), f.make(1, 0, 0), f.make(1, 0, ones), f.make(0, 1, 0), f.number(1),
            f.number(-1.5), f.make(0, f.bias, 1), f.make(0, f.top - 1, ones), s[0], s[1], s[3], s[4]]


def unsupported(count_nans=True):
    """Extended encodings no processor since the 387 makes."""
    f = FORMATS[10]
    values = [
        f.make(0, 0, 0, integer=True), f.make(1, 0, 1, integer=True),  # pseudo-denormals
        f.make(0, f.bias, 0, integer=False), f.make(1, 1, 5, integer=False),  # unnormals
        f.make(0, f.top, 0, integer=False),  # pseudo-infinity
    ]
    if count_nans:
        values += [f.make(0, f.top, 1, integer=False),
                   f.make(1, f.top, 1 << 62 | 7, integer=False)]  # pseudo-NaNs
    return values


class Chooser:
    """Random operands with a purpose."""

    def __init__(self, seed):
        self.rng = Rng(seed)

    def fraction(self, f):
        rng = self.rng
        width = f.fraction_bits
        ones = (1 << width) - 1
        pick = rng.below(8)
        if pick == 0:
            return 0
        if pick == 1:
            return ones
        if pick == 2:
            return 1
        if pick == 3:  # few high bits: exact products and ties
            return (rng.next() & ones) >> width - 8 << width - 8
        if pick == 4:  # half of them: products that end next to a tie
            keep = width // 2 + rng.below(3)
            return (rng.next() & ones) >> width - keep << width - keep
        if pick == 5:
            return ones - (rng.next() & 7)
        return rng.next() & ones

    def normal(self, f, exponent):
        """A number with this biased exponent, a denormal if it is too low for a normal one."""
        if exponent <= 0:
            fraction = (self.fraction(f) | 1 << f.fraction_bits) >> min(1 - exponent, f.fraction_bits + 1)
            return f.make(self.rng.below(2), 0, fraction)
        return f.make(self.rng.below(2), min(exponent, f.top - 1), self.fraction(f))

    def any(self, size):
        f = FORMATS[size]
        pick = self.rng.below(16)
        if pick == 0:
            return self.rng.choice(special(size))
        if pick == 1:
            return self.rng.choice(points(size))
        if pick == 2:
            return self.normal(f, -self.rng.below(f.fraction_bits + 1))
        if pick == 3:
            return self.rng.next() & (1 << 8 * min(size, 8)) - 1 if size <= 8 else \
                self.rng.next() | self.rng.below(1 << 16) << 64
        if pick < 10:
            return self.normal(f, f.bias + self.rng.below(2 * f.fraction_bits + 8) - f.fraction_bits - 4)
        return self.normal(f, self.rng.below(f.top))

    def target(self, f):
        """The biased exponent the result should have."""
        rng = self.rng
        pick = rng.below(8)
        if pick < 2:
            return f.top - 1 + rng.below(3) - 1
        if pick < 4:
            return rng.below(3)
        if pick == 4:
            return -rng.below(f.fraction_bits + 3)
        if pick == 5:
            return -f.fraction_bits + 1 - rng.below(3)
        return 1 + rng.below(f.top - 2)

    def exponent_for(self, f):
        return 1 + self.rng.below(f.top - 2)

    def sum(self, size):
        f = FORMATS[size]
        rng = self.rng
        target = self.target(f)
        a = self.normal(f, target)
        pick = rng.below(6)
        if pick == 0:  # a tie or next to one
            b = self.normal(f, target - f.fraction_bits - rng.below(3))
        elif pick == 1:  # cancellation
            b = negate(size, a) + rng.below(5) - 2
            b &= (1 << 8 * size) - 1
        elif pick == 2:  # far below: only the direction of the rounding sees it
            b = self.normal(f, target - f.fraction_bits - 2 - rng.below(60))
        else:
            b = self.normal(f, target - rng.below(f.fraction_bits + 2))
        return (a, b) if rng.chance(1, 2) else (b, a)

    def product(self, size):
        f = FORMATS[size]
        target = self.target(f)
        for _ in range(64):
            first = self.exponent_for(f)
            second = target + f.bias - first - self.rng.below(2)
            if 0 < second < f.top:
                break
        return self.normal(f, first), self.normal(f, second)

    def quotient(self, size):
        f = FORMATS[size]
        target = self.target(f)
        for _ in range(64):
            divisor = self.exponent_for(f)
            dividend = target - f.bias + divisor + self.rng.below(2)
            if 0 < dividend < f.top:
                break
        a, b = self.normal(f, dividend), self.normal(f, divisor)
        if self.rng.chance(1, 6):  # equal significands: a power of two exactly
            keep = (1 << f.fraction_bits) - 1
            b = b & ~keep | a & keep
        return a, b

    def fused(self, size):
        """a, b, c for a*b + c, with c at a chosen distance from the product."""
        f = FORMATS[size]
        rng = self.rng
        a, b = self.product(size)
        exponent = ((a >> f.fraction_bits & f.top) + (b >> f.fraction_bits & f.top) - f.bias)
        pick = rng.below(6)
        if pick == 0:
            c = self.normal(f, exponent - f.fraction_bits - rng.below(4))
        elif pick == 1:
            c = self.normal(f, exponent + f.fraction_bits + rng.below(4))
        elif pick == 2:  # the rounded product: what is left is the product's rounding error
            fraction = f.fraction_bits
            product = ((a & (1 << fraction) - 1 | 1 << fraction)
                       * (b & (1 << fraction) - 1 | 1 << fraction))
            carry = product >> 2 * fraction + 1
            significand = product >> fraction + carry
            c = f.make((a ^ b) >> f.sign_shift & 1 ^ rng.below(2),
                       max(min(exponent + carry, f.top - 1), 0), significand)
        elif pick == 3:
            c = self.any(size)
        else:
            c = self.normal(f, exponent + rng.below(8) - 4)
        return a, b, c


def integers(size):
    """Bit patterns of `size`-byte integers around every power of two."""
    width = 8 * size
    values = []
    for bit in range(0, width, 1):
        for offset in (-1, 0, 1):
            values.append((1 << bit) + offset)
    for bit in range(11, width, 9):
        values += [(1 << bit) + (1 << bit - 11), 3 << bit - 1, -(1 << bit) - 1, -(1 << bit), 1 - (1 << bit)]
    values += [(1 << width - 1) - 1, 1 << width - 1, (1 << width) - 1, -(1 << width - 2) - 1]
    return list(dict.fromkeys(value & (1 << width) - 1 for value in values))


def near_integers(size):
    """Numbers of the format around the limits of every integer width, and halfway cases."""
    f = FORMATS[size]
    values = []
    for bit in (7, 8, 15, 16, 31, 32, 52, 53, 62, 63, 64):
        for sign in (0, 1):
            limit = f.make(sign, f.bias + bit, 0)
            values += [limit, limit + 1, limit - 1]
            for offset in (-1, -0.5, 0.5, 1, 1.5):
                if bit + 1 < f.fraction_bits:
                    values.append(f.number((-1 if sign else 1) * (2 ** bit + offset)))
    for tie in range(0, 9):
        for sign in (1, -1):
            exact = f.number(sign * (tie + 0.5))
            values += [exact, exact + 1, exact - 1]
    return list(dict.fromkeys(values))


def unary(size, seed, count):
    """Points, integer limits, every exponent once, and `count` random ones."""
    f = FORMATS[size]
    chooser = Chooser(seed)
    values = points(size) + near_integers(size)
    step = 1 if f.top < 300 else f.top // 150
    values += [chooser.normal(f, exponent) for exponent in range(1, f.top, step)]
    values += [chooser.normal(f, -n) for n in range(0, f.fraction_bits + 1, 2)]
    values += [chooser.any(size) for _ in range(count)]
    return list(dict.fromkeys(values))
