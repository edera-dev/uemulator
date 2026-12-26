"""The functions the approximating instructions compute, to PRECISION bits, in integer arithmetic only:
no floating point goes into a claim about an error bound. Numbers are Fractions; an irrational value
is (n, d) with |value - n / 2^d| < 2^(GUARD - d), and `error_in_ulps` takes that slack into account."""

from fractions import Fraction
from functools import cache
from math import isqrt

PRECISION = 256
GUARD = 16
ONE = 1 << PRECISION
# What the x87 divides angles by: pi cut to 66 bits (SDM vol. 1, 8.3.8).
PI_66 = Fraction(0xC90FDAA22168C234C, 1 << 66)


def atan_inverse(n):
    """atan(1 / n), scaled by ONE, for an integer n > 1."""
    total, power, k = 0, ONE // n, 0
    while power:
        total += (power // (2 * k + 1)) * (-1) ** k
        power //= n * n
        k += 1
    return total


@cache
def pi_scaled():
    """Machin's formula."""
    return 4 * (4 * atan_inverse(5) - atan_inverse(239))


@cache
def ln2_scaled():
    """2 atanh(1/3)."""
    total, power, k = 0, 2 * ONE // 3, 0
    while power:
        total += power // (2 * k + 1)
        power //= 9
        k += 1
    return total


def scaled(value, shift=0):
    """A Fraction times ONE * 2^shift, rounded down."""
    return (value.numerator << PRECISION + shift) // value.denominator


def spare_bits(value):
    """How far below 1 a value lies, so that a small result keeps PRECISION significant bits."""
    return max(0, value.denominator.bit_length() - abs(value.numerator).bit_length())


def sine_cosine(angle):
    """(sin, cos) as (n, d) for a Fraction |angle| <= 1, by Taylor series."""
    extra = spare_bits(angle) + 2
    unit = ONE << extra
    x = scaled(angle, extra)
    square = x * x // unit
    sine = term = x
    k = 1
    while term:
        term = -term * square // unit // ((k + 1) * (k + 2))
        sine += term
        k += 2
        if term == -1:
            break
    cosine = term = unit
    k = 0
    while term:
        term = -term * square // unit // ((k + 1) * (k + 2))
        cosine += term
        k += 2
        if term == -1:
            break
    return (sine, PRECISION + extra), (cosine, PRECISION + extra)


def reduced(x, pi):
    """(quadrant, remainder) of x by pi/2, the remainder within pi/4 of zero."""
    quarter = pi / 2
    quadrant = (x / quarter + Fraction(1, 2)).__floor__()
    return quadrant & 3, x - quadrant * quarter


def sine(x, pi=PI_66):
    quadrant, rest = reduced(x, pi)
    s, c = sine_cosine(rest)
    n, d = c if quadrant & 1 else s
    return (-n if quadrant & 2 else n), d


def cosine(x, pi=PI_66):
    quadrant, rest = reduced(x, pi)
    s, c = sine_cosine(rest)
    n, d = s if quadrant & 1 else c
    return (-n if quadrant in (1, 2) else n), d


def quotient(a, b):
    """a / b for two (n, d) values, keeping PRECISION significant bits."""
    (an, ad), (bn, bd) = a, b
    shift = PRECISION + max(0, abs(bn).bit_length() - abs(an).bit_length())
    sign = -1 if (an < 0) != (bn < 0) else 1
    return sign * ((abs(an) << shift) // abs(bn)), shift + ad - bd


def tangent(x, pi=PI_66):
    return quotient(sine(x, pi), cosine(x, pi))


def arctangent(y, x):
    """atan2 of two Fractions, x or y not zero."""
    if x == 0:
        value = pi_scaled() >> 1
        return (value if y > 0 else -value), PRECISION
    ratio = abs(y / x)
    inverted = ratio > 1
    if inverted:
        ratio = 1 / ratio
    # Halve the angle by atan(t) = 2 atan(t / (1 + sqrt(1 + t^2))) until the series converges fast.
    extra = spare_bits(ratio) + 2
    unit = ONE << extra
    t = scaled(ratio, extra)
    halvings = 0
    while t > unit >> 8:
        t = t * unit // (unit + isqrt(unit * unit + t * t))
        halvings += 1
    square = t * t // unit
    total, power, k = 0, t, 0
    while power:
        total += power // (2 * k + 1) * (-1) ** k
        power = power * square // unit
        k += 1
    n, d = total << halvings, PRECISION + extra
    if inverted:
        n = (pi_scaled() << extra >> 1) - n
    if x < 0:
        n = (pi_scaled() << extra) - n
    return (n if y >= 0 else -n), d


def binary_logarithm(ratio):
    """log2 of a positive Fraction."""
    power = ratio.numerator.bit_length() - ratio.denominator.bit_length()
    mantissa = ratio / Fraction(2) ** power
    if mantissa > Fraction(3, 2):
        mantissa, power = mantissa / 2, power + 1
    if mantissa < Fraction(3, 4):
        mantissa, power = mantissa * 2, power - 1
    s = (mantissa - 1) / (mantissa + 1)
    if s == 0:
        return power, 0
    extra = spare_bits(s) + 2
    unit = ONE << extra
    x = scaled(s, extra)
    square = x * x // unit
    total, term, k = 0, x, 0
    while term and term != -1:
        total += term // (2 * k + 1)
        term = term * square // unit
        k += 1
    n = 2 * total * ONE // ln2_scaled()
    return n + power * unit, PRECISION + extra


def exponential_less_one(x):
    """2^x - 1 for a Fraction |x| <= 1."""
    extra = spare_bits(x) + 2
    unit = ONE << extra
    t = scaled(x, extra) * ln2_scaled() // ONE
    total, term, k = 0, t, 1
    while term and term != -1:
        total += term
        k += 1
        term = term * t // unit // k
    return total, PRECISION + extra


def times(value, factor):
    """An (n, d) value times a Fraction whose denominator is a power of two."""
    n, d = value
    return n * factor.numerator, d + factor.denominator.bit_length() - 1


def error_in_ulps(result, exact, ulp):
    """An upper bound of |result - exact| / ulp for Fractions `result` and `ulp`."""
    n, d = exact
    slack = 0 if d == 0 else 1 << GUARD + max(0, abs(n).bit_length() - PRECISION)
    unit = Fraction(1, 1 << d) if d >= 0 else Fraction(1 << -d)
    return (abs(result - n * unit) + slack * unit) / ulp
