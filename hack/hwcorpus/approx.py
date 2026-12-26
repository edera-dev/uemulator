#!/usr/bin/env python3
"""The instructions whose results the manuals only bound: rcpps, rsqrtps, vrcp14, vrsqrt14 and the
x87 transcendentals.

    approx.py exhaustive       every single-precision input through the reciprocals (minutes);
                               writes approx.json
    approx.py record           writes crates/uemulator/src/cpu/hwcorpus/data/approx.bin
    approx.py verify [--samples N --seed N]
                               holds fresh x87 results against exact arithmetic (approx_exact.py):
                               the documented error bounds, monotonicity, and what C1 means;
                               writes approx.json

The data file ("HWA1", then a u32 count of groups) holds inputs and what this host answered. A group
is a name (u8 length, bytes), a u8 of IN_RANGE, the FCW as u16, a u32 count and its records:

    x87        x in ST(0) and, for a function of two, y in ST(1) (80 bits each); then the FSW and
               ST(0) afterwards and, for one that pushes, ST(1)
    otherwise  the input and the result, each as wide as the format

The replay (approx.rs) compares exactly what both vendors define exactly, and the rest by distance.
"""

import argparse
import json
import math
import os
import struct
import subprocess
import tempfile
from fractions import Fraction

import approx_exact as exact
import provenance
from hwcorpus import BUILD, Case, HERE, OUT, Rng, assemble
from undefined_probe import pack, run, x87_image

JSON = os.path.join(HERE, "approx.json")
COMMITTED_SEED = 0x7402
UNARY = ["f2xm1", "fsin", "fcos", "fsincos", "fptan"]
BINARY = ["fpatan", "fyl2x", "fyl2xp1"]
PUSHING = ["fsincos", "fptan"]
NEAREST, DOWN, UP, ZERO = 0x37F, 0x77F, 0xB7F, 0xF7F
SINGLE_PRECISION = 0x07F
# One exception unmasked at a time: IE, DE, ZE, OE, UE, PE.
UNMASKED = [0x37F & ~(1 << bit) for bit in range(6)]
BIAS, INTEGER_BIT, INFINITY = 16383, 1 << 63, 0x7FFF
C1, C2 = 1 << 9, 1 << 10
# Groups with operands outside the range the manuals define the function on are labelled.
IN_RANGE = 1


def extended(sign, exponent, significand):
    return (sign << 15 | exponent) << 64 | significand


SPECIALS = [extended(sign, exponent, significand) for sign in (0, 1) for exponent, significand in (
    (0, 0), (0, 1), (0, 1 << 40), (0, INTEGER_BIT), (1, INTEGER_BIT), (0x3FB0, 7 << 61),
    (0x3FFD, 0xFFFF << 48), (0x3FFE, INTEGER_BIT), (0x3FFE, 2 ** 64 - 1), (0x3FFF, INTEGER_BIT),
    (0x3FFF, INTEGER_BIT + 1), (0x4000, INTEGER_BIT), (0x403D, 2 ** 64 - 1), (0x403E, INTEGER_BIT),
    (0x7FFE, 2 ** 64 - 1), (INFINITY, INTEGER_BIT), (INFINITY, 0xC0 << 56 | 5), (INFINITY, 0x80 << 56 | 9),
    # Unsupported: an unnormal and a pseudo-infinity.
    (0x3FFF, 1), (INFINITY, 0))]

# Enough of them for ST(1): both zeros, a denormal, 1, a large and a small number, infinities, NaNs.
SECOND_SPECIALS = [SPECIALS[i] for i in (0, 2, 5, 9, 14, 15, 17, 18, 20, 23, 29, 34, 35, 36)]


def value(v):
    exponent, significand = max(v >> 64 & 0x7FFF, 1), v & (1 << 64) - 1
    result = significand * Fraction(2) ** (exponent - BIAS - 63)
    return -result if v >> 79 else result


def ulp(v):
    return Fraction(2) ** (max(v >> 64 & 0x7FFF, 1) - BIAS - 63)


def finite(v):
    return (v >> 64 & 0x7FFF) != INFINITY and (v >> 63 & 1 or not v >> 64 & 0x7FFF)


def in_range(name, x):
    """Whether the manuals define `name` at ST(0) = x."""
    if not finite(x):
        # Infinities and NaNs are in the tables of all but f2xm1 and fyl2xp1, NaNs and unsupported
        # values follow the general rules.
        return name not in ("f2xm1", "fyl2xp1") or (x & (1 << 79) - 1) != extended(0, INFINITY, INTEGER_BIT)
    if name == "f2xm1":
        return abs(value(x)) <= 1
    if name == "fyl2xp1":
        # |x| <= 1 - sqrt(1/2)
        magnitude = abs(value(x))
        return magnitude < 1 and 2 * (1 - magnitude) ** 2 >= 1
    return True


def random_operand(rng, low, high, positive=False):
    sign = 0 if positive else rng.below(2)
    return extended(sign, BIAS + low + rng.below(high - low + 1), rng.next() | INTEGER_BIT)


def near_half_pi_multiple(rng):
    """The closest extended value to a multiple of pi/2, where the reduction matters most."""
    quotient = 1 + rng.next() % (1 << 1 + rng.below(60))
    target = quotient * exact.PI_66 / 2
    exponent = target.__floor__().bit_length() - 1
    return extended(rng.below(2), BIAS + exponent, (target / Fraction(2) ** (exponent - 63)).__round__())


def operands(name, rng):
    """One random (x, y) where the function is defined."""
    y = random_operand(rng, -9, 9)
    pick = rng.below(4)
    if name == "f2xm1":
        return random_operand(rng, *((-70, -1) if pick else (-4, -1))), y
    if name == "fyl2x":
        x = random_operand(rng, *((-1, 0) if pick < 2 else (-16000, 16000)), positive=True)
        return x, y if pick != 1 else extended(0, BIAS, INTEGER_BIT)
    if name == "fyl2xp1":
        x = random_operand(rng, *((-70, -3) if pick else (-4, -3)))
        return x, y if pick != 1 else extended(0, BIAS, INTEGER_BIT)
    if name == "fpatan":
        return random_operand(rng, -9, 9), y
    if pick == 0:
        return near_half_pi_multiple(rng), y
    return random_operand(rng, *((-40, 0) if pick == 1 else (0, 62))), y


def opcodes(names):
    cases = [Case(name, name, 0) for name in names]
    assemble(cases)
    return {case.name: case.code[:-1] for case in cases}


def x87_results(code, pairs, fcw):
    return run(code, [pack(x87=x87_image(pair, 0, fcw)) for pair in pairs])


def x87_groups(rng, samples):
    code = opcodes(UNARY + BINARY)
    for name in UNARY + BINARY:
        two = name in BINARY
        pairs = [(x, y) for x in SPECIALS for y in (SECOND_SPECIALS if two else SPECIALS[:1])]
        few = [pair for pair in pairs if rng.below(12) == 0] if two else pairs
        plans = [(NEAREST, pairs)] + [(fcw, few) for fcw in [DOWN, UP, ZERO] + UNMASKED]
        plans += [(fcw, [operands(name, rng) for _ in range(samples)])
                  for fcw in (NEAREST, NEAREST, DOWN, UP, ZERO, SINGLE_PRECISION)]
        for fcw, pairs in plans:
            for documented in (IN_RANGE, 0):
                group = [pair for pair in pairs if in_range(name, pair[0]) == bool(documented)]
                if not group:
                    continue
                records = b""
                for (x, y), after in zip(group, x87_results(code[name], group, fcw)):
                    records += x.to_bytes(10, "little") + (y.to_bytes(10, "little") if two else b"")
                    records += struct.pack("<H", after.fsw())
                    records += b"".join(after.st(i).to_bytes(10, "little") for i in range(1 + (name in PUSHING)))
                yield name, documented, fcw, len(group), records


# name: (assembly, bytes per element, square root, 14-bit)
RECIPROCALS = {
    "rcpps": ("rcpps xmm1, xmm0", 4, False, False), "rsqrtps": ("rsqrtps xmm1, xmm0", 4, True, False),
    "vrcp14ps": ("vrcp14ps xmm1, xmm0", 4, False, True), "vrsqrt14ps": ("vrsqrt14ps xmm1, xmm0", 4, True, True),
    "vrcp14pd": ("vrcp14pd xmm1, xmm0", 8, False, True), "vrsqrt14pd": ("vrsqrt14pd xmm1, xmm0", 8, True, True),
}


def reciprocal_inputs(rng, size, samples):
    fraction_bits, exponents = (23, 255) if size == 4 else (52, 2047)
    top = 1 << 8 * size - 1
    ones = (1 << fraction_bits) - 1
    fields = [0, 1, 2, 3, exponents // 2 - 1, exponents // 2, exponents // 2 + 1, exponents - 3, exponents - 2, exponents - 1,
              exponents]
    inputs = [sign | field << fraction_bits | fraction for sign in (0, top) for field in fields
              for fraction in (0, 1, ones >> 1, (ones >> 1) + 1, ones, 1 << fraction_bits - 2)]
    inputs += [rng.next() & (2 * top - 1) for _ in range(samples)]
    return inputs + [0] * (-len(inputs) % (16 // size))


def reciprocal_groups(rng, samples):
    cases = [Case(name, asm, 0) for name, (asm, *_rest) in RECIPROCALS.items()]
    assemble(cases)
    for case in cases:
        size = RECIPROCALS[case.name][1]
        inputs = reciprocal_inputs(rng, size, samples)
        packed = b"".join(v.to_bytes(size, "little") for v in inputs)
        after = run(case.code[:-1], [pack(xmm=(packed[at:at + 16], bytes(16))) for at in range(0, len(packed), 16)])
        assert not any(a.mxcsr & 0x3F for a in after), f"{case.name} raised a flag"
        results = b"".join(a.xmm[1] for a in after)
        records = b"".join(packed[at:at + size] + results[at:at + size] for at in range(0, len(packed), size))
        yield case.name, IN_RANGE, 0, len(inputs), records


def data(seed=COMMITTED_SEED, samples=1):
    rng = Rng(seed)
    groups = [*x87_groups(rng, 48 * samples), *reciprocal_groups(rng, 300 * samples)]
    out = b"HWA1" + struct.pack("<I", len(groups))
    for name, documented, fcw, count, records in groups:
        out += struct.pack("<B", len(name)) + name.encode() + struct.pack("<BHI", documented, fcw, count) + records
    return out, sum(group[3] for group in groups)


def update_json(key, content):
    known = json.load(open(JSON)) if os.path.exists(JSON) else {}
    known["host"] = provenance.identity()
    known[key] = content
    with open(JSON, "w") as f:
        json.dump(known, f, indent=1)
        f.write("\n")


EXACT = {
    "f2xm1": lambda x, y: exact.exponential_less_one(x), "fsin": lambda x, y: exact.sine(x),
    "fcos": lambda x, y: exact.cosine(x), "fptan": lambda x, y: exact.tangent(x),
    "fpatan": lambda x, y: exact.arctangent(y, x),
    "fyl2x": lambda x, y: exact.times(exact.binary_logarithm(x), y),
    "fyl2xp1": lambda x, y: exact.times(exact.binary_logarithm(1 + x), y),
}
# SDM vol. 1, 8.3.10, in units in the last place: rounding to nearest, and otherwise. The logarithms
# keep the first only for y = 1; for other y it says 1.35 to nearest and nothing else.
DOCUMENTED = (Fraction(1), Fraction(3, 2))
DOCUMENTED_LOGARITHM = Fraction(135, 100)


def verify(seed, samples):
    rng, code, report, good = Rng(seed), opcodes(EXACT), {}, True
    for name in EXACT:
        position = 1 if name in PUSHING else 0
        found = {}
        for mode, fcw in (("nearest", NEAREST), ("down", DOWN), ("up", UP), ("zero", ZERO)):
            pairs = [operands(name, rng) for _ in range(samples)]
            pairs = [(x, y) for x, y in pairs if in_range(name, x)]
            for (x, y), after in zip(pairs, x87_results(code[name], pairs, fcw)):
                result, unit_y = after.st(position), y == extended(0, BIAS, INTEGER_BIT)
                truth = EXACT[name](value(x), value(y))
                error = exact.error_in_ulps(value(result), truth, ulp(result))
                logarithm = name.startswith("fyl2x") and not unit_y
                key = mode + (", y != 1" if logarithm else "")
                entry = found.setdefault(key, {"inputs": 0, "worst_ulps": 0, "not_correctly_rounded": 0, "c1_wrong": 0})
                entry["inputs"] += 1
                entry["worst_ulps"] = max(entry["worst_ulps"], error)
                n, d = truth
                above = abs(value(result)) > abs(Fraction(n) / Fraction(2) ** d)
                entry["c1_wrong"] += bool(after.fsw() & C1) != above
                signed_above = value(result) > Fraction(n) / Fraction(2) ** d
                entry["not_correctly_rounded"] += error > Fraction(1, 2) if mode == "nearest" else (
                    error > 1 or (above if mode == "zero" else signed_above != (mode == "up")))
                bound = DOCUMENTED[mode != "nearest"] if not logarithm else (
                    DOCUMENTED_LOGARITHM if mode == "nearest" else None)
                if bound is not None and error > bound:
                    good = False
                    print(f"{name} {mode}: {float(error)} ulp for x {x:020x} y {y:020x}: {result:020x}")
        # Runs of neighbours: none may turn back.
        turns = runs = 0
        for _ in range(samples // 16 + 1):
            x, y = operands(name, rng)
            x &= ~0xFF
            pairs = [(x + step, y) for step in range(64) if in_range(name, x + step)]
            if name in ("fsin", "fcos", "fptan") and abs(value(x)) > Fraction(1, 2):
                continue
            series = [value(after.st(position)) for after in x87_results(code[name], pairs, NEAREST)]
            steps = [b - a for a, b in zip(series, series[1:])]
            runs += 1
            turns += any(step < 0 for step in steps) and any(step > 0 for step in steps)
        good &= not turns
        for entry in found.values():
            entry["worst_ulps"] = math.ceil(entry["worst_ulps"] * 10000) / 10000
        report[name] = found | {"monotonic_runs": runs, "runs_that_turn_back": turns}
        print(name, json.dumps(report[name]), flush=True)
    update_json("x87", {"seed": seed, "samples": samples, "functions": report})
    return good


# The documented relative error bounds, 1.5 x 2^-12 and 2^-14, in units of 2^-60. The square root's
# error is measured on r^2 x: 1 - (1 - e)^2 = 2e - e^2 at most below and 2e + e^2 above.
SCALE = 1 << 60


def exhaustive(doubles):
    binary = os.path.join(BUILD, "approx_exhaustive")
    os.makedirs(BUILD, exist_ok=True)
    subprocess.run(["gcc", "-O3", "-march=native", "-Wall", "-o", binary, os.path.join(HERE, "approx_exhaustive.c")],
                   check=True)
    tables = {}
    with tempfile.TemporaryDirectory() as directory:
        lines = subprocess.run([binary, str(doubles), directory], capture_output=True, text=True, check=True).stdout
        for name in os.listdir(directory):
            words = [word for word, in struct.iter_unpack("<I", open(os.path.join(directory, name), "rb").read())]
            if not name.startswith("rsqrt"):
                del words[len(words) // 2:]
            # All of them lie in [1/2, 1), so 12 bits of fraction say everything.
            assert all(word >> 23 == 126 and not word & 0x7FF for word in words), name
            tables[name.removesuffix(".table")] = "".join(f"{word >> 11 & 0xFFF:03x}" for word in words)
    report, good = {}, True
    for line in lines.splitlines():
        found = json.loads(line)
        name = found.pop("instruction")
        _asm, _size, root, fourteen = RECIPROCALS[name]
        bound = Fraction(1, 1 << 14) if fourteen else Fraction(3, 1 << 13)
        limit = (2 * bound - bound * bound if root else bound) * SCALE
        worst = found.pop("worst_error_2^-60")
        found["worst_relative_error_log2"] = round(math.log2(worst / SCALE / (2 if root else 1)), 3)
        found["within_bound"] = worst <= limit
        good &= found["within_bound"] and not found["exceptions_to_exact_rules"] and not found["mxcsr_flags"]
        report[name] = found
        print(name, json.dumps(found), flush=True)
        if name in tables:
            # The whole function: 12 fraction bits of the result, in [1/2, 1), for each value of the
            # deciding bits over [1, 2), and for the square root over [2, 4) too.
            found["result_fractions"] = tables[name]
    update_json("reciprocals", report)
    return good


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("exhaustive", "record", "verify"))
    parser.add_argument("--samples", type=int)
    parser.add_argument("--seed", type=int, default=COMMITTED_SEED)
    parser.add_argument("--output", default=os.path.join(OUT, "data", "approx.bin"))
    options = parser.parse_args()
    if options.command == "exhaustive":
        raise SystemExit(not exhaustive(options.samples or 1 << 26))
    if options.command == "verify":
        raise SystemExit(not verify(options.seed, options.samples or 2000))
    content, records = data(options.seed, options.samples or 1)
    with open(options.output, "wb") as f:
        f.write(content)
    print(f"{records} records, {len(content)} bytes")


if __name__ == "__main__":
    main()
