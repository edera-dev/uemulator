"""The litmus tests litmus.py records.

An operation is a word and its operands: W4 x 1 stores the dword 1 to x, R4 a x loads a dword into
the register a, NT4 a non-temporal store, X4 a x 1 exchanges, A4.lock a x 1 a locked xadd,
C4.lock a x 0 1 a locked cmpxchg expecting 0, S8x32 x 1 a rep stosq of 32 elements, M1x256 x s a
rep movsb from s; MF, SF, LF, CPUID and STACKLOCK are mfence, sfence, lfence, cpuid and a locked
instruction on the stack; FL, FO, WB and PW flush, write back or prefetch a line. A suffix picks the
instruction (R16.aps is vmovaps); *1 is the byte 1 all over. x, y, z are in cache lines of their own.

The names are the literature's: SB store buffering, MP message passing, LB load buffering, S, R,
2+2W, and with more processors WRC, RWC, ISA2 and IRIW."""

import itertools

BARRIERS = ["", "MF; ", "STACKLOCK; ", "SF; ", "LF; ", "CPUID; "]
BARRIER_NAMES = {"": "po", "MF; ": "mfence", "STACKLOCK; ": "lock", "SF; ": "sfence",
                 "LF; ": "lfence", "CPUID; ": "cpuid"}


def test(name, *threads, **options):
    return {"name": name, "threads": threads, **options}


def two_by_two():
    """Every program of two processors with two dword accesses each to two places, but for swapping
    the processors or the places: all the critical cycles of two processors and all the coherence
    shapes at once."""
    tests, seen = [], set()
    accesses = [(kind, place) for kind in "WR" for place in "xy"]
    pairs = list(itertools.product(accesses, repeat=2))
    for program in itertools.product(pairs, repeat=2):
        def renamed(threads, places):
            return tuple(tuple((kind, places[place]) for kind, place in thread) for thread in threads)
        same = [renamed(threads, places) for threads in (program, program[::-1])
                for places in ({"x": "x", "y": "y"}, {"x": "y", "y": "x"})]
        canonical = min(same)
        if canonical in seen:
            continue
        seen.add(canonical)
        shared = [place for place in "xy"
                  if all(any(place == p for _, p in thread) for thread in canonical)
                  and any(("W", place) in thread for thread in canonical)]
        if not shared:
            continue
        value, register, threads = 0, 0, []
        for thread in canonical:
            text = []
            for kind, place in thread:
                if kind == "W":
                    value += 1
                    text.append(f"W4 {place} {value}")
                else:
                    text.append(f"R4 {'abcd'[register]} {place}")
                    register += 1
            threads.append("; ".join(text))
        name = "2x2/" + "+".join("".join(kind + place for kind, place in thread) for thread in canonical)
        tests.append(test(name, *threads))
    return tests


def fenced():
    """The two-processor cycles with each barrier on each side, and with the stores locked."""
    shapes = {
        "SB": ("W4 x 1; {}R4 a y", "W4 y 1; {}R4 b x"),
        "MP": ("W4 x 1; {}W4 y 1", "R4 a y; {}R4 b x"),
        "LB": ("R4 a x; {}W4 y 1", "R4 b y; {}W4 x 1"),
        "S": ("W4 x 2; {}W4 y 1", "R4 a y; {}W4 x 1"),
        "R": ("W4 x 1; {}W4 y 1", "W4 y 2; {}R4 a x"),
        "2+2W": ("W4 x 1; {}W4 y 2", "W4 y 1; {}W4 x 2"),
    }
    tests = []
    for shape, (first, second) in shapes.items():
        for one in BARRIERS:
            for other in BARRIERS:
                # Both the same, or one alone.
                if one != other and one and other or one == other == "":
                    continue
                if shape not in ("SB", "MP", "R") and "CPUID; " in (one, other):
                    continue
                tests.append(test(f"{shape}+{BARRIER_NAMES[one]}+{BARRIER_NAMES[other]}",
                                  first.format(one), second.format(other)))
        locked = [text.format("").replace("W4 x", "X4 {r} x").replace("W4 y", "X4 {r} y")
                  for text in (first, second)]
        for thread, text in enumerate(locked):
            for name in ("e", "f"):
                text = text.replace("{r}", name, 1)
            locked[thread] = text
        tests.append(test(f"{shape}+xchg", *locked))
    sb = "W4 {0} 1; {2}R4 {3} {1}"
    for name, barrier in (("add", "A4.lock p{} p 0; "), ("cmpxchg-fails", "C4.lock p{} p 9 1; "),
                          ("xchg-own", "X4 p{} {} 1; "), ("plain-add", "A4.plain p{} p 0; "),
                          ("clflush", "FL {}; "), ("clflushopt", "FO {}; "), ("clwb", "WB {}; "),
                          ("clflush-other", "FL {}; "), ("clflush-lfence", "FL {}; LF; "),
                          ("prefetchw", "PW {}; ")):
        threads = []
        for me, other, n in (("x", "y", 0), ("y", "x", 1)):
            if barrier.startswith(("A4", "C4")):
                here = barrier.format(n).replace(" p ", f" {'zq'[n]} ")
            elif barrier.startswith("X4"):
                here = barrier.format(n, me)
            else:
                here = barrier.format(other if name == "clflush-other" else me)
            threads.append(sb.format(me, other, here, "ab"[n]))
        tests.append(test(f"SB+{name}", *threads))
    # One place and a barrier on it on one side only is not enough.
    tests.append(test("SB+xchg+po", "X4 e x 1; R4 a y", "W4 y 1; R4 b x"))
    tests.append(test("SB+xadd+cmpxchg", "A4.lock e x 1; R4 a y", "C4.lock f y 0 1; R4 b x"))
    return tests


def more_processors():
    tests = []
    for name, barrier in (("po", ""), ("mfence", "MF; "), ("lock", "STACKLOCK; "), ("lfence", "LF; ")):
        tests += [
            test(f"WRC+{name}", "W4 x 1", f"R4 a x; {barrier}W4 y 1", f"R4 b y; {barrier}R4 c x"),
            test(f"RWC+{name}", "W4 x 1", f"R4 a x; {barrier}R4 b y", f"W4 y 1; {barrier}R4 c x"),
            test(f"ISA2+{name}", f"W4 x 1; {barrier}W4 y 1", f"R4 a y; {barrier}W4 z 1",
                 f"R4 b z; {barrier}R4 c x"),
            test(f"W+RWC+{name}", f"W4 x 1; {barrier}W4 y 1", f"R4 a y; {barrier}R4 b z",
                 f"W4 z 1; {barrier}R4 c x"),
            test(f"WWC+{name}", "W4 x 2", f"R4 a x; {barrier}W4 y 1", f"R4 b y; {barrier}W4 x 1"),
            test(f"3.SB+{name}", f"W4 x 1; {barrier}R4 a y", f"W4 y 1; {barrier}R4 b z",
                 f"W4 z 1; {barrier}R4 c x"),
            test(f"3.LB+{name}", f"R4 a x; {barrier}W4 y 1", f"R4 b y; {barrier}W4 z 1",
                 f"R4 c z; {barrier}W4 x 1"),
            test(f"3.2W+{name}", f"W4 x 1; {barrier}W4 y 2", f"W4 y 1; {barrier}W4 z 2",
                 f"W4 z 1; {barrier}W4 x 2"),
            test(f"IRIW+{name}", "W4 x 1", "W4 y 1", f"R4 a x; {barrier}R4 b y", f"R4 c y; {barrier}R4 d x"),
        ]
    tests += [
        test("RWC+po+mfence", "W4 x 1", "R4 a x; R4 b y", "W4 y 1; MF; R4 c x"),
        test("IRIW+xchg", "X4 e x 1", "X4 f y 1", "R4 a x; R4 b y", "R4 c y; R4 d x"),
        test("IRIW+locked-reads", "W4 x 1", "W4 y 1", "A4.lock a x 0; A4.lock b y 0",
             "A4.lock c y 0; A4.lock d x 0"),
        test("IRIW+one-line", "W4 x 1", "W4 x+4 1", "R4 a x; R4 b x+4", "R4 c x+4; R4 d x"),
        test("IRIW+bytes", "W1 x 1", "W1 x+1 1", "R1 a x; R1 b x+1", "R1 c x+1; R1 d x"),
        test("CoRR2", "W4 x 1", "W4 x 2", "R4 a x; R4 b x", "R4 c x; R4 d x",
             about="everybody sees the stores to one place in one order"),
        test("CoRR2+halves", "W2 x 1", "W2 x+2 1", "R4 a x", "R4 b x",
             about="two loads that each see both places cannot disagree about which came first"),
        test("MP3+chain", "W4 x 1; W4 y 1; W4 z 1", "R4 a z; R4 b y; R4 c x"),
        test("LB+xchg+ring", "X4 a x 1", "X4 b x 2", "X4 c x 3",
             about="locked instructions on one place are in one order"),
    ]
    return tests


def forwarding():
    """A processor's own stores, seen early by itself: same size, part of the store, and more than
    the store has, where the rest has to come from the cache."""
    tests = [
        test("n5", "W4 x 1; R4 a x", "W4 x 2; R4 b x", about="x86-TSO paper"),
        test("n6", "W4 x 1; R4 a x; R4 b y", "W4 y 2; W4 x 2",
             about="x86-TSO paper: the first reads its own x=1 and y=0, though x=1 is last in memory"),
        test("n7", "W4 x 1; R4 a x; R4 b y", "W4 y 1", "R4 c y; R4 d x", about="x86-TSO paper"),
        test("SB+rfi", "W4 x 1; R4 a x; R4 b y", "W4 y 1; R4 c y; R4 d x",
             about="SDM vol. 3, 9.2.3.5: each sees its own store before the other's"),
        test("SB+rfi+mfence", "W4 x 1; MF; R4 a x; R4 b y", "W4 y 1; MF; R4 c y; R4 d x"),
        test("SB+xchg-rfi", "X4 e x 1; R4 a x; R4 b y", "X4 f y 1; R4 c y; R4 d x"),
        test("two-stores-forwarded", "W4 x 1; W4 x 2; R4 a x", "R4 b x; R4 c x; R4 d x"),
        test("own-store-then-other", "W4 x 1; R4 a x; R4 b x", "W4 x 2"),
    ]
    shapes = [
        # (name, store, load of the same place)
        ("low-byte", "W4 {} 1", "R1 {} {}"),
        ("low-half", "W8 {} *1", "R4 {} {}"),
        ("wider", "W1 {} 1", "R4 {} {}"),
        ("wider8", "W4 {} 1", "R8 {} {}"),
        ("wider16", "W8 {} *1", "R16.ups {} {}"),
        ("vector-to-qword", "W16.aps {} *1", "R8 {} {}"),
        ("high-half", "W8 {} *1", "R4 {} {}+4"),
        ("middle", "W8 {} *1", "R2 {} {}+3"),
        ("high-lane", "W32.aps {} *1", "R16.aps {} {}+16"),
        ("vector-in-vector", "W16.aps {} *1", "R32.aps {} {}"),
    ]
    for name, store, load in shapes:
        layout = {"x": 64, "y": 64}
        tests.append(test(f"SB+forward-{name}",
                          f"{store.format('x')}; {load.format('a', 'x')}; R4 b y",
                          f"{store.format('y')}; {load.format('c', 'y')}; R4 d x", layout=layout))
    for name, first, second, load in (
            ("two-halves", "W4 {} 1", "W4 {}+4 1", "R8 {} {}"),
            ("two-bytes", "W1 {} 1", "W1 {}+1 1", "R2 {} {}"),
            ("byte-over-dword", "W4 {} *1", "W1 {}+1 2", "R4 {} {}"),
            ("dword-over-byte", "W1 {}+1 2", "W4 {} *1", "R4 {} {}")):
        tests.append(test(f"SB+gather-{name}",
                          f"{first.format('x')}; {second.format('x')}; {load.format('a', 'x')}; R4 b y",
                          f"{first.format('y')}; {second.format('y')}; {load.format('c', 'y')}; R4 d x"))
    # Each processor stores its own half and loads both: a load that takes one half from its buffer
    # and the other from memory lets both miss the other's store.
    for size, unit in ((2, 1), (4, 2), (8, 4), (16, 8)):
        value = "*1" if unit == 8 else "1"
        load = f"R{size}.aps" if size == 16 else f"R{size}"
        tests.append(test(f"halves{size}", f"W{unit} x {value}; {load} a x",
                          f"W{unit} x+{unit} {value}; {load} b x", layout={"x": 64},
                          about="each stores one half and loads both"))
        tests.append(test(f"halves{size}+mfence", f"W{unit} x {value}; MF; {load} a x",
                          f"W{unit} x+{unit} {value}; MF; {load} b x", layout={"x": 64}))
    return tests


def mixed_sizes():
    line = {"x": 64}
    return [
        test("MP+one-line", "W4 x 1; W4 x+4 1", "R4 a x+4; R4 b x", layout=line),
        test("MP+one-line-far", "W4 x 1; W4 x+60 1", "R4 a x+60; R4 b x", layout=line),
        test("SB+one-line", "W4 x 1; R4 a x+4", "W4 x+4 1; R4 b x", layout=line),
        test("SB+one-qword-bytes", "W1 x 1; R1 a x+1", "W1 x+1 1; R1 b x", layout=line),
        test("LB+one-line", "R4 a x; W4 x+4 1", "R4 b x+4; W4 x 1", layout=line),
        test("2+2W+one-line", "W4 x 1; W4 x+4 2", "W4 x+4 1; W4 x 2", layout=line),
        test("MP+wide-store", "W8 x *1", "R4 a x+4; R4 b x", layout=line),
        test("MP+wide-store-down", "W8 x *1", "R4 a x; R4 b x+4", layout=line),
        test("MP+wide-load", "W4 x 1; W4 x+4 1", "R8 a x", layout=line,
             about="the load never has the second store without the first"),
        test("MP+vector-load", "W8 x *1; W8 x+8 *1", "R16.aps a x", layout=line),
        test("MP+ymm-load", "W8 x *1; W8 x+24 *1", "R32.aps a x", layout=line,
             about="the first store may be missed only if the load is several accesses"),
        test("MP+zmm-store", "W64.aps x *1", "R8 a x+56; R8 b x", layout=line),
        test("MP+zmm-store-down", "W64.aps x *1", "R8 a x; R8 b x+56", layout=line),
        test("MP+ymm-store", "W32.aps x *1", "R8 a x+24; R8 b x", layout=line),
        test("MP+ymm-store-down", "W32.aps x *1", "R8 a x; R8 b x+24", layout=line),
        test("MP+xmm-data", "W16.ups x *1; W4 y 1", "R4 a y; R16.ups b x", layout={"x": 64, "y": 64}),
        test("MP+zmm-data", "W64.ups x *1; W4 y 1", "R4 a y; R8 b x; R8 c x+56", layout={"x": 64, "y": 64}),
        test("SB+xmm", "W16.ups x *1; R8 a y", "W16.ups y *1; R8 b x", layout={"x": 64, "y": 64}),
        test("SB+xmm+mfence", "W16.ups x *1; MF; R8 a y", "W16.ups y *1; MF; R8 b x",
             layout={"x": 64, "y": 64}),
        test("SB+x87", "W8.fistp x *1; R8.fild a y", "W8.fistp y *1; R8.fild b x"),
        test("SB+push", "W8.push x 1; R8 a y", "W8.push y 1; R8 b x"),
        test("MP+push+pop", "W8 x 1; W8.push y 1", "R8.pop a y; R8 b x"),
        test("MP+stosd", "W4.stos x 1; W4 y 1", "R4 a y; R4 b x"),
        # A misaligned store and a load of its two halves in either order.
        test("MP+line-crossing-store", "W8 x+60 *1", "R4 a x+64; R4 b x+60", layout={"x": 128}),
        test("MP+line-crossing-store-down", "W8 x+60 *1", "R4 a x+60; R4 b x+64", layout={"x": 128}),
        test("MP+line-crossing-data", "W8 x+60 *1; W4 y 1", "R4 a y; R8 b x+60", layout={"x": 128, "y": 8}),
    ]


def streaming():
    """Non-temporal stores and what orders them, and cache line flushes, which order nothing that
    another processor can see."""
    big = {"x": 64, "y": 64}
    tests = []
    for name, between in (("po", ""), ("sfence", "SF; "), ("mfence", "MF; "), ("lock", "STACKLOCK; "),
                          ("lfence", "LF; "), ("cpuid", "CPUID; ")):
        tests += [
            test(f"MP+movnti+{name}", f"NT4 x 1; {between}W4 y 1", "R4 a y; R4 b x"),
            test(f"MP+movnti-flag+{name}", f"W4 x 1; {between}NT4 y 1", "R4 a y; R4 b x"),
            test(f"MP+movnti-both+{name}", f"NT4 x 1; {between}NT4 y 1", "R4 a y; R4 b x"),
            test(f"SB+movnti+{name}", f"NT4 x 1; {between}R4 a y", f"NT4 y 1; {between}R4 b x"),
        ]
    tests += [
        test("MP+movnti+xchg", "NT4 x 1; X4 e y 1", "R4 a y; R4 b x"),
        test("MP+movnti+same-line", "NT4 x 1; W4 x+8 1", "R4 a x+8; R4 b x", layout={"x": 64}),
        test("MP+movntdq", "NT16 x *1; W4 y 1", "R4 a y; R8 b x", layout=big),
        test("MP+movntdq+sfence", "NT16 x *1; SF; W4 y 1", "R4 a y; R8 b x", layout=big),
        test("MP+vmovntdq-zmm", "NT64 x *1; W4 y 1", "R4 a y; R8 b x; R8 c x+56", layout=big),
        test("MP+vmovntdq-zmm+sfence", "NT64 x *1; SF; W4 y 1", "R4 a y; R8 b x; R8 c x+56", layout=big),
        test("MP+maskmovdqu", "NT16.maskmov x *1; W4 y 1", "R4 a y; R2 b x", layout=big),
        test("MP+maskmovdqu+sfence", "NT16.maskmov x *1; SF; W4 y 1", "R4 a y; R2 b x", layout=big),
        test("MP+movdiri", "NT4.direct x 1; W4 y 1", "R4 a y; R4 b x"),
        test("MP+movdiri+sfence", "NT4.direct x 1; SF; W4 y 1", "R4 a y; R4 b x"),
        test("MP+movdir64b", "NT64.direct x *1; W4 y 1", "R4 a y; R8 b x; R8 c x+56", layout=big),
        test("MP+movdir64b+sfence", "NT64.direct x *1; SF; W4 y 1", "R4 a y; R8 b x; R8 c x+56", layout=big),
        test("movdir64b-halves", "NT64.direct x *1", "R8 a x+56; R8 b x", layout={"x": 64}),
        test("CoWW+movnti-then-mov", "NT4 x 1; W4 x 2", "R4 a x; R4 b x"),
        test("CoWW+mov-then-movnti", "W4 x 1; NT4 x 2", "R4 a x; R4 b x"),
        test("CoWW+movnti-twice", "NT4 x 1; NT4 x 2", "R4 a x; R4 b x"),
        test("movnti-forwarded", "NT4 x 1; R4 a x; R4 b y", "NT4 y 1; R4 c y; R4 d x"),
        test("2+2W+movnti", "NT4 x 1; NT4 y 2", "NT4 y 1; NT4 x 2"),
        test("MP+movntdqa-load", "W8 x *1; W4 y 1", "R4 a y; R16.ntdqa b x", layout=big),
        test("IRIW+movnti", "NT4 x 1", "NT4 y 1", "R4 a x; R4 b y", "R4 c y; R4 d x"),
    ]
    for name, flush in (("clflush", "FL"), ("clflushopt", "FO"), ("clwb", "WB")):
        tests += [
            test(f"MP+{name}-data", f"W4 x 1; {flush} x; W4 y 1", "R4 a y; R4 b x"),
            test(f"MP+{name}-reader", "W4 x 1; W4 y 1", f"R4 a y; {flush} x; R4 b x"),
            test(f"MP+{name}-both-lines", f"{flush} x; {flush} y; W4 x 1; W4 y 1", "R4 a y; R4 b x"),
            test(f"CoRR+{name}", "W4 x 1; W4 x 2", f"R4 a x; {flush} x; R4 b x"),
            test(f"S+{name}", f"W4 x 2; {flush} x; W4 y 1", "R4 a y; W4 x 1"),
        ]
    return tests


def strings():
    """rep stos and rep movs: long enough for the fast microcode, seen from another processor."""
    region = {"x": 256, "y": 8}
    source = {"x": 256, "y": 8, "s": 256}
    init = {"s": "*1"}
    tests = []
    for name, op in (("stosb", "S1x256 x 1"), ("stosd", "S4x64 x *1"), ("stosq", "S8x32 x *1"),
                     ("stosq-down", "S8x32.down x *1"),
                     ("movsb", "M1x256 x s"), ("movsd", "M4x64 x s"), ("movsq", "M8x32 x s"),
                     ("movsb-down", "M1x256.down x s"), ("stosq-short", "S8x3 x *1")):
        moves = "s" in op.split()
        options = {"layout": source if moves else region, "init": init if moves else None, "final": []}
        size = op[1]
        last = {"stosq-short": 16}.get(name, 256 - int(size))
        first, far = (last, 0) if "down" in name else (0, last)
        tests += [
            test(f"rep-{name}+inside", op, f"R{size} a x+{far}; R{size} b x+{first}",
                 about="the last element stored, then the first", **options),
            test(f"rep-{name}+then-store", f"{op}; W4 y 1", f"R4 a y; R{size} b x+{first}; R{size} c x+{far}",
                 about="no later store before the string's", **options),
            test(f"store-then-rep-{name}", f"W4 y 1; {op}", f"R{size} a x+{first}; R4 b y",
                 about="nor the string's before an earlier one", **options),
        ]
    tests += [
        test("rep-stosq-twice", "S8x16 x *1; S8x16 x+128 *1", "R8 a x+248; R8 b x", layout=region, final=[],
             about="two string instructions stay in order"),
        test("SB+rep-stosb", "S1x64 x 1; R1 a y", "S1x64 y 1; R1 b x", layout={"x": 64, "y": 64}, final=[]),
        test("rep-stosb-pair", "S1x64 x 1", "R2 a x+8", layout={"x": 64}, final=[],
             about="a word load over two byte elements"),
        test("rep-movsb-pair", "M1x64 x s", "R2 a x+8", layout={"x": 64, "s": 64}, init=init, final=[]),
        test("rep-stosb+sfence", "S1x256 x 1; SF; W4 y 1", "R4 a y; R1 b x; R1 c x+255", layout=region, final=[]),
    ]
    return tests


# Offsets, in a pair of pages, of an access of `size` bytes: aligned, misaligned within a quadword,
# across a quadword, across 16 bytes, across a cache line and across a page.
def offsets(size):
    yield "aligned", 4096
    if size < 8:
        yield "in-qword", 4096 + 1
    if size <= 8:
        yield "over-qword", 4096 + 8 - size // 2
    if size <= 16:
        yield "over-16", 4096 + 16 - (8 if size == 16 else size // 2)
        yield "over-16-odd", 4096 + 16 - 1
    if size > 16:
        yield "by-8", 4096 + 8
    yield "over-line", 4096 + 64 - size // 2
    yield "over-page", 4096 - size // 2


def atomicity():
    """One store and one load of the same bytes: old, new, or torn. And two stores: whose is last."""
    tests = []
    forms = [(2, "", ""), (4, "", ""), (8, "", ""), (8, ".movq", ".movq"), (8, ".mmx", ".mmx"),
             (8, ".fistp", ".fild"), (16, ".aps", ".aps"), (16, ".dqa", ".dqa"), (16, ".ups", ".ups"),
             (16, ".sse", ".sse"), (16, ".zdqa", ".zdqa"), (32, ".aps", ".aps"), (32, ".ups", ".ups"),
             (64, ".ups", ".ups")]
    needs_alignment = (".aps", ".dqa", ".sse", ".zdqa")
    for size, store, load in forms:
        for place, at in offsets(size):
            if place != "aligned" and store in needs_alignment:
                continue
            if store in (".movq", ".mmx", ".fistp") and place not in ("aligned", "over-qword", "over-line"):
                continue
            if size == 64 and place != "aligned":
                continue
            layout = {"x": (at, size)}
            name = f"atomic{size}{store}/{place}"
            tests.append(test(name, f"W{size}{store} x *1", f"R{size}{load} a x", layout=layout, final=[]))
            if store in ("", ".aps", ".ups") and size <= 32:
                tests.append(test(f"last-store{size}{store}/{place}", f"W{size}{store} x *1",
                                  f"W{size}{store} x *2", layout=layout))
    # Two loads of a wide vector store: a line that moves whole shows it whole.
    tests.append(test("atomic16-store-by-halves", "W16.aps x *1", "R8 a x; R8 b x+8", layout={"x": 64}))
    tests.append(test("atomic16-store-by-halves-down", "W16.aps x *1", "R8 a x+8; R8 b x", layout={"x": 64}))
    return tests


def locked():
    """Read-modify-writes: a locked one is one step wherever its operand lies, even across cache
    lines and pages, and against plain stores and loads; an unlocked one is a load and a store."""
    tests = []
    for size in (1, 2, 4, 8):
        for place, at in offsets(size):
            if size == 1 and place != "aligned":
                continue
            layout = {"x": (at, size)}
            tests.append(test(f"lock-xadd{size}/{place}", f"A{size}.lock a x 1", f"A{size}.lock b x 1",
                              layout=layout))
            if place in ("aligned", "over-line", "over-page") and size > 1:
                tests.append(test(f"xchg{size}/{place}", f"X{size} a x *1", f"X{size} b x *2", layout=layout))
                tests.append(test(f"lock-xadd{size}-against-store/{place}", f"A{size}.lock a x 1",
                                  f"W{size} x *3", layout=layout))
                tests.append(test(f"lock-xadd{size}-against-load/{place}", f"X{size} a x *1",
                                  f"R{size} b x", layout=layout, final=[]))
    for size in (4, 8, 16):
        layout = {"x": (4096, size)}
        tests.append(test(f"lock-cmpxchg{size}-race", f"C{size}.lock a x 0 *1", f"C{size}.lock b x 0 *2",
                          layout=layout, about="exactly one finds the zero"))
        load = f"R{size}.aps" if size == 16 else f"R{size}"
        store = f"W{size}.aps" if size == 16 else f"W{size}"
        tests.append(test(f"lock-cmpxchg{size}-against-load", f"C{size}.lock a x 0 *1", f"{load} b x",
                          layout=layout, final=[]))
        tests.append(test(f"lock-cmpxchg{size}-against-store", f"C{size}.lock a x 0 *1", f"{store} x *2",
                          layout=layout))
    tests += [
        test("xadd-unlocked", "A4.plain a x 1", "A4.plain b x 1", about="an update can get lost"),
        test("cmpxchg-unlocked", "C4.plain a x 0 1", "C4.plain b x 0 2"),
        test("xadd-unlocked-against-locked", "A4.plain a x 1", "A4.lock b x 1"),
        test("lock-xadd-three", "A4.lock a x 1", "A4.lock b x 1", "A4.lock c x 1"),
        test("lock-xadd-four-over-line", *(f"A4.lock {name} x 1" for name in "abcd"),
             layout={"x": (4096 + 62, 4)}),
        test("lock-bytes-of-one-dword", "A1.lock a x 1", "A1.lock b x+1 1", "A4.lock c x 65536",
             layout={"x": (4096, 4)}),
        test("SB+split-lock", "W4 x 1; A4.lock e z+126 1; R4 a y", "W4 y 1; A4.lock f z+126 1; R4 b x",
             layout={"x": 8, "y": 8, "z": 256}),
    ]
    return tests


FAMILIES = [two_by_two, fenced, more_processors, forwarding, mixed_sizes, streaming, strings, atomicity,
            locked]


def all_tests():
    for family in FAMILIES:
        for description in family():
            yield description
