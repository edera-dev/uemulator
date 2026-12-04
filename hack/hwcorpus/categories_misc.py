"""x87 and MMX snippets. Transcendentals (fsin, fpatan, f2xm1, ...) are left out: Intel and AMD
approximate them differently, so one vendor's result is no oracle for the other."""

from hwcorpus import Case, Flags, Rng, ARITH, DF, CF, PF, ZF, GPR_INDEX, SCRATCH, OVERRIDE_FCW

BASE_INDEX = GPR_INDEX["r15"]
# FSW condition codes; C0, C2 and C3 are undefined after most arithmetic (SDM vol. 1, 8.1.3.1).
C0, C1, C2, C3 = 0x100, 0x200, 0x400, 0x4000
FSW_IGNORE_SHIFT = 16


def fcw(rng):
    """Masked exceptions, with every precision and rounding control."""
    precision = rng.choice([0, 2, 3, 3, 3])
    rounding = rng.choice([0, 0, 1, 2, 3])
    return 0x3F | 0x40 | precision << 8 | rounding << 10


def x87_cases():
    rng = Rng(51)
    cases = []
    loads = [("fld dword ptr [r15 + {d}]", 4), ("fld qword ptr [r15 + {d}]", 8),
             ("fild word ptr [r15 + {d}]", 2), ("fild dword ptr [r15 + {d}]", 4),
             ("fild qword ptr [r15 + {d}]", 8), ("fld1", 0), ("fldz", 0), ("fldpi", 0),
             ("fldl2e", 0), ("fldl2t", 0), ("fldlg2", 0), ("fldln2", 0)]
    binary = ["fadd", "fsub", "fsubr", "fmul", "fdiv", "fdivr"]
    unary = ["fsqrt", "fabs", "fchs", "frndint", "fscale", "fprem", "fprem1", "fxtract",
             "fxch st(1)", "ftst", "fxam", "fdecstp\nfincstp"]
    stores = ["fst dword ptr [r15 + {d}]", "fst qword ptr [r15 + {d}]",
              "fstp tbyte ptr [r15 + {d}]\nfld tbyte ptr [r15 + {d}]",
              "fist word ptr [r15 + {d}]", "fist dword ptr [r15 + {d}]",
              "fistp qword ptr [r15 + {d}]\nfldz", "fisttp dword ptr [r15 + {d}]\nfldz",
              "fisttp qword ptr [r15 + {d}]\nfldz", "fbstp tbyte ptr [r15 + {d}]\nfldz",
              "fnstsw ax", "fnstcw word ptr [r15 + {d}]"]

    def disp():
        return rng.below(0x700) * 8

    for n in range(700):
        lines = []
        depth = 0
        ignore = 0
        for _ in range(rng.below(3) + 1):
            text, _size = rng.choice(loads)
            lines.append(text.format(d=disp()))
            depth += 1
        for _ in range(rng.below(4) + 1):
            pick = rng.below(10)
            if pick < 5 and depth >= 1:
                op = rng.choice(binary)
                form = rng.below(5)
                if form == 0:
                    lines.append(f"{op} dword ptr [r15 + {disp()}]")
                elif form == 1:
                    lines.append(f"{op} qword ptr [r15 + {disp()}]")
                elif form == 2:
                    lines.append(f"fi{op[1:]} {'word' if rng.chance(1, 2) else 'dword'} ptr [r15 + {disp()}]")
                elif form == 3 and depth >= 2:
                    lines.append(f"{op} st, st(1)" if rng.chance(1, 2) else f"{op}p st(1), st")
                    if "p " in lines[-1]:
                        depth -= 1
                else:
                    lines.append(f"{op} st, st(0)")
                ignore = C0 | C2 | C3
            elif pick < 8 and depth >= 1:
                op = rng.choice(unary)
                if op in ("fscale", "fprem", "fprem1", "fxch st(1)") and depth < 2:
                    continue
                if op == "fxtract":
                    depth += 1
                lines.append(op)
                ignore = 0 if op in ("ftst", "fxam", "fprem", "fprem1") else C0 | C2 | C3
                if op == "fxch st(1)":
                    ignore = C0 | C2 | C3
            elif depth >= 1:
                text = rng.choice(stores)
                lines.append(text.format(d=disp() + 0x4000))
                ignore = C0 | C2 | C3
            if depth >= 7:
                break
        cw = fcw(rng)
        flags = Flags()
        cases.append(Case("x87", "\n".join(lines), rng.next(), {BASE_INDEX: SCRATCH, OVERRIDE_FCW: cw},
                          flags.mask() | ignore << FSW_IGNORE_SHIFT))
    # comparisons into EFLAGS and the status word
    for op in ["fcomi st, st(1)", "fucomi st, st(1)", "fcomip st, st(1)", "fucomip st, st(1)",
               "fcom st(1)", "fucom st(1)", "fcompp", "fucompp", "ficom dword ptr [r15 + 64]",
               "fcom qword ptr [r15 + 72]"]:
        for _ in range(12):
            a, b = rng.below(0x700) * 8, rng.below(0x700) * 8
            width = rng.choice(["dword", "qword"])
            text = (f"fld {width} ptr [r15 + {a}]\nfld {width} ptr [r15 + {b}]\n{op}\nfnstsw ax")
            flags = Flags()
            flags.op(ARITH) if "comi" in op else None
            cases.append(Case("fcmp_" + op.split()[0], text, rng.next(),
                              {BASE_INDEX: SCRATCH, OVERRIDE_FCW: fcw(rng)}, flags.mask()))
    for cc in ["b", "e", "be", "u", "nb", "ne", "nbe", "nu"]:
        for _ in range(4):
            text = (f"fld qword ptr [r15 + {rng.below(0x700) * 8}]\nfld qword ptr [r15 + "
                    f"{rng.below(0x700) * 8}]\nfcmov{cc} st, st(1)")
            cases.append(Case(f"fcmov{cc}", text, rng.next(), {BASE_INDEX: SCRATCH},
                              ARITH | DF | (C0 | C2 | C3) << FSW_IGNORE_SHIFT))
    # stack overflow and underflow with masked invalid: the indefinite value is pushed
    for n in range(10):
        text = "\n".join(["fld1"] * (8 + rng.below(3)))
        cases.append(Case("stack_overflow", text, rng.next()))
        cases.append(Case("stack_underflow", "fld1\nfaddp\nfaddp", rng.next()))
    # BCD round trip and fbld of out-of-range digits
    for n in range(10):
        text = (f"fild qword ptr [r15 + {rng.below(0x700) * 8}]\nfbstp tbyte ptr [r15 + 0x5000]\n"
                "fbld tbyte ptr [r15 + 0x5000]")
        cases.append(Case("bcd", text, rng.next(), {BASE_INDEX: SCRATCH, OVERRIDE_FCW: fcw(rng)},
                          ARITH | DF | (C0 | C2 | C3) << FSW_IGNORE_SHIFT))
    return cases, []


def mmx_cases():
    """MMX shares the x87 registers: every MMX instruction sets TOP to 0 and tags all eight
    registers valid, and writes set the exponent field to all ones."""
    rng = Rng(52)
    cases = []
    ops = ("paddb paddw paddd paddq paddsb paddsw paddusb paddusw psubb psubw psubd psubq "
           "pmullw pmulhw pmulhuw pmuludq pmaddwd pavgb pavgw pminub pmaxub pminsw pmaxsw "
           "psadbw pcmpeqb pcmpgtw pand pandn por pxor packsswb packssdw packuswb punpcklbw "
           "punpckhdq psllw pslld psrlq psraw pshufb phaddw pmaddubsw pmulhrsw psignb "
           "pabsd").split()
    for op in ops:
        for _ in range(5):
            a, b = rng.below(8), rng.below(8)
            src = f"mm{b}" if rng.chance(1, 2) else f"qword ptr [r15 + {rng.below(0x700) * 8}]"
            text = (f"movq mm{a}, qword ptr [r15 + {rng.below(0x700) * 8}]\n"
                    f"movq mm{b}, qword ptr [r15 + {rng.below(0x700) * 8}]\n{op} mm{a}, {src}")
            if rng.chance(1, 3):
                text += f"\nmovq qword ptr [r15 + 0x6000], mm{a}\nemms"
            cases.append(Case(f"mmx_{op}", text, rng.next(), {BASE_INDEX: SCRATCH}))
    for op in ["pshufw mm0, mm1, {i}", "psllq mm2, {i}", "psrad mm3, {i}", "pinsrw mm1, eax, {j}",
               "pextrw ecx, mm2, {j}", "palignr mm1, mm2, {i}", "pmovmskb edx, mm3",
               "movd mm4, eax", "movd ecx, mm5", "movq rax, mm6", "cvtpi2ps xmm1, mm2",
               "cvtps2pi mm3, xmm4", "cvttpd2pi mm5, xmm6", "movq2dq xmm7, mm1",
               "movdq2q mm2, xmm3"]:
        for _ in range(4):
            text = (f"movq mm1, qword ptr [r15 + {rng.below(0x700) * 8}]\n"
                    f"movq mm2, qword ptr [r15 + {rng.below(0x700) * 8}]\n"
                    + op.format(i=rng.below(256), j=rng.below(4)))
            cases.append(Case("mmx_" + op.split()[0], text, rng.next(), {BASE_INDEX: SCRATCH}))
    # mixing: an x87 load after MMX, and MMX after x87 values
    for _ in range(20):
        text = ("fld qword ptr [r15 + 8]\nfld1\nmovq mm1, qword ptr [r15 + 16]\npaddd mm1, mm0\n"
                + ("emms\nfld1\n" if rng.chance(1, 2) else ""))
        cases.append(Case("mmx_x87_mix", text, rng.next(), {BASE_INDEX: SCRATCH + rng.below(0x100) * 8}))
    return cases, []


CATEGORIES = {
    "x87": ("x87 arithmetic, conversions, comparisons, BCD and stack faults under every "
            "precision and rounding control.", x87_cases),
    "mmx": ("MMX arithmetic and its aliasing of the x87 register stack.", mmx_cases),
}
