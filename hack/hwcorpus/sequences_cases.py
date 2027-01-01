"""What hunt found, minimised, and the families around it: the hand-kept part of the `sequences`
category. sequences.py adds random programs."""

from hwcorpus import (ARITH, DF, MODE_COMPAT32, MODE_USER64, OVERRIDE_MODE, SCRATCH,
                      Case)
from sequences_forms import C1_CODE, CODES, FIXED_TAIL, vector_forms

MODES = {"64": MODE_USER64, "32": MODE_COMPAT32}
STACK_MAP = 0x700000
# Past the end of scratch memory.
UNMAPPED = SCRATCH + 0x100000


def user(name, asm, mode="64", overrides=None, seed=1, flags_mask=ARITH | DF):
    if mode == "32":
        asm = ".code32\n" + asm
    return Case(name, asm, seed, {**(overrides or {}), OVERRIDE_MODE: MODES[mode]}, flags_mask)


# enter faults if a push at the new stack pointer would, whatever it wrote before.
ENTERS = ("enter 0, 0", "enter 1, 0", "enter 16, 0", "enter 240, 0", "enter 0xffff, 0", "enter 16, 1",
          ".byte 0x66\nenter 16, 0")


def enter_cases():
    cases = []
    for mode in MODES:
        for instruction in ENTERS:
            for offset in (4, 8, 0x10, 0x18, 0xf0):
                cases.append(user(f"enter_probe_{mode}",
                                  f"mov esp, {STACK_MAP + offset:#x}\n{instruction}", mode,
                                  {5: STACK_MAP + 0x80000}))
    return cases


# An unmasked x87 exception left by the fld: whatever uses an mm register reports it.
PENDING = f"""fninit
mov dword ptr [{SCRATCH + 0x20000:#x}], 0x37e
fldcw word ptr [{SCRATCH + 0x20000:#x}]
fld1
ffree st(1)
fld st(1)
"""
MMX = ("emms", "movq mm1, mm2", "movq mm1, [rdi]", "movq [rdi], mm1", "movd mm1, eax", "movd eax, mm1",
       "movntq [rdi], mm1", "paddq mm1, mm2", "pand mm1, [rdi]", "pmuludq mm1, [rdi]", "psllw mm4, 3",
       "punpcklbw mm1, mm2", "pshufw mm1, mm2, 0x1b", "pmovmskb eax, mm2", "pextrw eax, mm2, 1",
       "pinsrw mm1, eax, 2", "maskmovq mm1, mm2", "pshufb mm1, mm2", "pshufb mm1, [rdi]",
       "palignr mm1, mm2, 3", "pabsb mm1, mm2", "cvtpi2ps xmm1, mm2", "cvtpi2pd xmm1, mm2",
       "cvtpi2ps xmm1, [rdi]", "cvtpi2pd xmm1, [rdi]", "cvttps2pi mm1, xmm2", "cvttps2pi mm1, [rdi]",
       "cvtpd2pi mm1, xmm2", "movq2dq xmm1, mm2", "movdq2q mm1, xmm2")


def pending_cases():
    cases = []
    ignored = ARITH | DF | CODES
    for before in (PENDING, "fninit\nfld1\n"):
        kind = "pending" if before is PENDING else "entered"
        for instruction in MMX:
            cases.append(user(f"mmx_{kind}", before + instruction, "64",
                              {7: SCRATCH + 0x4000}, flags_mask=ignored))
    # An MMX instruction the JIT has already checked the x87 unit for, then the exception.
    cases.append(user("mmx_between", "paddb mm1, mm2\n" + PENDING + "paddb mm1, mm3",
                      flags_mask=ignored))
    return cases


KMOV = "mov rax, {:#x}\nkmovq k1, rax\n"


def bytes_line(code):
    return ".byte " + ", ".join(f"{byte:#04x}" for byte in code)


def suppressed_cases():
    """Masked memory operands that cannot be read or written: which instructions let the mask
    suppress the fault, and for which elements."""
    whole, partial, seen = [], [], set()
    for v in vector_forms(MODE_USER64):
        if v.space != "evex" or not v.memory or not v.maskable or v.vsib:
            continue
        if v.name.startswith(("vp4dp", "v4f", "vp2inter")):
            continue
        element = 8 if v.w else 4
        lanes = 1 << v.length
        # Nothing at all, or only bits past the last element.
        for bits in (0, ~0 << 16 * lanes // element & 2**64 - 1 if v.broadcast else 0):
            if (v.name, bits != 0) not in seen:
                seen.add((v.name, bits != 0))
                reg = 1 if 1 in v.regs else v.regs[0]
                whole.append((v, KMOV.format(bits) + bytes_line(
                    v.encode(reg, None, 3 if v.vvvvs != [0] else 0, 1, 0, FIXED_TAIL, 0, 1, 0,
                             bytes(v.immediate))), UNMAPPED + 0x800))
        repeats = "broadcast" in v.name and v.name[-2] == "x"
        if repeats:
            for before in (4, 8, 16):
                for bits in (0x3333, 0x1111, 0xcccc, 8, 0x100):
                    partial.append((v, KMOV.format(bits) + bytes_line(
                        v.encode(1, None, 0, 1, 0, b"\x07", 0, 1, 0, b"")), UNMAPPED - before))
    cases = []
    for kind, made in (("whole", whole), ("partial", partial)):
        for v, asm, address in made:
            cases.append(user(f"mask_{kind}_{v.map}_{v.op >> 4:x}", asm, "64", {15: address}, 3))
    return cases


def fault_cases():
    """Stores that fault partway: nothing is written, and CR2 is the first byte that is missing."""
    cases = []
    for mode, pointer in (("64", "rdi"), ("32", "edi")):
        for before, size in ((0, "ps"), (31, "ps"), (31, "pd")):
            cases.append(user(f"masked_store_{mode}", "vpcmpeqd ymm1, ymm1, ymm1\n"
                              f"vmaskmov{size} [{pointer}], ymm1, ymm2", mode, {7: UNMAPPED - before}))
        # A 256-bit load is one access: the missing upper half is reported before the lower half's
        # unmasked exceptions, and for the quadword that vmovddup drops too.
        for before in (5, 16, 24):
            for instruction in ("vmovddup", "vsqrtpd"):
                cases.append(user(f"whole_load_{mode}", f"{instruction} ymm1, [{pointer}]", mode,
                                  {7: UNMAPPED - before, 17: 0}))
        for before in (1, 3, 5, 13):
            for instruction in ("vextractf32x4 xmmword ptr [{}], ymm2, 1",
                                "vextracti64x2 xmmword ptr [{}], ymm2, 0", "vpmovsqd qword ptr [{}], xmm2",
                                "vmovdqu16 [{}], xmm2", "vpscatterdd [{} + xmm3] {{{{k1}}}}, xmm2"):
                setup = "kxnorw k1, k1, k1\nvpxor xmm3, xmm3, xmm3\n" if "scatter" in instruction else ""
                cases.append(user(f"split_store_{mode}", setup + instruction.format(pointer).replace(
                    "{{", "{").replace("}}", "}"), mode, {7: UNMAPPED - before}))
        # W1 is ignored in 32-bit code: the lengths are eax and edx, not rax and rdx.
        for opcode in (0x60, 0x61):
            cases.append(user(f"string_lengths_{mode}",
                              f".byte 0xc4, 0xe3, 0xf9, {opcode:#x}, 0xea, 0xb4", mode,
                              {0: 5, 1: 0, 2: 0xffffffff}))
    # An unmasked denormal operand (or division by zero) stops the instruction before it rounds.
    for control in (0x37d, 0xb7d, 0x37b):
        for instruction in ("fdiv", "fadd", "fmul", "fsubr"):
            cases.append(user("x87_before_rounding", f"""fninit
mov dword ptr [rdi], {control:#x}
fldpi
fldcw word ptr [rdi]
mov dword ptr [rdi], {0 if control == 0x37b else 3}
{instruction} dword ptr [rdi]""", overrides={7: SCRATCH + 0x4000}, flags_mask=ARITH | DF | CODES & ~C1_CODE))
    # fld st(i) of an empty register onto a full stack: C1 says underflow, not overflow.
    for empty, source in ((0, 0), (3, 3), (3, 2), (7, 7), (7, 1)):
        cases.append(user("x87_load_empty", "fninit\n" + "fldz\n" * 8 +
                          f"ffree st({empty})\nfld st({source})",
                          flags_mask=ARITH | DF | CODES & ~C1_CODE))
    # The sum raises its exceptions (a denormal product here) though no lane receives it.
    for selector in (0x10, 0x9c, 0x9f):
        cases.append(user("dot_product_nowhere", f"""mov rax, 0x98cd4f0fa18b9ecd
movq xmm6, rax
dppd xmm6, xmm6, {selector:#x}""", overrides={17: 0x5f80}))
    return cases


def kept_cases():
    return fault_cases() + enter_cases() + pending_cases() + suppressed_cases()


def x87_cases():
    """Found after the processor under sequences.bin had changed, so kept in a file of their own."""
    cases = []
    for instruction in ("fxtract", "fptan", "fsincos"):
        cases.append(user("x87_replace_empty", "fninit\n" + "fldz\n" * 8 + f"ffree st(0)\n{instruction}",
                          flags_mask=ARITH | DF | CODES & ~C1_CODE))
    # An unmasked overflow or underflow that moving the exponent by 24576 does not bring back into
    # range is infinity or zero in every rounding mode.
    for count in (30000, 50000, -30000, -50000):
        for control in (0x377, 0x777, 0xb77, 0xf77, 0x36f, 0x76f, 0xb6f, 0xf6f):
            cases.append(user("x87_scale", f"""fninit
mov dword ptr [rdi], {count}
fild dword ptr [rdi]
fldpi
mov dword ptr [rdi], {control:#x}
fldcw word ptr [rdi]
fscale""", overrides={7: SCRATCH + 0x4000}, flags_mask=ARITH | DF | CODES & ~C1_CODE))
    return cases
