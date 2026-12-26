"""The encodings of rcpps, rsqrtps, vrcp14 and vrsqrt14 that the sweeps leave out because their
results are approximations: register, memory and broadcast sources, scalar merges, masking and
zeroing. The inputs are those whose result the manuals define exactly (zeros, infinities, NaNs,
negative operands of a square root, denormals of the 12-bit ones, powers of two of the 14-bit ones),
so everything is compared; approx.py has the inputs between them."""

from hwcorpus import ARITH, Case, DF, OVERRIDE_MXCSR, Rng

SPECIAL_SINGLES = [0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC01234, 0xFFC00001, 0x7F800001, 0xFFBFFFFF]
# Treated as zeros by the 12-bit instructions, whatever MXCSR says.
DENORMAL_SINGLES = [0x00000001, 0x807FFFFF]
POWER_SINGLES = [0x3F800000, 0x40800000, 0x3E800000, 0x01000000, 0x7E000000]
SPECIAL_DOUBLES = [0x0, 1 << 63, 0x7FF << 52, 0xFFF << 52, 0x7FF8000000001234, 0xFFF8000000000001, 0x7FF0000000000001]
POWER_DOUBLES = [0x3FF << 52, 0x401 << 52, 0x3FD << 52, 0x010 << 52, 0x7EF << 52]
# rsqrt14 of an even power of two only
EVEN_POWER_SINGLES = [0x3F800000, 0x40800000, 0x3E800000, 0x01800000]
EVEN_POWER_DOUBLES = [0x3FF << 52, 0x401 << 52, 0x3FD << 52, 0x011 << 52]
# The 14-bit ones follow MXCSR: a denormal operand, and an operand whose result is one.
TINY_SINGLES = [0x00400000, 0x80200000, 0x7F000000, 0xFF000000]
TINY_ROOT_SINGLES = [0x00200000, 0x00000002]
TINY_DOUBLES = [1 << 51, 1 << 63 | 1 << 50, 0x7FE << 52, 0xFFE << 52]
TINY_ROOT_DOUBLES = [1 << 50, 1 << 48]
MXCSR_DEFAULT, MXCSR_DAZ, MXCSR_FTZ, MXCSR_ROUND_UP = 0x1F80, 1 << 6, 1 << 15, 2 << 13
REGISTERS = {128: "xmm", 256: "ymm", 512: "zmm"}
POINTERS = {4: "dword", 8: "qword", 16: "xmmword", 32: "ymmword", 64: "zmmword"}


def table(rng, values, element):
    directive = ".long" if element == 4 else ".quad"
    lines = ", ".join(hex(rng.choice(values)) for _ in range(64 // element))
    return f"\nhlt\n.balign 64\n{{L}}table: {directive} {lines}"


def cases():
    rng = Rng(0xA99F)
    made = []

    def add(name, operands, values, element, mxcsr=MXCSR_DEFAULT):
        """{source} in the operands is the table, or a register loaded from it."""
        made.append(Case(name, f"vmovdqu64 zmm7, zmmword ptr [rip + {{L}}table]\n{name} {operands}"
                         + table(rng, values, element), rng.next(),
                         {} if mxcsr == MXCSR_DEFAULT else {OVERRIDE_MXCSR: mxcsr}, ARITH | DF))

    def memory(size):
        return f"{POINTERS[size]} ptr [rip + {{L}}table]"

    for name in ("rcpps", "rsqrtps"):
        values = SPECIAL_SINGLES + DENORMAL_SINGLES
        for _ in range(2):
            add(name, "xmm1, xmm7", values, 4)
            add(name, f"xmm1, {memory(16)}", values, 4)
            for bits in (128, 256):
                add("v" + name, f"{REGISTERS[bits]}1, {REGISTERS[bits]}7", values, 4)
                add("v" + name, f"{REGISTERS[bits]}9, {memory(bits // 8)}", values, 4)
        scalar = name.replace("ps", "ss")
        for _ in range(3):
            add(scalar, "xmm1, xmm7", values, 4)
            add(scalar, f"xmm1, {memory(4)}", values, 4)
            add("v" + scalar, "xmm1, xmm2, xmm7", values, 4)
            add("v" + scalar, f"xmm9, xmm12, {memory(4)}", values, 4)
    for operation, powers in (("vrcp14", (POWER_SINGLES, POWER_DOUBLES)),
                              ("vrsqrt14", (EVEN_POWER_SINGLES, EVEN_POWER_DOUBLES))):
        for suffix, element, values in (("s", 4, SPECIAL_SINGLES + powers[0]), ("d", 8, SPECIAL_DOUBLES + powers[1])):
            packed, scalar = operation + "p" + suffix, operation + "s" + suffix
            for mask in ("", " {{k3}}", " {{k5}} {{z}}"):
                mask = mask.replace("{{", "{").replace("}}", "}")
                for bits in (128, 256, 512):
                    register, elements = REGISTERS[bits], bits // 8 // element
                    add(packed, f"{register}1{mask}, {register}7", values, element)
                    add(packed, f"{register}18{mask}, {memory(bits // 8)}", values, element)
                    add(packed, f"{register}1{mask}, {memory(element)}{{1to{elements}}}", values, element)
                for _ in range(2):
                    add(scalar, f"xmm1{mask}, xmm2, xmm7", values, element)
                    add(scalar, f"xmm18{mask}, xmm28, {memory(element)}", values, element)
        for suffix, element, values in (("s", 4, TINY_SINGLES if operation == "vrcp14" else TINY_ROOT_SINGLES),
                                        ("d", 8, TINY_DOUBLES if operation == "vrcp14" else TINY_ROOT_DOUBLES)):
            for controls in (0, MXCSR_DAZ, MXCSR_FTZ, MXCSR_DAZ | MXCSR_FTZ, MXCSR_ROUND_UP):
                mxcsr = MXCSR_DEFAULT | controls
                add(operation + "p" + suffix, "zmm1, zmm7", values, element, mxcsr)
                add(operation + "s" + suffix, "xmm1, xmm2, xmm7", values, element, mxcsr)
    return sorted(made, key=lambda case: case.name), []


CATEGORIES = {
    "approx_forms": ("Every form of the approximate reciprocals, on inputs with an exact result.", cases),
}
