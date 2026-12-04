"""Vector instruction snippets: SSE through SSE4.2, AES/PCLMUL/SHA/GFNI, AVX/AVX2/FMA/F16C and
AVX-512, instantiated from operand templates over every vector width they support."""

from hwcorpus import Case, Rng, ARITH, DF, GPR_INDEX, SCRATCH, OVERRIDE_MXCSR, OVERRIDE_RFLAGS

BASE_INDEX = GPR_INDEX["r15"]
PTR = {1: "byte", 2: "word", 4: "dword", 8: "qword", 16: "xmmword", 32: "ymmword",
       64: "zmmword"}
REG_PREFIX = {16: "xmm", 32: "ymm", 64: "zmm"}

# MXCSR values for floating-point forms: every rounding mode, FTZ, DAZ, sticky flags already
# set, and (rarely) an unmasked exception so #XM shows up too.
MXCSR_DEFAULT = 0x1F80
ROUNDING = [0x0000, 0x2000, 0x4000, 0x6000]
FTZ = 0x8000
DAZ = 0x0040
INVALID_MASK = 0x0080
PRECISION_MASK = 0x1000


def mxcsr(rng):
    value = MXCSR_DEFAULT
    pick = rng.below(10)
    if pick < 4:
        return value
    value = (value & ~0x6000) | rng.choice(ROUNDING)
    if rng.chance(1, 3):
        value |= FTZ
    if rng.chance(1, 3):
        value |= DAZ
    if rng.chance(1, 4):
        value |= rng.below(64)
    if pick == 9 and rng.chance(1, 2):
        value &= ~rng.choice([INVALID_MASK, PRECISION_MASK, 0x0200, 0x0400, 0x0800])
    return value


class Builder:
    """Turns an operand template into assembly for one width."""

    def __init__(self, rng, width, encoding):
        self.rng = rng
        self.width = width  # vector bytes: 16, 32 or 64
        self.encoding = encoding  # "legacy", "vex" or "evex"
        self.overrides = {}
        self.used = set()

    def vreg(self, width=None, any_bank=True):
        width = width or self.width
        top = 32 if self.encoding == "evex" and any_bank else 16
        return f"{REG_PREFIX[max(width, 16)]}{self.rng.below(top)}"

    def memory(self, size, aligned=True):
        self.overrides[BASE_INDEX] = SCRATCH
        align = min(max(size, 1), 64) if aligned else 1
        disp = (self.rng.below(0x7000) // align) * align
        if not aligned and self.rng.chance(1, 2):
            disp += self.rng.below(64)
        return f"{PTR[size]} ptr [r15 + {disp}]"

    def gpr(self, size):
        names = {32: ["eax", "ecx", "edx", "ebx", "esi", "edi", "r8d", "r9d", "r12d"],
                 64: ["rax", "rcx", "rdx", "rbx", "rsi", "rdi", "r8", "r9", "r12"]}
        return self.rng.choice(names[size])

    def operand(self, token):
        rng, width = self.rng, self.width
        if token == "X":
            return self.vreg()
        if token == "X0":  # the implicit xmm0 of blendv and sha256rnds2
            return "xmm0"
        if token == "XL":  # always an xmm register
            return self.vreg(16)
        if token == "XY":  # ymm for zmm forms, xmm otherwise (extract/insert halves)
            return self.vreg(32 if width == 64 else 16)
        if token == "XM":
            return self.vreg() if rng.chance(1, 2) else self.memory(width, self.encoding ==
                                                                   "legacy")
        if token.startswith("XS"):
            # a source 1/n of the vector width: register (at least xmm) or memory
            part = width // int(token[2:])
            if rng.chance(1, 2):
                return self.vreg(max(part, 16))
            return self.memory(part, False)
        if token.startswith("XR"):  # register only, width / n
            part = width // int(token[2:])
            return self.vreg(max(part, 16))
        if token.startswith("MS"):  # memory only, width / n
            return self.memory(width // int(token[2:]), False)
        if token == "M":
            return self.memory(width, self.encoding == "legacy")
        if token == "MU":
            return self.memory(width, False)
        if token.startswith("M") and token[1:].isdigit():
            return self.memory(int(token[1:]) // 8, False)
        if token.startswith("XM") and token[2:].isdigit():  # scalar: xmm or memory of n bits
            if rng.chance(1, 2):
                return self.vreg(16)
            return self.memory(int(token[2:]) // 8, False)
        if token == "I":
            return str(rng.below(256))
        if token.startswith("I") and token[1:].isdigit():
            return str(rng.below(int(token[1:])))
        if token in ("G32", "G64"):
            return self.gpr(int(token[1:]))
        if token in ("GM32", "GM64"):
            size = int(token[2:])
            return self.gpr(size) if rng.chance(1, 2) else self.memory(size // 8, False)
        if token == "GM8":
            return rng.choice(["al", "cl", "dl", "bl"]) if rng.chance(1, 2) else self.memory(1)
        if token == "GM16":
            return rng.choice(["ax", "cx", "dx", "bx"]) if rng.chance(1, 2) else self.memory(2)
        if token == "K":
            return f"k{rng.below(8)}"
        if token in ("B32", "B64"):
            # a full-width memory operand or an element broadcast
            element = int(token[1:]) // 8
            if rng.chance(1, 3):
                return self.vreg()
            if rng.chance(1, 2):
                return self.memory(width, False)
            return f"{self.memory(element, False)}{{1to{width // element}}}"
        raise ValueError(token)

    def build(self, mnemonic, template, masking):
        tokens = [t.strip() for t in template.split(",")] if template else []
        operands = [self.operand(t) for t in tokens]
        if masking and operands:
            pick = self.rng.below(4)
            if pick == 1:
                operands[0] += f" {{k{self.rng.below(7) + 1}}}"
            elif pick == 2:
                operands[0] += f" {{k{self.rng.below(7) + 1}}} {{z}}"
        return f"{mnemonic} {', '.join(operands)}".strip()


def expand(spec_table, encoding, widths, seed, repeats, prefix=""):
    """spec_table rows: (mnemonic, template, options) where options may contain 'fp' (vary
    MXCSR), 'nomask' (EVEX form without write masking), 'w=16' / 'w=16,32' (widths), 'flags'
    (the instruction writes arithmetic flags: compare them)."""
    rng = Rng(seed)
    cases = []
    for row in spec_table:
        mnemonic, template = row[0], row[1]
        options = row[2] if len(row) > 2 else ""
        row_widths = widths
        for part in options.split():
            if part.startswith("w="):
                row_widths = [int(w) for w in part[2:].split(",")]
        for width in row_widths:
            for _ in range(repeats):
                builder = Builder(rng, width, encoding)
                masking = encoding == "evex" and "nomask" not in options
                text = builder.build(mnemonic, template, masking)
                over = builder.overrides
                if "fp" in options:
                    over[OVERRIDE_MXCSR] = mxcsr(rng)
                over[OVERRIDE_RFLAGS] = rng.next() & ARITH
                if "maskmov" in mnemonic:
                    over[GPR_INDEX["rdi"]] = SCRATCH + 0x8000 + rng.below(0x100)
                name = f"{prefix}{mnemonic}_{width * 8}"
                cases.append(Case(name, text, rng.next(), over))
    return cases


SSE_INT = [(m, "X, XM") for m in (
    "paddb paddw paddd paddq paddsb paddsw paddusb paddusw psubb psubw psubd psubq psubsb "
    "psubsw psubusb psubusw pmullw pmulhw pmulhuw pmuludq pmaddwd pavgb pavgw pminub pmaxub "
    "pminsw pmaxsw psadbw pcmpeqb pcmpeqw pcmpeqd pcmpgtb pcmpgtw pcmpgtd pand pandn por pxor "
    "packsswb packssdw packuswb punpcklbw punpcklwd punpckldq punpcklqdq punpckhbw punpckhwd "
    "punpckhdq punpckhqdq psllw pslld psllq psrlw psrld psrlq psraw psrad "
    "pshufb phaddw phaddd phaddsw phsubw phsubd phsubsw pmaddubsw pmulhrsw psignb psignw "
    "psignd pminsb pminsd pmaxsb pmaxsd pminuw pminud pmaxuw pmaxud pmulld pmuldq pcmpeqq "
    "packusdw pcmpgtq").split()] + [
    ("pabsb", "X, XM"), ("pabsw", "X, XM"), ("pabsd", "X, XM"), ("phminposuw", "X, XM"),
    ("pshufd", "X, XM, I"), ("pshuflw", "X, XM, I"), ("pshufhw", "X, XM, I"),
    ("palignr", "X, XM, I"), ("pblendw", "X, XM, I"), ("mpsadbw", "X, XM, I"),
    ("psllw", "X, I"), ("pslld", "X, I"), ("psllq", "X, I"), ("psrlw", "X, I"),
    ("psrld", "X, I"), ("psrlq", "X, I"), ("psraw", "X, I"), ("psrad", "X, I"),
    ("pslldq", "X, I"), ("psrldq", "X, I"),
    ("pinsrb", "X, G32, I16"), ("pinsrw", "X, G32, I8"), ("pinsrd", "X, GM32, I4"),
    ("pinsrq", "X, GM64, I2"), ("pextrb", "G32, X, I16"), ("pextrw", "G32, X, I8"),
    ("pextrd", "GM32, X, I4"), ("pextrq", "GM64, X, I2"), ("pextrb", "M8, X, I16"),
    ("pmovmskb", "G32, X"), ("ptest", "X, XM"), ("pblendvb", "X, XM, X0"),
    ("pmovzxbw", "X, XS2"), ("pmovzxbd", "X, XS4"), ("pmovzxbq", "X, XS8"),
    ("pmovzxwd", "X, XS2"), ("pmovzxwq", "X, XS4"), ("pmovzxdq", "X, XS2"),
    ("pmovsxbw", "X, XS2"), ("pmovsxbd", "X, XS4"), ("pmovsxbq", "X, XS8"),
    ("pmovsxwd", "X, XS2"), ("pmovsxwq", "X, XS4"), ("pmovsxdq", "X, XS2"),
    ("movdqa", "X, XM"), ("movdqu", "X, MU"), ("movdqu", "MU, X"), ("movdqa", "M, X"),
    ("movq", "X, XM64"), ("movq", "X, G64"), ("movq", "G64, X"), ("movd", "X, GM32"),
    ("movd", "GM32, X"), ("movq", "M64, X"), ("movntdq", "M, X"), ("lddqu", "X, MU"),
    ("movntdqa", "X, M"), ("maskmovdqu", "X, X"),
]

SSE_FP = [(m + s, "X, XM", "fp") for m in (
    "add sub mul div min max".split()) for s in ("ps", "pd")] + [
    (m + s, f"X, XM{bits}", "fp") for m in "add sub mul div min max sqrt".split()
    for s, bits in (("ss", 32), ("sd", 64))] + [
    (m, "X, XM", "fp") for m in (
        "sqrtps sqrtpd haddps haddpd hsubps hsubpd addsubps addsubpd cvtdq2ps cvtps2dq "
        "cvttps2dq cvtpd2dq cvttpd2dq cvtpd2ps").split()] + [
    ("andps", "X, XM"), ("andnps", "X, XM"), ("orps", "X, XM"), ("xorps", "X, XM"),
    ("andpd", "X, XM"), ("xorpd", "X, XM"), ("unpcklps", "X, XM"), ("unpckhps", "X, XM"),
    ("unpcklpd", "X, XM"), ("unpckhpd", "X, XM"), ("shufps", "X, XM, I"),
    ("shufpd", "X, XM, I4"), ("blendps", "X, XM, I16"), ("blendpd", "X, XM, I4"),
    ("blendvps", "X, XM, X0"), ("blendvpd", "X, XM, X0"),
    ("cmpps", "X, XM, I8", "fp"), ("cmppd", "X, XM, I8", "fp"),
    ("cmpss", "X, XM32, I8", "fp"), ("cmpsd", "X, XM64, I8", "fp"),
    ("dpps", "X, XM, I", "fp"), ("dppd", "X, XM, I", "fp"),
    ("roundps", "X, XM, I16", "fp"), ("roundpd", "X, XM, I16", "fp"),
    ("roundss", "X, XM32, I16", "fp"), ("roundsd", "X, XM64, I16", "fp"),
    ("cvtdq2pd", "X, XM64", "fp"), ("cvtps2pd", "X, XM64", "fp"),
    ("cvtss2sd", "X, XM32", "fp"), ("cvtsd2ss", "X, XM64", "fp"),
    ("cvtsi2ss", "X, GM32", "fp"), ("cvtsi2sd", "X, GM32", "fp"),
    ("cvtsi2ss", "X, G64", "fp"), ("cvtsi2sd", "X, G64", "fp"),
    ("cvtss2si", "G32, XM32", "fp"), ("cvttss2si", "G32, XM32", "fp"),
    ("cvtsd2si", "G64, XM64", "fp"), ("cvttsd2si", "G64, XM64", "fp"),
    ("cvtss2si", "G64, XM32", "fp"), ("cvttsd2si", "G32, XM64", "fp"),
    ("comiss", "X, XM32", "fp"), ("ucomiss", "X, XM32", "fp"),
    ("comisd", "X, XM64", "fp"), ("ucomisd", "X, XM64", "fp"),
    ("movmskps", "G32, X"), ("movmskpd", "G32, X"),
    ("movss", "X, X"), ("movss", "X, M32"), ("movss", "M32, X"), ("movsd", "X, X"),
    ("movsd", "X, M64"), ("movhlps", "X, X"), ("movlhps", "X, X"), ("movhps", "X, M64"),
    ("movlps", "M64, X"), ("movsldup", "X, XM"), ("movshdup", "X, XM"),
    ("movddup", "X, XM64"), ("insertps", "X, XM32, I"), ("extractps", "GM32, X, I4"),
    ("movaps", "X, XM"), ("movups", "X, MU"), ("movapd", "M, X"),
    ("rcpss", "X, X"),  # replaced below: approximations differ between vendors
]
SSE_FP = [row for row in SSE_FP if not row[0].startswith("rcp")]

CRYPTO = [
    ("aesenc", "X, XM"), ("aesenclast", "X, XM"), ("aesdec", "X, XM"), ("aesdeclast", "X, XM"),
    ("aesimc", "X, XM"), ("aeskeygenassist", "X, XM, I"), ("pclmulqdq", "X, XM, I"),
    ("sha1rnds4", "X, XM, I4"), ("sha1nexte", "X, XM"), ("sha1msg1", "X, XM"),
    ("sha1msg2", "X, XM"), ("sha256rnds2", "X, XM, X0"), ("sha256msg1", "X, XM"),
    ("sha256msg2", "X, XM"), ("gf2p8mulb", "X, XM"), ("gf2p8affineqb", "X, XM, I"),
    ("gf2p8affineinvqb", "X, XM, I"),
]

STRING = [(m, "X, XM, I") for m in ("pcmpistri", "pcmpistrm", "pcmpestri", "pcmpestrm")]


def vex_of(rows, three_operand=True):
    """The VEX twin of each legacy row: 'v' prefix and a separate first source."""
    out = []
    for row in rows:
        mnemonic, template = row[0], row[1]
        options = row[2] if len(row) > 2 else ""
        parts = [t.strip() for t in template.split(",")]
        if (three_operand and len(parts) >= 2 and parts[0] == "X" and
                parts[1] in ("XM", "XM32", "XM64", "X") and mnemonic not in NOT_NDS):
            parts = ["X", "X"] + parts[1:]
        if parts in (["X", "I"],):
            parts = ["X", "X", "I"]
        if len(parts) == 3 and parts[0] == "X" and parts[1].startswith(("G", "GM")):
            parts = ["X", "X"] + parts[1:]
        if parts and parts[-1] == "X0":
            parts[-1] = "X"
        out.append(("v" + mnemonic, ", ".join(parts), options))
    return out


# Legacy two-operand forms whose VEX twin keeps two operands.
NOT_NDS = set(
    "pabsb pabsw pabsd phminposuw pshufd pshuflw pshufhw ptest pmovzxbw pmovzxbd pmovzxbq "
    "pmovzxwd pmovzxwq pmovzxdq pmovsxbw pmovsxbd pmovsxbq pmovsxwd pmovsxwq pmovsxdq movdqa "
    "movdqu movq movd lddqu movntdqa sqrtps sqrtpd cvtdq2ps cvtps2dq cvttps2dq cvtpd2dq "
    "cvttpd2dq cvtpd2ps roundps roundpd cvtdq2pd cvtps2pd comiss ucomiss comisd ucomisd "
    "movsldup movshdup movddup movaps movups movapd aesimc aeskeygenassist pcmpistri "
    "pcmpistrm pcmpestri pcmpestrm movmskps movmskpd pmovmskb maskmovdqu cvtss2si cvttss2si "
    "cvtsd2si cvttsd2si".split())

AVX_ONLY = [
    ("vpermd", "X, X, XM", "w=32"), ("vpermps", "X, X, XM", "w=32 fp"),
    ("vpermq", "X, XM, I", "w=32"), ("vpermpd", "X, XM, I", "w=32"),
    ("vperm2i128", "X, X, XM, I", "w=32"), ("vperm2f128", "X, X, XM, I", "w=32"),
    ("vinserti128", "X, X, XS2, I2", "w=32"), ("vextracti128", "XS2, X, I2", "w=32"),
    ("vinsertf128", "X, X, XS2, I2", "w=32"), ("vextractf128", "XS2, X, I2", "w=32"),
    ("vpbroadcastb", "X, XM8"), ("vpbroadcastw", "X, XM16"), ("vpbroadcastd", "X, XM32"),
    ("vpbroadcastq", "X, XM64"), ("vbroadcastss", "X, XM32"), ("vbroadcastsd", "X, XM64", "w=32"),
    ("vbroadcasti128", "X, M128", "w=32"),
    ("vpsllvd", "X, X, XM"), ("vpsllvq", "X, X, XM"), ("vpsrlvd", "X, X, XM"),
    ("vpsrlvq", "X, X, XM"), ("vpsravd", "X, X, XM"),
    ("vpblendd", "X, X, XM, I"), ("vpermilps", "X, X, XM"), ("vpermilps", "X, XM, I"),
    ("vpermilpd", "X, X, XM"), ("vpermilpd", "X, XM, I"), ("vtestps", "X, XM"),
    ("vtestpd", "X, XM"), ("vmaskmovps", "X, X, M"), ("vmaskmovps", "M, X, X"),
    ("vpmaskmovd", "X, X, M"), ("vpmaskmovq", "M, X, X"),
    ("vcvtph2ps", "X, XS2", "fp"), ("vcvtps2ph", "XS2, X, I8", "fp"),
    ("vzeroupper", ""), ("vzeroall", ""),
] + [(f"vf{kind}{order}{suffix}", "X, X, XM" if suffix[1] == "p" else
      f"X, X, XM{32 if suffix == 'ss' else 64}", "fp" if suffix[1] == "p" else "fp w=16")
     for kind in ("madd", "msub", "nmadd", "nmsub") for order in ("132", "213", "231")
     for suffix in ("ps", "pd", "ss", "sd")] + [
    (f"vf{kind}{order}{suffix}", "X, X, XM", "fp") for kind in ("maddsub", "msubadd")
    for order in ("132", "213", "231") for suffix in ("ps", "pd")] + [
    ("vpdpbusd", "X, X, XM"), ("vpdpwssd", "X, X, XM"), ("vpdpbusds", "X, X, XM"),
    ("vpdpwssds", "X, X, XM"), ("vaesenc", "X, X, XM"), ("vpclmulqdq", "X, X, XM, I"),
]


AVX512 = [(m, "X, X, B32") for m in (
    "vpaddd vpsubd vpmulld vpminsd vpmaxud vpandd vpord vpxord vpandnd vpsllvd vpsravd "
    "vprolvd vprorvd vpermd vpermt2d vpermi2d").split()] + [
    (m, "X, X, B64") for m in (
        "vpaddq vpsubq vpmullq vpminsq vpmaxuq vpandq vporq vpxorq vpsravq vprolvq vpermq "
        "vpermt2q vpermi2q vpmuludq vpmadd52luq vpmadd52huq vpmultishiftqb").split()] + [
    (m, "X, X, XM") for m in (
        "vpaddb vpaddw vpsubsb vpaddusw vpmullw vpmulhrsw vpmaddubsw vpavgb vpminub vpmaxsw "
        "vpshufb vpacksswb vpackusdw vpunpcklbw vpunpckhwd vpermw vpermb vpermt2b vpermi2w "
        "vpsllvw vpsrlvw vpsravw vpshldvd vpshrdvq vpshldvw").split()] + [
    (m, "X, X, B32", "fp") for m in (
        "vaddps vsubps vmulps vdivps vminps vmaxps vscalefps vpermt2ps vpermi2ps").split()] + [
    (m, "X, X, B64", "fp") for m in (
        "vaddpd vsubpd vmulpd vdivpd vminpd vmaxpd vscalefpd vpermt2pd").split()] + [
    (m, "X, B32", "fp") for m in (
        "vsqrtps vgetexpps vcvtdq2ps vcvtps2dq vcvttps2dq vcvtps2udq vcvttps2udq "
        "vcvtudq2ps").split()] + [
    (m, "X, B64", "fp") for m in (
        "vsqrtpd vgetexppd vcvtqq2pd vcvtpd2qq vcvttpd2qq vcvtuqq2pd vcvtpd2uqq").split()] + [
    ("vpternlogd", "X, X, B32, I"), ("vpternlogq", "X, X, B64, I"),
    ("vprold", "X, B32, I"), ("vprorq", "X, B64, I"), ("vpsrad", "X, B32, I"),
    ("vpsraq", "X, B64, I"), ("vpsraq", "X, X, XM128"), ("vpshldd", "X, X, B32, I"),
    ("vpshrdq", "X, X, B64, I"), ("vpshldw", "X, X, XM, I"),
    ("vgetmantps", "X, B32, I16", "fp"), ("vgetmantpd", "X, B64, I16", "fp"),
    ("vrndscaleps", "X, B32, I", "fp"), ("vrndscalepd", "X, B64, I", "fp"),
    ("vreduceps", "X, B32, I", "fp"), ("vrangepd", "X, X, B64, I16", "fp"),
    ("vfixupimmps", "X, X, B32, I", "fp"), ("vfixupimmpd", "X, X, B64, I", "fp"),
    ("vfmadd231ps", "X, X, B32", "fp"), ("vfnmsub213pd", "X, X, B64", "fp"),
    ("vpconflictd", "X, B32"), ("vpconflictq", "X, B64"), ("vplzcntd", "X, B32"),
    ("vplzcntq", "X, B64"), ("vpopcntd", "X, B32"), ("vpopcntq", "X, B64"),
    ("vpopcntb", "X, XM"), ("vpopcntw", "X, XM"), ("vpshufbitqmb", "K, X, XM", "nomask"),
    ("vpabsq", "X, B64"), ("vpcompressd", "X, X"), ("vpexpandq", "X, XM"),
    ("vpcompressb", "X, X"), ("vpexpandw", "X, XM"), ("vcompressps", "X, X"),
    ("vpdpbusd", "X, X, B32"), ("vpdpwssds", "X, X, B32"), ("vdbpsadbw", "X, X, XM, I"),
    ("vpmovqd", "XR2, X"), ("vpmovsqb", "XR8, X"), ("vpmovusdw", "XR2, X"),
    ("vpmovwb", "XR2, X"), ("vpmovsxbd", "X, XS4"), ("vpmovzxwq", "X, XS4"),
    ("vpcmpd", "K, X, B32, I8", "nomask"), ("vpcmpuq", "K, X, B64, I8", "nomask"),
    ("vpcmpb", "K, X, XM, I8", "nomask"), ("vpcmpeqw", "K, X, XM", "nomask"),
    ("vpcmpgtq", "K, X, B64", "nomask"), ("vptestmd", "K, X, B32", "nomask"),
    ("vptestnmb", "K, X, XM", "nomask"), ("vcmpps", "K, X, B32, I32", "fp nomask"),
    ("vcmppd", "K, X, B64, I32", "fp nomask"), ("vfpclassps", "K, X, I", "nomask"),
    ("vpmovm2d", "X, K", "nomask"), ("vpmovm2b", "X, K", "nomask"),
    ("vpmovd2m", "K, X", "nomask"), ("vpmovb2m", "K, X", "nomask"),
    ("vpbroadcastd", "X, G32"), ("vpbroadcastq", "X, XM64"), ("vbroadcasti32x4", "X, M128",
                                                              "w=32,64"),
    ("vshufi32x4", "X, X, B32, I", "w=32,64"), ("vshuff64x2", "X, X, B64, I", "w=32,64"),
    ("valignd", "X, X, B32, I"), ("valignq", "X, X, B64, I"),
    ("vinserti32x4", "X, X, XM128, I2", "w=32,64"), ("vextracti64x2", "XR2, X, I2", "w=32,64"),
    ("vinserti64x4", "X, X, XS2, I2", "w=64"), ("vextractf32x8", "XS2, X, I2", "w=64"),
    ("vmovdqu8", "X, MU"), ("vmovdqu16", "MU, X"), ("vmovdqa32", "X, X"),
    ("vmovdqu64", "X, MU"), ("vblendmps", "X, X, B32"), ("vpblendmb", "X, X, XM"),
    ("vcvtne2ps2bf16", "X, X, B32", "fp"), ("vdpbf16ps", "X, X, B32", "fp"),
    ("vcvtps2pd", "X, XS2", "fp"), ("vcvtpd2ps", "XR2, X", "fp"), ("vcvtph2ps", "X, XS2", "fp"),
    ("vcvtps2ph", "XS2, X, I8", "fp"), ("vgf2p8affineqb", "X, X, B64, I"),
    ("vaesenclast", "X, X, XM"), ("vpclmulqdq", "X, X, XM, I", "nomask"),
]

AVX512_SCALAR = [
    ("vaddss", "X, X, XM32", "fp"), ("vdivsd", "X, X, XM64", "fp"),
    ("vsqrtss", "X, X, XM32", "fp"), ("vgetexpsd", "X, X, XM64", "fp"),
    ("vscalefss", "X, X, XM32", "fp"), ("vfmadd213sd", "X, X, XM64", "fp"),
    ("vrndscaless", "X, X, XM32, I", "fp"), ("vgetmantsd", "X, X, XM64, I16", "fp"),
    ("vfixupimmss", "X, X, XM32, I", "fp"), ("vrangesd", "X, X, XM64, I16", "fp"),
    ("vcvtusi2sd", "X, X, G64", "fp"), ("vcvtsd2usi", "G64, XM64", "fp nomask"),
    ("vcvttss2usi", "G32, XM32", "fp nomask"), ("vcmpsd", "K, X, XM64, I32", "fp nomask"),
    ("vminss", "X, X, XM32", "fp"), ("vmovss", "X, X, X"), ("vmovsd", "X, M64"),
]

# Embedded rounding and suppress-all-exceptions on register forms (zmm or scalar).
AVX512_ROUNDING = [
    ("vaddps", "zmm, zmm, zmm"), ("vmulpd", "zmm, zmm, zmm"), ("vdivps", "zmm, zmm, zmm"),
    ("vsqrtpd", "zmm, zmm"), ("vcvtps2dq", "zmm, zmm"), ("vcvtpd2ps", "ymm, zmm"),
    ("vfmadd231ps", "zmm, zmm, zmm"), ("vscalefpd", "zmm, zmm, zmm"),
    ("vaddss", "xmm, xmm, xmm"), ("vsubsd", "xmm, xmm, xmm"), ("vsqrtss", "xmm, xmm, xmm"),
    ("vcvtsd2ss", "xmm, xmm, xmm"), ("vcvtusi2ss", "xmm, xmm, rax"),
    ("vfnmadd132sd", "xmm, xmm, xmm"), ("vcvtqq2ps", "ymm, zmm"),
]


def rounding_cases(seed, repeats):
    rng = Rng(seed)
    cases = []
    for mnemonic, shape in AVX512_ROUNDING:
        for _ in range(repeats):
            operands = []
            for part in shape.split(", "):
                operands.append(part if part == "rax" else f"{part}{rng.below(32)}")
            rounding = rng.choice(["{rn-sae}", "{rd-sae}", "{ru-sae}", "{rz-sae}"])
            mask = f" {{k{rng.below(7) + 1}}}" if rng.chance(1, 3) else ""
            operands[0] += mask
            text = f"{mnemonic} {', '.join(operands)}, {rounding}"
            cases.append(Case(f"{mnemonic}_er", text, rng.next(),
                              {OVERRIDE_MXCSR: mxcsr(rng)}))
    return cases


def kmask_cases(seed):
    rng = Rng(seed)
    cases = []
    for op in ("kandw kandnw korw kxorw kxnorw kaddw kandb korq kxord kaddq kandnd "
               "kunpckbw kunpckwd kunpckdq").split():
        for _ in range(4):
            a, b, c = (f"k{rng.below(8)}" for _ in range(3))
            cases.append(Case(op, f"{op} {a}, {b}, {c}", rng.next()))
    for op in "knotw knotb knotq knotd kmovw kmovb kmovd kmovq".split():
        for _ in range(3):
            cases.append(Case(op, f"{op} k{rng.below(8)}, k{rng.below(8)}", rng.next()))
    for op, size in (("kmovw", 32), ("kmovb", 32), ("kmovd", 32), ("kmovq", 64)):
        for _ in range(3):
            g = rng.choice(["eax", "ecx", "r9d"]) if size == 32 else rng.choice(["rax", "r9"])
            cases.append(Case(op + "_from_gpr", f"{op} k{rng.below(8)}, {g}", rng.next()))
            cases.append(Case(op + "_to_gpr", f"{op} {g}, k{rng.below(8)}", rng.next()))
    for op in "kshiftlw kshiftrw kshiftlq kshiftrd kshiftlb".split():
        for _ in range(3):
            cases.append(Case(op, f"{op} k{rng.below(8)}, k{rng.below(8)}, {rng.below(80)}",
                              rng.next()))
    for op in "kortestw kortestq ktestb ktestd ktestw kortestb".split():
        for _ in range(4):
            cases.append(Case(op, f"{op} k{rng.below(8)}, k{rng.below(8)}", rng.next(),
                              {OVERRIDE_RFLAGS: rng.next() & ARITH}))
    return cases


def gather_cases(seed):
    """Gathers and scatters with in-bounds indices (the index vector is built in the snippet
    so every element lands in scratch)."""
    rng = Rng(seed)
    cases = []
    forms = [
        ("vpgatherdd", "xmm", "xmm", 4, "vex"), ("vpgatherdd", "ymm", "ymm", 4, "vex"),
        ("vpgatherqq", "ymm", "ymm", 8, "vex"), ("vgatherdps", "xmm", "xmm", 4, "vex"),
        ("vpgatherdq", "ymm", "xmm", 8, "vex"), ("vgatherqpd", "xmm", "xmm", 8, "vex"),
        ("vpgatherdd", "zmm", "zmm", 4, "evex"), ("vpgatherqq", "zmm", "zmm", 8, "evex"),
        ("vgatherdpd", "zmm", "ymm", 8, "evex"), ("vpscatterdd", "zmm", "zmm", 4, "evex"),
        ("vpscatterqq", "ymm", "ymm", 8, "evex"), ("vscatterdps", "xmm", "xmm", 4, "evex"),
    ]
    for mnemonic, data, index, element, encoding in forms:
        for _ in range(4):
            dword_index = mnemonic[-2] == "d" or mnemonic.endswith("dps") or \
                mnemonic.endswith("dpd")
            index_bits = 32 if dword_index else 64
            mask_value = (2 ** 64 - 1) if rng.chance(1, 2) else rng.next()
            scale = rng.choice([1, 2, 4, 8])
            # keep the indices within [0, 0x3ff] so every address stays in scratch
            and_mask = "vpandd" if encoding == "evex" else "vpand"
            setup = [f"mov eax, 0x3ff", f"vpbroadcast{'d' if index_bits == 32 else 'q'} "
                     f"{index}7, {('eax' if index_bits == 32 else 'rax') if encoding == 'evex' else 'xmm8'}"]
            if encoding == "vex":
                setup = ["mov eax, 0x3ff", "vmovd xmm8, eax",
                         f"vpbroadcast{'d' if index_bits == 32 else 'q'} {index}7, xmm8"]
            setup.append(f"{and_mask} {index}6, {index}6, {index}7")
            if encoding == "vex":
                if "scatter" in mnemonic:
                    continue
                text = "\n".join(setup + [f"{mnemonic} {data}1, [r15 + {index}6*{scale}], {data}2"])
            elif "scatter" in mnemonic:
                text = "\n".join(setup + [
                    f"mov rax, {mask_value}", "kmovq k1, rax",
                    f"{mnemonic} [r15 + {index}6*{scale}] {{k1}}, {data}1"])
            else:
                text = "\n".join(setup + [
                    f"mov rax, {mask_value}", "kmovq k1, rax",
                    f"{mnemonic} {data}1 {{k1}}, [r15 + {index}6*{scale}]"])
            cases.append(Case(mnemonic, text, rng.next(), {BASE_INDEX: SCRATCH + 0x1000}))
    return cases


def misaligned_cases(seed):
    """Legacy SSE memory operands must be 16-byte aligned (#GP otherwise); VEX ones need not
    be, except the explicitly aligned moves."""
    rng = Rng(seed)
    cases = []
    for text in ["paddd xmm1, xmmword ptr [r15 + 4]", "movaps xmm2, xmmword ptr [r15 + 8]",
                 "movdqa xmmword ptr [r15 + 1], xmm3", "addps xmm0, xmmword ptr [r15 + 12]",
                 "vpaddd xmm1, xmm1, xmmword ptr [r15 + 4]", "vmovaps ymm2, ymmword ptr [r15 + 16]",
                 "vmovdqa64 zmm1, zmmword ptr [r15 + 32]", "vmovdqu64 zmm1, zmmword ptr [r15 + 3]",
                 "movups xmm1, xmmword ptr [r15 + 3]", "addss xmm0, dword ptr [r15 + 1]",
                 "movntdq xmmword ptr [r15 + 8], xmm1", "vaddps ymm1, ymm2, ymmword ptr [r15 + 7]"]:
        for _ in range(2):
            cases.append(Case("misaligned_" + text.split()[0], text, rng.next(),
                              {BASE_INDEX: SCRATCH + 0x100}))
    return cases


def sse_cases():
    cases = expand(SSE_INT, "legacy", [16], 21, 4)
    cases += misaligned_cases(22)
    return cases, []


def sse_fp_cases():
    return expand(SSE_FP, "legacy", [16], 23, 5), []


def crypto_cases():
    cases = expand(CRYPTO, "legacy", [16], 24, 6)
    cases += expand(STRING, "legacy", [16], 25, 40)
    # pcmpestr* take explicit lengths in eax and edx; give them in-range and out-of-range ones
    rng = Rng(26)
    for mnemonic in ("pcmpestri", "pcmpestrm", "vpcmpestri", "vpcmpistrm"):
        for _ in range(20):
            text = f"{mnemonic} xmm{rng.below(16)}, xmm{rng.below(16)}, {rng.below(128)}"
            cases.append(Case(mnemonic + "_len", text, rng.next(), {
                GPR_INDEX["rax"]: rng.choice([0, 1, 5, 8, 16, 17, -3 & (2**64 - 1),
                                              rng.next()]),
                GPR_INDEX["rdx"]: rng.choice([0, 3, 15, 16, 20, -20 & (2**64 - 1)])}))
    return cases, []


def avx_cases():
    cases = expand(vex_of(SSE_INT), "vex", [16, 32], 31, 2)
    cases += expand(vex_of(SSE_FP), "vex", [16, 32], 32, 2)
    cases += expand(AVX_ONLY, "vex", [16, 32], 33, 3)
    return [c for c in cases if not bad_vex(c)], []


def bad_vex(case):
    """Rows whose VEX twin has no ymm form; the assembler drops the rest."""
    return False


def avx512_cases():
    cases = expand(AVX512, "evex", [16, 32, 64], 41, 2)
    cases += expand(AVX512_SCALAR, "evex", [16], 42, 6)
    cases += rounding_cases(43, 6)
    cases += kmask_cases(44)
    cases += gather_cases(45)
    return cases, []


# Instructions whose immediate spends separate bits on each 128-bit lane, or whose data moves
# between lanes: running a 128-bit kernel per lane with the same immediate gets these wrong.
LANE_IMMEDIATES_EVEX = [
    ("vshufpd", "X, X, B64, I"), ("vshufps", "X, X, B32, I"), ("vpermilpd", "X, B64, I"),
    ("vpermilps", "X, B32, I"), ("vpermilpd", "X, X, B64"), ("vpermilps", "X, X, B32"),
    ("vpshufd", "X, B32, I"), ("vpshufhw", "X, XM, I"), ("vpshuflw", "X, XM, I"),
    ("vpalignr", "X, X, XM, I"), ("vdbpsadbw", "X, X, XM, I"), ("vpsadbw", "X, X, XM", "nomask"),
    ("vshuff32x4", "X, X, B32, I", "w=32,64"), ("vshufi64x2", "X, X, B64, I", "w=32,64"),
    ("vunpckhps", "X, X, B32"), ("vunpcklpd", "X, X, B64"), ("vmovsldup", "X, XM"),
    ("vmovddup", "X, XM"), ("vpclmulqdq", "X, X, XM, I", "nomask"),
    ("vgf2p8affineqb", "X, X, B64, I"), ("vpmultishiftqb", "X, X, B64"),
]
LANE_IMMEDIATES_VEX = [
    ("vshufpd", "X, X, XM, I"), ("vshufps", "X, X, XM, I"), ("vpermilpd", "X, XM, I"),
    ("vpermilps", "X, XM, I"), ("vblendps", "X, X, XM, I"), ("vblendpd", "X, X, XM, I"),
    ("vpblendd", "X, X, XM, I"), ("vpblendw", "X, X, XM, I"), ("vmpsadbw", "X, X, XM, I"),
    ("vperm2f128", "X, X, XM, I", "w=32"), ("vperm2i128", "X, X, XM, I", "w=32"),
    ("vpermq", "X, XM, I", "w=32"), ("vpermpd", "X, XM, I", "w=32"),
    ("vdpps", "X, X, XM, I", "w=32 fp"), ("vroundps", "X, XM, I", "fp"),
]


def lane_cases():
    cases = expand(LANE_IMMEDIATES_EVEX, "evex", [16, 32, 64], 46, 4, "evex_")
    cases += expand(LANE_IMMEDIATES_VEX, "vex", [16, 32], 47, 4, "vex_")
    return cases, []


CATEGORIES = {
    "sse_int": ("SSE2 through SSE4.2 integer instructions, and misaligned operands.",
                sse_cases),
    "sse_fp": ("SSE floating point under every MXCSR rounding, FTZ and DAZ setting.",
               sse_fp_cases),
    "crypto": ("AES, PCLMULQDQ, SHA, GFNI and the SSE4.2 string compares.", crypto_cases),
    "avx": ("AVX, AVX2, FMA, F16C and AVX-VNNI at 128 and 256 bits.", avx_cases),
    "avx512": ("AVX-512 with write masks, broadcasts, embedded rounding, opmask "
               "instructions, gathers and scatters.", avx512_cases),
    "lanes": ("VEX and EVEX forms whose immediate or data crosses 128-bit lanes.",
              lane_cases),
}
