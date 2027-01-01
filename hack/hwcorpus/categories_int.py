"""Integer instruction snippets: ALU, shifts, multiply/divide, bit operations, BMI, moves,
strings and control flow."""

from hwcorpus import (Case, Flags, Reject, Rng, ARITH, DF, CF, PF, AF, ZF, SF, OF, SZP,
                      GPR_INDEX, SCRATCH, OVERRIDE_RFLAGS)

R64 = ["rax", "rcx", "rdx", "rbx", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12",
       "r13", "r14"]
R32 = ["eax", "ecx", "edx", "ebx", "ebp", "esi", "edi", "r8d", "r9d", "r10d", "r11d", "r12d",
       "r13d", "r14d"]
R16 = ["ax", "cx", "dx", "bx", "bp", "si", "di", "r8w", "r9w", "r10w", "r11w", "r12w", "r13w",
       "r14w"]
R8_LEGACY = ["al", "cl", "dl", "bl", "ah", "ch", "dh", "bh"]
R8_REX = ["al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil", "r8b", "r9b", "r10b", "r11b",
          "r12b", "r13b", "r14b"]
REGS = {8: R8_REX, 16: R16, 32: R32, 64: R64}
PTR = {8: "byte", 16: "word", 32: "dword", 64: "qword"}
# r15 points into scratch memory in every snippet that touches memory.
BASE = "r15"
BASE_INDEX = GPR_INDEX["r15"]
SIZES = [8, 16, 32, 64]


def wide(name):
    """The 64-bit register an operand name belongs to."""
    for table in (R64, R32, R16, R8_REX):
        if name in table:
            return R64[table.index(name)] if table is not R8_REX else (
                ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi"] + R64[7:])[
                table.index(name)]
    return {"ah": "rax", "ch": "rcx", "dh": "rdx", "bh": "rbx"}[name]


def reg(rng, size, avoid=()):
    if size == 8 and rng.chance(1, 3):
        pool = R8_LEGACY
    else:
        pool = REGS[size]
    choices = [r for r in pool if r not in avoid and r != "spl"]
    return rng.choice(choices)


def pair(rng, size):
    """Two register operands that can share an instruction (no ah with REX registers)."""
    while True:
        a = reg(rng, size)
        b = reg(rng, size)
        high = {"ah", "ch", "dh", "bh"}
        rex = {"spl", "bpl", "sil", "dil"} | {r for r in R8_REX if r.startswith("r")}
        if size == 8 and ((a in high and b in rex) or (b in high and a in rex)):
            continue
        return a, b


def mem(rng, size, align=1):
    disp = rng.below(0x7000) & ~(align - 1)
    form = rng.below(3)
    if form == 0:
        return f"{PTR[size]} ptr [{BASE} + {disp}]", {BASE_INDEX: SCRATCH}
    if form == 1:
        return f"{PTR[size]} ptr [{BASE}]", {BASE_INDEX: SCRATCH + disp}
    # an index register too; r14 is reserved for it so the operand stays in scratch
    scale = rng.choice([1, 2, 4, 8])
    index = rng.below(0x100) * (align if align > 1 else 1)
    return (f"{PTR[size]} ptr [{BASE} + r14*{scale} + {disp // 2 & ~(align - 1)}]",
            {BASE_INDEX: SCRATCH, GPR_INDEX["r14"]: index})


def imm(rng, size):
    bits = min(size, 32)
    pick = rng.below(6)
    if pick == 0:
        value = rng.below(256) - 128
    elif pick == 1:
        value = rng.choice([0, 1, -1, 0x7F, -0x80])
    else:
        value = rng.next() % (1 << bits) - (1 << (bits - 1))
    if size == 8:
        value = (value + 128) % 256 - 128
    elif size == 16:
        value = (value + 0x8000) % 0x10000 - 0x8000
    return str(value)


def rflags(rng):
    return {OVERRIDE_RFLAGS: rng.next() & ARITH}


ALU2 = {
    # mnemonic: (flags written, flags undefined, flags read)
    "add": (ARITH, 0, 0), "adc": (ARITH, 0, CF), "sub": (ARITH, 0, 0), "sbb": (ARITH, 0, CF),
    "and": (ARITH, AF, 0), "or": (ARITH, AF, 0), "xor": (ARITH, AF, 0), "cmp": (ARITH, 0, 0),
    "test": (ARITH, AF, 0),
}
ALU1 = {"inc": (ARITH & ~CF, 0, 0), "dec": (ARITH & ~CF, 0, 0), "neg": (ARITH, 0, 0),
        "not": (0, 0, 0)}


def alu_cases():
    cases = []
    rng = Rng(1)
    for mnemonic, (writes, undefined, reads) in ALU2.items():
        for size in SIZES:
            for form in ["rr", "ri", "rm", "mr", "mi"]:
                if mnemonic == "test" and form == "rm":
                    continue
                for _ in range(5 if form in ("rr", "ri") else 3):
                    over = rflags(rng)
                    a, b = pair(rng, size)
                    if form == "rr":
                        text = f"{mnemonic} {a}, {b}"
                    elif form == "ri":
                        text = f"{mnemonic} {a}, {imm(rng, size)}"
                    elif form == "rm":
                        m, o = mem(rng, size)
                        a = reg(rng, size, avoid=("r14d", "r14w", "r14b", "r14"))
                        over.update(o)
                        text = f"{mnemonic} {a}, {m}"
                    elif form == "mr":
                        m, o = mem(rng, size)
                        b = reg(rng, size)
                        over.update(o)
                        text = f"{mnemonic} {m}, {b}"
                    else:
                        m, o = mem(rng, size)
                        over.update(o)
                        text = f"{mnemonic} {m}, {imm(rng, size)}"
                    flags = Flags()
                    flags.op(writes, undefined, reads)
                    cases.append(Case(f"{mnemonic}_{form}{size}", text, rng.next(), over,
                                      flags.mask()))
    for mnemonic, (writes, undefined, reads) in ALU1.items():
        for size in SIZES:
            for form in ["r", "m"]:
                for _ in range(5):
                    over = rflags(rng)
                    if form == "r":
                        text = f"{mnemonic} {reg(rng, size)}"
                    else:
                        m, o = mem(rng, size)
                        over.update(o)
                        text = f"{mnemonic} {m}"
                    cases.append(Case(f"{mnemonic}_{form}{size}", text, rng.next(), over))
    # Sign-extended 8-bit immediates, the accumulator short forms and lock prefixes.
    for mnemonic in ["add", "adc", "sub", "sbb", "and", "or", "xor", "cmp"]:
        writes, undefined, reads = ALU2[mnemonic]
        for size, acc in [(8, "al"), (16, "ax"), (32, "eax"), (64, "rax")]:
            for _ in range(3):
                flags = Flags()
                flags.op(writes, undefined, reads)
                cases.append(Case(f"{mnemonic}_acc{size}", f"{mnemonic} {acc}, {imm(rng, size)}",
                                  rng.next(), rflags(rng), flags.mask()))
        if mnemonic != "cmp":
            for size in SIZES:
                for _ in range(2):
                    m, o = mem(rng, size)
                    over = rflags(rng)
                    over.update(o)
                    flags = Flags()
                    flags.op(writes, undefined, reads)
                    cases.append(Case(f"lock_{mnemonic}{size}",
                                      f"lock {mnemonic} {m}, {reg(rng, size, avoid=('r14', 'r14d', 'r14w', 'r14b'))}",
                                      rng.next(), over, flags.mask()))
    # Chains: flags from one instruction feed the next (adc/sbb carry chains, multi-word math).
    for n in range(120):
        flags = Flags()
        lines = []
        for _ in range(rng.below(6) + 2):
            mnemonic = rng.choice(list(ALU2) + list(ALU1))
            size = rng.choice(SIZES)
            writes, undefined, reads = (ALU2 | ALU1)[mnemonic]
            try:
                flags.op(writes, undefined, reads)
            except Reject:
                continue
            if mnemonic in ALU1:
                lines.append(f"{mnemonic} {reg(rng, size)}")
            elif rng.chance(1, 2):
                a, b = pair(rng, size)
                lines.append(f"{mnemonic} {a}, {b}")
            else:
                lines.append(f"{mnemonic} {reg(rng, size)}, {imm(rng, size)}")
        cases.append(Case("chain", "\n".join(lines), rng.next(), rflags(rng), flags.mask()))
    # 128- and 256-bit add/subtract with carry, as bignum code does it.
    for n in range(40):
        words = rng.choice([2, 3, 4])
        op, carry_op = rng.choice([("add", "adc"), ("sub", "sbb")])
        lines = []
        for w in range(words):
            lines.append(f"mov rax, qword ptr [r15 + {8 * w + 0x100}]")
            lines.append(f"{op if w == 0 else carry_op} qword ptr [r15 + {8 * w}], rax")
        lines.append("setc cl")
        cases.append(Case(f"bignum_{op}{words * 64}", "\n".join(lines), rng.next(),
                          {BASE_INDEX: SCRATCH + rng.below(0x400) * 8}))
    return cases, []


SHIFTS = ["shl", "shr", "sar", "rol", "ror", "rcl", "rcr", "sal"]


def shift_flags(mnemonic, size, count):
    """Writes/undefined/reads for one shift or rotate by a known count (SDM vol. 2B, SAL/SAR/
    SHL/SHR and RCL/RCR/ROL/ROR)."""
    mask = 0x3F if size == 64 else 0x1F
    masked = count & mask
    reads = CF if mnemonic in ("rcl", "rcr") else 0
    if masked == 0:
        return 0, 0, reads
    if mnemonic in ("rol", "ror", "rcl", "rcr"):
        effective = masked
        if mnemonic in ("rcl", "rcr") and size < 32:
            effective = masked % (size + 1)
        writes = CF | OF
        undefined = 0 if masked == 1 else OF
        if mnemonic in ("rol", "ror") and size < 32 and masked % size == 0:
            # the rotate is a no-op on the value but still writes CF from it
            pass
        return writes, undefined, reads
    writes = ARITH
    undefined = AF | (0 if masked == 1 else OF)
    if size < 32 and masked >= size:
        undefined |= CF
    return writes, undefined, reads


def shift_cases():
    cases = []
    rng = Rng(2)
    for mnemonic in SHIFTS:
        for size in SIZES:
            for form in ["1", "imm", "cl", "m_imm", "m_cl"]:
                for _ in range(4):
                    over = rflags(rng)
                    if form == "1":
                        count = 1
                    elif form in ("imm", "m_imm"):
                        count = rng.choice([0, 1, 2, size - 1, size, size + 1, 31, 32, 63,
                                            rng.below(256)])
                    else:
                        count = rng.choice([0, 1, 2, size - 1, size, size + 1, 31, 32, 33, 63,
                                            64, 65, rng.below(256)])
                        over[GPR_INDEX["rcx"]] = (rng.next() & ~0xFF) | count
                    count &= 0xFF
                    if form.startswith("m"):
                        m, o = mem(rng, size)
                        over.update(o)
                        target = m
                    else:
                        avoid = {"cl", "cx", "ecx", "rcx", "ch"} if "cl" in form else set()
                        target = reg(rng, size, avoid)
                    operand = {"1": "1", "imm": str(count), "cl": "cl", "m_imm": str(count),
                               "m_cl": "cl"}[form]
                    writes, undefined, reads = shift_flags(mnemonic, size, count)
                    flags = Flags()
                    flags.op(writes, undefined, reads)
                    cases.append(Case(f"{mnemonic}{size}_{form}_{count}",
                                      f"{mnemonic} {target}, {operand}", rng.next(), over,
                                      flags.mask()))
    for mnemonic in ["shld", "shrd"]:
        for size in [16, 32, 64]:
            for form in ["imm", "cl", "m_imm"]:
                for _ in range(8):
                    over = rflags(rng)
                    count = rng.choice([0, 1, 2, 7, size - 1, size // 2, rng.below(size)])
                    if size == 16 and rng.chance(1, 4):
                        count = rng.choice([16, 17, 20, 31])  # result undefined above 16
                        continue
                    a, b = pair(rng, size)
                    if form == "cl":
                        over[GPR_INDEX["rcx"]] = (rng.next() & ~0xFF) | count
                        while a in ("cx", "ecx", "rcx") or b in ("cx", "ecx", "rcx"):
                            a, b = pair(rng, size)
                        text = f"{mnemonic} {a}, {b}, cl"
                    elif form == "imm":
                        text = f"{mnemonic} {a}, {b}, {count}"
                    else:
                        m, o = mem(rng, size)
                        over.update(o)
                        b = reg(rng, size, avoid=("r14", "r14d", "r14w"))
                        text = f"{mnemonic} {m}, {b}, {count}"
                    masked = count & (0x3F if size == 64 else 0x1F)
                    flags = Flags()
                    if masked:
                        flags.op(ARITH, AF | (OF if masked != 1 else 0))
                    cases.append(Case(f"{mnemonic}{size}_{form}", text, rng.next(), over,
                                      flags.mask()))
    for mnemonic in ["sarx", "shlx", "shrx", "rorx"]:
        for size in [32, 64]:
            for _ in range(10):
                a, b = pair(rng, size)
                if mnemonic == "rorx":
                    text = f"rorx {a}, {b}, {rng.below(size * 2)}"
                else:
                    c = reg(rng, size)
                    text = f"{mnemonic} {a}, {b}, {c}"
                cases.append(Case(f"{mnemonic}{size}", text, rng.next(), rflags(rng)))
    return cases, []


def muldiv_cases():
    cases = []
    rng = Rng(3)
    mul_flags = (CF | OF | SZP | AF, SZP | AF)
    for mnemonic in ["mul", "imul"]:
        for size in SIZES:
            for form in ["r", "m"]:
                for _ in range(8):
                    over = rflags(rng)
                    if form == "r":
                        src = reg(rng, size)
                    else:
                        src, o = mem(rng, size)
                        over.update(o)
                    flags = Flags()
                    flags.op(*mul_flags)
                    cases.append(Case(f"{mnemonic}{size}_{form}", f"{mnemonic} {src}", rng.next(),
                                      over, flags.mask()))
    for size in [16, 32, 64]:
        for form in ["rr", "rri", "rm", "rmi"]:
            for _ in range(8):
                over = rflags(rng)
                a, b = pair(rng, size)
                if form == "rr":
                    text = f"imul {a}, {b}"
                elif form == "rri":
                    text = f"imul {a}, {b}, {imm(rng, size)}"
                else:
                    m, o = mem(rng, size)
                    over.update(o)
                    a = reg(rng, size, avoid=("r14", "r14d", "r14w"))
                    text = f"imul {a}, {m}" + (f", {imm(rng, size)}" if form == "rmi" else "")
                flags = Flags()
                flags.op(*mul_flags)
                cases.append(Case(f"imul{size}_{form}", text, rng.next(), over, flags.mask()))
    for mnemonic in ["div", "idiv"]:
        for size in SIZES:
            for form in ["r", "m"]:
                for trial in range(12):
                    over = rflags(rng)
                    # Mostly divisions that fit; some that overflow or divide by zero (#DE).
                    if form == "r":
                        avoid = {8: ("al", "ah"), 16: ("ax", "dx"), 32: ("eax", "edx"),
                                 64: ("rax", "rdx")}[size]
                        src = reg(rng, size, avoid=avoid + ("dl", "dh"))
                    else:
                        src, o = mem(rng, size)
                        over.update(o)
                    if trial < 9 and form == "r":
                        # keep the high half of the dividend small so the quotient fits
                        name = {8: "rax", 16: "rdx", 32: "rdx", 64: "rdx"}[size]
                        if size == 8:
                            over[GPR_INDEX["rax"]] = rng.next() & ~0xFF00 | (rng.below(4) << 8)
                        else:
                            over[GPR_INDEX[name]] = rng.choice([0, 1, 2**64 - 1, rng.below(16)])
                        wide_name = wide(src)
                        if wide_name != "rax" and wide_name != "rdx":
                            over[GPR_INDEX[wide_name]] = (rng.next() | 1 << (size - 2)) & (
                                2**64 - 1)
                    flags = Flags()
                    flags.op(ARITH, ARITH)
                    cases.append(Case(f"{mnemonic}{size}_{form}", f"{mnemonic} {src}", rng.next(),
                                      over, flags.mask()))
    for _ in range(20):
        cases.append(Case("mulx", f"mulx {reg(rng, 64)}, {reg(rng, 64)}, {reg(rng, 64)}",
                          rng.next(), rflags(rng)))
        cases.append(Case("mulx32", f"mulx {reg(rng, 32)}, {reg(rng, 32)}, {reg(rng, 32)}",
                          rng.next(), rflags(rng)))
    # Sign extensions that feed division in compiled code.
    for text in ["cbw", "cwde", "cdqe", "cwd", "cdq", "cqo"]:
        for _ in range(4):
            cases.append(Case(text, text, rng.next(), rflags(rng)))
    return cases, []


def bit_cases():
    cases = []
    rng = Rng(4)
    for mnemonic in ["bt", "bts", "btr", "btc"]:
        for size in [16, 32, 64]:
            for form in ["rr", "ri", "mi", "mr"]:
                for _ in range(6):
                    over = rflags(rng)
                    if form == "rr":
                        a, b = pair(rng, size)
                        text = f"{mnemonic} {a}, {b}"
                    elif form == "ri":
                        text = f"{mnemonic} {reg(rng, size)}, {rng.below(256)}"
                    elif form == "mi":
                        m, o = mem(rng, size)
                        over.update(o)
                        text = f"{mnemonic} {m}, {rng.below(256)}"
                    else:
                        # bit-string addressing: the bit offset reaches past the operand, both
                        # forwards and backwards (SDM vol. 2A, BT)
                        b = reg(rng, size, avoid=("r14", "r14d", "r14w"))
                        b64 = wide(b)
                        over[BASE_INDEX] = SCRATCH + 0x4000
                        over[GPR_INDEX[b64]] = (rng.below(0x8000) - 0x4000) & (2**64 - 1)
                        text = f"{mnemonic} {PTR[size]} ptr [r15], {b}"
                    flags = Flags()
                    flags.op(CF | OF | SF | AF | PF, OF | SF | AF | PF)
                    cases.append(Case(f"{mnemonic}{size}_{form}", text, rng.next(), over,
                                      flags.mask()))
    for mnemonic in ["bsf", "bsr"]:
        for size in [16, 32, 64]:
            for _ in range(10):
                a, b = pair(rng, size)
                b64 = wide(b)
                over = rflags(rng)
                if rng.chance(4, 5):
                    over[GPR_INDEX[b64]] = (rng.next() >> rng.below(64)) | 1 << rng.below(size)
                    flags = Flags()
                    flags.op(ARITH, ARITH & ~ZF)
                    cases.append(Case(f"{mnemonic}{size}", f"{mnemonic} {a}, {b}", rng.next(),
                                      over, flags.mask()))
                else:
                    # zero source: ZF set, destination left alone on both vendors in practice
                    # but architecturally undefined on Intel, so check only the flag
                    over[GPR_INDEX[b64]] = 0
                    flags = Flags()
                    flags.op(ARITH, ARITH & ~ZF)
                    cases.append(Case(f"{mnemonic}{size}_zero",
                                      f"{mnemonic} {a}, {b}\nmov {a}, 0", rng.next(), over,
                                      flags.mask()))
    for mnemonic, writes, undefined in [("lzcnt", CF | ZF, OF | SF | PF | AF),
                                        ("tzcnt", CF | ZF, OF | SF | PF | AF),
                                        ("popcnt", ARITH, 0)]:
        for size in [16, 32, 64]:
            for form in ["r", "m"]:
                for _ in range(6):
                    over = rflags(rng)
                    a, b = pair(rng, size)
                    if form == "m":
                        b, o = mem(rng, size)
                        a = reg(rng, size, avoid=("r14", "r14d", "r14w"))
                        over.update(o)
                    elif rng.chance(1, 4):
                        b64 = wide(b)
                        over[GPR_INDEX[b64]] = rng.choice([0, 1, 2**63, 2**64 - 1])
                    flags = Flags()
                    flags.op(writes, undefined)
                    cases.append(Case(f"{mnemonic}{size}_{form}", f"{mnemonic} {a}, {b}",
                                      rng.next(), over, flags.mask()))
    for size in [32, 64]:
        for _ in range(6):
            cases.append(Case(f"bswap{size}", f"bswap {reg(rng, size)}", rng.next()))
    for size in [16, 32, 64]:
        for _ in range(6):
            cases.append(Case(f"movbe_load{size}", f"movbe {reg(rng, size, ('r14', 'r14d', 'r14w'))}, {mem(rng, size)[0]}",
                              rng.next(), {BASE_INDEX: SCRATCH, GPR_INDEX['r14']: 8}))
            cases.append(Case(f"movbe_store{size}", f"movbe {mem(rng, size)[0]}, {reg(rng, size)}",
                              rng.next(), {BASE_INDEX: SCRATCH, GPR_INDEX['r14']: 8}))
    for size, src_sizes in [(32, [8, 16, 32]), (64, [8, 64])]:
        for src_size in src_sizes:
            for form in ["r", "m"]:
                for _ in range(6):
                    over = {BASE_INDEX: SCRATCH, GPR_INDEX["r14"]: 4}
                    dst = reg(rng, size, ("r14", "r14d"))
                    if form == "r":
                        src = reg(rng, src_size)
                        if size == 64 and src_size == 8 and src in R8_LEGACY[4:]:
                            src = "bl"
                    else:
                        src, o = mem(rng, src_size)
                        over.update(o)
                    cases.append(Case(f"crc32_{size}_{src_size}{form}", f"crc32 {dst}, {src}",
                                      rng.next(), over))
    return cases, []


BMI = {
    "andn": ("rrr", SF | ZF | OF | CF, AF | PF),
    "bextr": ("rrr", ARITH, AF | SF | PF),
    "blsi": ("rr", ARITH, AF | PF),
    "blsmsk": ("rr", ARITH, AF | PF),
    "blsr": ("rr", ARITH, AF | PF),
    "bzhi": ("rrr", ARITH, AF | PF),
    "pdep": ("rrr", 0, 0),
    "pext": ("rrr", 0, 0),
}


def bmi_cases():
    cases = []
    rng = Rng(5)
    for mnemonic, (shape, writes, undefined) in BMI.items():
        for size in [32, 64]:
            for form in ["r", "m"]:
                for _ in range(10):
                    over = rflags(rng)
                    a = reg(rng, size, ("r14", "r14d"))
                    b = reg(rng, size, ("r14", "r14d"))
                    last = reg(rng, size, ("r14", "r14d"))
                    if mnemonic in ("bextr", "bzhi"):
                        # control register: start/length bytes in interesting ranges
                        last64 = wide(last)
                        control = rng.below(80) | rng.below(80) << 8
                        over[GPR_INDEX[last64]] = (rng.next() & ~0xFFFF) | control \
                            if rng.chance(1, 4) else control
                    if form == "m":
                        m, o = mem(rng, size)
                        over.update(o)
                    else:
                        m = None
                    if shape == "rr":
                        text = f"{mnemonic} {a}, {m or b}"
                    elif mnemonic in ("bextr", "bzhi"):
                        text = f"{mnemonic} {a}, {m or b}, {last}"
                    else:
                        text = f"{mnemonic} {a}, {b}, {m or last}"
                    flags = Flags()
                    flags.op(writes, undefined)
                    cases.append(Case(f"{mnemonic}{size}_{form}", text, rng.next(), over,
                                      flags.mask()))
    for mnemonic, flag in [("adcx", CF), ("adox", OF)]:
        for size in [32, 64]:
            for _ in range(10):
                a, b = pair(rng, size)
                cases.append(Case(f"{mnemonic}{size}", f"{mnemonic} {a}, {b}", rng.next(),
                                  rflags(rng)))
    # The mulx/adcx/adox multiply-accumulate idiom of big-number libraries.
    for n in range(20):
        lines = ["xor eax, eax", "mov rdx, qword ptr [r15]"]
        for w in range(4):
            lines.append(f"mulx r9, r8, qword ptr [r15 + {8 * (w + 1)}]")
            lines.append(f"adcx r8, qword ptr [r15 + {0x100 + 8 * w}]")
            lines.append(f"adox r8, r10")
            lines.append(f"mov qword ptr [r15 + {0x200 + 8 * w}], r8")
            lines.append("mov r10, r9")
        cases.append(Case("mulx_adx_row", "\n".join(lines), rng.next(),
                          {BASE_INDEX: SCRATCH + rng.below(0x100) * 8},
                          # the xor leaves AF undefined, and nothing after it sets AF
                          (ARITH & ~AF) | DF))
    return cases, []


CONDITIONS = ["o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge",
              "le", "g"]


def move_cases():
    cases = []
    rng = Rng(6)
    for cc in CONDITIONS:
        for size in [16, 32, 64]:
            for _ in range(4):
                a, b = pair(rng, size)
                cases.append(Case(f"cmov{cc}{size}", f"cmov{cc} {a}, {b}", rng.next(),
                                  rflags(rng)))
            m, o = mem(rng, size)
            over = rflags(rng)
            over.update(o)
            cases.append(Case(f"cmov{cc}{size}_m", f"cmov{cc} {reg(rng, size, ('r14', 'r14d', 'r14w'))}, {m}",
                              rng.next(), over))
        for _ in range(4):
            cases.append(Case(f"set{cc}", f"set{cc} {reg(rng, 8)}", rng.next(), rflags(rng)))
        # compare then branch-free select, as compilers emit it
        for size in [32, 64]:
            for _ in range(3):
                a, b = pair(rng, size)
                c, d = pair(rng, size)
                cases.append(Case(f"cmp_cmov{cc}{size}",
                                  f"cmp {a}, {b}\ncmov{cc} {c}, {d}\nset{cc} al", rng.next()))
    for dst, srcs in [(16, [8]), (32, [8, 16]), (64, [8, 16, 32])]:
        for src_size in srcs:
            for mnemonic in ["movzx", "movsx"]:
                if src_size == 32:
                    mnemonic = "movsxd" if mnemonic == "movsx" else "mov"
                    if mnemonic == "mov":
                        continue
                for _ in range(4):
                    s = reg(rng, src_size)
                    d = reg(rng, dst)
                    if src_size == 8 and s in R8_LEGACY[4:] and dst == 64:
                        s = "cl"
                    if src_size == 8 and s in R8_LEGACY[4:] and d.startswith("r") and \
                            d[1:2].isdigit():
                        s = "dl"
                    cases.append(Case(f"{mnemonic}{dst}_{src_size}", f"{mnemonic} {d}, {s}",
                                      rng.next()))
                    m, o = mem(rng, src_size)
                    cases.append(Case(f"{mnemonic}{dst}_{src_size}m",
                                      f"{mnemonic} {reg(rng, dst, ('r14', 'r14d', 'r14w'))}, {m}",
                                      rng.next(), o))
    # writes to 32-bit registers zero the upper half; 8/16-bit writes merge
    for size in SIZES:
        for _ in range(6):
            a, b = pair(rng, size)
            cases.append(Case(f"mov{size}_rr", f"mov {a}, {b}", rng.next()))
            cases.append(Case(f"mov{size}_ri", f"mov {reg(rng, size)}, {imm(rng, size)}",
                              rng.next()))
            m, o = mem(rng, size)
            cases.append(Case(f"mov{size}_store", f"mov {m}, {reg(rng, size)}", rng.next(), o))
            m, o = mem(rng, size)
            cases.append(Case(f"mov{size}_load", f"mov {reg(rng, size, ('r14', 'r14d', 'r14w', 'r14b'))}, {m}",
                              rng.next(), o))
    for _ in range(10):
        cases.append(Case("movabs", f"movabs {reg(rng, 64)}, {rng.next()}", rng.next()))
    # xchg, cmpxchg, xadd and their locked forms
    for size in SIZES:
        for _ in range(4):
            a, b = pair(rng, size)
            cases.append(Case(f"xchg{size}", f"xchg {a}, {b}", rng.next()))
            m, o = mem(rng, size)
            cases.append(Case(f"xchg{size}_m", f"xchg {m}, {reg(rng, size, ('r14', 'r14d', 'r14w', 'r14b'))}",
                              rng.next(), o))
            a, b = pair(rng, size)
            cases.append(Case(f"xadd{size}", f"xadd {a}, {b}", rng.next(), rflags(rng)))
            m, o = mem(rng, size)
            cases.append(Case(f"lock_xadd{size}", f"lock xadd {m}, {reg(rng, size, ('r14', 'r14d', 'r14w', 'r14b'))}",
                              rng.next(), o))
            a, b = pair(rng, size)
            cases.append(Case(f"cmpxchg{size}", f"cmpxchg {a}, {b}", rng.next(), rflags(rng)))
            # equal and unequal comparisons against memory
            m, o = mem(rng, size, align=size // 8)
            acc = {8: "al", 16: "ax", 32: "eax", 64: "rax"}[size]
            pre = f"mov {acc}, {m}\n" if rng.chance(1, 2) else ""
            cases.append(Case(f"lock_cmpxchg{size}", f"{pre}lock cmpxchg {m}, {reg(rng, size, ('r14', 'r14d', 'r14w', 'r14b', acc))}",
                              rng.next(), o))
    for _ in range(8):
        pre = "mov rax, qword ptr [r15]\nmov rdx, qword ptr [r15 + 8]\n" if rng.chance(1, 2) else ""
        cases.append(Case("cmpxchg16b", pre + "lock cmpxchg16b xmmword ptr [r15]", rng.next(),
                          {BASE_INDEX: SCRATCH + rng.below(0x100) * 16}))
        pre = "mov eax, dword ptr [r15]\nmov edx, dword ptr [r15 + 4]\n" if rng.chance(1, 2) else ""
        cases.append(Case("cmpxchg8b", pre + "lock cmpxchg8b qword ptr [r15]", rng.next(),
                          {BASE_INDEX: SCRATCH + rng.below(0x100) * 8}))
    # lea with every addressing shape, including 32-bit address size and wraparound
    for _ in range(60):
        base = rng.choice(R64)
        index = rng.choice([r for r in R64 if r != "rsp"])
        scale = rng.choice([1, 2, 4, 8])
        disp = rng.choice([0, 1, -1, 127, -128, 0x7FFFFFFF, -0x80000000, rng.below(2**32) - 2**31])
        dst_size = rng.choice([16, 32, 64])
        address = rng.choice([f"[{base} + {index}*{scale} + {disp}]", f"[{base} + {disp}]",
                              f"[{index}*{scale} + {disp}]", f"[{base} + {index}]"])
        if rng.chance(1, 4):
            address = address.replace(base, R32[R64.index(base)]).replace(
                index, R32[R64.index(index)])
        cases.append(Case(f"lea{dst_size}", f"lea {reg(rng, dst_size)}, {address}", rng.next()))
    # stack operations
    for _ in range(10):
        a, b = pair(rng, 64)
        cases.append(Case("push_pop", f"push {a}\npush {b}\npop {a}\npop {b}", rng.next()))
        cases.append(Case("push_imm", f"push {imm(rng, 32)}\npush {imm(rng, 8)}\npop rax\npop rcx",
                          rng.next()))
        cases.append(Case("push16", f"push {reg(rng, 16)}\npop {reg(rng, 16)}", rng.next()))
        m, o = mem(rng, 64)
        cases.append(Case("push_mem", f"push {m}\npop rax\npush rax\npop {m}", rng.next(), o))
    for _ in range(4):
        cases.append(Case("enter_leave", f"enter {rng.below(64) * 8}, 0\nmov qword ptr [rbp - 8], rax\nleave",
                          rng.next(), {GPR_INDEX["rbp"]: 0x7FF000}))
        cases.append(Case("enter_nested", f"enter 32, {rng.below(4) + 1}\nleave",
                          rng.next(), {GPR_INDEX["rbp"]: 0x7FF000}))
    # sahf/lahf/cmc/clc/stc/salc-free flag manipulation
    for text in ["lahf", "sahf", "cmc", "clc", "stc", "sahf\nlahf", "cld\nstd\npushfq\npop rax\ncld"]:
        for _ in range(3):
            mask = ARITH | DF
            if "pushfq" in text:
                continue
            cases.append(Case("flags_" + text.split()[0], text, rng.next(), rflags(rng), mask))
    return cases, []


def string_cases():
    cases = []
    rng = Rng(7)
    sizes = {"b": 1, "w": 2, "d": 4, "q": 8}
    for suffix, width in sizes.items():
        for op in ["movs", "stos", "lods", "cmps", "scas"]:
            for prefix in ["", "rep ", "repe ", "repne "]:
                if prefix in ("repe ", "repne ") and op not in ("cmps", "scas"):
                    continue
                if prefix == "rep " and op in ("cmps", "scas"):
                    continue
                if prefix == "rep " and op == "lods":
                    pass
                for direction in ["cld", "std"]:
                    for _ in range(3):
                        count = rng.choice([0, 1, 2, 3, 7, 16, 33, rng.below(300)])
                        over = {
                            GPR_INDEX["rsi"]: SCRATCH + 0x2000 + rng.below(0x400),
                            GPR_INDEX["rdi"]: SCRATCH + 0x6000 + rng.below(0x400),
                            GPR_INDEX["rcx"]: count,
                        }
                        over.update(rflags(rng))
                        setup = ""
                        if op in ("cmps", "scas") and rng.chance(1, 2):
                            # make a prefix of the two strings equal so repe runs a while
                            setup = (f"push rsi\npush rdi\npush rcx\nmov rcx, {rng.below(64)}\n"
                                     f"xchg rsi, rdi\nrep movsb\npop rcx\npop rdi\npop rsi\n")
                            setup = "cld\n" + setup
                        text = f"{setup}{direction}\n{prefix}{op}{suffix}"
                        if direction == "std":
                            text += "\ncld"
                        flags = Flags()
                        if op in ("cmps", "scas"):
                            flags.op(ARITH)
                        cases.append(Case(f"{prefix.strip() or 'one'}_{op}{suffix}_{direction}",
                                          text, rng.next(), over, flags.mask()))
    # overlapping moves, where element order is visible
    for _ in range(16):
        delta = rng.choice([1, 2, 3, 4, 7, 8, -1, -3, -8])
        width = rng.choice(list(sizes))
        base = SCRATCH + 0x3000
        cases.append(Case(f"rep_movs{width}_overlap", f"rep movs{width}", rng.next(), {
            GPR_INDEX["rsi"]: base, GPR_INDEX["rdi"]: base + delta,
            GPR_INDEX["rcx"]: rng.below(200)}))
    # 32-bit address size: rsi/rdi/rcx used as esi/edi/ecx
    for op in ["movsb", "stosd", "lodsw"]:
        for _ in range(3):
            cases.append(Case(f"addr32_{op}", f"rep {op.replace('s', 's', 1)} " if False else
                              f".byte 0x67\nrep {op}", rng.next(), {
                                  GPR_INDEX["rsi"]: (0xDEAD << 32) | (SCRATCH + 0x1000),
                                  GPR_INDEX["rdi"]: (0xBEEF << 32) | (SCRATCH + 0x5000),
                                  GPR_INDEX["rcx"]: (0x1234 << 32) | rng.below(100)}))
    return cases, []


def flow_cases():
    cases = []
    rng = Rng(8)
    for cc in CONDITIONS:
        for _ in range(6):
            text = (f"mov eax, 1\nj{cc} {{L}}taken\nmov eax, 2\n{{L}}taken:\n"
                    f"add eax, 10")
            cases.append(Case(f"j{cc}", text, rng.next(), rflags(rng)))
    for _ in range(10):
        count = rng.below(40)
        cases.append(Case("loop", f"xor eax, eax\n{{L}}top:\ninc eax\nloop {{L}}top", rng.next(),
                          {GPR_INDEX["rcx"]: count or 1}))
        cases.append(Case("loope", f"{{L}}top:\ncmp byte ptr [r15 + rcx], 0x55\nloopne {{L}}top",
                          rng.next(), {GPR_INDEX["rcx"]: rng.below(100) + 1, BASE_INDEX: SCRATCH}))
        cases.append(Case("jrcxz", "jrcxz {L}skip\nmov eax, 7\n{L}skip:\nnop", rng.next(),
                          {GPR_INDEX["rcx"]: rng.choice([0, 1, 1 << 32])}))
        cases.append(Case("jecxz", "jecxz {L}skip\nmov eax, 7\n{L}skip:\nnop", rng.next(),
                          {GPR_INDEX["rcx"]: rng.choice([0, 1, 1 << 32])}))
    for _ in range(10):
        cases.append(Case("call_ret", "call {L}f\nadd rax, 1\njmp {L}end\n{L}f:\nmov rax, [rsp]\n"
                          "ret\n{L}end:\nnop", rng.next()))
        cases.append(Case("call_ret_imm", "push 5\ncall {L}f\njmp {L}end\n{L}f:\nret 8\n{L}end:\nnop",
                          rng.next()))
        cases.append(Case("call_indirect", "lea rax, [rip + {L}f]\ncall rax\njmp {L}end\n{L}f:\n"
                          "lea rcx, [rcx + 1]\nret\n{L}end:\nnop", rng.next()))
        cases.append(Case("jmp_table",
                          "and rdi, 3\nlea rax, [rip + {L}table]\nmovsxd rcx, dword ptr [rax + rdi*4]\n"
                          "add rax, rcx\njmp rax\n{L}a:\nmov edx, 1\njmp {L}end\n{L}b:\nmov edx, 2\n"
                          "jmp {L}end\n{L}c:\nmov edx, 3\njmp {L}end\n{L}d:\nmov edx, 4\njmp {L}end\n"
                          "{L}table:\n.long {L}a - {L}table, {L}b - {L}table, {L}c - {L}table, "
                          "{L}d - {L}table\n{L}end:\nnop", rng.next()))
    # recursion: fib(n) through the stack
    for n in range(12):
        text = ("mov edi, %d\ncall {L}fib\njmp {L}end\n{L}fib:\ncmp edi, 2\njb {L}base\npush rdi\n"
                "dec edi\ncall {L}fib\npop rdi\npush rax\nsub edi, 2\ncall {L}fib\npop rcx\n"
                "add rax, rcx\nret\n{L}base:\nmov eax, edi\nret\n{L}end:\nnop") % (n + 3)
        cases.append(Case(f"fib{n + 3}", text, rng.next()))
    # a branchy loop: collatz steps for a few starting values
    for _ in range(12):
        start = rng.below(10000) + 1
        text = ("mov rax, %d\nxor ecx, ecx\n{L}top:\ncmp rax, 1\nje {L}end\ninc ecx\ntest al, 1\n"
                "jz {L}even\nlea rax, [rax + rax*2 + 1]\njmp {L}top\n{L}even:\nshr rax, 1\n"
                "jmp {L}top\n{L}end:\nnop") % start
        cases.append(Case("collatz", text, rng.next()))
    return cases, []


CATEGORIES = {
    "alu": ("Two- and one-operand ALU instructions, lock prefixes, flag chains and carries.",
            alu_cases),
    "shifts": ("Shifts, rotates, double shifts and the BMI2 shifts at boundary counts.",
               shift_cases),
    "muldiv": ("Multiplies, divides (including #DE), mulx and sign extensions.", muldiv_cases),
    "bits": ("Bit tests, scans, counts, bswap, movbe and crc32.", bit_cases),
    "bmi": ("BMI1/BMI2 bit manipulation and the ADX carry chains.", bmi_cases),
    "moves": ("cmov/setcc, extensions, register merging, exchanges, lea and the stack.",
              move_cases),
    "strings": ("String instructions with rep prefixes in both directions.", string_cases),
    "flow": ("Branches, loops, calls, returns, jump tables and recursion.", flow_cases),
}
