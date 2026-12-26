"""What depends on the processor or on the operating system but is still a function of the case: the
x87 instruction and operand pointers in every state image, MXCSR_MASK, which components xsave calls
in use, the descriptors of Linux's GDT that lar, lsl, verr and verw can see, and the FS and GS bases.

A case leaves what it is about in general registers. Those that two processors may answer
differently are in the OVERRIDE_PROCESSOR_REGISTERS label (a bit per register): recorded, not
compared. provenance.json has the CPUID bits that say which behaviour this host has."""

from hwcorpus import (ARITH, Case, DF, MODE_COMPAT32, MODE_USER64, OVERRIDE_MODE,
                      OVERRIDE_PROCESSOR_REGISTERS, Rng, SCRATCH, STACK_TOP)

AT = SCRATCH + 0x4000
DATA = SCRATCH + 0x5000
RAX, RCX, RDX, RBX, RSP, RSI, RDI = 0, 1, 2, 3, 4, 6, 7
R8, R9, R10, R11, R12, R13, R14 = range(8, 15)
CODES_IGNORED = 0x4700 << 16
UNMASK_ALL = "mov word ptr [rsi + 8], 0x340\nfldcw word ptr [rsi + 8]\n"

# What ran last before the image is written. rsi points at an SNaN, 1.0, and a control word. The
# exceptions of the second group are unmasked, which is when all processors save everything.
MASKED = {
    "nothing": "", "register": "fld1\nfadd st, st(0)", "memory": "fld dword ptr [rsi + 4]",
    "store": "fld1\nfstp qword ptr [rsi + 16]", "register_after_memory": "fld dword ptr [rsi + 4]\nfchs",
    "prefixed": "fld1\n.byte 0x3e, 0x66\nfadd dword ptr [rsi + 4]", "fnop": "fnop", "ffree": "ffree st(1)",
    "fincstp": "fld1\nfincstp", "fxch": "fld1\nfld1\nfxch", "compare": "fld1\nfld1\nfucomi st, st(1)",
    "invalid": "fld1\nfadd dword ptr [rsi]", "fwait": "fld1\nfwait", "mmx": "fld1\nmovd mm0, eax",
    "emms": "fld1\nemms", "sse": "fld1\naddps xmm0, xmm1",
    # The control instructions, which leave the pointers at the instruction before them, or clear them.
    "fnclex": "fld1\nfnclex", "fldcw": "fld1\nfldcw word ptr [rsi + 10]", "fnstcw": "fld1\nfnstcw word ptr [rsi + 10]",
    "fnstsw": "fld1\nfnstsw ax", "fnstsw_memory": "fld1\nfnstsw word ptr [rsi + 12]", "fninit": "fld1\nfninit",
    "fnsave": "fld1\nfnsave [rsi + 64]", "frstor": "fld1\nfnsave [rsi + 64]\nfldz\nfrstor [rsi + 64]",
    "fldenv": "fld1\nfnstenv [rsi + 64]\nfldz\nfldenv [rsi + 64]",
    "fxrstor": "fld1\nfxsave [rsi + 64]\nfldz\nfxrstor [rsi + 64]",
}
UNMASKED = {
    "invalid_memory": "fld1\nfadd dword ptr [rsi]", "zero_divide": "fldz\nfld1\nfdivrp",
    "stack_underflow": "fchs", "denormal": "mov dword ptr [rsi], 1\nfld dword ptr [rsi]",
    "precision_store": "fldpi\nfstp dword ptr [rsi + 16]",
    "then_fnclex": "fld1\nfadd dword ptr [rsi]\nfnclex\nfldz",
}
# image: (instruction, 64-bit code only, where FIP, FCS, FOP, FDP and FDS are, as (offset, bytes))
IMAGES = {
    "fnstenv": ("fnstenv [rbx]", False, ((12, 4), (16, 2), (18, 2), (20, 4), (24, 2))),
    "fnstenv16": (".byte 0x66\nfnstenv [rbx]", False, ((6, 2), (8, 2), None, (10, 2), (12, 2))),
    "fnsave": ("fnsave [rbx]", False, ((12, 4), (16, 2), (18, 2), (20, 4), (24, 2))),
    "fxsave": ("fxsave [rbx]", False, ((8, 4), (12, 2), (6, 2), (16, 4), (20, 2))),
    "fxsave64": ("fxsave64 [rbx]", True, ((8, 8), None, (6, 2), (16, 8), None)),
    "xsave": ("mov eax, 3\nxor edx, edx\nxsave [rbx]", False, ((8, 4), (12, 2), (6, 2), (16, 4), (20, 2))),
    "xsave64": ("mov eax, 3\nxor edx, edx\nxsave64 [rbx]", True, ((8, 8), None, (6, 2), (16, 8), None)),
    "xsavec64": ("mov eax, 3\nxor edx, edx\nxsavec64 [rbx]", True, ((8, 8), None, (6, 2), (16, 8), None)),
}
# FIP, FCS, FOP, FDP, FDS and MXCSR_MASK go here; 32-bit code has no more registers than these.
WIDE_TARGETS = (R8, R9, R10, R11, R12, R13)
NARROW_TARGETS = (RAX, RCX, RDX, RDI, 5, None)
NAMES64 = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi"] + [f"r{n}" for n in range(8, 16)]
NAMES32 = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"] + [f"r{n}d" for n in range(8, 16)]
MXCSR_MASK_AT = 28
XSAVE_RESERVED, XSAVE_LEGACY_AND_HEADER = 528, 576


def take(field, target):
    """Moves an image's field to a register and zeroes it, so that the rest can be compared."""
    offset, size = field
    wide, narrow = NAMES64[target], NAMES32[target]
    load = {2: f"movzx {narrow}, word ptr [rbx + {offset}]", 4: f"mov {narrow}, dword ptr [rbx + {offset}]",
            8: f"mov {wide}, qword ptr [rbx + {offset}]"}[size]
    pointer = {2: "word", 4: "dword", 8: "qword"}[size]
    return f"{load}\nmov {pointer} ptr [rbx + {offset}], 0\n"


def pointer_case(rng, setup_name, setup, unmasked, image, code32):
    save, _only64, fields = IMAGES[image]
    targets = NARROW_TARGETS if code32 else WIDE_TARGETS
    asm = "mov dword ptr [rsi], 0x7fa00000\nmov dword ptr [rsi + 4], 0x3f800000\nmov word ptr [rsi + 10], 0x37f\n"
    asm += (UNMASK_ALL if unmasked else "") + (setup + "\n" if setup else "") + save + "\n"
    processor = 0
    for index, (field, target) in enumerate(zip(fields, targets)):
        if field is None:
            continue
        asm += take(field, target)
        # Everybody saves FIP. FOP and FDP follow every instruction on AMD and only unmasked
        # exceptions on Intel, and Intel has done away with the selectors.
        exception = unmasked and setup_name != "then_fnclex"
        if index in (1, 4) or index == 2 and not exception or index == 3 and not (exception and "[rsi" in setup):
            processor |= 1 << target
    if "xsave" in image or "fxsave" in image:
        if code32:
            asm += f"mov dword ptr [rbx + {MXCSR_MASK_AT}], 0\n"
        else:
            asm += take((MXCSR_MASK_AT, 4), R13)
            processor |= 1 << R13
    if image == "xsavec64":
        # The SDM has xsavec leave the header's reserved bytes alone, as this host does. We are not
        # sure the APM does not have them zeroed.
        asm += f"mov r14, qword ptr [rbx + {XSAVE_RESERVED}]\n"
        asm += "".join(f"mov qword ptr [rbx + {n}], 0\n" for n in range(XSAVE_RESERVED, XSAVE_LEGACY_AND_HEADER, 8))
        processor |= 1 << R14
    asm += "fninit"
    if "[rsi + 64]" in setup:
        # The setup's own image has the pointers too.
        asm += "".join(f"\nmov dword ptr [rsi + {64 + offset}], 0" for offset in range(4, 32, 4))
    if code32:
        asm = ".code32\n" + asm.replace("[rbx", "[ebx").replace("[rsi", "[esi")
    overrides = {RBX: AT, RSI: DATA, OVERRIDE_MODE: MODE_COMPAT32 if code32 else MODE_USER64,
                 OVERRIDE_PROCESSOR_REGISTERS: processor}
    if code32:
        overrides[RSP] = STACK_TOP & 0xFFFFFFFF
    kind = "unmasked" if unmasked else "last"
    return Case(f"{image}_{kind}" + ("_32" if code32 else ""), asm, rng.next(), overrides,
                CODES_IGNORED | DF | ARITH)


def pointer_cases(rng):
    for image, (_save, only64, _fields) in IMAGES.items():
        for code32 in (False, True):
            if code32 and only64:
                continue
            for unmasked, setups in ((False, MASKED), (True, UNMASKED)):
                for name, setup in setups.items():
                    # Every setup through two images; the others show how each image lays them out.
                    if image not in ("fnstenv", "fxsave64") and name not in (
                            "nothing", "memory", "register_after_memory", "invalid_memory", "zero_divide"):
                        continue
                    if "xsave" in image and name == "nothing":
                        continue  # a component in its initial configuration need not be written
                    yield pointer_case(rng, name, setup, unmasked, image, code32)


# How to put each component of XCR0 in its initial configuration and take it out again.
INITIAL = "fninit\nmov dword ptr [rsi], 0x1f80\nldmxcsr dword ptr [rsi]\nvzeroall\n" + \
    "".join(f"vpxord zmm{n}, zmm{n}, zmm{n}\n" for n in range(16, 32)) + \
    "".join(f"kxorq k{n}, k{n}, k{n}\n" for n in range(8))
DIRTY = {"none": "", "x87": "fld1\n", "x87_control": "mov word ptr [rsi], 0x27f\nfldcw word ptr [rsi]\n",
         "sse": "movd xmm3, eax\n", "mxcsr": "mov dword ptr [rsi], 0x3f80\nldmxcsr dword ptr [rsi]\n",
         "avx": "vpcmpeqb ymm3, ymm3, ymm3\n", "opmask": "kxnorq k3, k3, k3\n",
         "zmm_low": "vpternlogd zmm3, zmm3, zmm3, 0xff\n", "zmm_high": "vpternlogd zmm19, zmm19, zmm19, 0xff\n",
         "zmm_high_128": "vpcmpeqd k1, xmm3, xmm3\nkxorq k1, k1, k1\nvmovd xmm19, esi\n"}
USED_COMPONENTS = {"none": 0, "x87": 1, "x87_control": 1, "sse": 2, "mxcsr": 2, "avx": 6, "opmask": 0x20,
                   "zmm_low": 0x46, "zmm_high": 0x80, "zmm_high_128": 0x80}
COMPONENTS = 0xE7


def in_use_cases(rng):
    """XGETBV(1) and the XSTATE_BV of each way of saving. A component that is not in its initial
    configuration has to be reported in use (r12); of one that is, the processor may say either."""
    for name, dirty in DIRTY.items():
        asm = INITIAL + dirty + "mov ecx, 1\nxgetbv\nmov r8d, eax\n"
        for target, save in ((9, "xsave"), (10, "xsaveopt"), (11, "xsavec")):
            asm += "".join(f"mov qword ptr [rbx + {n}], 0\n" for n in range(512, 576, 8))
            asm += f"mov eax, {COMPONENTS}\nxor edx, edx\n{save} [rbx]\nmov r{target}, qword ptr [rbx + 512]\n"
        # AMX, which not every processor has, may be in XGETBV's answer.
        asm += f"and r8d, {COMPONENTS}\nmov r12, r8\nand r12, r9\nand r12, r10\nand r12, r11\nand r12d, {USED_COMPONENTS[name]}\n"
        # The images hold what the processor chose to write.
        asm += "lea rdi, [rbx]\nmov ecx, 512\nxor eax, eax\nrep stosq\n"
        overrides = {RBX: AT, RSI: DATA, OVERRIDE_MODE: MODE_USER64,
                     OVERRIDE_PROCESSOR_REGISTERS: 1 << R8 | 1 << R9 | 1 << R10 | 1 << R11}
        yield Case("components_in_use", asm, rng.next(), overrides, ARITH | DF)


# Linux's GDT (asm/segment.h) as a process sees it, with null and what is beyond the limit. The
# TSS, LDT, TLS and per-CPU entries hold what the kernel likes.
SELECTORS = [0, 3, 0x08, 0x0B, 0x10, 0x13, 0x18, 0x1B, 0x20, 0x23, 0x28, 0x2B, 0x30, 0x33, 0x80, 0xFFF8, 0xFFFB,
             # an entry of the local descriptor table there is none of
             0x04, 0x0F]


def descriptor_cases(rng):
    for selector in SELECTORS:
        for text in ("lar eax, cx", "lar rax, cx", "lar ax, cx", "lsl eax, cx", "lsl rax, cx", "lsl ax, cx",
                     "verr cx", "verw cx"):
            mnemonic = text.split()[0]
            for code32 in (False, True):
                if code32 and "rax" in text:
                    continue
                if code32 and selector not in (0x10, 0x23, 0x2B, 0x33, 0x80):
                    continue
                yield Case(mnemonic + ("_32" if code32 else ""), (".code32\n" if code32 else "") + text, rng.next(),
                           {RCX: rng.next() & ~0xFFFF | selector, OVERRIDE_MODE: MODE_COMPAT32 if code32 else MODE_USER64,
                            **({RSP: STACK_TOP & 0xFFFFFFFF} if code32 else {})}, ARITH | DF)
    for selector in (0x23, 0x2B, 0x33, 0x80):
        for mnemonic in ("lar", "lsl"):
            yield Case(mnemonic, f"mov word ptr [rsi], {selector}\n{mnemonic} edx, word ptr [rsi]", rng.next(),
                       {RSI: DATA, OVERRIDE_MODE: MODE_USER64}, ARITH | DF)


def base_cases(rng):
    """The FS and GS bases, put back before the recorder needs them."""
    bases = [0, SCRATCH, DATA, 0x7FFFFFFFF000, 0xFFFF800000000000, 2**64 - 1, 0x12345678 << 32 | SCRATCH]
    for segment in ("fs", "gs"):
        for base in bases:
            canonical = (base >> 47) in (0, 0x1FFFF)
            for size, name in ((8, "rax"), (4, "eax")):
                if size == 8 and not canonical:
                    continue
                asm = f"rd{segment}base r15\nwr{segment}base {name}\nrd{segment}base rcx\nrd{segment}base edx\n"
                usable = (base if size == 8 else base & 0xFFFFFFFF) in (SCRATCH, DATA)
                if usable:
                    asm += (f"mov rbx, qword ptr {segment}:[0x18]\nlea rdi, {segment}:[0x20]\n"
                            f"mov dword ptr {segment}:[rsi], ebx\nadd dword ptr {segment}:[esi + 8], 3\n")
                asm += f"wr{segment}base r15\nxor r15d, r15d"
                yield Case(f"{segment}base", asm, rng.next(), {RAX: base, RSI: 0x140, OVERRIDE_MODE: MODE_USER64}, ARITH | DF)
        # Not canonical with 57 bits either, so refused by every processor.
        for base in (1 << 56, 0x8000 << 48, 0x7FFF << 48):
            yield Case(f"{segment}base", f"wr{segment}base rax", rng.next(), {RAX: base, OVERRIDE_MODE: MODE_USER64}, ARITH | DF)


def cases(seed=0x7403):
    rng = Rng(seed)
    all_cases = [*pointer_cases(rng), *in_use_cases(rng), *descriptor_cases(rng), *base_cases(rng)]
    return sorted(all_cases, key=lambda case: case.name), []


CATEGORIES = {
    "undefined_state": ("State that depends on the processor or the operating system: the x87 pointers, "
                        "MXCSR_MASK, components in use, Linux's descriptors, the FS and GS bases.", cases),
}
