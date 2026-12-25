"""Snippets run in ring 3, in 64-bit and in 32-bit code (`environment.rs`): what a sweep of single
instructions cannot aim at, because it needs a chosen address, selector or sequence."""

from hwcorpus import (Case, Rng, ARITH, DF, MODE_COMPAT32, MODE_USER64, OVERRIDE_MODE, SCRATCH,
                      STACK_TOP)

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8, R9 = range(10)
# Nothing is mapped from here to the stack's 0x700000.
SCRATCH_END = SCRATCH + 0x100000
UNMAPPED = 0x600000
PAGE = 0x1000
USER32_CS, USER_DS, USER_CS = 0x23, 0x2B, 0x33


class Cases:
    def __init__(self, seed):
        self.rng = Rng(seed)
        self.cases = []

    def add(self, mode, name, asm, overrides=None, flags=ARITH | DF):
        overrides = dict(overrides or {})
        overrides[OVERRIDE_MODE] = mode
        if mode == MODE_COMPAT32:
            # An interrupt during the case returns with rsp[63:32] cleared.
            overrides[RSP] = overrides.get(RSP, STACK_TOP) & 0xFFFFFFFF
            asm = ".code32\n" + asm
            name += "_32"
        self.cases.append(Case(name, asm, self.rng.next(), overrides, flags))

    def by_name(self):
        """Cases of one name together, in the order the names first came."""
        order = {}
        for case in self.cases:
            order.setdefault(case.name, len(order))
        return sorted(self.cases, key=lambda case: order[case.name])

    def both(self, name, asm, overrides=None, flags=ARITH | DF):
        """`asm` uses 32-bit register names, or {a}-style names for the address registers."""
        for mode, prefix in ((MODE_USER64, "r"), (MODE_COMPAT32, "e")):
            text = asm
            for register in ("ax", "cx", "dx", "bx", "sp", "bp", "si", "di"):
                text = text.replace("{" + register + "}", prefix + register)
            self.add(mode, name, text, overrides, flags)


# Every access size an instruction has, as (name, load, store).
ACCESSES = [
    (1, "mov al, byte ptr [{bx}]", "mov byte ptr [{bx}], al"),
    (2, "mov ax, word ptr [{bx}]", "mov word ptr [{bx}], ax"),
    (4, "mov eax, dword ptr [{bx}]", "mov dword ptr [{bx}], eax"),
    (8, "movq mm1, qword ptr [{bx}]", "movq qword ptr [{bx}], mm1"),
    (8, "movlps xmm1, qword ptr [{bx}]", "movlps qword ptr [{bx}], xmm1"),
    (10, "fld tbyte ptr [{bx}]", "fld1\nfstp tbyte ptr [{bx}]"),
    (16, "movups xmm1, xmmword ptr [{bx}]", "movups xmmword ptr [{bx}], xmm1"),
    (32, "vmovups ymm1, ymmword ptr [{bx}]", "vmovups ymmword ptr [{bx}], ymm1"),
    (64, "vmovups zmm1, zmmword ptr [{bx}]", "vmovups zmmword ptr [{bx}], zmm1"),
]


def fault_cases():
    c = Cases(0x7001)
    for size, load, store in ACCESSES:
        for text in (load, store):
            name = text.split("\n")[-1].split()[0]
            # wholly inside, crossing out of and wholly past the last mapped page, crossing in
            for at in {SCRATCH_END - size, SCRATCH_END - size // 2 - (size == 1),
                       SCRATCH_END, SCRATCH - size // 2 - (size == 1)}:
                c.both(f"edge_{name}", text, {RBX: at})
    read_modify_write = [
        "add dword ptr [{bx}], ecx", "inc dword ptr [{bx}]", "neg dword ptr [{bx}]",
        "shl dword ptr [{bx}], 3", "lock add dword ptr [{bx}], ecx", "xchg dword ptr [{bx}], ecx",
        "lock cmpxchg dword ptr [{bx}], ecx", "cmpxchg dword ptr [{bx}], ecx",
        "lock xadd dword ptr [{bx}], ecx", "lock cmpxchg8b qword ptr [{bx}]",
        "btc dword ptr [{bx}], 3", "rcl dword ptr [{bx}], 1", "shld dword ptr [{bx}], ecx, 5"]
    others = [
        "test dword ptr [{bx}], ecx", "cmp dword ptr [{bx}], 1", "movzx eax, word ptr [{bx}]",
        "imul eax, dword ptr [{bx}], 3", "div dword ptr [{bx}]", "push dword ptr [{bx}]",
        "pop dword ptr [{bx}]", "sete byte ptr [{bx}]", "movnti dword ptr [{bx}], eax",
        "call dword ptr [{bx}]", "jmp dword ptr [{bx}]", "fild qword ptr [{bx}]",
        "fbld tbyte ptr [{bx}]", "fld1\nfbstp tbyte ptr [{bx}]", "fldenv [{bx}]", "fnstenv [{bx}]",
        "frstor [{bx}]", "fnsave [{bx}]", "fldcw word ptr [{bx}]", "fnstcw word ptr [{bx}]",
        "ldmxcsr dword ptr [{bx}]", "stmxcsr dword ptr [{bx}]", "cvtsi2sd xmm1, dword ptr [{bx}]",
        "addss xmm1, dword ptr [{bx}]", "pextrw word ptr [{bx}], xmm1, 1",
        "movmskps eax, xmm1\nmovntps xmmword ptr [{bx} - 14], xmm1", "prefetcht0 byte ptr [{bx}]",
        "clflush byte ptr [{bx}]", "vpbroadcastd zmm1, dword ptr [{bx}]",
        "vpermilps zmm1, zmm2, dword ptr [{bx}]{1to16}"]
    for text in read_modify_write + others:
        name = " ".join(text.split("\n")[-1].split()[:2 if text.startswith("lock") else 1])
        if name in ("push", "pop", "call", "jmp"):
            text64 = text.replace("dword", "qword")
            for at in (SCRATCH_END - 2, UNMAPPED):
                c.add(MODE_USER64, f"access_{name}", text64.replace("{bx}", "rbx"), {RBX: at})
                c.add(MODE_COMPAT32, f"access_{name}", text.replace("{bx}", "ebx"), {RBX: at})
            continue
        for at in (SCRATCH_END - 2, UNMAPPED):
            c.both(f"access_{name}", text, {RBX: at})

    # Misaligned operands of the instructions that insist, which is #GP(0) and beats the #PF.
    for text in ("movaps xmm1, xmmword ptr [{bx}]", "movaps xmmword ptr [{bx}], xmm1",
                 "addps xmm1, xmmword ptr [{bx}]", "pshufb xmm1, xmmword ptr [{bx}]",
                 "vmovaps ymm1, ymmword ptr [{bx}]", "vaddps ymm1, ymm2, ymmword ptr [{bx}]",
                 "vmovdqa64 zmmword ptr [{bx}], zmm1", "movntdqa xmm1, xmmword ptr [{bx}]",
                 "fxsave [{bx}]", "fxrstor [{bx}]", "movups xmm1, xmmword ptr [{bx}]",
                 "pcmpistri xmm1, xmmword ptr [{bx}], 0", "lddqu xmm1, xmmword ptr [{bx}]"):
        for at in (SCRATCH + 0x108, UNMAPPED + 8):
            c.both(f"aligned_{text.split()[0]}", text, {RBX: at})
    c.add(MODE_USER64, "aligned_cmpxchg16b", "cmpxchg16b xmmword ptr [rbx]", {RBX: SCRATCH + 8})

    # Repeated string instructions stop in the middle with the registers advanced.
    strings = [("movs", "b"), ("movs", "w"), ("movs", "d"), ("stos", "b"), ("stos", "d"),
               ("lods", "b"), ("lods", "d")]
    for operation, size in strings:
        step = {"b": 1, "w": 2, "d": 4}[size]
        for source, destination in ((SCRATCH_END - 7 * step, SCRATCH + 0x200),
                                    (SCRATCH + 0x200, SCRATCH_END - 5 * step),
                                    (SCRATCH_END - 7 * step + step // 2, SCRATCH_END - 5 * step),
                                    (SCRATCH + 0x200, SCRATCH_END - PAGE - 3)):
            c.both(f"rep_{operation}{size}", f"rep {operation}{size}",
                   {RSI: source, RDI: destination, RCX: 12})
        c.both(f"rep_{operation}{size}_down", f"std\nrep {operation}{size}",
               {RSI: SCRATCH + 4 * step, RDI: SCRATCH + 0x100, RCX: 12})
        c.both(f"rep_{operation}{size}_down", f"std\nrep {operation}{size}",
               {RSI: SCRATCH + 0x100, RDI: SCRATCH + 6 * step, RCX: 12})
        c.both(f"rep_{operation}{size}_none", f"rep {operation}{size}",
               {RSI: UNMAPPED, RDI: UNMAPPED, RCX: 0})
        c.both(f"rep_{operation}{size}_large", f"rep {operation}{size}",
               {RSI: SCRATCH + 0x10, RDI: SCRATCH_END - 0x1800, RCX: 0x4000})
    for operation in ("cmpsb", "cmpsd", "scasb", "scasd"):
        for prefix in ("repe", "repne"):
            # The compared bytes past the seeded part of scratch are all zero.
            c.both(f"{prefix}_{operation}", f"mov eax, 0\n{prefix} {operation}",
                   {RSI: SCRATCH_END - 0x23, RDI: SCRATCH_END - 0x43, RCX: 0x100})
            c.both(f"{prefix}_{operation}", f"mov eax, 1\n{prefix} {operation}",
                   {RSI: SCRATCH + 0x20, RDI: SCRATCH_END - 0x13, RCX: 0x100})

    # Fault suppression: a masked-out element touches nothing.
    for mask in (0, 1, 0xF, 0x1F, 0xFFFF):
        for text in ("vmovups zmm1 {{k1}}, zmmword ptr [{bx}]", "vmovups zmmword ptr [{bx}] {{k1}}, zmm1",
                     "vaddps zmm1 {{k1}}, zmm2, zmmword ptr [{bx}]",
                     "vmovss xmm1 {{k1}}, dword ptr [{bx}]", "vmovss dword ptr [{bx}] {{k1}}, xmm1",
                     "vpcompressd zmmword ptr [{bx}] {{k1}}, zmm1",
                     "vpexpandd zmm1 {{k1}}, zmmword ptr [{bx}]",
                     "vaddps zmm1 {{k1}}, zmm2, dword ptr [{bx}]{{1to16}}",
                     "vpmovdb xmmword ptr [{bx}] {{k1}}, zmm1",
                     "vpmovzxbd zmm1 {{k1}}, xmmword ptr [{bx}]"):
            text = text.replace("{{", "{").replace("}}", "}")
            # A masked store that straddles the end reports an odd CR2 on Intel (not the first byte
            # that faults), so stores that fault start past it.
            straddles = mask >= 0x1F and "ptr [{bx}] {k1}" in text
            for at in (UNMAPPED,) if straddles else (SCRATCH_END - 16, UNMAPPED):
                c.both(f"masked_{text.split()[0]}", f"mov ecx, {mask}\nkmovw k1, ecx\n{text}",
                       {RBX: at})
    for text, mask in (("vmaskmovps xmm1, xmm3, xmmword ptr [{bx}]", "0x{:x}"),
                       ("vmaskmovps xmmword ptr [{bx}], xmm3, xmm1", "0x{:x}"),
                       ("vpmaskmovq xmm1, xmm3, xmmword ptr [{bx}]", "0x{:x}"),
                       ("vpmaskmovq xmmword ptr [{bx}], xmm3, xmm1", "0x{:x}"),
                       ("maskmovdqu xmm1, xmm3", "0x{:x}")):
        for value in (0, 0x80000000, 0x80):
            for at in (SCRATCH_END - 8, SCRATCH_END - 16, UNMAPPED):
                # Whether maskmovdqu faults on bytes it does not store depends on the processor.
                if text.startswith("maskmovdqu") and at != SCRATCH_END - 16:
                    continue
                c.both(f"masked_{text.split()[0]}",
                       f"mov ecx, {mask.format(value)}\nvmovd xmm3, ecx\n{text}",
                       {RBX: at, RDI: at})
    # Gathers and scatters clear the mask of what they completed before the fault.
    indices = ("mov eax, 0x{:x}\nvmovd xmm2, eax\nvpslldq xmm2, xmm2, {}\n"
               "vpcmpeqd ymm3, ymm3, ymm3\nmov ecx, 0xf\nkmovw k1, ecx\n")
    for lane in range(4):
        setup = indices.format(UNMAPPED - SCRATCH, 4 * lane)
        for text in ("vpgatherdd xmm1, [{bx} + xmm2], xmm3",
                     "vgatherdps ymm1, [{bx} + ymm2], ymm3",
                     "vgatherdpd ymm1, [{bx} + xmm2], ymm3",
                     "vpgatherdd xmm1 {{k1}}, [{bx} + xmm2]",
                     "vpgatherdd zmm1 {{k1}}, [{bx} + zmm2]",
                     "vpscatterdd [{bx} + xmm2] {{k1}}, xmm1",
                     "vpscatterdd [{bx} + zmm2] {{k1}}, zmm1",
                     "vscatterdpd [{bx} + ymm2] {{k1}}, zmm1"):
            c.both(f"partial_{text.split()[0]}",
                   setup + text.replace("{{", "{").replace("}}", "}"), {RBX: SCRATCH})

    # Stack accesses.
    for text in ("push {ax}", "pop {ax}", "call 1f\n1:", "ret", "ret 8", "leave", "enter 16, 0",
                 "enter 16, 3", "pushf{q}", "popf{q}", "push 5", ".byte 0x66, 0x6a, 0x05", "pop ax"):
        # ret finds a zero past the seeded part of scratch memory, and fetches from there.
        lowest = SCRATCH + 0x20000 if text.startswith("ret") else SCRATCH
        for at in (lowest, SCRATCH_END, SCRATCH_END - 2, UNMAPPED):
            for mode, prefix, q in ((MODE_USER64, "r", "q"), (MODE_COMPAT32, "e", "d")):
                body = text.replace("{ax}", prefix + "ax").replace("{q}", q)
                c.add(mode, "stack_" + text.split()[0].replace("{q}", "").replace(".byte", "pushw"), body,
                      {RSP: at, RBP: at})
    # Not popa across the end: which registers have changed when it faults is up to the processor.
    for at in (SCRATCH, SCRATCH + 12, SCRATCH_END):
        c.add(MODE_COMPAT32, "stack_pusha", "pushad", {RSP: at})
        c.add(MODE_COMPAT32, "stack_popa", "popad", {RSP: at})
        c.add(MODE_COMPAT32, "stack_pusha", "pushaw", {RSP: at})

    # Fetching: the instruction pointer is already the target when the page fault comes.
    for text in ("jmp {ax}", "call {ax}", "push {ax}\nret", "jmp dword ptr [{bx}]"):
        for at in (UNMAPPED, SCRATCH + 0x100):
            for mode, prefix, size in ((MODE_USER64, "r", "qword"), (MODE_COMPAT32, "e", "dword")):
                body = text.replace("{ax}", prefix + "ax").replace("{bx}", prefix + "bx")
                body = body.replace("dword", size)
                c.add(mode, "fetch", f"mov {size} ptr [{prefix}bx], {prefix}ax\n{body}",
                      {RAX: at, RBX: SCRATCH + 0x400})

    # Non-canonical addresses: #SS(0) through rsp and rbp, #GP(0) through the rest.
    first_bad = 0x0000800000000000
    for text in ("mov rax, qword ptr [{}]", "mov qword ptr [{}], rax", "add byte ptr [{}], 1",
                 "movups xmm1, xmmword ptr [{}]", "vmovups zmmword ptr [{}], zmm1",
                 "bt qword ptr [{}], rcx", "lock xadd qword ptr [{}], rax", "fld qword ptr [{}]",
                 "cmpxchg16b xmmword ptr [{}]", "xchg qword ptr [{}], rcx", "div qword ptr [{}]",
                 "vaddpd zmm1, zmm2, qword ptr [{}]{{1to8}}", "prefetcht0 byte ptr [{}]",
                 "pop qword ptr [{}]", "fxsave [{}]", "jmp qword ptr [{}]"):
        for base in ("rbx", "rbp", "rsp", "rbp + rbx", "rbx + rbp", "r13"):
            c.add(MODE_USER64, f"canonical_{text.split()[0]}", text.format(base),
                  {RBX: first_bad if base == "rbx" else 0, RBP: first_bad, 13: first_bad,
                   RSP: first_bad if base == "rsp" else STACK_TOP, RCX: 5})
    for text in ("push rax", "pop rax", "call 1f\n1:", "ret", "enter 8, 0", "enter 8, 2", "leave",
                 "pushfq", "popfq", "push qword ptr [rbx]", "pop qword ptr [rbx]"):
        c.add(MODE_USER64, f"canonical_{text.split()[0]}", text,
              {RSP: first_bad + 0x1000, RBP: first_bad + 0x1000, RBX: SCRATCH + 8})
    for text in ("rep movsb", "rep stosq", "lodsb", "scasb", "cmpsb", "xlatb",
                 "pcmpeqb mm2, mm2\nmaskmovq mm1, mm2"):
        c.add(MODE_USER64, "canonical_string", text,
              {RSI: first_bad, RDI: first_bad, RBX: first_bad, RCX: 3})
        c.add(MODE_USER64, "canonical_string", text,
              {RSI: SCRATCH, RDI: first_bad, RBX: first_bad, RCX: 3})
    for text in ("jmp rax", "call rax", "push rax\nret"):
        c.add(MODE_USER64, "canonical_target", text, {RAX: first_bad})
    # 64-bit code wraps nothing: base, index and displacement add up past the boundary.
    c.add(MODE_USER64, "canonical_sum", "mov eax, dword ptr [rbx + 8*rcx + 0x100]",
          {RBX: 0x7FFFFFFFF000, RCX: 0x1000})
    c.add(MODE_USER64, "canonical_wrap", "mov eax, dword ptr [rbx + rcx]",
          {RBX: 0xFFFFFFFFFFFFFFF0, RCX: SCRATCH + 0x20})

    # Fifteen bytes is the longest instruction.
    for count in (13, 14, 15):
        c.both(f"length_{count + 1}", ".byte " + ", ".join(["0x66"] * count + ["0x90"]))
        c.both(f"length_{count + 1}", ".byte " + ", ".join(["0x2e"] * count + ["0x90"]))
    # Prefixes a VEX, EVEX or REX prefix does not tolerate before it.
    for prefix in (0x66, 0xF2, 0xF3, 0xF0, 0x2E, 0x64, 0x67, 0x48, 0x40):
        if prefix not in (0x48, 0x40):
            c.add(MODE_COMPAT32, "prefix_vex", f".byte {prefix:#x}, 0xc5, 0xf8, 0x28, 0xc1")
            c.add(MODE_COMPAT32, "prefix_evex",
                  f".byte {prefix:#x}, 0x62, 0xf1, 0x7c, 0x48, 0x28, 0xc1")
        c.add(MODE_USER64, "prefix_vex", f".byte {prefix:#x}, 0xc5, 0xf8, 0x28, 0xc1")
        c.add(MODE_USER64, "prefix_evex", f".byte {prefix:#x}, 0x62, 0xf1, 0x7c, 0x48, 0x28, 0xc1")
    # A REX prefix counts only right before the opcode.
    for code in ("0x48, 0x66, 0xb8, 0x34, 0x12", "0x66, 0x48, 0x01, 0xc8", "0x41, 0x48, 0x01, 0xc8",
                 "0x4f, 0xf3, 0x0f, 0xb8, 0xc1", "0xf3, 0x4f, 0x0f, 0xb8, 0xc1",
                 "0x44, 0x2e, 0x01, 0xc8", "0xf3, 0xf2, 0x0f, 0x58, 0xc1",
                 "0xf2, 0xf3, 0x0f, 0x58, 0xc1", "0x66, 0xf3, 0x0f, 0x58, 0xc1",
                 "0xf3, 0x66, 0x0f, 0x58, 0xc1", "0x66, 0xf2, 0x0f, 0x10, 0xc1"):
        c.add(MODE_USER64, "prefix_order", f".byte {code}")

    # The privileged of these are #GP(0) before their operand is looked at.
    for text in ("verr word ptr [{}]", "verw word ptr [{}]", "lar eax, word ptr [{}]",
                 "lldt word ptr [{}]", "ltr word ptr [{}]", "lgdt [{}]", "lmsw word ptr [{}]",
                 "invlpg byte ptr [{}]"):
        for base in ("rbx", "rbp", "rsp"):
            c.add(MODE_USER64, "canonical_system", text.format(base),
                  {RBX: first_bad, RBP: first_bad, RSP: first_bad})
    # An element's address is what counts, and its index is a vector register, up to zmm31.
    for text in ("vpgatherdd zmm17 {{k1}}, [{} + 4*zmm16]", "vpgatherqq zmm17 {{k1}}, [{} + 8*zmm31]",
                 "vpscatterdd [{} + 4*zmm16] {{k1}}, zmm17", "vpgatherdd xmm1, [{} + xmm0], xmm3",
                 "vpgatherqq ymm1, [{} + 8*ymm0], ymm3",
                 # destination and index the same: #UD
                 "{{evex}} vpgatherdd zmm0 {{k1}}, [{} + 4*zmm0]"):
        for base in ("rbx", "rbp", "rsp"):
            c.add(MODE_USER64, "canonical_gather",
                  "vpxor xmm0, xmm0, xmm0\nvmovdqa64 zmm16, zmm0\nvmovdqa64 zmm31, zmm0\n"
                  "vpcmpeqd ymm3, ymm3, ymm3\nkxnorw k1, k1, k1\n" + text.format(base),
                  {RBX: first_bad, RBP: first_bad, RSP: first_bad})
    # vpgatherdd zmm1 {k1}, [esp + 4*zmm2] with one bit of vvvv clear.
    for mode in (MODE_USER64, MODE_COMPAT32):
        for p1 in (0x3D, 0x5D, 0x75):
            c.add(mode, "gather_vvvv", f".byte 0x62, 0xf2, {p1:#x}, 0x49, 0x90, 0x0c, 0x94")
    return c.by_name(), []


def system_cases():
    c = Cases(0x7002)
    # Privileged instructions are #GP(0) in ring 3; the ones that do not exist there are #UD.
    for text in ("cli", "sti", "clts", "invd", "wbinvd", "wrmsr", "rdmsr", "swapgs",
                 "lgdt [{bx}]", "lidt [{bx}]", "lldt ax", "ltr ax", "lmsw ax", "invlpg byte ptr [{bx}]",
                 "xsetbv", "in al, dx", "in eax, 0x80", "out dx, ax", "out 0x80, al", "insb", "outsd",
                 "rep insw", "rep outsb", "ud2", "ud1 eax, eax", "ud1 eax, dword ptr [{bx}]",
                 ".byte 0x0f, 0xff, 0xc0", ".byte 0x0f, 0x0b"):
        if text == "swapgs":
            c.add(MODE_USER64, "privileged", text)
            continue
        for at, count in ((SCRATCH, 1), (UNMAPPED, 0)):
            c.both("privileged", text, {RBX: at, RCX: count, RDX: 0x80, RSI: at, RDI: at, RAX: 0})
    for register in (0, 2, 3, 4, 8, 1, 5, 7, 9, 15):
        rex = 0x44 | 0x40 if register > 7 else 0x40
        for opcode in (0x20, 0x22):
            c.add(MODE_USER64, "privileged_control",
                  f".byte {rex:#x}, 0x0f, {opcode:#x}, {0xC0 | (register & 7) << 3:#x}")
            if register < 8:
                c.add(MODE_COMPAT32, "privileged_control",
                      f".byte 0x0f, {opcode:#x}, {0xC0 | register << 3:#x}")
    for register in range(8):
        for opcode in (0x21, 0x23):
            c.both("privileged_debug", f".byte 0x0f, {opcode:#x}, {0xC0 | register << 3:#x}")

    # Selectors that mean the same in the recorder's GDT and the replay's: null, kernel and user
    # code and data at each RPL, an empty LDT and one past the GDT's limit.
    selectors = [0, 3, 0x10, 0x13, 0x18, 0x1B, USER32_CS, USER32_CS & ~3, USER_DS, USER_DS & ~3,
                 USER_DS & ~3 | 1, USER_CS, USER_CS & ~3, 0x2F, 0x07, 0x80, 0x1000, 0xFFF8]
    for selector in selectors:
        for text in ("lar eax, ecx", "lsl eax, ecx", "verr cx", "verw cx", "lar ax, cx",
                     "lsl ax, cx"):
            c.both(f"selector_{text.split()[0]}", text, {RCX: 0xABCD0000 | selector})
        c.add(MODE_USER64, "selector_lar", "lar rax, rcx", {RCX: selector})
        for segment in ("ds", "es", "fs", "gs", "ss"):
            c.both("selector_load", f"mov {segment}, ecx\nmov eax, {segment}",
                   {RCX: selector, RAX: 0xFFFFFFFFFFFFFFFF})
            if segment in ("ds", "es"):
                c.add(MODE_COMPAT32, "selector_use",
                      f"mov {segment}, ecx\nmov eax, dword ptr {segment}:[ebx]\n"
                      f"mov dword ptr {segment}:[ebx + 4], eax", {RCX: selector, RBX: SCRATCH + 8})
        c.add(MODE_USER64, "selector_pop", "push rcx\npop fs\nmov eax, fs", {RCX: selector})
        c.add(MODE_COMPAT32, "selector_pop", "push ecx\npop es\nmov eax, es", {RCX: selector})
        for segment in ("fs", "gs") if selector else ():
            size = "fword ptr [{bx}]"
            c.both("selector_far_load",
                   f"mov dword ptr [{{bx}}], 0x12345678\nmov word ptr [{{bx}} + 4], cx\n"
                   f"l{segment} eax, {size}\nmov ecx, {segment}", {RCX: selector, RBX: SCRATCH + 8})
        # Far transfers that fail or land in the other mode
        c.both("far_jump", "mov dword ptr [{bx}], 0x1000200\nmov word ptr [{bx} + 4], cx\n"
               "jmp fword ptr [{bx}]", {RCX: selector or 4, RBX: SCRATCH + 8}) \
            if selector not in (USER32_CS, USER32_CS & ~3, USER_CS, USER_CS & ~3) else None
        if selector not in (USER32_CS, USER_CS):
            c.add(MODE_USER64, "far_return", "lea rax, [rip + 1f]\npush rcx\npush rax\nretfq\n1:",
                  {RCX: selector})
            c.add(MODE_USER64, "interrupt_return",
                  "lea rax, [rip + 1f]\npush 0x2b\npush rbp\npush 0x202\npush rcx\npush rax\niretq\n1:",
                  {RCX: selector, RBP: SCRATCH + 0x1000})
            c.add(MODE_USER64, "interrupt_return",
                  "lea rax, [rip + 1f]\npush rcx\npush rbp\npush 0x202\npush 0x33\npush rax\niretq\n1:",
                  {RCX: selector, RBP: SCRATCH + 0x1000})

    # From 64-bit to 32-bit code and back.
    enter32 = "lea rax, [rip + 1f]\npush 0x23\npush rax\nretfq\n.code32\n1:\n"
    bodies = ["inc eax\ndec ecx", "add eax, ecx\n.byte 0x48\nnop", "mov eax, dword ptr [ebx]",
              "push eax\npop ecx", "movups xmm1, xmmword ptr [ebx]"]
    for body in bodies:
        c.add(MODE_USER64, "to_compat", enter32 + body,
              {RSP: STACK_TOP - 0x100, RBX: SCRATCH + 0x40})
        c.add(MODE_USER64, "to_compat_and_back",
              enter32 + "mov dx, 0x2b\nmov ds, dx\n" + body +
              "\ncall 2f\n2:\npop eax\n.byte 0x05\n.long 3f - 2b\npush 0x33\npush eax\nretf\n"
              ".code64\n3:\nmov rdx, qword ptr [rbx]\nmov r9, rsp",
              {RSP: STACK_TOP - 0x100, RBX: SCRATCH + 0x40})
    c.add(MODE_COMPAT32, "to_long",
          "call 1f\n1:\npop eax\n.byte 0x05\n.long 2f - 1b\npush 0x33\npush eax\nretf\n.code64\n2:\n"
          "mov r9, rsp\nmovabs rax, 0x123456789abcdef0\nmov cs, eax")
    for size, slot in (("q", 8), ("", 4)):
        c.add(MODE_USER64, "far_same_mode",
              f"lea rax, [rip + 1f]\nsub rsp, {2 * slot}\n"
              f"mov {'qword' if slot == 8 else 'dword'} ptr [rsp], {'rax' if slot == 8 else 'eax'}\n"
              f"mov dword ptr [rsp + {slot}], 0x33\n" + (".byte 0x48\n" if size else "") +
              ".byte 0xcb\nnop\n1:\nmov ecx, cs")
    c.add(MODE_USER64, "far_call",
          "lea rax, [rip + 1f]\nmov dword ptr [rbx], eax\nmov word ptr [rbx + 4], 0x33\n"
          "call fword ptr [rbx]\n1:\nmov rcx, qword ptr [rsp]", {RBX: SCRATCH + 0x40})
    c.add(MODE_COMPAT32, "far_call",
          "call 2f\n2:\npop eax\n.byte 0x05\n.long 1f - 2b\nmov dword ptr [ebx], eax\n"
          "mov word ptr [ebx + 4], 0x23\ncall fword ptr [ebx]\n1:\nmov ecx, dword ptr [esp + 4]",
          {RBX: SCRATCH + 0x40})
    # Same-privilege iret with every flag a program may change.
    for flags in (0x202, 0x8D7, 0x40202, 0x200202, 0x4202, 0x3202, 0x602, 0x10202, 0x2):
        c.add(MODE_USER64, "interrupt_return_flags",
              f"lea rax, [rip + 1f]\npush 0x2b\npush rbp\npush {flags:#x}\npush 0x33\npush rax\n"
              "iretq\n1:\npushfq\npop rcx\npush 2\npopfq", {RBP: SCRATCH + 0x1000})
        c.both("popf_flags", f"push {flags:#x}\npopf{{q}}\npushf{{q}}\npop {{cx}}\npush 2\npopf{{q}}"
               .replace("popf{q}", "popf").replace("pushf{q}", "pushf"))
        c.both("popfw_flags", f".byte 0x66, 0x68, {flags & 0xFF:#x}, {flags >> 8 & 0xFF:#x}\n.byte 0x66, 0x9d\n.byte 0x66, 0x9c\n"
               "pop cx\n.byte 0x66, 0x6a, 0x02\n.byte 0x66, 0x9d", {RCX: 0})
    # TF: the trap comes after the instruction that follows popf.
    c.both("single_step", "push 0x302\npopf\nnop\nnop")
    c.both("single_step", "push 0x302\npopf\nmov ecx, 5\nnop")
    c.both("single_step", "push 0x302\npopf\njmp 1f\nnop\n1:\nnop")
    c.both("single_step", "push 0x302\npopf\nrep stosb\nnop", {RCX: 5, RDI: SCRATCH + 0x100})
    c.both("breakpoint", "nop\nint3\nnop")
    c.both("breakpoint", ".byte 0xf1\nnop")
    c.both("breakpoint", ".byte 0x66, 0xcc")

    # #DE and the 32-bit-only checks.
    for text in ("div ecx", "idiv ecx", "div cx", "idiv cx", "div cl", "idiv cl"):
        for a, d, divisor in ((5, 0, 0), (0, 1, 1), (0x80000000, 0xFFFFFFFF, 0xFFFFFFFF),
                              (0x8000, 0xFFFF, 0xFFFF), (0xFF80, 0, 0xFF), (7, 0, 2)):
            c.both("divide", text, {RAX: a, RDX: d, RCX: divisor}, DF)
    for a, d, divisor in ((0, 1, 1), (1 << 63, 2**64 - 1, 2**64 - 1), (7, 0, 2), (0, 5, 5)):
        c.add(MODE_USER64, "divide", "div rcx", {RAX: a, RDX: d, RCX: divisor}, DF)
        c.add(MODE_USER64, "divide", "idiv rcx", {RAX: a, RDX: d, RCX: divisor}, DF)
    c.add(MODE_COMPAT32, "divide", "aam 0", {}, DF)
    for a in (0x7FFFFFFF, 1):
        c.add(MODE_COMPAT32, "into", "add eax, 1\ninto\nnop", {RAX: a})
    for value in (0, 5, 10, 11, -1, -11):
        for opsize in ("", "0x66, "):
            c.add(MODE_COMPAT32, "bound",
                  "mov dword ptr [ebx], 0xfffffff6\nmov dword ptr [ebx + 4], 10\n"
                  f".byte {opsize}0x62, 0x03", {RAX: value & 0xFFFFFFFF, RBX: SCRATCH + 0x40})
    c.add(MODE_COMPAT32, "bound", ".byte 0x62, 0x03", {RBX: SCRATCH_END - 4})
    c.add(MODE_COMPAT32, "arpl", "arpl cx, dx", {RCX: 0x10, RDX: 3})
    c.add(MODE_COMPAT32, "arpl", "arpl cx, dx", {RCX: 0x13, RDX: 1})
    c.add(MODE_COMPAT32, "arpl", "arpl word ptr [ebx], dx", {RBX: SCRATCH, RDX: 3})
    for register in ("es", "ss", "ds"):
        c.add(MODE_COMPAT32, "segment_push", f"push {register}\npop eax\npush {register}\n"
              f"pop {register}")
    c.add(MODE_COMPAT32, "segment_push", "push cs\npop eax\n.byte 0x66, 0x0e\npop cx")
    for register, push in (("fs", "0xa0"), ("gs", "0xa8")):
        c.both("segment_push", f"push {register}\npop {{ax}}\n.byte 0x66, 0x0f, {push}\npop cx")

    # FS and GS bases, and what a segment override does in 64-bit code.
    base = SCRATCH + 0x800
    for write in ("wrgsbase rcx", "wrgsbase ecx"):
        for text in ("mov rax, qword ptr gs:[rbx]", "mov qword ptr gs:[rbx + 8], rax",
                     "mov rax, qword ptr gs:[0x18]", "lea rax, gs:[rbx]", "gs lodsq",
                     "gs movsb", "gs xlatb", "gs cmpsb", "rep movsb qword ptr es:[rdi], gs:[rsi]"
                     .replace("qword", "byte"), "addr32 mov eax, dword ptr gs:[ebx]",
                     "lock add dword ptr gs:[rbx], eax", "push qword ptr gs:[rbx]",
                     "lea rax, [rip + 1f]\nmov qword ptr gs:[rbx], rax\njmp qword ptr gs:[rbx]\nud2\n1:", "movups xmm1, xmmword ptr gs:[rbx]",
                     "vpgatherdd xmm1, gs:[rbx + xmm2], xmm3", "fld qword ptr gs:[rbx]",
                     "vmovups zmmword ptr gs:[rbx + 0x40], zmm1", "gs stosb", "bt qword ptr gs:[rbx], rax",
                     "mov rax, qword ptr gs:[rbp]", "maskmovq mm1, mm2", "gs maskmovdqu xmm1, xmm2"):
            setup = "vpxor xmm2, xmm2, xmm2\nvpcmpeqd xmm3, xmm3, xmm3\n" if "gather" in text else ""
            destination = SCRATCH + 0x3000
            c.add(MODE_USER64, "gs_base", f"{setup}{write}\n{text}\nrdgsbase rdx\nrdgsbase r9d",
                  {RCX: base, RBX: 0x40, RSI: 0x80, RDI: destination, RBP: 0x100, RAX: 0x23})
    # Non-canonical at 57 bits as well: a processor with LA57 checks bases against that whatever
    # the paging mode is.
    for value in (0xFFFFFFFFFFFFFFF0, 0x0100000000000000, 0xFEFFFFFFFFFFFFFF, 0x7FFFFFFFFFFF):
        c.add(MODE_USER64, "gs_base", "wrgsbase rcx\nmov eax, dword ptr gs:[rbx]\nrdgsbase rdx",
              {RCX: value, RBX: SCRATCH + 0x20})
    c.add(MODE_USER64, "gs_base", "wrgsbase rcx\nmov gs, eax\nrdgsbase rdx",
          {RCX: base, RAX: USER_DS})
    for prefix in (0x26, 0x2E, 0x36, 0x3E):
        c.add(MODE_USER64, "null_override", f".byte {prefix:#x}\nmov eax, dword ptr [rbx]",
              {RBX: SCRATCH + 0x30})
        c.add(MODE_USER64, "null_override", f".byte 0x65, {prefix:#x}\nmov eax, dword ptr [rbx]",
              {RBX: SCRATCH + 0x30})
        c.add(MODE_USER64, "null_override", f".byte {prefix:#x}\nmov eax, dword ptr [rbx]",
              {RBX: 0x0000800000000000})
    for segment in ("cs", "ss", "ds", "es"):
        c.add(MODE_COMPAT32, "override", f"mov eax, dword ptr {segment}:[ebx]", {RBX: SCRATCH + 0x30})
        c.add(MODE_COMPAT32, "override", f"mov dword ptr {segment}:[ebx], eax", {RBX: SCRATCH + 0x30})
    # xgetbv, cpuid-free feature reads and fences do nothing to the state
    for text in ("mfence", "lfence", "sfence", "pause", "endbr64", "endbr32", "nop word ptr [{bx}]"):
        c.both("hint", text, {RBX: UNMAPPED})
    return c.by_name(), []


def addressing_cases():
    """Every ModRM and SIB form through lea, with random registers, and at both address sizes."""
    c = Cases(0x7003)
    rng = Rng(0x7103)
    for mode in (MODE_USER64, MODE_COMPAT32):
        for size in (b"", b"\x67"):
            for modrm in range(0xC0):
                mod, rm = modrm >> 6, modrm & 7
                small = mode == MODE_COMPAT32 and size
                sibs = [None] if small or rm != 4 else [rng.below(256) for _ in range(12)]
                for sib in sibs:
                    displacement = {0: 0, 1: 1, 2: 2 if small else 4}[mod]
                    if small and mod == 0 and rm == 6:
                        displacement = 2
                    elif not small and mod == 0 and (rm == 5 or sib is not None and sib & 7 == 5):
                        displacement = 4
                    if modrm >> 3 & 7 == RSP and mode == MODE_COMPAT32:
                        continue
                    rex = b"" if mode == MODE_COMPAT32 else bytes([0x40 | rng.below(16)])
                    tail = bytes([modrm]) + (b"" if sib is None else bytes([sib])) + \
                        bytes(rng.below(256) for _ in range(displacement))
                    code = size + rng.choice([b"", b"\x66"]) + rex + b"\x8d" + tail
                    c.add(mode, "lea", ".byte " + ", ".join(f"{b:#04x}" for b in code))
    # The same forms used to access memory at the sizes that reach it.
    for index in range(8):
        for scale in (1, 2, 4, 8):
            if index != RSP:
                name = ("eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi")[index]
                base = "ebx" if index != RBX else "edx"
                overrides = {index: 0x40, RBX if index != RBX else RDX: SCRATCH + 0x100}
                c.add(MODE_USER64, "load_67", f"mov eax, dword ptr [{base} + {scale}*{name} - 8]",
                      {k: v | 0xDEADBEEF00000000 for k, v in overrides.items()})
                c.add(MODE_COMPAT32, "load", f"mov eax, dword ptr [{base} + {scale}*{name} - 8]",
                      overrides)
    for text in ("mov ax, word ptr [bx + si]", "mov word ptr [bp + di + 4], ax",
                 "add dword ptr [si], eax", "lea eax, [bp + 0x7fff]", "mov al, byte ptr [0x1234]"):
        c.add(MODE_COMPAT32, "address16", text)
    # 67 on string, loop and jcxz instructions: esi, edi and ecx (or si, di and cx).
    for text in ("addr32 lodsb", "addr32 stosd", "addr32 rep movsb", "addr32 repne scasb",
                 "addr32 rep stosq", "loop 1f\nnop\n1:", ".byte 0x67\nloop 1f\nnop\n1:",
                 ".byte 0x67\njrcxz 1f\nnop\n1:", ".byte 0x67, 0xe1, 0x01\nnop",
                 ".byte 0x67, 0xe0, 0x01\nnop", "addr32 xlatb"):
        # Intel clears the upper halves even if ecx is 0 (KVM's `string_registers_quirk`), AMD not.
        for count in (0x500000001, 3) if "rep" in text else (0x700000000, 0x500000001, 3):
            if ".byte 0x67\njrcxz" in text:
                text = ".byte 0x67, 0xe3, 0x01\nnop"
            c.add(MODE_USER64, "address32",
                  text, {RSI: 0xAB00000000 | SCRATCH + 0x80, RDI: 0xCD00000000 | SCRATCH + 0x900,
                         RBX: 0xEF00000000 | SCRATCH + 0x100, RCX: count})
    for text in (".byte 0x67, 0xe3, 0x01\nnop", ".byte 0x67, 0xe2, 0x01\nnop",
                 ".byte 0x67, 0xe1, 0x01\nnop", ".byte 0xe3, 0x01\nnop", ".byte 0x67, 0xac",
                 ".byte 0x67, 0xf3, 0xaa"):
        for count in (0x10000, 0x20001, 1, 0):
            c.add(MODE_COMPAT32, "address16_string", text, {RCX: count})
    return c.by_name(), []


# x87 and SSE state images. FIP, FDP and FOP are left out: the CPU models differ in when they
# save them (AMD's only do with an exception pending).
def state_cases():
    c = Cases(0x7004)
    at = SCRATCH + 0x4000
    fills = ["", "fld1\nfldpi\n", "fldz\nfld1\nfldl2e\nfldln2\nfldlg2\nfldl2t\nfldpi\nfld1\n",
             "fld tbyte ptr [{si}]\nfld qword ptr [{si} + 16]\n", "fld1\nffree st(0)\nfld1\n",
             "fld1\nfldz\nfdivp st(1), st\n", "movq mm3, qword ptr [{si}]\n", "fldz\nfchs\nfincstp\n"]
    pointers32 = "".join(f"mov dword ptr [{{bx}} + {n}], 0\n" for n in (12, 16, 20, 24))
    pointers16 = "".join(f"mov word ptr [{{bx}} + {n}], 0\n" for n in (6, 8, 10, 12))
    fx_clean = "".join(f"mov dword ptr [{{bx}} + {n}], 0\n" for n in (8, 12, 16, 20, 28)) + \
        "mov word ptr [{bx} + 6], 0\n"
    overrides = {RBX: at, RSI: SCRATCH + 0x100}
    undefined = (0x4700 << 16) | ARITH | DF  # C0-C3 after the loads
    for fill in fills:
        c.both("fnstenv", fill + "fnstenv [{bx}]\n" + pointers32, overrides, undefined)
        c.both("fnstenv", fill + ".byte 0x66\nfnstenv [{bx}]\n" + pointers16, overrides, undefined)
        c.both("fnsave", fill + "fnsave [{bx}]\n" + pointers32, overrides, undefined)
        c.both("fnsave", fill + ".byte 0x66\nfnsave [{bx}]\n" + pointers16, overrides, undefined)
        c.both("fxsave", fill + "fxsave [{bx}]\n" + fx_clean, overrides, undefined)
        c.both("frstor", fill + "fnsave [{bx}]\n" + pointers32 + "fldz\nfrstor [{bx}]", overrides,
               undefined)
        c.both("fldenv", fill + "fnstenv [{bx}]\nfninit\nfldenv [{bx}]\n" + pointers32, overrides, undefined)
        c.both("fxrstor", fill + "fxsave [{bx}]\n" + fx_clean + "fninit\npxor xmm1, xmm1\nfxrstor [{bx}]",
               overrides, undefined)
        c.add(MODE_USER64, "fxsave64", fill.replace("{si}", "rsi") + "fxsave64 [rbx]\n" +
              fx_clean.replace("{bx}", "rbx"), overrides, undefined)
    # Images made of seeded memory: any tag word, any status.
    for offset in range(0x200, 0x800, 0x80):
        c.both("fldenv_random", "or word ptr [{bx}], 0x3f\nfldenv [{bx}]\n", {RBX: SCRATCH + offset})
        c.both("fldenv_random", "or word ptr [{bx}], 0x3f\n.byte 0x66\nfldenv [{bx}]\n",
               {RBX: SCRATCH + offset + 2})
        c.both("frstor_random", "or word ptr [{bx}], 0x3f\nfrstor [{bx}]\n", {RBX: SCRATCH + offset})
        c.both("fxrstor_random", "or word ptr [{bx}], 0x3f\nand dword ptr [{bx} + 24], 0xffff\n"
               "fxrstor [{bx}]\n", {RBX: SCRATCH + offset})
        c.both("fxrstor_reserved", "fxrstor [{bx}]\n", {RBX: SCRATCH + offset})
    header = "".join(f"mov dword ptr [{{bx}} + {n}], 0\n" for n in range(512, 576, 4))
    # Which bits of MXCSR exist is a property of the processor.
    clean = fx_clean + "mov dword ptr [{bx} + 28], 0\n"
    for requested in (1, 2, 4, 3, 6, 7, 0xE0, 0xE7, 0x20, 0x60):
        # XSTATE_BV depends on which components are in their initial state, which nothing here is
        # but the x87's; `fld1` settles that.
        for save in ("xsave", "xsaveopt"):
            c.both(save, header + f"fld1\nmov eax, {requested}\nxor edx, edx\n{save} [{{bx}}]\n" + clean, overrides, undefined)
        c.both("xsavec", header + f"fld1\nmov eax, {requested}\nxor edx, edx\nxsavec [{{bx}}]\n" + clean, overrides, undefined)
        for save in ("xsave", "xsavec"):
            c.both("xrstor", header + f"fld1\nmov eax, {requested}\nxor edx, edx\n{save} [{{bx}}]\n{clean}"
                   f"vzeroall\nfninit\nkxorq k1, k1, k1\nmov eax, 0xe7\nxrstor [{{bx}}]\n{clean}", overrides,
                   undefined)
            c.both("xrstor", header + f"fld1\nmov eax, 0xe7\nxor edx, edx\n{save} [{{bx}}]\n{clean}"
                   f"vzeroall\nfninit\nkxorq k1, k1, k1\nmov eax, {requested}\nxrstor [{{bx}}]\n{clean}",
                   overrides, undefined)
    # Images xrstor rejects
    for bad in ("mov dword ptr [{bx} + 512], 0x400", "mov dword ptr [{bx} + 528], 1",
                "mov dword ptr [{bx} + 516], 0x80000000", "mov dword ptr [{bx} + 520], 1",
                "mov dword ptr [{bx} + 512], 2\nmov dword ptr [{bx} + 24], 0xffffffff",
                "mov dword ptr [{bx} + 524], 0x80000000\nmov dword ptr [{bx} + 512], 4"):
        c.both("xrstor_invalid", header + bad + "\nmov eax, 7\nxor edx, edx\nxrstor [{bx}]", overrides)
    c.both("xsave_misaligned", "mov eax, 7\nxor edx, edx\nxsave [{bx}]", {RBX: at + 8})
    for value in (0x1F80, 0xFFFF, 0x10000, 0x1FBF, 0x10040):
        c.both("ldmxcsr", f"mov dword ptr [{{bx}}], {value:#x}\nldmxcsr dword ptr [{{bx}}]", overrides)
    c.both("emms", "movq mm3, qword ptr [{si}]\nemms\nfld1", overrides)
    c.both("emms", "fld1\nmovq mm3, qword ptr [{si}]\nfld1\n", overrides, undefined)
    return c.by_name(), []


CATEGORIES = {
    "faults": ("Page faults, general protection and stack faults in ring 3: error codes, CR2, "
               "partial completion and suppression.", fault_cases),
    "system": ("Ring 3 and the system instructions, selectors, far transfers, mode switches, traps "
               "and segment bases.", system_cases),
    "addressing": ("Effective addresses: every ModRM and SIB form at both address sizes.",
                   addressing_cases),
    "state": ("x87, SSE and AVX state images.", state_cases),
}
