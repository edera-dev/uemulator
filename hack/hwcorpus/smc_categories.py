"""Self-modifying code in ring 3: stores of every kind into the next instruction, the running
block, a function between two calls and an instruction across a page boundary, through the address
the code runs at and through a second mapping of it; and code that decodes two ways, entered in the
middle of its instructions.

A processor sees its own stores into code at the next instruction when the store uses the linear
address the code is fetched from (SDM vol. 3, 9.1.3; APM vol. 2, 7.6.1). Through another linear
address of the page it needs a serializing instruction first, so those cases run cpuid, and so do
non-temporal stores, which wait in the write-combining buffers."""

from hwcorpus import (AF, ARITH, CODE_BASE, DF, MODE_COMPAT32, MODE_USER64, OVERRIDE_CODE_ALIAS,
                      OVERRIDE_MODE, STACK_TOP, Case, Rng)

RCX, RDX, RBX, RSP, RBP = 1, 2, 3, 4, 5
# Where runner.c maps the code again, and the distance from the first mapping.
ALIAS = 0x3000000
ALIAS_DELTA = ALIAS - 0x1000000
PAGE = 0x1000
# A page boundary past any snippet, inside the code mapping.
FAR_PAGE = 0x1004000
# cpuid's outputs are the host's; none of these changes a flag.
SERIALIZE = "cpuid\nmov eax, 0\nmov ebx, 0x101\nmov ecx, 0x202\nmov edx, 0x303"

# Instructions by length that leave no flag undefined, only touch eax's three neighbours, and run
# at any address: what the patched places hold before and after. {i} is a random immediate.
POOL = {
    1: ["stc", "clc", "cmc", "nop"],
    2: ["add edx, ebx", "sub ebx, ecx", "adc cl, dl", "mov cl, {b}",
        "mov dl, bh", "neg ebx", "not edx"],
    3: ["add ecx, {b}", "lea edx, [{r}cx + {b}]", "sbb ebx, {b}", "adc edx, {b}", "bswap ecx\nnop"],
    4: ["lea ebx, [{r}cx + {r}dx * 2 + {b}]", "movzx ecx, bl\nnop", "cmp edx, ebx\nadc bl, cl"],
    5: ["mov ecx, {i}", "mov edx, {i}", "mov ebx, {i}"],
    6: ["add edx, {i}", "sub ebx, {i}", "adc ecx, {i}"],
    7: ["lea ecx, [{r}dx + {r}bx * 4 + {i}]"],
}
# inc and dec of a register are one byte in 32-bit code.
POOL_64 = {
    2: ["inc ecx", "dec edx"],
    4: ["add rcx, {b}", "lea rdx, [rbx + {b}]", "dec r13d\nnop"],
    7: ["mov rcx, -{i}", "add rdx, {i}"],
    10: ["movabs rdx, 0x{i:08x}{i:08x}", "movabs rbx, 0x{i:08x}{i:08x}"],
}


def body(rng, size, bits=64):
    """Random instructions of `size` bytes in all."""
    lines = []
    while size:
        length = rng.below(min(size, 10)) + 1
        choices = POOL.get(length, []) + (POOL_64.get(length, []) if bits == 64 else [])
        if not choices:
            continue
        text = rng.choice(choices)
        lines.append(text.format(b=rng.below(127) + 1, i=0x1000000 + rng.below(0x60000000),
                                 r="r" if bits == 64 else "e"))
        size -= length
    return "\n".join(lines)


# (name, bytes written, store). {di} points at the code to replace and {si} at the new bytes;
# {ax} and its parts, mm0, st0, zmm1 and k1 are free. `rcx` is free before the store only.
STORES = [
    ("mov8", 1, "mov al, [{si}]\nmov [{di}], al"),
    ("mov16", 2, "mov ax, [{si}]\nmov [{di}], ax"),
    ("mov32", 4, "mov eax, [{si}]\nmov [{di}], eax"),
    ("mov_high_byte", 1, "mov ah, [{si}]\nmov [{di}], ah"),
    ("mov_misaligned", 4, "mov eax, [{si}]\n.balign 4\nmov [{di}], eax"),
    ("mov32_imm", 4, "mov dword ptr [{di}], 0xcaffc1ff"),  # inc ecx; dec edx
    ("mov16_imm", 2, "mov word ptr [{di}], 0xcbff"),  # dec ebx
    ("mov8_imm", 1, "mov byte ptr [{di}], 0xf9"),  # stc
    ("add32", 4, "mov eax, [{si}]\nsub eax, [{di}]\nadd [{di}], eax"),
    ("lock_add32", 4, "mov eax, [{si}]\nsub eax, [{di}]\nlock add [{di}], eax"),
    ("sub8", 1, "mov al, [{di}]\nsub al, [{si}]\nsub [{di}], al"),
    ("xor32", 4, "mov eax, [{si}]\nxor eax, [{di}]\nxor [{di}], eax"),
    ("lock_xor16", 2, "mov ax, [{si}]\nxor ax, [{di}]\nlock xor [{di}], ax"),
    ("xchg8", 1, "mov al, [{si}]\nxchg [{di}], al"),
    ("xchg32", 4, "mov eax, [{si}]\nxchg [{di}], eax"),
    ("cmpxchg32", 4, "mov ebx, [{si}]\nmov eax, [{di}]\ncmpxchg [{di}], ebx"),
    ("lock_cmpxchg32", 4, "mov ebx, [{si}]\nmov eax, [{di}]\nlock cmpxchg [{di}], ebx"),
    ("lock_cmpxchg8b", 8, "mov ebx, [{si}]\nmov ecx, [{si} + 4]\nmov eax, [{di}]\n"
                          "mov edx, [{di} + 4]\nlock cmpxchg8b [{di}]"),
    ("xadd32", 4, "mov eax, [{si}]\nsub eax, [{di}]\nxadd [{di}], eax"),
    ("stosb", 1, "mov al, [{si}]\nstosb"),
    ("stosw", 2, "mov ax, [{si}]\nstosw"),
    ("stosd", 4, "mov eax, [{si}]\nstosd"),
    ("movsb", 1, "movsb"),
    ("movsd", 4, "movsd"),
    ("rep_movsb", 23, "mov ecx, 23\nrep movsb"),
    ("rep_movsd", 32, "mov ecx, 8\nrep movsd"),
    ("rep_movsb_down", 16, "mov ecx, 16\nadd {di}, 15\nadd {si}, 15\nstd\nrep movsb\ncld"),
    ("rep_stosb", 9, "mov al, 0x90\nmov ecx, 9\nrep stosb"),
    ("rep_stosd", 64, "mov eax, 0x9090c1ff\nmov ecx, 16\nrep stosd"),
    ("pop_mem", None, "push {word} ptr [{si}]\npop {word} ptr [{di}]"),
    ("push", None, "lea {sp}, [{di} + {bytes}]\npush {word} ptr [{si}]"),
    ("movbe", 4, "mov eax, [{si}]\nbswap eax\nmovbe [{di}], eax"),
    ("movd", 4, "movd xmm1, [{si}]\nmovd [{di}], xmm1"),
    ("movss", 4, "movss xmm1, [{si}]\nmovss [{di}], xmm1"),
    ("movsd_xmm", 8, "movsd xmm1, qword ptr [{si}]\nmovsd qword ptr [{di}], xmm1"),
    ("movq", 8, "movq xmm1, qword ptr [{si}]\nmovq qword ptr [{di}], xmm1"),
    ("movhps", 8, "movhps xmm1, [{si}]\nmovhps [{di}], xmm1"),
    ("movups", 16, "movups xmm1, [{si}]\nmovups [{di}], xmm1"),
    ("movdqu", 16, "movdqu xmm1, [{si}]\nmovdqu [{di}], xmm1"),
    ("pextrb", 1, "movd xmm1, [{si}]\npextrb byte ptr [{di}], xmm1, 0"),
    ("pextrd", 4, "movups xmm1, [{si}]\npextrd dword ptr [{di}], xmm1, 0"),
    ("extractps", 4, "movups xmm1, [{si}]\nextractps dword ptr [{di}], xmm1, 0"),
    ("vmovups_ymm", 32, "vmovups ymm1, [{si}]\nvmovups [{di}], ymm1"),
    ("vmovups_zmm", 64, "vmovups zmm1, [{si}]\nvmovups [{di}], zmm1"),
    ("vextracti128", 16, "vmovups ymm1, [{si} - 16]\nvextracti128 [{di}], ymm1, 1"),
    ("vmaskmovps", 16, "vpcmpeqd xmm2, xmm2, xmm2\nvmovups xmm1, [{si}]\nvmaskmovps [{di}], xmm2, xmm1"),
    ("vmovdqu8_masked", 5, "mov eax, 0x1f\nkmovd k1, eax\nvmovdqu8 zmm1, [{si}]\nvmovdqu8 [{di}]{{k1}}, zmm1"),
    ("vpcompressd", 8, "mov eax, 0x9\nkmovd k1, eax\nvmovups xmm1, [{si}]\nvpshufd xmm1, xmm1, 0x40\n"
                       "vpcompressd [{di}]{{k1}}, xmm1"),
    ("vpscatterdd", 16, "mov eax, 0x3020100\nmovd xmm2, eax\nvpmovzxbd xmm2, xmm2\nvpslld xmm2, xmm2, 2\n"
                        "vmovups xmm1, [{si}]\nkxnorw k1, k1, k1\nvpscatterdd [{di} + xmm2]{{k1}}, xmm1"),
    ("vpmovqd", 16, "vpmovzxdq ymm1, [{si}]\nvpmovqd [{di}], ymm1"),
    ("kmovd", 4, "kmovd k1, [{si}]\nkmovd [{di}], k1"),
    ("movq_mmx", 8, "movq mm0, [{si}]\nmovq [{di}], mm0"),
    ("fistp", 8, "fild qword ptr [{si}]\nfistp qword ptr [{di}]"),
]
STORES_64 = [
    ("mov64", 8, "mov rax, [rsi]\nmov [rdi], rax"),
    ("mov64_indexed", 8, "mov rax, [rsi]\nmov ecx, 2\nmov [rdi + rcx * 8 - 16], rax"),
    ("stosq", 8, "mov rax, [rsi]\nstosq"),
    ("movsq", 8, "movsq"),
    ("rep_movsq", 40, "mov ecx, 5\nrep movsq"),
    ("lock_cmpxchg16b", 16, "mov rbx, [rsi]\nmov rcx, [rsi + 8]\nmov rax, [rdi]\nmov rdx, [rdi + 8]\n"
                            "lock cmpxchg16b [rdi]", True),
    ("xchg64", 8, "mov rax, [rsi]\nxchg [rdi], rax"),
    ("pextrq", 8, "movups xmm1, [rsi]\npextrq qword ptr [rdi], xmm1, 0"),
]
# Weakly ordered stores: sfence and a serializing instruction before the new code runs.
STREAMING = [
    ("movnti", 4, "mov eax, [{si}]\nmovnti [{di}], eax"),
    ("movntps", 16, "movups xmm1, [{si}]\nmovntps [{di}], xmm1", True),
    ("movntdq", 16, "movdqu xmm1, [{si}]\nmovntdq [{di}], xmm1", True),
    ("movntq", 8, "movq mm0, [{si}]\nmovntq [{di}], mm0"),
    ("maskmovdqu", 16, "pcmpeqd xmm2, xmm2\nmovdqu xmm1, [{si}]\nmaskmovdqu xmm1, xmm2"),
    ("vmovntps_zmm", 64, "vmovups zmm1, [{si}]\nvmovntps [{di}], zmm1", True),
    ("movdiri", 4, "mov eax, [{si}]\nmovdiri [{di}], eax"),
    ("movdir64b", 64, "movdir64b {di}, [{si}]", True),
]


# Folds everything the instructions of POOL change into a register they leave alone.
OBSERVE = "adc esi, ecx\nadd esi, edx\nadd esi, esi\nadd esi, ebx"


class Smc:
    def __init__(self, seed):
        self.rng = Rng(seed)
        self.cases = []

    def add(self, bits, name, asm, overrides=None, flags=ARITH & ~AF | DF):
        overrides = {OVERRIDE_MODE: MODE_USER64 if bits == 64 else MODE_COMPAT32, **(overrides or {})}
        if bits == 32:
            overrides[RSP] = STACK_TOP
            asm = ".code32\n{L}start:\n" + asm
            name += "_32"
        self.cases.append(Case(name, asm, self.rng.next(), overrides, flags))

    def by_name(self):
        order = {}
        for case in self.cases:
            order.setdefault(case.name, len(order))
        return sorted(self.cases, key=lambda case: order[case.name])


def store_forms(bits, streaming=False):
    """(name, bytes, text, needs an aligned destination)"""
    forms = STREAMING if streaming else STORES + (STORES_64 if bits == 64 else [])
    prefix, word, size = ("r", "qword", 8) if bits == 64 else ("e", "dword", 4)
    for name, width, text, *aligned in forms:
        yield name, width or size, text.format(
            di=prefix + "di", si=prefix + "si", sp=prefix + "sp", word=word, bytes=size), bool(aligned)


def point(bits, register, label):
    """Loads the address of `label` without touching flags. 32-bit code has no rip-relative
    operand, and the assembler no address to resolve, so there it is a mov spelled in bytes."""
    if bits == 64:
        return f"lea {register}, [rip + {label}]"
    opcode = {"edi": 0xBF, "esi": 0xBE}[register]
    return f".byte {opcode:#x}\n.long {label} - {{L}}start + {CODE_BASE:#x}"


def replaced(rng, width, bits):
    """The code to patch, from `old` on and entered at `entry`, and what replaces it."""
    if width == 1:  # an immediate: most one-byte instructions leave no trace
        old = f"{{L}}entry: .byte 0xb1\n{{L}}old: .byte {rng.below(128)}"
        new = f".byte {rng.below(128) + 128}"
    else:
        old = f"{{L}}entry:\n{{L}}old:\n{body(rng, width, bits)}"
        new = body(rng, width, bits)
    return f"{old}\n{OBSERVE}", new


def patched(c, bits, streaming=False):
    """Each store into the instructions that follow it, and into a function between two calls."""
    rng = c.rng

    for name, width, store, aligned in store_forms(bits, streaming):
        fence = f"\nsfence\n{SERIALIZE}" if streaming else ""
        rdi, rsi, rsp, rbp = ("rdi", "rsi", "rsp", "rbp") if bits == 64 else ("edi", "esi", "esp", "ebp")
        pointers = f"{point(bits, rdi, '{L}old')}\n{point(bits, rsi, '{L}new')}\n"
        # The snippet starts at 0x...200, so aligning in the section aligns the address.
        align = ".balign 64, 0x90\n" if aligned else ""
        for distance in (0, 1, rng.below(12) + 2):
            old, new = replaced(rng, width, bits)
            nops = "\nnop" * distance
            c.add(bits, "next_" + name,
                  f"{pointers}{store}{fence}{nops}\n{align}{old}\nhlt\n.balign 32\n{{L}}new:\n{new}\n"
                  f"{body(rng, 16, bits)}")
        # The first call runs the old code, so a translation of it exists; the store comes from
        # another block.
        old, new = replaced(rng, width, bits)
        # The push borrows the stack pointer; the others have ebp free for the first run's esi.
        keep, restore = ("", f"lea {rsp}, [{rbp}]\n") if name == "push" else ("mov ebp, esi\n", "")
        c.add(bits, "between_calls_" + name,
              f"call {{L}}entry\n{keep}{pointers}{store}{fence}\n{restore}call {{L}}entry\nhlt\n"
              f"{align}{old}\nret\n.balign 32\n{{L}}new:\n{new}\n{body(rng, 16, bits)}",
              {RBP: STACK_TOP} if name == "push" else None)


def backwards(c):
    """Loops that rewrite an instruction above the store: the block being run, or one it is linked to."""
    rng = c.rng
    stores = [("mov8", "mov [{L}at + {o}], al"), ("lock_add8", "lock add [{L}at + {o}], al"),
              ("mov32", "mov [{L}at + {o}], eax"), ("xchg32", "xchg [{L}at + {o}], eax"),
              ("inc8", "inc byte ptr [{L}at + {o}]"),
              ("movd", "movd xmm3, eax\nmovd [{L}at + {o}], xmm3"),
              ("bts32", "bts dword ptr [{L}at + {o}], eax"),
              ("setc", "setc byte ptr [{L}at + {o}]"),
              ("rol8", "rol byte ptr [{L}at + {o}], 1")]
    for name, store in stores:
        for split in (False, True):
            text = store.replace("[{L}at", "[rip + {L}at").replace("{o}", "2")
            middle = "jmp {L}tail\n{L}tail:\n" if split else ""
            # A bit offset must stay within the immediate.
            start, step = (rng.below(8), 5) if name == "bts32" else (rng.below(30) + 1, 0x1030507)
            c.add(64, "loop_" + name,
                  f"mov eax, {start}\nmov r8d, 5\n{{L}}top:\n{{L}}at: add ecx, 0x1111111\n"
                  f"add edx, ecx\n{middle}{text}\nadd eax, {step}\ndec r8d\njnz {{L}}top")


def lengths(c):
    """One byte turns an instruction into a longer or shorter one, and everything after it decodes
    differently."""
    changes = [
        # (old bytes, offset, new byte)
        ("prefix_66", "90 b8 11 22 ff c1 01 c1 90 90", 0, 0x66),
        ("prefix_rex_w", "90 b8 11 22 ff c1 01 c1 90 90 90 90 90", 0, 0x48),
        ("prefix_rex_b", "90 b9 11 22 33 44 01 c1", 0, 0x41),
        ("imm8_to_imm32", "83 c1 10 90 90 90 01 ca", 0, 0x81),
        ("imm32_to_imm8", "81 c1 10 90 90 90 01 ca", 0, 0x83),
        ("mov_to_push", "b8 50 58 90 90 01 c1", 0, 0x90),
        ("nop_to_jump_opcode", "90 02 ff c1 ff c2", 0, 0xEB),
        ("jump_distance", "eb 00 ff c1 ff c2 ff c3", 1, 4),
        ("jump_to_itself_plus_one", "eb 00 c1 ff c2", 1, 0xFF),
        ("two_byte_opcode", "90 b6 ca 90 90", 0, 0x0F),
        ("modrm_gains_displacement", "8d 01 90 ff c1", 1, 0x41),
        ("modrm_gains_sib", "8d 01 90 ff c1", 1, 0x04),
        ("into_int3", "90 ff c1", 0, 0xCC),
        ("into_ud2", "0f 1f c1 ff c1", 1, 0x0B),
        ("into_hlt", "90 ff c1", 0, 0xF4),
        ("out_of_int3", "cc ff c1", 0, 0x90),
        ("out_of_ud2", "0f 0b c1 ff c1", 1, 0x1F),
        ("condition", "39 c9 74 02 ff c2 ff c3", 2, 0x75),
        ("vex_length", "c5 f4 58 c1 90 ff c1", 1, 0xF0),
    ]
    for name, old, at, new in changes:
        data = ", ".join("0x" + byte for byte in old.split())
        for distance in (0, 3):
            c.add(64, "length_" + name,
                  f"mov byte ptr [rip + {{L}}at + {at}], {new:#x}\n" + "nop\n" * distance +
                  f"{{L}}at: .byte {data}", {RCX: 0x1004, RDX: 0x20, RBX: 0x300})
        # Run once before, unless the old code would end the case.
        if not name.startswith("out_of"):
            c.add(64, "length_" + name,
                  f"call {{L}}at\nmov byte ptr [rip + {{L}}at + {at}], {new:#x}\ncall {{L}}at\nhlt\n"
                  f"{{L}}at: .byte {data}\nret", {RCX: 0x1004, RDX: 0x20, RBX: 0x300})


def generated(c):
    """A code generator's life: functions copied into a buffer, called, and copied over, where the
    buffer straddles a page boundary by every few bytes, with every way to copy."""
    rng = c.rng
    copies = [
        ("rep_movsb", "mov ecx, 32\nrep movsb"),
        ("rep_movsq", "mov ecx, 4\nrep movsq"),
        ("rep_movsb_down", "mov ecx, 32\nadd rdi, 31\nadd rsi, 31\nstd\nrep movsb\ncld"),
        ("movups", "movups xmm1, [rsi]\nmovups xmm2, [rsi + 16]\nmovups [rdi], xmm1\nmovups [rdi + 16], xmm2"),
        ("ymm", "vmovdqu ymm1, [rsi]\nvmovdqu [rdi], ymm1"),
        ("zmm", "vmovdqu64 zmm1, [rsi]\nvmovdqu64 [rdi], zmm1"),
        ("zmm_masked", "mov eax, -1\nkmovq k1, rax\nvmovdqu8 zmm1, [rsi]\nvmovdqu8 [rdi]{{k1}}, zmm1"),
        ("bytes", "mov ecx, 32\n{L}{n}: mov al, [rsi + rcx - 1]\nmov [rdi + rcx - 1], al\ndec ecx\njnz {L}{n}"),
        ("qwords", "mov rax, [rsi]\nmov [rdi], rax\nmov rax, [rsi + 8]\nmov [rdi + 8], rax\n"
                   "mov rax, [rsi + 16]\nmov [rdi + 16], rax\nmov rax, [rsi + 24]\nmov [rdi + 24], rax"),
        ("lock_cmpxchg", "mov edx, [rsi]\nmov eax, [rdi]\nlock cmpxchg [rdi], edx\n"
                         "movups xmm1, [rsi + 4]\nmovups [rdi + 4], xmm1\n"
                         "movups xmm1, [rsi + 16]\nmovups [rdi + 16], xmm1"),
    ]
    for name, copy in copies:
        for before in (0, 1, 3, 9, 17, 30):
            text = ""
            for n in range(3):
                body_copy = copy.replace("{n}", f"copy{n}").replace("{{k1}}", "{k1}")
                text += (f"lea rsi, [rip + {{L}}f{n}]\nmov edi, {FAR_PAGE - before:#x}\n{body_copy}\n"
                         f"mov eax, {FAR_PAGE - before:#x}\ncall rax\n")
            text += "hlt"
            for n in range(3):
                text += f"\n{{L}}f{n}:\n{body(rng, 31)}\nret"
            c.add(64, "generated_" + name, text + "\n.fill 32, 1, 0x90")
    # One byte of an instruction across the boundary, on either page, after it has run.
    for before in range(1, 7):
        for at in range(7):
            c.add(64, "across_pages",
                  f"movabs rax, 0x44332211c181\nmov edi, {FAR_PAGE - before:#x}\nmov [rdi], rax\n"
                  f"mov byte ptr [rdi + 6], 0xc3\ncall rdi\n"
                  f"mov byte ptr [rdi + {at}], {[0x69, 0xc2, 0x99, 0x99, 0x99, 0x99, 0xc3][at]:#x}\n"
                  f"call rdi", flags=DF)
    # A block that ends at the boundary, then goes on.
    for tail in ("ret", "nop", "jmp rsi"):
        c.add(64, "page_end",
              f"lea rsi, [rip + {{L}}out]\nmov edi, {FAR_PAGE:#x}\nmov dword ptr [rdi - 2], 0xc1ffc1ff\n"
              f"mov byte ptr [rdi + 2], 0xc3\nlea rax, [rdi - 2]\ncall rax\n"
              f"mov word ptr [rdi], 0xcaff\ncall rax\nmov word ptr [rdi - 2], 0xc3ff\ncall rax\n"
              f"lea r9, [rip + {{L}}tail]\nmov ax, [r9]\nmov [rdi], ax\nlea rax, [rdi - 2]\ncall rax\n"
              f"{{L}}out: hlt\n{{L}}tail: {tail}\nnop")
    # A decryptor over the code after it.
    for unit, register in (("byte", "r10b"), ("dword", "r10d"), ("qword", "r10")):
        size = {"byte": 1, "dword": 4, "qword": 8}[unit]
        c.add(64, "decrypt",
              f"lea rsi, [rip + {{L}}plain]\nlea rdi, [rip + {{L}}sealed]\nmov r9d, {24 // size}\n"
              f"{{L}}more: mov {register}, [rsi]\nsub {register}, [rdi]\nadd {unit} ptr [rdi], 0\n"
              f"add [rdi], {register}\nadd rsi, {size}\nadd rdi, {size}\ndec r9d\njnz {{L}}more\n"
              f"{{L}}sealed: .fill 24, 1, 0xcc\nhlt\n{{L}}plain:\n{body(rng, 24)}")


def aliased(c):
    """Stores through a second mapping of the code (runner.c maps it when asked), serialized, and
    data that one mapping stores and the other loads, which needs nothing."""
    rng = c.rng
    overrides = {OVERRIDE_CODE_ALIAS: ALIAS}
    for streaming in (False, True):
        for name, width, store, aligned in store_forms(64, streaming):
            if name in ("push", "pop_mem"):
                continue
            align = ".balign 64, 0x90\n" if aligned else ""
            fence = "\nsfence" if streaming else ""
            old, new = replaced(rng, width, 64)
            c.add(64, "alias_next_" + name,
                  f"lea rdi, [rip + {{L}}old + {ALIAS_DELTA:#x}]\nlea rsi, [rip + {{L}}new]\n{store}{fence}\n"
                  f"{SERIALIZE}\n{align}{old}\nhlt\n.balign 32\n{{L}}new:\n{new}\n{body(rng, 16)}",
                  overrides)
    for direction in ("original", "alias", "both"):
        # f, `mov ecx, imm32; ret`, runs at one address or both while its immediate is written
        # through the other, or half of it through each.
        call = {"original": "call {L}old\n", "alias": "call r12\n",
                "both": "call {L}old\ncall r12\n"}[direction]
        write = {"original": "mov [r12 + 1], eax\n", "alias": "mov [rip + {L}old + 1], eax\n",
                 "both": "mov [r12 + 1], ax\nshr eax, 16\nmov [rip + {L}old + 3], ax\n"}[direction]
        for _ in range(4):
            text = f"lea r12, [rip + {{L}}old + {ALIAS_DELTA:#x}]\n" + call
            for _ in range(3):
                text += f"add r13, rcx\nmov eax, {rng.below(2**31)}\n{write}{SERIALIZE}\n{call}"
            c.add(64, "alias_runs_at_" + direction,
                  text + "hlt\n.balign 8\n{L}old: mov ecx, 0x1234567\nret", overrides)
    loads = [("mov", "mov eax, [{p}]"), ("movzx", "movzx eax, byte ptr [{p}]"),
             ("mov64", "mov rax, [{p}]"), ("movups", "movups xmm1, [{p}]"),
             ("zmm", "vmovups zmm1, [{p}]"), ("fld", "fld qword ptr [{p}]")]
    writes = [("mov8", "mov [{p}], cl"), ("mov32", "mov [{p}], ecx"), ("mov64", "mov [{p}], rcx"),
              ("movups", "movups [{p}], xmm2"), ("zmm", "vmovups [{p}], zmm2"),
              ("xadd", "lock xadd [{p}], rcx")]
    for load_name, load in loads:
        for write_name, write in writes:
            offset = 0x800 + 64 * rng.below(8) + rng.below(64)
            shift = rng.below(9) - 4
            near, far = FAR_PAGE + offset, FAR_PAGE + ALIAS_DELTA + offset
            if rng.chance(1, 2):
                near, far = far, near
            c.add(64, "alias_data_" + load_name,
                  f"mov edi, {near:#x}\nmov esi, {far + shift:#x}\n" + write.format(p="rdi") + "\n" +
                  load.format(p="rsi") + "\n" + write.format(p="rsi + 3") + "\n" +
                  "mov rbx, [rdi - 8]\nadd rbx, [rdi]\nadd rbx, [rdi + 8]", overrides)


def overlapping(c):
    """The same bytes run from two starting points, so two decodings of one address range live side
    by side."""
    rng = c.rng
    two_byte = ["0xff, 0xc1", "0xff, 0xca", "0x01, 0xca", "0x01, 0xd3", "0xf7, 0xdb", "0xb1, 0x5a",
                "0x10, 0xd1", "0x86, 0xca"]
    # mov eax, imm32 whose immediate is an instruction and a jump over the next opcode byte.
    for links in (1, 2, 5, 12):
        for order in ((0, 1), (1, 0), (0, 1, 0, 1)):
            chain = "\n".join(f".byte 0xb8, {rng.choice(two_byte)}, 0xeb, 1" for _ in range(links))
            calls = "\n".join(f"call {{L}}chain + {entry}" for entry in order)
            c.add(64, "hidden_in_immediates", f"{calls}\nhlt\n{{L}}chain:\n{chain}\nnop\nadd ecx, eax\nret")
    # And patched in between: the store changes what both decodings do.
    for at in (0, 1, 2, 5, 6):
        value = {0: 0xBB, 1: 0x03, 2: 0xC2, 5: 0xBA, 6: 0x03}[at]
        patch = f"mov byte ptr [rip + {{L}}chain + {at}], {value:#x}"
        c.add(64, "hidden_patched",
              f"call {{L}}chain\ncall {{L}}chain + 1\n{patch}\ncall {{L}}chain + 1\ncall {{L}}chain\nhlt\n"
              "{L}chain:\n.byte 0xb8, 0xff, 0xc1, 0xeb, 1, 0xb8, 0xff, 0xca, 0xeb, 1\nnop\nadd ecx, eax\nret")
    # movabs holding three instructions
    for _ in range(4):
        hidden = ", ".join(rng.choice(two_byte) for _ in range(3))
        c.add(64, "hidden_in_movabs",
              f"call {{L}}at\ncall {{L}}at + 2\nhlt\n{{L}}at: .byte 0x48, 0xb8, {hidden}, 0x90, 0x90\nret")
    # A jump into itself: eb ff is a jump to its own second byte, ff c0 and friends.
    for second in (0xC0, 0xC1, 0xCA, 0xC3):
        c.add(64, "jump_into_itself", f".byte 0xeb, 0xff, {second:#x}")
        c.add(32, "jump_into_itself", f".byte 0xeb, 0xff, {second:#x}")
    # Entered past a prefix: with it and without it.
    prefixed = [
        ("operand_size", "0x66, 0xb8, 0x90, 0x90, 0x90, 0x90"),
        ("rex_w", "0x48, 0x83, 0xc1, 0xff"),
        ("rex_b", "0x41, 0xff, 0xc1"),
        ("lock", "0xf0, 0x01, 0x0d, 0, 0, 0, 0"),
        ("rep", "0xf3, 0x90"),
        ("rep_stos", "0xf3, 0xaa"),
        ("movd_or_mmx", "0x66, 0x0f, 0x6e, 0xc1"),
        ("popcnt", "0xf3, 0x0f, 0xb8, 0xc1, 0x90, 0x90, 0x90"),
        ("fs", "0x65, 0x89, 0xc8"),
    ]
    for name, data in prefixed:
        for order in ((0, 1), (1, 0)):
            calls = "\n".join(f"call {{L}}at + {entry}" for entry in order)
            # rip-relative over the code itself, so give `lock add` somewhere harmless.
            data_here = data.replace("0, 0, 0, 0", "0x40, 0, 0, 0")
            if name == "popcnt":
                continue  # 0f b8 without f3 is jmpe
            c.add(64, "past_prefix_" + name,
                  f"lea rdi, [rip + {{L}}room]\nmov ecx, 3\n{calls}\nhlt\n{{L}}at: .byte {data_here}\n"
                  "ret\nnop\n{L}room: .fill 96, 1, 0")
    # Every offset into a run of long instructions, all of them reaching the same ret.
    data = "0x48, 0x8d, 0x84, 0x91, 0x90, 0x90, 0x90, 0x04, 0x05, 0x90, 0x90, 0x90, 0x04, 0x90"
    for entry in range(14):
        if entry != 2:  # 84 91: a test with memory
            c.add(64, "every_offset", f"call {{L}}at + {entry}\ncall {{L}}at\nhlt\n{{L}}at: .byte {data}\nret")


def random_program(c):
    """A function of eight 8-byte slots, called a few times; its own instructions and its caller
    replace slots, ahead of the running one, behind it, and the one the store is in. Every slot has
    an instruction starting at its middle, so a store that replaces itself goes on sensibly.
    Some run from a copy that lies across a page boundary, and in some the caller stores through the
    second mapping."""
    rng = c.rng
    slots, before = 8, 16
    immediate_slots = (2, 5)
    code_slots = [n for n in range(slots) if n not in immediate_slots]
    values = ["r9", "r10", "r11", "r12"]
    copied, through_alias = rng.chance(1, 3), rng.chance(1, 4)
    # Bytes of the copy on the first page: a boundary between two slots, or inside an instruction.
    on_first_page = 8 * (rng.below(slots) + 1) - rng.choice([0, 0, 2, 5, 7])

    def slot(n):
        # rdi points `before` bytes below the function, so every store has a displacement byte.
        return before + 8 * n

    def store(function="rdi"):
        """A store of 4 bytes of code, to the function 16 bytes above the address in `function`."""
        return store_through_rdi().replace("rdi", function)

    def store_through_rdi():
        kind = rng.below(7)
        immediate = slot(rng.choice(immediate_slots)) + 1
        if kind == 0:
            return f"mov [rdi + {immediate + rng.below(4)}], cl\nnop"
        if kind == 1:
            return f"mov [rdi + {immediate}], ebx\nnop"
        if kind == 2:
            return f"add byte ptr [rdi + {immediate + rng.below(4)}], {rng.below(99)}"
        if kind == 3:  # two slots at once
            return f"movups [rdi + {slot(rng.choice([0, 6]))}], xmm{rng.below(3) + 1}"
        if kind == 4:
            return f"xchg [rdi + {slot(rng.choice(code_slots))}], {rng.choice(values)}"
        return f"mov [rdi + {slot(rng.choice(code_slots))}], {rng.choice(values)}"

    def slot_code(numerator, denominator):
        first = store() if rng.chance(numerator, denominator) else body(rng, 4)
        return f"{first}\n{body(rng, 4)}\n"

    text = f"lea rdi, [rip + {{L}}f - {before}]\n"
    call = "call {L}f\n"
    if copied:
        at = FAR_PAGE - on_first_page
        text = (f"lea rsi, [rip + {{L}}f]\nmov edi, {at:#x}\nmov ecx, {8 * slots + 1}\nrep movsb\n"
                f"mov edi, {at - before:#x}\nlea r15, [rdi + {before}]\n")
        call = "call r15\n"
    if through_alias:
        text += f"lea r14, [rdi + {ALIAS_DELTA:#x}]\n"
    for n, register in enumerate(values):
        text += f"mov {register}, [rip + {{L}}pool + {8 * n}]\n"
    for n in range(3):
        text += f"movups xmm{n + 1}, [rip + {{L}}pool + {8 * (4 + 2 * n)}]\n"
    text += f"mov r8d, {rng.below(4) + 3}\n{{L}}again:\n{call}"
    for _ in range(rng.below(3)):
        text += (f"{store('r14')}\n{SERIALIZE}" if through_alias else store()) + "\n"
        if rng.chance(1, 3):
            text += call
    text += "dec r8d\njnz {L}again\nhlt\n.balign 16\n{L}f:\n"
    for n in range(slots):
        if n in immediate_slots:
            register = rng.choice(["ecx", "edx", "ebx"])
            text += f"mov {register}, {0x1000000 + rng.below(0x60000000)}\n{body(rng, 3)}\n"
        else:
            text += slot_code(1, 2)
    text += "ret\n.balign 16\n{L}pool:\n"
    for _ in range(4 + 2 * 3):
        text += slot_code(1, 4)  # these store too, once they land in the function
    c.add(64, f"random_{rng.below(8)}", text, {OVERRIDE_CODE_ALIAS: ALIAS} if through_alias else None)


# What the repository keeps; hunt.py runs others (--seed, --repeats).
RANDOM_PROGRAMS = 240


def smc_cases(seed=71, programs=RANDOM_PROGRAMS):
    c = Smc(seed)
    for bits in (64, 32):
        patched(c, bits)
        patched(c, bits, streaming=True)
    backwards(c)
    lengths(c)
    generated(c)
    aliased(c)
    overlapping(c)
    for _ in range(programs):
        random_program(c)
    return c.by_name(), []


CATEGORIES = {
    "smc": ("Self-modifying code: every kind of store into the running code, through one mapping and "
            "two, and bytes that decode two ways.", smc_cases),
}
