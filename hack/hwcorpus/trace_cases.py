"""Cases made for the single-step traces (traces.py), which also run at full speed like any other:
what the trap flag does, repeated string instructions, and the C kernels compiled for 32-bit code."""

import os
import re
import subprocess
import tempfile

from hwcorpus import (Case, Rng, ARITH, BUILD, DF, GPR_INDEX, HERE, MODE_COMPAT32, MODE_USER64,
                      OVERRIDE_MODE, SCRATCH)
from programs import COMMON, LINKER_SCRIPT, OUTPUT, SOURCE

RUNTIME = os.path.join(HERE, "programs", "runtime32.c")
USER_DS, USER_CS, USER32_CS = 0x2B, 0x33, 0x23
RAX, RCX, RDX, RBX, RSI, RDI, RBP = (
    GPR_INDEX[name] for name in ("rax", "rcx", "rdx", "rbx", "rsi", "rdi", "rbp"))

# As a distribution's i386 port, a plain -O0, x87 arithmetic (i686 without SSE), and a build for
# a current processor.
CONFIGS32 = [
    ("gcc", ["-O2", "-march=i686", "-msse2", "-mfpmath=sse"]), ("gcc", ["-O0", "-march=i686"]),
    ("gcc", ["-O2", "-march=i686", "-mno-sse", "-mfpmath=387"]),
    ("clang", ["-O2", "-march=pentium4"]), ("clang", ["-O3", "-march=x86-64-v3"]),
]
# These need __int128.
NOT_IN_32_BITS = ("k_divisions", "k_bignum_mul")


def build32(compiler, flags):
    """The flat image and each kernel's entry offset. The arguments arrive in the registers of the
    64-bit programs, with arg's upper half in ebx, and the stub pushes them."""
    with open(SOURCE) as f:
        source = f.read()
    for name in NOT_IN_32_BITS:
        source, count = re.subn(rf"^KERNEL {name}\(.*?^}}\n", "", source, flags=re.M | re.S)
        assert count == 1, name
    if "-march=i686" in flags and "-msse2" not in flags:
        source = source.replace('__asm__("sqrtsd %1, %0" : "=x"(x) : "x"(x));',
                                '__asm__("fsqrt" : "+t"(x));')
    names = re.findall(r"^KERNEL (k_\w+)\(", source, re.M)
    os.makedirs(BUILD, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        kernels, stubs = (os.path.join(temporary, name) for name in ("kernels.c", "entry.s"))
        with open(kernels, "w") as f:
            f.write(source)
        with open(stubs, "w") as f:
            f.write('.section .text.entry,"ax",@progbits\n')
            for name in names:
                f.write(f".globl entry_{name}\nentry_{name}:\nsub $8, %esp\npush %ebx\npush %ecx\npush %edx\n"
                        f"push $0\npush %esi\npush %edi\ncall {name}\nadd $32, %esp\nhlt\n")
        objects = []
        for path in (kernels, RUNTIME, stubs):
            obj = path if path != RUNTIME else os.path.join(temporary, "runtime32")
            obj += ".o"
            extra = [] if path == stubs else [*COMMON, *flags]
            if path == kernels and compiler == "gcc":
                extra.append("-fno-tree-loop-distribute-patterns")
            subprocess.run([compiler, "-m32", *extra, "-c", path, "-o", obj], check=True)
            objects.append(obj)
        script, elf, image = (os.path.join(temporary, name)
                              for name in ("link.ld", "image.elf", "image.bin"))
        with open(script, "w") as f:
            f.write(LINKER_SCRIPT)
        subprocess.run(["ld", "-m", "elf_i386", "-static", "-nostdlib", "-z", "noexecstack",
                        "--no-warn-rwx-segments", "-T", script, "-o", elf, *objects], check=True)
        subprocess.run(["objcopy", "-O", "binary", "-j", ".image", elf, image], check=True)
        with open(image, "rb") as f:
            blob = f.read()
        symbols = subprocess.run(["nm", elf], capture_output=True, text=True, check=True).stdout
    entries = {}
    for line in symbols.splitlines():
        address, _kind, name = line.split()
        if name.startswith("entry_"):
            entries[name[len("entry_"):]] = int(address, 16) - 0x1000200
    return blob, entries


def program32_cases():
    rng = Rng(62)
    cases, blobs = [], []
    for compiler, flags in CONFIGS32:
        blob, entries = build32(compiler, flags)
        tag = re.sub(r"[^a-z0-9]+", "_", f"{compiler}_{'_'.join(flags)}".lower())
        blobs.append(blob)
        for name, entry in sorted(entries.items(), key=lambda item: item[1]):
            n = rng.choice([7, 64, 100, 300, rng.below(1000)])
            arg = rng.next()
            over = {RDI: SCRATCH, RSI: n, RDX: OUTPUT, RCX: arg & 0xFFFFFFFF, RBX: arg >> 32,
                    GPR_INDEX["rsp"]: 0x800000, OVERRIDE_MODE: MODE_COMPAT32}
            source = f"{name}(in, n={n}, out, arg={arg:#x}) built with {compiler} -m32 " + \
                " ".join(flags)
            cases.append(Case(tag, source, rng.next(), over, DF,
                              blob=len(blobs) - 1, entry=entry))
    return cases, blobs


class Cases:
    def __init__(self):
        self.rng = Rng(63)
        self.cases = []

    def add(self, mode, name, text, overrides=None, flags_mask=ARITH | DF):
        overrides = {OVERRIDE_MODE: mode, **(overrides or {})}
        if mode == MODE_COMPAT32:
            text = ".code32\n" + text
        self.cases.append(Case(name, text, self.rng.next(), overrides, flags_mask))

    def both(self, name, text, overrides=None):
        """`text` with {a} for rax or eax, {b} rbx/ebx, {q} the operand size of a plain push."""
        for mode, wide in ((MODE_USER64, True), (MODE_COMPAT32, False)):
            prefix = "r" if wide else "e"
            body = text
            for register in "abcd":
                body = body.replace("{%s}" % register, f"{prefix}{register}x")
            body = body.replace("{sp}", f"{prefix}sp").replace("{q}", "q" if wide else "d")
            self.add(mode, name, body, overrides)

# Pushes the address of label 1 in 32-bit code, which has no rip-relative lea; clobbers eax.
PUSH_NEXT = "call 2f\n2:\npop eax\n.byte 0x05\n.long 1f - 2b\npush eax\n"


def stepping_cases():
    c = Cases()
    # A load of SS holds the trap back until the next instruction has run, whatever that is.
    load = "mov eax, ss\nmov ss, eax\n"
    for text in ("nop\nnop", "mov ecx, 5\nmov edx, 6", "add ecx, edx\nnop",
                 "push {a}\npop {b}", "jmp 1f\nnop\n1:\nnop", "pushf\npop {a}", "cld\nnop",
                 "call 1f\n1:\npop {b}"):
        c.both("stack_segment_load", load + text)
    c.both("stack_segment_load_then_string", load + "rep stosb\nnop",
           {RCX: 3, RDI: SCRATCH + 0x100})
    c.both("stack_segment_load_from_memory",
           f"mov word ptr [{{b}}], {USER_DS:#x}\nmov ss, word ptr [{{b}}]\nnop\nnop",
           {RBX: SCRATCH + 0x40})
    for text in ("nop\nnop", "mov ecx, 5\nnop", "push eax\npop ebx"):
        c.add(MODE_COMPAT32, "stack_segment_pop", "push ss\npop ss\n" + text)
    # Other segment loads do not.
    c.both("data_segment_load", "mov eax, ss\nmov ds, eax\nmov es, eax\nnop")
    # The flags image with TF clear, then set, by every way to load it.
    for flags in (0x202, 0x302, 0x8D7, 0x9D7, 0x602):
        c.both("popf", f"push {flags:#x}\npopf{{q}}\nnop\nmov ecx, 5\npush 2\npopf{{q}}"
               .replace("popf{q}", "popf"))
        c.both("popfw", f".byte 0x66, 0x68, {flags & 0xFF:#x}, {flags >> 8:#x}\n"
               ".byte 0x66, 0x9d\nnop\nmov ecx, 5\n.byte 0x66, 0x6a, 0x02\n.byte 0x66, 0x9d")
        c.add(MODE_USER64, "iretq",
              f"lea rax, [rip + 1f]\npush {USER_DS}\npush rbp\npush {flags:#x}\npush {USER_CS}\n"
              "push rax\niretq\n1:\nnop\nmov ecx, 5\npush 2\npopfq", {RBP: SCRATCH + 0x1000})
        c.add(MODE_COMPAT32, "iretd",
              f"push {flags:#x}\npush {USER32_CS}\n{PUSH_NEXT}"
              "iretd\n1:\nnop\nmov ecx, 5\npush 2\npopfd")
    # TF is in the image pushf stores and not in the one lahf does.
    c.both("pushf", "pushf\npop {a}\nlahf\nsahf\n.byte 0x66, 0x9c\npop bx")
    # The trap comes after every iteration of a repeated instruction, with rip still on it.
    strings = ["movs", "stos", "lods", "cmps", "scas"]
    for mode, sizes in ((MODE_USER64, "bwdq"), (MODE_COMPAT32, "bwd")):
        for operation in strings:
            for size in sizes:
                width = 1 << "bwdq".index(size)
                prefixes = ("repe", "repne") if operation in ("cmps", "scas") else ("rep",)
                for prefix in prefixes:
                    for backwards in (False, True):
                        count = c.rng.choice([0, 1, 2, 5])
                        # equal, or different after the first elements: both reasons to stop
                        source, destination = SCRATCH + 0x800, SCRATCH + 0x900
                        same = c.rng.below(3)
                        registers = ("rsi", "rdi") if mode == MODE_USER64 else ("esi", "edi")
                        text = f"{prefix} {operation}{size}\nnop"
                        if operation in ("cmps", "scas"):
                            count += 1
                            step = -width if backwards else width
                            wide = "qword" if size == "q" else {"b": "byte", "w": "word"}.get(
                                size, "dword")
                            accumulator = {"b": "al", "w": "ax", "d": "eax", "q": "rax"}[size]
                            setup = [f"mov {accumulator}, {wide} ptr [{registers[0]}]"]
                            for element in range(same):
                                at = step * element
                                if operation == "cmps":
                                    setup.append(f"mov {accumulator}, {wide} ptr "
                                                 f"[{registers[0]} + {at}]")
                                setup.append(f"mov {wide} ptr [{registers[1]} + {at}], "
                                             f"{accumulator}")
                            text = "\n".join(setup) + "\n" + text
                        if backwards:
                            text = "std\n" + text + "\ncld"
                        c.add(mode, f"{prefix}_{operation}", text,
                              {RCX: count, RSI: source, RDI: destination})
    for prefix in ("addr32 rep movsb", "addr32 rep stosd", "addr32 repne scasb"):
        c.add(MODE_USER64, "addr32_" + prefix.split()[-1], prefix + "\nnop",
              {RCX: 0x500000003, RSI: SCRATCH + 0x800, RDI: SCRATCH + 0x900})
    # Without a prefix, and with one that means nothing there.
    c.both("single_string", "movsb\nstosd\nlodsw\ncmpsb\nscasd\nnop",
           {RSI: SCRATCH + 0x800, RDI: SCRATCH + 0x900})
    # Control flow.
    for operation in ("loop", "loope", "loopne"):
        for flags in ("cmp eax, eax", "test esp, esp"):
            c.both(operation, f"1:\ninc edx\n{flags}\n{operation} 1b\nnop", {RCX: 3})
    c.both("counted_jump", "1:\njecxz 2f\ndec ecx\njmp 1b\n2:\nnop", {RCX: 2})
    c.both("call", "call 1f\nadd ecx, 1\njmp 3f\n1:\ncall 2f\nret\n2:\nret\n3:\nnop")
    c.add(MODE_USER64, "return_immediate", "push 7\ncall 1f\njmp 2f\n1:\nret 8\n2:\nnop")
    c.add(MODE_COMPAT32, "return_immediate", "push 7\ncall 1f\njmp 2f\n1:\nret 4\n2:\nnop")
    c.both("frame", "enter 16, 0\npush {a}\nleave\nenter 32, 2\nleave", {RBP: 0x7FFF00})
    c.add(MODE_USER64, "far_return", f"push {USER_CS}\nlea rax, [rip + 1f]\npush rax\nretfq\nnop\n"
          "1:\nnop")
    c.add(MODE_COMPAT32, "far_return", f"push {USER32_CS}\n{PUSH_NEXT}"
          "retf\nnop\n1:\nnop")
    # Between the two modes: compatibility mode ends where 64-bit code goes on.
    c.add(MODE_USER64, "into_32_bit_code_and_back",
          f"push {USER32_CS}\nlea rax, [rip + 1f]\npush rax\nretfq\n.code32\n1:\ninc eax\n"
          f"mov ecx, 5\npush {USER_CS}\n{PUSH_NEXT}retf\n.code64\n"
          "1:\nmov rdx, rcx\nnop")
    # A fault with TF set is the fault: no trap comes with it.
    for text in ("ud2", "xor ecx, ecx\ndiv ecx", "mov eax, dword ptr [0x10]", "int3", "cli"):
        c.both("fault", "nop\n" + text)
    c.both("fault_after_stack_segment_load", load + "ud2")
    return sorted(c.cases, key=lambda case: case.name), []


CATEGORIES = {
    "stepping": ("What a program sees one instruction at a time: the trap flag, the shadow of a "
                 "stack segment load, repeated string instructions and changes of mode.",
                 stepping_cases),
    "programs32": ("The C kernels as gcc and clang compile them for 32-bit code, with SSE2, with "
                   "AVX2 and with x87 arithmetic.", program32_cases),
}
