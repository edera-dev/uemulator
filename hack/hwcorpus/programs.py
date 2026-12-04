"""Compiled C programs: programs/kernels.c built by gcc and clang at several optimization and
ISA levels, each kernel run on a few inputs."""

import os
import re
import subprocess
import tempfile

from hwcorpus import Case, Rng, BUILD, CODE_BASE, DF, GPR_INDEX, HERE, SCRATCH

SOURCE = os.path.join(HERE, "programs", "kernels.c")
OUTPUT = SCRATCH + 0x20000

COMMON = ["-ffreestanding", "-fno-stack-protector", "-fno-pic", "-fno-pie", "-nostdlib",
          "-fcf-protection=none", "-fno-asynchronous-unwind-tables", "-mno-red-zone"]
# (compiler, flags): the generic baseline, each optimization level, and the ISA levels a
# distribution or a -march=native build would use. znver4 is the closest -march to the
# emulated CPU that this host also runs.
CONFIGS = [
    ("gcc", ["-O0"]), ("gcc", ["-O1"]), ("gcc", ["-O2"]), ("gcc", ["-O3"]), ("gcc", ["-Os"]),
    ("gcc", ["-O3", "-march=x86-64-v2"]), ("gcc", ["-O3", "-march=x86-64-v3"]),
    ("gcc", ["-O3", "-march=x86-64-v4"]), ("gcc", ["-O3", "-march=znver4"]),
    ("clang", ["-O0"]), ("clang", ["-O2"]), ("clang", ["-O3", "-march=x86-64-v3"]),
    ("clang", ["-O3", "-march=x86-64-v4"]), ("clang", ["-O3", "-march=znver4"]),
    ("clang", ["-Os", "-march=x86-64-v2"]),
]
LINKER_SCRIPT = f"""
SECTIONS {{
  . = {CODE_BASE:#x};
  .image : {{
    *(.text.entry) *(.text .text.*) *(.rodata .rodata.*)
    . = ALIGN(4096);
    *(.data .data.*) *(.bss .bss.*) *(COMMON)
    BYTE(0)
  }}
  /DISCARD/ : {{ *(.comment) *(.note*) *(.eh_frame*) }}
}}
"""


def kernels():
    with open(SOURCE) as f:
        return re.findall(r"^KERNEL (k_\w+)\(", f.read(), re.M)


def build(compiler, flags, names):
    """The flat image and each kernel's entry offset: `call kernel; hlt` stubs first."""
    os.makedirs(BUILD, exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        stubs = os.path.join(temporary, "entry.s")
        with open(stubs, "w") as f:
            f.write('.section .text.entry,"ax",@progbits\n')
            for name in names:
                f.write(f".globl entry_{name}\nentry_{name}:\ncall {name}\nhlt\n")
        objects = []
        for source in (SOURCE, stubs):
            obj = os.path.join(temporary, os.path.basename(source) + ".o")
            if source == SOURCE:
                # gcc would otherwise turn copy loops back into calls to the memcpy below them
                extra = ["-fno-tree-loop-distribute-patterns"] if compiler == "gcc" else []
                command = [compiler, *COMMON, *extra, *flags, "-c", source, "-o", obj]
            else:
                command = [compiler, "-c", source, "-o", obj]
            subprocess.run(command, check=True)
            objects.append(obj)
        script = os.path.join(temporary, "link.ld")
        with open(script, "w") as f:
            f.write(LINKER_SCRIPT)
        elf = os.path.join(temporary, "image.elf")
        # libgcc for the helpers the compilers call (__popcountdi2 without POPCNT, ...)
        libgcc = subprocess.run(["gcc", "-print-libgcc-file-name"], capture_output=True,
                                text=True, check=True).stdout.strip()
        # One flat writable and executable image is the point, so its warnings are noise.
        subprocess.run(["ld", "-static", "-nostdlib", "-z", "noexecstack",
                        "--no-warn-rwx-segments", "-T", script, "-o", elf, *objects, libgcc],
                       check=True)
        image = os.path.join(temporary, "image.bin")
        subprocess.run(["objcopy", "-O", "binary", "-j", ".image", elf, image], check=True)
        with open(image, "rb") as f:
            blob = f.read()
        symbols = subprocess.run(["nm", elf], capture_output=True, text=True,
                                 check=True).stdout
        entries = {}
        for line in symbols.splitlines():
            address, _kind, name = line.split()
            if name.startswith("entry_"):
                entries[name[len("entry_"):]] = int(address, 16) - CODE_BASE
    return blob, entries


def program_cases():
    rng = Rng(61)
    names = kernels()
    cases, blobs = [], []
    for compiler, flags in CONFIGS:
        blob, entries = build(compiler, flags, names)
        config = f"{compiler} {' '.join(flags)}"
        tag = re.sub(r"[^a-z0-9]+", "_", f"{compiler}_{'_'.join(flags)}".lower())
        index = len(blobs)
        blobs.append(blob)
        for name in names:
            for _ in range(3):
                n = rng.choice([0, 1, 7, 64, 100, 1000, 4096, 10000, rng.below(5000)])
                arg = rng.next()
                over = {GPR_INDEX["rdi"]: SCRATCH, GPR_INDEX["rsi"]: n,
                        GPR_INDEX["rdx"]: OUTPUT, GPR_INDEX["rcx"]: arg}
                source = f"{name}(in, n={n}, out, arg={arg:#x}) built with {config}"
                cases.append(Case(f"{name[2:]}_{tag}", source, rng.next(), over, DF,
                                  blob=index, entry=entries[name]))
    return cases, blobs


CATEGORIES = {
    "programs": ("Real-world C kernels (sorting, hashing, SHA-256, base64, bignums, matrix "
                 "math, a bytecode VM, ...) as gcc and clang compile them at -O0 through "
                 "-O3 for x86-64-v1 through v4 and znver4.", program_cases),
}
