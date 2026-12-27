#!/usr/bin/env python3
"""Compiled programs beyond programs.py: the kernels of programs/compiled/ and the random programs
of compiled_random.py, built by gcc, clang and rustc with many options (compiled_builds.py) for
64-bit, x32 and 32-bit code. The categories hold a selection chosen for what it executes
(selection.txt); the rest is for hunting.

    python3 hack/hwcorpus/compiled.py agree --programs 100    # do all builds give one result?
    python3 hack/hwcorpus/compiled.py select --programs 1500  # choose again: selection.txt
    python3 hack/hwcorpus/compiled.py hunt --seed 1 --programs 40 --batches 10 --test BINARY
    python3 hack/hwcorpus/gen.py compiled64 compiled32        # record the selection

`hunt` records fresh programs, compares the builds with each other and replays them on the
emulator (hunt.rs); `--kernels` takes fresh inputs of the kernels instead of random programs.
"""

import argparse
import array
import bisect
import collections
import functools
import glob
import hashlib
import heapq
import os
import re
import struct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from hwcorpus import (BUILD, CODE_BASE, DF, GPR_INDEX, HERE, MODE_COMPAT32, MODE_USER64, OVERRIDE_MODE,
                      SAME_CODE, SCRATCH, Case, Rng, assemble, corpus_bytes, run_on_host, stop_of)
from categories_misc import C1, FSW_IGNORE_SHIFT
from compiled_builds import BUILDS_32, BUILDS_64, EXTRAS, FEATURE_MACROS
import compiled_random
import coverage
from opcode_space import FILL, INVALID_OPCODE, Disassembler, probe

DIRECTORY = os.path.join(HERE, "programs", "compiled")
SELECTION = os.path.join(DIRECTORY, "selection.txt")
SCRATCH_BYTES = 0x100000
OUTPUT = SCRATCH + 0x20000
# DF, and C1 of the x87 status word: the manuals say fcomi and its relatives clear it, and the hosts
# leave it as it was.
FLAGS_MASK = DF | C1 << FSW_IGNORE_SHIFT
JOBS = int(os.environ.get("HWCORPUS_JOBS", "2"))

COMMON = ["-fno-stack-protector", "-nostdlib", "-fno-asynchronous-unwind-tables", "-w",
          "-ffunction-sections", "-fdata-sections", "-Wa,--noexecstack"]
# Later options win, so a build can turn these on.
DEFAULTS = ["-fno-pic", "-fno-pie", "-fcf-protection=none", "-ffp-contract=off"]
# Options that change floating-point results by design.
INEXACT = re.compile(r"-ffast-math|-ffp-contract=fast|-mfpmath=(387|both)|-mlong-double")
FLOAT_KERNEL = re.compile(r"k_(elementary|linear|signal|simulation|specials|rounding|conversions|decimal|colors|"
                          r"bits_of_floats|float_calls|extended|half|mandelbrot|loops_f|mixed_loops|vector_floats|"
                          r"matrix_blocks|fused|avx512|avx2|sse2|sse4|random_f)")
# Not a function of the case, or an approximation, which another processor answers differently.
FORBIDDEN = re.compile(r"v?rcp|v?rsqrt|fsin|fcos|fptan|fpatan|fyl2x|f2xm1|rdtsc|rdrand|rdseed|cpuid|xgetbv|rdpid|"
                       r"syscall|sysenter|int\b|ldtilecfg|vexp2")

# libcore refers to the unwinder's routine, which nothing here calls.
LINKER_SCRIPT = f"""
PROVIDE(rust_eh_personality = 0);
SECTIONS {{
  . = {CODE_BASE:#x};
  .image : {{
    KEEP(*(.text.entry)) *(.text .text.* .ltext .ltext.* .gnu.linkonce.t.*) *(.rodata .rodata.* .lrodata .lrodata.*)
    . = ALIGN(16);
    *(.got .got.* .data .data.* .ldata .ldata.*) *(.bss .bss.* .lbss .lbss.*) *(COMMON)
    BYTE(0)
  }}
  /DISCARD/ : {{ *(.comment) *(.note*) *(.eh_frame*) *(.gcc_except_table*) *(.debug*) *(.llvm*) }}
}}
"""


class Build:
    def __init__(self, compiler, options):
        self.compiler, self.options = compiler, options
        words = options.split()
        self.bits = 32 if "-m32" in words else 64
        self.abi = "x32" if "-mx32" in words else str(self.bits)

    @functools.cached_property
    def exact(self):
        """Whether floating point is done in the precision of its type: the x87 keeps more."""
        return not INEXACT.search(self.options) and "#define __SSE2_MATH__ " in macros(self)

    def __str__(self):
        return f"{self.compiler} {self.options}"


def host_features():
    """The macros of FEATURE_MACROS whose instruction this host executes."""
    cases = [Case(macro, asm, 1) for macro, asm in FEATURE_MACROS.items()]
    assemble(cases)
    results = probe([case.code + FILL for case in cases], MODE_USER64)
    return {case.name for case, (stop, vector, _rip) in zip(cases, results) if stop == 0 or vector != INVALID_OPCODE}


def run(command):
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"{' '.join(command)}\n{done.stderr[:3000]}")
    return done.stdout


def macros(build):
    """What the compiler predefines for a build; for rustc, what gcc does for the same processor."""
    options = build.options.split()
    if build.compiler == "rustc":
        cpu = re.search(r"target-cpu=(\S+)", build.options)
        options = [f"-march={cpu[1]}"] if cpu else []
    return run(["gcc" if build.compiler == "rustc" else build.compiler, *options, "-dM", "-E", "-x", "c", "/dev/null"])


def runnable(build, have):
    text = macros(build)
    return all(macro in have for macro in FEATURE_MACROS if f"#define {macro} " in text)


def rust_core():
    libraries = os.path.join(run(["rustc", "--print", "sysroot"]).strip(), "lib/rustlib/x86_64-unknown-linux-gnu/lib")
    return glob.glob(os.path.join(libraries, "libcore-*.rlib"))


def compile_object(build, source, output, support):
    options = build.options.split()
    if build.compiler == "rustc":
        run(["rustc", "--edition", "2024", "--crate-type", "lib", "--emit", "obj", "-Cpanic=abort",
             "-Crelocation-model=static", "-Ccodegen-units=1", *options, source, "-o", output])
        return
    extra = []
    if support:
        extra = ["-ffreestanding", "-fno-builtin"]
        if build.compiler == "gcc":
            extra.append("-fno-tree-loop-distribute-patterns")
        # its shifts and sums may wrap, and the checks would call the functions themselves
        options = [option for option in options if not re.search(r"trapv|sanitize", option)]
    run([build.compiler, *COMMON, *DEFAULTS, *extra, *options, "-I", DIRECTORY, "-c", source, "-o", output])


def objects(build, sources):
    """The objects of `sources` and of the support functions, cached by contents and options."""
    cache = os.path.join(BUILD, "compiled")
    os.makedirs(cache, exist_ok=True)
    runtime = os.path.join(DIRECTORY, "runtime.c")
    made = []
    for source in [*sources, runtime]:
        own = Build("gcc", "-O2") if source == runtime and build.compiler == "rustc" else build
        key = hashlib.sha256(repr((str(own), COMMON, DEFAULTS)).encode())
        for path in (source, os.path.join(DIRECTORY, "compiled.h")):
            with open(path, "rb") as f:
                key.update(f.read())
        path = os.path.join(cache, key.hexdigest()[:24] + ".o")
        if not os.path.exists(path):
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                partial = os.path.join(temporary, "object.o")
                try:
                    compile_object(own, source, partial, source == runtime)
                except SystemExit as error:
                    # gcc has bugs in 128-bit library calls with -mabi=ms
                    if "internal compiler error" not in str(error):
                        raise
                    print(f"compiler bug: {own}: {os.path.basename(source)}", flush=True)
                    continue
                os.replace(partial, path)
        made.append(path)
    return made


def defined(paths):
    """The kernels in the objects: what a build lacks the instructions for is not compiled."""
    return sorted(set(re.findall(r" T (k_\w+)$", run(["nm", *paths]), re.M)))


ENTRY_64 = "call {name}\nhlt\n"
# in, n, out and arg from the registers the 64-bit code has them in, onto an aligned stack; ebx has
# the high half of arg.
ENTRY_32 = "subl $12, %esp\npushl %ebx\npushl %ecx\npushl %edx\npushl %esi\npushl %edi\ncall {name}\nhlt\n"
LINK = {"64": ("--64", "elf_x86_64"), "x32": ("--x32", "elf32_x86_64"), "32": ("--32", "elf_i386")}


def link(build, paths, names, functions=None):
    """The flat image with an entry for each kernel, and the entries' offsets. `functions` gets the
    image's [(offset, size)]."""
    assembler, emulation = LINK[build.abi]
    with tempfile.TemporaryDirectory() as temporary:
        stubs, script, elf, image = (os.path.join(temporary, name)
                                     for name in ("entry.s", "link.ld", "image.elf", "image.bin"))
        body = ENTRY_32 if build.bits == 32 else ENTRY_64
        with open(stubs, "w") as f:
            f.write('.section .text.entry,"ax",@progbits\n')
            for name in names:
                f.write(f".globl entry_{name}\n.type entry_{name}, @function\nentry_{name}:\n{body.format(name=name)}"
                        f".size entry_{name}, . - entry_{name}\n")
        with open(script, "w") as f:
            f.write(LINKER_SCRIPT)
        run(["as", assembler, stubs, "-o", stubs + ".o"])
        libraries = rust_core() if build.compiler == "rustc" else []
        run(["ld", "-m", emulation, "-static", "-nostdlib", "-z", "noexecstack", "--gc-sections", "--no-relax",
             "--no-warn-rwx-segments", "-e", f"entry_{names[0]}", "-T", script, "-o", elf, stubs + ".o",
             *paths, *libraries])
        run(["objcopy", "-O", "binary", "-j", ".image", elf, image])
        with open(image, "rb") as f:
            blob = f.read()
        entries = {match[2][len("entry_"):]: int(match[1], 16) - CODE_BASE
                   for match in re.finditer(r"^(\w+) \w (entry_\w+)$", run(["nm", elf]), re.M)}
        if functions is not None:
            # by symbol type: nm calls the constants code too, being in the same section
            functions[blob] = sorted(
                (int(match[1], 16) - CODE_BASE, int(match[2], 0))
                for match in re.finditer(r": (\w+) +(\w+) FUNC ", run(["readelf", "-sW", elf])))
    return blob, entries


def kernel_sources(build):
    if build.compiler == "rustc":
        return [os.path.join(DIRECTORY, "kernels.rs")]
    left_out = ["runtime.c"]
    if "NO_FLOAT" in build.options:
        left_out += ["floating.c", "vectors.c", "isa.c"]
    return [path for path in sorted(glob.glob(os.path.join(DIRECTORY, "*.c")))
            if os.path.basename(path) not in left_out]


def random_source(seed):
    """The file of one random program, whose kernel is k_random_i<seed> or k_random_f<seed>."""
    directory = os.path.join(BUILD, "compiled", "random")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{seed}.c")
    # In one step: another build may be reading it.
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as f:
        f.write(compiled_random.program(seed))
    os.replace(f.name, path)
    return path


SIZES = [300, 64, 24, 9, 100, 33, 5, 1, 0]


def kernel_input(rng, large):
    """(n, arg, seed) of a run; most take one of the larger sizes, which reach more."""
    return SIZES[rng.below(5) if large else rng.below(len(SIZES))], rng.next(), rng.next()


def make_case(build, name, entry, run_input):
    n, arg, seed = run_input
    over = {GPR_INDEX["rdi"]: SCRATCH, GPR_INDEX["rsi"]: n, GPR_INDEX["rdx"]: OUTPUT, GPR_INDEX["rcx"]: arg,
            OVERRIDE_MODE: MODE_USER64}
    if build.bits == 32:
        over[GPR_INDEX["rcx"]] = arg & 0xFFFFFFFF
        over[GPR_INDEX["rbx"]] = arg >> 32
        over[OVERRIDE_MODE] = MODE_COMPAT32
    case = Case(name[2:], f"{name}(in, {n}, out, {arg:#x}): {build}", seed, over, FLAGS_MASK, blob=0, entry=entry)
    case.build, case.kernel, case.input = build, name, run_input
    return case


# A compiler's fault, or what the option is for: (part of the options, kernel).
EXPECTED_DISAGREEMENTS = [
    ("-fsanitize-trap", "k_aes_soft"),  # clang 18's SLP vectorizer with the null and alignment checks
    ("-mspeculative-load-hardening", "k_coroutine"),  # keeps its mask in rsp, which the kernel switches
]


def result_of(case):
    """What a build may not change: how the case ended, the value returned and what is in `out`."""
    expected = case.expected
    at = 1 + 1 + 4 + 8  # stop, vector, error code, rip
    (changed,) = struct.unpack_from("<H", expected, at)
    at += 2
    values = {}
    for register in range(16):
        if changed >> register & 1:
            (values[register],) = struct.unpack_from("<Q", expected, at)
            at += 8
    # Registers that kept their value are not in the record. rax and rdx start from the seed and
    # from an override; a kernel that returned just that is told from the others all the same.
    value = values.get(GPR_INDEX["rax"], "unchanged")
    if case.build.bits == 32 and value != "unchanged":
        value = value & 0xFFFFFFFF | (values.get(GPR_INDEX["rdx"], OUTPUT) & 0xFFFFFFFF) << 32
    at += 8 + 4  # RFLAGS, MXCSR
    at += 1 + (85 if expected[at] else 0)  # x87
    (vectors,) = struct.unpack_from("<I", expected, at)
    at += 4 + 64 * vectors.bit_count()
    at += 1 + 8 * expected[at].bit_count()  # opmasks
    at += 1  # count of regions
    assert struct.unpack_from("<QI", expected, at) == (SCRATCH, SCRATCH_BYTES)
    return expected[0], expected[1], value, expected[at + 12:at + 20].hex()


def disagreements(cases):
    """Prints and counts the runs of one kernel on one input whose builds left different results."""
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for case in cases:
        if any(option in case.build.options and case.kernel == kernel for option, kernel in EXPECTED_DISAGREEMENTS):
            continue
        if case.build.exact or not FLOAT_KERNEL.match(case.kernel):
            groups[case.kernel, case.input][result_of(case)].append(case)
    count = 0
    for (kernel, run_input), results in groups.items():
        if len(results) < 2:
            continue
        count += 1
        print(f"DISAGREE {kernel} {run_input}")
        for result, group in sorted(results.items(), key=lambda item: -len(item[1])):
            print(f"  {result}: {len(group)} builds, {'; '.join(str(case.build) for case in group[:3])}")
    return count


def estimates_in(blob, bits):
    """The approximations -ffast-math put in an image."""
    with tempfile.NamedTemporaryFile(suffix=".bin") as f:
        f.write(blob)
        f.flush()
        text = run(["objdump", "-D", "-b", "binary", "-m", "i386" if bits == 32 else "i386:x86-64",
                    "--no-show-raw-insn", f.name])
    return sorted(set(re.findall(r"\tv?(rcp\w+|rsqrt\w+)", text)))


def trace(cases, blobs, blocks):
    """Yields (stop, the blocks executed) of each on the host (compiled_trace.c). `blocks` has the
    offsets of each image's."""
    binary = os.path.join(BUILD, "compiled_trace")
    sources = [os.path.join(HERE, name) for name in ("compiled_trace.c", "enter.S", "runner.c")]
    if not os.path.exists(binary) or any(os.path.getmtime(s) > os.path.getmtime(binary) for s in sources):
        run(["gcc", "-O2", "-mfsgsbase", "-fno-stack-protector", "-fPIE", "-pie", "-mavx512f", "-w",
             "-o", binary, *sources[:2]])

    def part(some):
        jobs = bytearray()
        before = None
        for case in some:
            if case.blob == before:
                jobs += struct.pack("<I", SAME_CODE)
            else:
                jobs += struct.pack("<I", len(blobs[case.blob])) + blobs[case.blob]
                offsets = blocks[case.blob]
                jobs += struct.pack(f"<I{len(offsets)}I", len(offsets), *offsets)
            before = case.blob
            jobs += struct.pack("<IQB", case.entry, case.seed, len(case.overrides))
            for register, value in sorted(case.overrides.items()):
                jobs += struct.pack("<BQ", register, value)
        done = subprocess.run([binary], input=bytes(jobs), capture_output=True)
        if done.returncode:
            raise SystemExit(f"compiled_trace: {done.returncode} {done.stderr.decode()}")
        return done.stdout

    size = 400
    with ThreadPoolExecutor(JOBS) as pool:
        for output in pool.map(part, [cases[at:at + size] for at in range(0, len(cases), size)]):
            at = 0
            while at < len(output):
                stop, _vector, count = struct.unpack_from("<BBI", output, at)
                at += 6
                yield stop, struct.unpack_from(f"<{count}I", output, at)
                at += 4 * count


# What a new feature of each kind is worth when choosing.
WEIGHTS = {"form": 40, "address": 4, "operand": 1, "pair": 1, "kernel": 20, "build": 40}


class Image:
    """The blocks of an image and what is in each: the form of each instruction as coverage.py has
    them, how it addresses memory, and each pair of instructions that run one after the other."""

    def __init__(self, blob, functions, mode, number):
        self.compat = mode == MODE_COMPAT32
        self.mode, self.number = mode, number
        self.disassemble = Disassembler(mode)
        # offset: (instruction, size, branch target or None, whether the next is reached)
        self.code = {}
        starts = set()
        for start, size in functions:
            starts.add(start)
            at = start
            while at < start + size:
                window = blob[at:min(at + coverage.MAX_INSN_BYTES, start + size)]
                length = coverage.length_of(window, self.compat, self.disassemble)
                if not length:
                    break
                target, goes_on = coverage.branch_target(window, length, self.compat)
                self.code[at] = window[:length], length, target and at + target, goes_on
                if target is not None:
                    starts.add(at + target)
                at += length
                if target is not None or not goes_on:
                    starts.add(at)
        self.starts_set = starts & self.code.keys()
        self.starts = sorted(self.starts_set)
        self.known = {}

    def instruction(self, at):
        """(form, the shape of its address or None, mnemonic)."""
        window = self.code[at][0]
        prefixes = coverage.prefix_bytes(window, self.compat)
        # LLVM names some prefixes as instructions of their own
        text = next((text for text, length in map(self.disassemble, (window[at:] for at in range(prefixes + 1)))
                     if length > 0 and text.split()[0] not in ("lock", "rep", "repne", "data16")), "?")
        memory = re.search(r"\[([^\]]*)\]", text)
        shape = None
        if memory:
            registers = re.findall(r"[a-z][a-z0-9]+", memory[1])
            scale = re.search(r"(\d)\*", memory[1])
            number = re.search(r"([+-]) (\d+)$", memory[1])
            far = bool(number) and not -128 <= int(number[1] + number[2]) < 128
            shape = (len(registers), scale and scale[1], bool(number), far, "rip" in registers,
                     registers[0] if registers and registers[0][1:] in ("sp", "bp", "12", "13") else "",
                     0x67 in window[:prefixes])
        return coverage.form_of(window, self.mode), shape, text.split()[0]

    def block(self, start):
        """(the numbers of the block's features, whether it has a forbidden instruction, where it
        goes next)."""
        if start in self.known:
            return self.known[start]
        found, forbidden, before, at = set(), False, None, start
        following = []
        while at in self.code and (at == start or at not in self.starts_set):
            _code, length, target, goes_on = self.code[at]
            form, shape, mnemonic = self.instruction(at)
            forbidden |= bool(FORBIDDEN.match(mnemonic))
            found.add(("form", self.mode, form))
            if shape:
                found.add(("address", self.mode, form[0], shape))
                found.add(("operand", self.mode, form[:3], shape[:4]))
            if before:
                found.add(self.pair(before, form))
            before = form
            following = ([] if target is None else [target]) + ([at + length] if goes_on else [])
            at += length
        self.known[start] = {self.number(feature) for feature in found}, forbidden, before, following
        return self.known[start]

    def pair(self, before, after):
        return "pair", self.mode, before[:3], before[-1], after[:3], after[-1]

    def features(self, hits):
        """(the numbers of the features of the blocks, whether one has a forbidden instruction)."""
        found, forbidden = set(), False
        for start in hits:
            numbers, bad, last, following = self.block(start)
            found |= numbers
            forbidden |= bad
            for after in following:
                if after in hits and last:
                    found.add(self.number(self.pair(last, self.first(after))))
        return found, forbidden

    def first(self, start):
        return coverage.form_of(self.code[start][0], self.mode)


def builds(bits):
    chosen = [Build(*entry) for entry in (BUILDS_64 if bits == 64 else BUILDS_32)]
    have = host_features()
    with ThreadPoolExecutor(JOBS) as pool:
        fits = list(pool.map(lambda build: runnable(build, have), chosen))
    return [build for build, fit in zip(chosen, fits) if fit]


def candidates(bits, inputs, seeds, builds_of_random, functions=None):
    """(cases, images): every kernel in every build, and each random program in a few. An image
    has all the kernels of one build."""
    rng = Rng(bits)
    work = [(build, None) for build in builds(bits)]
    compilers = [build for build, _seeds in work if build.compiler != "rustc"]
    batches = [seeds[at:at + 40] for at in range(0, len(seeds), 40)]
    for batch in batches:
        for seed in batch:
            random_source(seed)
        work += [(rng.choice(compilers), batch) for _ in range(builds_of_random)]

    def make(item):
        build, batch = item
        sources = kernel_sources(build)
        if batch is not None:
            sources = [random_source(seed) for seed in batch
                       if not ("NO_FLOAT" in build.options and compiled_random.floating(seed))]
        paths = objects(build, sources)
        return build, *link(build, paths, defined(paths), functions)

    chosen_inputs = {}
    result = []
    with ThreadPoolExecutor(JOBS) as pool:
        for build, blob, entries in pool.map(make, work):
            for name in sorted(entries):
                if name not in chosen_inputs:
                    own = Rng(int.from_bytes(hashlib.sha256(f"{bits} {name}".encode()).digest()[:8], "little"))
                    chosen_inputs[name] = [kernel_input(own, i < 2) for i in range(inputs)]
                result += [(make_case(build, name, entries[name], one), blob) for one in chosen_inputs[name]]
    return number_blobs(result)


def number_blobs(pairs):
    """Gives each distinct image one index; returns (cases, blobs)."""
    index, blobs = {}, []
    for case, blob in pairs:
        if blob not in index:
            index[blob] = len(blobs)
            blobs.append(blob)
        case.blob = index[blob]
    return [case for case, _blob in pairs], blobs


# Besides the code: changed registers and stack, the source line and the header, on average; and an
# image's constants and padding.
RECORD_BYTES = 1600
IMAGE_BYTES = 200
# Not worth a case.
LEAST_GAIN = 6


def choose(bits, budget, seeds):
    """Greedy: each time the case with the most new features per byte."""
    functions = {}
    cases, blobs = candidates(bits, 2, seeds, 4, functions)
    print(f"{bits}-bit: {len(cases)} candidates in {len(blobs)} images", flush=True)
    mode = MODE_COMPAT32 if bits == 32 else MODE_USER64
    numbers, weights = {}, []

    def number(feature):
        """Features by number: as sets of tuples they do not fit in memory."""
        if feature not in numbers:
            numbers[feature] = len(numbers)
            weights.append(WEIGHTS[feature[0]])
        return numbers[feature]

    images = [Image(blob, functions[blob], mode, number) for blob in blobs]
    print("  disassembled", flush=True)
    kept, features, sizes = [], [], []
    for case, (stop, hits) in zip(cases, trace(cases, blobs, [image.starts for image in images])):
        if stop == 1:
            print(f"  faults: {case.asm}")
        if stop:
            continue
        hits = set(hits)
        found, forbidden = images[case.blob].features(hits)
        if forbidden:
            continue
        found.add(number(("build", str(case.build))))
        if "random" not in case.kernel:
            found.add(number(("kernel", case.kernel, case.build.compiler)))
        kept.append(case)
        features.append(array.array("I", sorted(found)))
        ran = functions[blobs[case.blob]]
        starts = [start for start, _size in ran]
        sizes.append(IMAGE_BYTES + sum(ran[at][1] for at in {bisect.bisect_right(starts, hit) - 1 for hit in hits}))
    print(f"  {len(kept)} usable", flush=True)
    covered, chosen, used, size = bytearray(len(numbers)), [], set(), 0

    def cost(index):
        return RECORD_BYTES + (0 if (kept[index].blob, kept[index].kernel) in used else sizes[index])

    def gain(index):
        return sum(weights[feature] for feature in features[index] if not covered[feature])

    queue = [(-gain(index) / cost(index), index) for index in range(len(kept))]
    heapq.heapify(queue)
    while queue:
        _worth, index = heapq.heappop(queue)
        new = gain(index)
        if new < LEAST_GAIN or size + cost(index) > budget:
            continue
        now = -new / cost(index)
        if queue and now > queue[0][0]:
            heapq.heappush(queue, (now, index))
            continue
        size += cost(index)
        used.add((kept[index].blob, kept[index].kernel))
        for feature in features[index]:
            covered[feature] = 1
        chosen.append(kept[index])
    have = collections.Counter(feature[0] for feature, number in numbers.items() if covered[number])
    exist = collections.Counter(feature[0] for feature in numbers)
    print(f"  chose {len(chosen)}, about {size} bytes: "
          + ", ".join(f"{have[kind]} of {exist[kind]} {kind}s" for kind in WEIGHTS), flush=True)
    return chosen


def selected_cases(bits):
    chosen = []
    with open(SELECTION) as f:
        for line in f:
            if line.startswith(f"{bits} "):
                _bits, kernel, n, arg, seed, compiler, options = line.rstrip("\n").split(" ", 6)
                chosen.append((Build(compiler, options), kernel, (int(n), int(arg, 16), int(seed, 16))))
    groups = {(str(build), kernel): build for build, kernel, _input in chosen}
    numbers = {kernel: int(re.search(r"\d+$", kernel)[0]) for _build, kernel in groups if "random" in kernel}
    for number in numbers.values():
        random_source(number)

    def make(key):
        build, kernel = groups[key], key[1]
        sources = [random_source(numbers[kernel])] if kernel in numbers else kernel_sources(build)
        return key, link(build, objects(build, sources), [kernel])

    with ThreadPoolExecutor(JOBS) as pool:
        images = dict(pool.map(make, groups))
    pairs = []
    for build, kernel, run_input in chosen:
        blob, entries = images[str(build), kernel]
        case = make_case(build, kernel, entries[kernel], run_input)
        if kernel in numbers:
            kind = "floats" if compiled_random.floating(numbers[kernel]) else "integers"
            case.name = f"random_{kind}_{'abcdefghijklmnop'[numbers[kernel] % 16]}"
        pairs.append((case, blob))
    # by name, for the tests to have all of one kernel's cases
    return number_blobs(sorted(pairs, key=lambda pair: pair[0].name))


CATEGORIES = {
    "compiled64": ("Compiled programs in 64-bit code: C and Rust kernels and random C programs, built by gcc, "
                   "clang and rustc with many options, chosen by `compiled.py select` for what they execute.",
                   lambda: selected_cases(64)),
    "compiled32": ("Compiled programs in 32-bit code: C kernels and random C programs, built by gcc and clang for "
                   "processors from the i386 to AVX-512, chosen by `compiled.py select` for what they execute.",
                   lambda: selected_cases(32)),
}


def seeds_of(options):
    return range(options.seed * 1000000, options.seed * 1000000 + options.programs)


def agree(options):
    for bits in options.bits:
        cases, blobs = candidates(bits, options.inputs, seeds_of(options), options.builds)
        run_on_host(cases, blobs)
        print(f"{bits}-bit: {len(cases)} cases, {len(blobs)} images")
        for case in cases:
            if stop_of(case)[0]:
                print(f"  stop {stop_of(case)}: {case.asm}")
        print(f"  {disagreements(cases)} disagreements", flush=True)


def select(options):
    lines = ["# What compiled.py select chose: word size, kernel, n, arg, seed, compiler and options.\n"]
    for bits, budget in ((64, options.budget_64), (32, options.budget_32)):
        for case in choose(bits, budget, seeds_of(options)):
            n, arg, seed = case.input
            lines.append(f"{bits} {case.kernel} {n} {arg:#x} {seed:#x} {case.build}\n")
    with open(SELECTION, "w") as f:
        f.writelines(lines)


def replay(path, options):
    """Failed cases of a file on the emulator."""
    done = subprocess.run([options.test, "--ignored", "--nocapture", "--exact", "cpu::hwcorpus::hunt::replay_file"],
                          capture_output=True, text=True,
                          env={**os.environ, "UEMULATOR_HWCORPUS_HUNT": path, "UEMULATOR_HWCORPUS_SHOWN": str(options.shown)})
    summary = re.search(r"^(\d+) cases, (\d+) failed", done.stdout, re.M)
    if not summary:
        raise SystemExit(done.stdout[-3000:] + done.stderr[-3000:])
    if int(summary[2]):
        print(done.stdout[:options.show_bytes], flush=True)
    return int(summary[2])


def hunt(options):
    """Batches of fresh random programs, or of fresh inputs of the kernels, one image a build."""
    everything = [build for bits in options.bits for build in builds(bits)]
    os.makedirs(os.path.join(BUILD, "hunt"), exist_ok=True)
    total = collections.Counter()
    for batch in range(options.first_batch, options.first_batch + options.batches):
        rng = Rng(options.seed * 1000003 + batch)
        first = options.seed * 1000000 + batch * options.programs
        numbers = [] if options.kernels else range(first, first + options.programs)
        sources = {number: random_source(number) for number in numbers}
        chosen = []
        while len(chosen) < options.builds:
            build = rng.choice(everything)
            if not options.kernels:
                if build.compiler == "rustc":
                    continue
                extra = [rng.choice(EXTRAS[build.compiler]) for _ in range(rng.below(3))]
                build = Build(build.compiler, " ".join([build.options, *extra]))
            chosen.append(build)

        def make(build):
            own = [path for number, path in sources.items()
                   if not ("NO_FLOAT" in build.options and compiled_random.floating(number))]
            try:
                paths = objects(build, own or kernel_sources(build))
                return build, *link(build, paths, defined(paths))
            except SystemExit as error:
                print(f"not built: {str(error)[-900:]}", flush=True)
                return build, None, {}

        pairs, inputs = [], {}
        with ThreadPoolExecutor(JOBS) as pool:
            for build, blob, entries in pool.map(make, chosen):
                if blob is None:
                    total["not built"] += 1
                    continue
                if "fast-math" in build.options and (unwanted := estimates_in(blob, build.bits)):
                    total["left out"] += 1
                    print(f"left out for {' '.join(unwanted)}: {build}")
                    continue
                for name in sorted(entries):
                    if name not in inputs:
                        inputs[name] = [kernel_input(rng, rng.chance(2, 3)) for _ in range(options.inputs)]
                    pairs += [(make_case(build, name, entries[name], one), blob) for one in inputs[name]]
        cases, blobs = number_blobs(pairs)
        run_on_host(cases, blobs)
        for case in cases:
            if stop_of(case)[0] == 2:
                print(f"too long: {case.asm}")
        cases = [case for case in cases if stop_of(case)[0] != 2]
        total["cases"] += len(cases)
        total["faults"] += sum(stop_of(case)[0] == 1 for case in cases)
        total["disagreements"] += disagreements(cases)
        path = os.path.join(BUILD, "hunt", f"compiled-{options.seed}-{batch}.bin")
        with open(path, "wb") as f:
            f.write(corpus_bytes(cases, blobs))
        if options.test:
            failed = replay(path, options)
            total["failed"] += failed
            if not failed:
                os.remove(path)
        for source in sources.values():
            os.remove(source)
        print(f"batch {batch}: {dict(total)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("agree", "select", "hunt"))
    parser.add_argument("--seed", type=int, default=0, help="which random programs")
    parser.add_argument("--programs", type=int, default=0, help="how many (for hunt, in a batch)")
    parser.add_argument("--inputs", type=int, default=2, help="inputs of each program")
    parser.add_argument("--builds", type=int, default=12, help="builds of each random program")
    parser.add_argument("--bits", type=int, nargs="+", default=[64, 32])
    parser.add_argument("--budget-64", type=int, default=2_250_000, help="bytes to choose")
    parser.add_argument("--budget-32", type=int, default=1_500_000)
    parser.add_argument("--kernels", action="store_true", help="hunt with the kernels")
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--first-batch", type=int, default=0)
    parser.add_argument("--test", help="the test binary to replay with")
    parser.add_argument("--shown", type=int, default=1)
    parser.add_argument("--show-bytes", type=int, default=6000)
    options = parser.parse_args()
    {"agree": agree, "select": select, "hunt": hunt}[options.command](options)


if __name__ == "__main__":
    main()
