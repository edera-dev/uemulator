#!/usr/bin/env python3
"""Footprints: which bytes each instruction form with a memory operand reads and which it writes,
found by sliding the operand across a page boundary with one side absent or read-only, and at which
alignments it faults, with RFLAGS.AC clear and set. The forms are the surveyed opcode space
(opcode_space.py) plus what addresses memory implicitly.

    python3 hack/hwcorpus/footprint.py                 # record data/footprint.bin
    python3 hack/hwcorpus/footprint.py --only REGEX --print
    python3 hack/hwcorpus/footprint.py --table data/footprint.bin   # the extents, as a table
"""

import argparse
import os
import re

from hwcorpus import (Case, MODE_COMPAT32, MODE_USER64, OUT, OVERRIDE_MODE, OVERRIDE_RFLAGS,
                      assemble)
from footprint_host import (BOUNDARY, FILL_PATTERN, FILL_ZERO, IGNORE_ALL, IGNORE_CR2, IGNORE_STATE,
                            IGNORE_WRITTEN, NONE, NO_SLIDE, OTHER, OVERRIDE_K0, OVERRIDE_VECTOR,
                            READ, STACK, WRITE, Form, Sweep, check_host, record, read_file,
                            record_written, show, supported, write_file)
from opcode_space import (FILL, INVALID_OPCODE, MAP_0F38, MAP_1BYTE, MAP_BYTES,
                          VSIB_OPCODES, Disassembler, evex_prefix, evex_space, exists,
                          legacy_space, probe, survey, vex_prefix, vex_space)
from sweep import (NOT_ON_AMD, NOT_REPRODUCIBLE, half_precision, legacy_modrm, name_of,
                   vendor_specific)

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = range(8)
R15 = 15
ALIGNMENT_CHECK = 1 << 18
PF_VECTOR, GP_VECTOR, AC_VECTOR = 14, 13, 17
PF_WRITE = 2
ONES = 2**64 - 1

# The state every form starts from, on top of the one runner.c derives from footprint.c's seed.
# Small values: a divide of 1 by anything but 0 does not fault, and a bit offset or a repeat
# count stays near.
BASE_STATE = {RAX: 1, RCX: 1, RDX: 0, RBX: OTHER + 0x100, RSP: STACK, RBP: OTHER + 0x900,
              RSI: OTHER + 0x200, RDI: OTHER + 0x300, R15: OTHER, OVERRIDE_MODE: MODE_USER64}

ALL_WRITABLE = [WRITE] * 8


def layout(below, above):
    """Two pages on either side of the boundary; the page OTHER is always writable."""
    return [below, below, above, above, WRITE, READ, NONE, WRITE]


SIDES = [layout(WRITE, NONE), layout(NONE, WRITE), layout(WRITE, READ), layout(READ, WRITE)]
ABSENT = layout(NONE, NONE)

VECTOR_MASK_MOVES = {0x2C, 0x2D, 0x2E, 0x2F, 0x8C, 0x8E}  # VEX map 0f38; the mask is in vvvv
MASK_VECTOR = 5
INDEX_VECTOR = 4
GATHER_STRIDE = 8

# Instructions that refuse most of what random memory holds, or go where it says.
WANTS_ZEROS = re.compile(r"v?ldmxcsr|fx?rstor.*|fldenv|xrstor.*|(mov|pop)[wlq]?$|"
                         r"(l?jmp|l?call|l[a-z]s|lar|lsl|verr|verw|ret|retf|bound).*")


def is_segment_load(e):
    return e.map == MAP_1BYTE and e.op == 0x8E


def wanted(e):
    """Whether a surveyed encoding has a footprint to record that Zen 5 shares."""
    if not exists(e) or half_precision(e):
        return False
    name = name_of(e)
    if NOT_ON_AMD.fullmatch(name):
        return False
    if e.space == "legacy":
        if not legacy_modrm(e.map, e.op) or vendor_specific(e, name):
            return False
        # near branches with 66 are 16 bits wide on AMD in 64-bit code; the far ones differ in
        # REX.W (sweep.vendor_specific has the loads)
        if e.map == MAP_1BYTE and e.op == 0xFF and 2 <= e.reg <= 5 and (e.pp or e.w):
            return False
        # ss is not to be loaded with what memory holds
        if is_segment_load(e) and e.reg == 2:
            return False
    return e.memory and (name in ("lar", "lsl", "verr", "verw") or name not in NOT_REPRODUCIBLE)


def register_of(encodings, group):
    """The ModRM.reg to use: rcx or its vector counterpart, where the field is a register."""
    regs = {e.reg for e in encodings}
    return min(regs) if group or 1 not in regs else 1


def surveyed(space, mode, one_each=False):
    """[(Form, encoding, may be masked)] of a space, one per opcode, prefix, W, length and
    broadcast (and ModRM.reg where that is part of the opcode)."""
    groups = {}
    for e in survey(space, mode):
        if e.memory and wanted(e):
            groups.setdefault(e.key() + (name_of(e),), []).append(e)
    chosen = []
    for encodings in groups.values():
        reg = register_of(encodings, len({e.reg for e in encodings}) < 8)
        mine = [e for e in encodings if e.reg == reg]
        # vvvv where it means something is xmm5, and maskable forms come masked too
        vvvv = max(e.vvvv or 0 for e in mine)
        for mask in sorted({e.mask for e in mine}):
            match = [e for e in mine if e.mask == mask and not e.zero and (e.vvvv or 0) == vvvv]
            if match:
                chosen.append(match[0])
    if one_each:
        seen, few = {}, []
        for e in chosen:
            key = (e.map, e.op, e.pp, e.w, e.mask, name_of(e))
            if key not in seen:
                seen[key] = True
                few.append(e)
        chosen = few
    codes = [encode(e, mode) for e in chosen]
    disassemble = Disassembler(mode)
    forms = []
    for e, code, (stop, vector, rip) in zip(chosen, codes, probe([c + FILL for c in codes], mode)):
        if stop == 1 and vector == INVALID_OPCODE and rip == 0:
            continue
        text, size = disassemble(code + FILL)
        if text is None:
            if stop != 0:
                continue
            text, size = name_of(e), rip - 1
        overrides = {OVERRIDE_MODE: mode}
        if e.space != "legacy" and e.map == MAP_0F38 and e.op in VSIB_OPCODES:
            for lane in range(8):
                value = lane * GATHER_STRIDE if e.op & 1 else \
                    2 * lane * GATHER_STRIDE | (2 * lane + 1) * GATHER_STRIDE << 32
                overrides[OVERRIDE_VECTOR + 8 * INDEX_VECTOR + lane] = value
        if e.space == "vex" and e.map == MAP_0F38 and (e.op in VSIB_OPCODES or
                                                       e.op in VECTOR_MASK_MOVES):
            overrides.update(vector_mask(ONES))
        fill = FILL_ZERO if WANTS_ZEROS.fullmatch(name_of(e)) and (
            name_of(e) != "mov" or is_segment_load(e)) else FILL_PATTERN
        form = Form(name_of(e), text, (code + FILL)[:size], overrides, fill)
        form.encoding, form.slide = e, RDI if mode == MODE_COMPAT32 else R15
        forms.append(form)
    return forms


def vector_mask(value):
    return {OVERRIDE_VECTOR + 8 * MASK_VECTOR + lane: value for lane in range(8)}


def encode(e, mode):
    """The surveyed encoding with [r15] ([edi] in 32-bit code) for its operand, [r15 + xmm4] for a
    vector index."""
    extend = 0 if mode == MODE_COMPAT32 else 1
    vsib = e.space != "legacy" and e.map == MAP_0F38 and e.op in VSIB_OPCODES
    tail = bytes([(e.reg & 7) << 3 | 4, INDEX_VECTOR << 3 | 7]) if vsib else \
        bytes([(e.reg & 7) << 3 | 7])
    if e.space == "legacy":
        rex = 0x40 | e.w << 3 | extend
        return e.pp + (bytes([rex]) if extend else b"") + MAP_BYTES[e.map] + bytes([e.op]) + tail
    vvvv = e.vvvv or 0
    if e.space == "vex":
        return vex_prefix(0, 0, extend, e.map, e.w, vvvv, e.length, e.pp) + bytes([e.op]) + tail
    return evex_prefix(e.reg & 7, 0, extend, e.map, e.w, vvvv, e.length, e.pp, e.mask, 0,
                       e.broadcast) + bytes([e.op]) + tail


class Implicit:
    """Instructions whose operand has no ModRM byte, or needs a state of its own. {ax} and so on in
    `asm` are the 64-bit names, or the 32-bit ones in 32-bit code."""

    def __init__(self):
        self.forms, self.cases = [], []

    def add(self, name, asm, slide, overrides=None, fill=FILL_PATTERN,
            modes=(MODE_USER64, MODE_COMPAT32)):
        for mode in modes:
            text = asm
            for register in ("ax", "cx", "dx", "bx", "sp", "bp", "si", "di"):
                text = text.replace("{" + register + "}",
                                    ("e" if mode == MODE_COMPAT32 else "r") + register)
            code = ".code32\n" + text if mode == MODE_COMPAT32 else text
            source = text.replace("{L}", "").replace("\n", "; ")
            form = Form(name, source, b"", {**(overrides or {}), OVERRIDE_MODE: mode}, fill)
            form.slide, form.encoding = slide, None
            self.forms.append(form)
            self.cases.append(Case(name, code, 0))

    def assembled(self):
        assemble(self.cases)
        assert len(self.cases) == len(self.forms)
        for form, case in zip(self.forms, self.cases):
            form.code = case.code[:-1]
        return self.forms


DIRECTION = {OVERRIDE_RFLAGS: 0x400}
ONLY64, ONLY32 = (MODE_USER64,), (MODE_COMPAT32,)


def implicit_forms():
    f = Implicit()
    zeros = FILL_ZERO
    # The stack pointer slides.
    for mode, registers in ((ONLY64, ("rbx", "bx")), (ONLY32, ("ebx", "bx"))):
        for register in registers:
            f.add("push", f"push {register}", RSP, modes=mode)
            f.add("pop", f"pop {register}", RSP, modes=mode)
    f.add("push_imm", "push 5", RSP)
    f.add("push_imm", ".byte 0x66, 0x6a, 5 # pushw 5", RSP)
    for size in ("word", "qword"):
        f.add("push_mem", f"push {size} ptr [rbx]", RSP, modes=ONLY64)
        f.add("pop_mem", f"pop {size} ptr [rbx]", RSP, modes=ONLY64)
        f.add("push_mem_source", f"push {size} ptr [rbx]", RBX, modes=ONLY64)
        f.add("pop_mem_destination", f"pop {size} ptr [rbx]", RBX, modes=ONLY64)
    f.add("push_mem", "push dword ptr [ebx]", RSP, modes=ONLY32)
    f.add("pop_mem", "pop dword ptr [ebx]", RSP, modes=ONLY32)
    f.add("push_mem_source", "push dword ptr [ebx]", RBX, modes=ONLY32)
    f.add("pop_mem_destination", "pop dword ptr [ebx]", RBX, modes=ONLY32)
    f.add("push_segment", "push fs", RSP)
    f.add("pop_segment", "pop fs", RSP, fill=zeros)
    f.add("pushf", "pushf", RSP)
    f.add("pushf", "pushfw", RSP)
    f.add("popf", "popf", RSP, fill=zeros)
    f.add("popf", "popfw", RSP, fill=zeros)
    f.add("pusha", "pushad", RSP, modes=ONLY32)
    f.add("pusha", "pushaw", RSP, modes=ONLY32)
    f.add("popa", "popad", RSP, modes=ONLY32)
    f.add("popa", "popaw", RSP, modes=ONLY32)
    f.add("call", "call {L}next\n{L}next:", RSP)
    f.add("call_register", "call {bx}", RSP, {RBX: 0})
    f.add("call_mem", "call qword ptr [rbx]", RSP, fill=zeros, modes=ONLY64)
    f.add("call_mem", "call dword ptr [ebx]", RSP, fill=zeros, modes=ONLY32)
    f.add("ret", "ret", RSP, fill=zeros)
    f.add("ret_imm", "ret 16", RSP, fill=zeros)
    f.add("retf", "retf", RSP, fill=zeros)
    f.add("retf", "rex64 retf", RSP, fill=zeros, modes=ONLY64)
    f.add("iret", "iretq", RSP, fill=zeros, modes=ONLY64)
    f.add("iret", "iretd", RSP, fill=zeros)
    f.add("leave", "leave", RBP)
    f.add("enter", "enter 0, 0", RSP)
    f.add("enter", "enter 16, 0", RSP)
    f.add("enter", "enter 16, 1", RSP)
    f.add("enter", "enter 16, 3", RSP)
    f.add("enter_frame", "enter 16, 3", RBP)
    # String instructions, each pointer in turn, alone and repeated, in both directions.
    for letter in "bwdq":
        modes = ONLY64 if letter == "q" else (MODE_USER64, MODE_COMPAT32)
        for operation, pointers in (("movs", (RSI, RDI)), ("cmps", (RSI, RDI)), ("stos", (RDI,)),
                                    ("lods", (RSI,)), ("scas", (RDI,))):
            repeat = "repe " if operation in ("cmps", "scas") else "rep "
            for pointer in pointers:
                which = "source" if pointer == RSI else "destination"
                name = f"{operation}_{which}"
                f.add(name, operation + letter, pointer, modes=modes)
                f.add(name + "_backward", operation + letter, pointer, DIRECTION, modes=modes)
                f.add("rep_zero_" + name, repeat + operation + letter, pointer, {RCX: 0},
                      modes=modes)
                # equal memory, so that repe goes on
                f.add("rep_" + name, repeat + operation + letter, pointer, {RCX: 3, RAX: 0},
                      fill=zeros, modes=modes)
                f.add("rep_" + name + "_backward", repeat + operation + letter, pointer,
                      {RCX: 3, RAX: 0, **DIRECTION}, fill=zeros, modes=modes)
    f.add("xlat", "xlatb", RBX)
    # Bit strings reach beyond their operand.
    for size, register in (("word", "ax"), ("dword", "eax"), ("qword", "rax")):
        for operation in ("bt", "bts", "btr", "btc"):
            for bit in (0, 77, -1):
                f.add("bit_string_" + operation, f"{operation} {size} ptr [rbx], {register}", RBX,
                      {RAX: bit}, modes=ONLY64)
        # no change to memory
        f.add("bts_set", f"bts {size} ptr [rbx], {register}", RBX, {RAX: 0}, modes=ONLY64)
        f.add("btr_clear", f"btr {size} ptr [rbx], {register}", RBX, {RAX: 0}, zeros, ONLY64)
    # Read-modify-writes that leave memory as it is.
    for size in ("byte", "word", "dword", "qword"):
        for operation in ("shl", "shr", "sar", "rol", "ror", "rcl", "rcr"):
            f.add("shift_by_zero", f"{operation} {size} ptr [rbx], 0", RBX, modes=ONLY64)
            f.add("shift_by_zero_cl", f"{operation} {size} ptr [rbx], cl", RBX, {RCX: 0},
                  modes=ONLY64)
        register = {"byte": "dl", "word": "dx", "dword": "edx", "qword": "rdx"}[size]
        for prefix in ("", "lock "):
            f.add("cmpxchg_unequal", f"{prefix}cmpxchg {size} ptr [rbx], {register}", RBX,
                  modes=ONLY64)
            f.add("cmpxchg_equal", f"{prefix}cmpxchg {size} ptr [rbx], {register}", RBX, {RAX: 0},
                  zeros, ONLY64)
            f.add("add_zero", f"{prefix}add {size} ptr [rbx], {register}", RBX, modes=ONLY64)
        if size != "byte":
            for operation in ("shld", "shrd"):
                f.add("shift_by_zero", f"{operation} {size} ptr [rbx], {register}, 0", RBX,
                      modes=ONLY64)
                f.add("shift_by_zero_cl", f"{operation} {size} ptr [rbx], {register}, cl", RBX,
                      {RCX: 0}, modes=ONLY64)
            wide = {"word": "ax", "dword": "eax", "qword": "rax"}[size]
            # OF is clear: neither moves
            f.add("cmov_false", f"cmovo {wide}, {size} ptr [rbx]", RBX, modes=ONLY64)
    for prefix in ("", "lock "):
        f.add("cmpxchg8b_equal", f"{prefix}cmpxchg8b [rbx]", RBX, {RAX: 0, RDX: 0}, zeros, ONLY64)
        f.add("cmpxchg16b_equal", f"{prefix}cmpxchg16b [rbx]", RBX, {RAX: 0, RDX: 0}, zeros, ONLY64)
    # Byte-masked stores through rdi; xmm5 (mm5 through movdq2q would need a second instruction).
    for vex in ("", "v"):
        for name, low, high in (("ones", ONES, ONES), ("zero", 0, 0), ("first", 0x80, 0),
                                ("last", 0, 0x80 << 56), ("middle", 0, 0x80)):
            f.add("maskmovdqu_" + name, f"{vex}maskmovdqu xmm1, xmm5", RDI,
                  {OVERRIDE_VECTOR + 40: low, OVERRIDE_VECTOR + 41: high}, modes=ONLY64)
    # maskmovq mm1, mm1: the pattern selects some bytes
    f.add("maskmovq", "maskmovq mm1, mm1", RDI, modes=ONLY64)
    # 64 bytes from memory to memory
    f.add("movdir64b_source", "movdir64b rbx, [r15]", R15, modes=ONLY64)
    f.add("movdir64b_destination", "movdir64b rbx, [r15]", RBX, modes=ONLY64)
    # x87, SSE, AVX, and with AVX-512 on top
    for components in (0x3, 0x7, 0xE7):
        for operation in ("xsave", "xsavec", "xsaveopt"):
            f.add(operation + "_components", f"{operation} [r15]", R15, {RAX: components},
                  modes=ONLY64)
        f.add("xrstor_components", "xrstor [r15]", R15, {RAX: components}, zeros, ONLY64)
    return f.assembled()


# How far a slide goes to each side for operands of up to 64 bytes.
NEAR = 72
FAR = 0x1000
COARSE = 64
ALIGNMENT_POSITIONS = 64


def slides(form, span, step, extra=None):
    """The four slides across the boundary."""
    count = 2 * span // step + 1
    return [Sweep(sides, extra, form.slide, BOUNDARY - span, step, count) for sides in SIDES]


def required_alignment(outcomes):
    """The smallest power of two whose multiples all avoid the #GP the other positions get."""
    faults = [o.vector == GP_VECTOR and not any(o.changed) for o in outcomes]
    if all(faults) or not any(faults):
        return 1
    return next(a for a in (2, 4, 8, 16, 32, 64) if not any(faults[::a]))


def record_footprints(forms):
    """Adds every sweep to every form, in rounds: alignment first, for the step of the slides, and
    the extent, for their length."""
    aligned = {}
    for form in forms:
        aligned[id(form)] = [
            form.run(Sweep(ALL_WRITABLE, {OVERRIDE_RFLAGS: flags | form.overrides.get(
                OVERRIDE_RFLAGS, 0)}, form.slide, OTHER + 0x800, 1, ALIGNMENT_POSITIONS))
            for flags in (0, ALIGNMENT_CHECK)]
    record(BASE_STATE, forms)
    # Which operands are longer than NEAR, up or down
    coarse = []
    for form in forms:
        probe_form = Form(form.name, form.source, form.code, form.overrides, form.fill)
        probe_form.run(Sweep(SIDES[0], {}, form.slide, BOUNDARY - FAR, COARSE, FAR // COARSE + 1))
        probe_form.run(Sweep(SIDES[1], {}, form.slide, BOUNDARY, COARSE, FAR // COARSE + 1))
        coarse.append(probe_form)
    record(BASE_STATE, coarse)
    for form, probe_form in zip(forms, coarse):
        above, below = (r.outcomes() for r in probe_form.results)
        reach = max([0] +
                    [FAR - COARSE * i for i, o in enumerate(above)
                     if o.vector == PF_VECTOR and o.rip is None] +
                    [COARSE * i for i, o in enumerate(below)
                     if o.vector == PF_VECTOR and o.rip is None])
        form.alignment = required_alignment(aligned[id(form)][0].outcomes())
        span = NEAR if reach < COARSE else reach + COARSE
        gather = OVERRIDE_VECTOR + 8 * INDEX_VECTOR in form.overrides
        step = form.alignment
        if gather:
            span, step = 128 + GATHER_STRIDE, GATHER_STRIDE
        form.span = -(-span // step) * step
        form.step = step
        for sweep in slides(form, form.span, step):
            form.run(sweep)
    record(BASE_STATE, forms)
    record_masks(forms)
    record_written(BASE_STATE, forms, BOUNDARY)


def writes(form):
    """Whether the slide into a read-only page faulted."""
    return any(o.vector == PF_VECTOR and o.error_code & PF_WRITE
               for result in form.results for o in result.outcomes()
               if result.sweep.layout in (tuple(SIDES[2]), tuple(SIDES[3])))


def record_masks(forms):
    """Which elements a mask lets through: each mask bit alone with nothing mapped, then slides with
    only the first, only the last and every other element."""
    masked = []
    for form in forms:
        e = form.encoding
        if e is None:
            continue
        if e.space == "evex" and e.mask:
            values = [{OVERRIDE_K0 + e.mask: value} for value in [0] + [1 << b for b in range(64)]]
        elif OVERRIDE_VECTOR + 8 * MASK_VECTOR in form.overrides:
            width = 64 if e.w else 32
            values = [vector_mask(0)] + [
                {**vector_mask(0), OVERRIDE_VECTOR + 8 * MASK_VECTOR + bit // 64: 1 << bit % 64}
                for bit in range(width - 1, 256, width)]
        else:
            continue
        form.elements = form.run(Sweep(ABSENT, {}, positions=[
            {form.slide: BOUNDARY, **value} for value in values]))
        form.mask_values = values
        masked.append(form)
    record(BASE_STATE, masked)
    for form in masked:
        reached = [i for i, o in enumerate(form.elements.outcomes()) if i and not o.completed]
        if not reached:
            continue
        last = reached[-1]
        everyother = {}
        for index in range(2, last + 1, 2):
            for key, value in form.mask_values[index].items():
                everyother[key] = everyother.get(key, 0) | value
        chosen = [form.mask_values[1]]
        if last > 1:
            chosen += [form.mask_values[last], everyother]
        keep = SIDES if writes(form) else SIDES[:2]
        for value in chosen:
            for sweep in slides(form, form.span, form.step, value):
                if list(sweep.layout) in keep:
                    form.run(sweep)
    record(BASE_STATE, masked)


LONG_IMAGE = r"fn?stenv|fldenv|fn?save|frstor|fxsave.*|fxrstor.*|xsave.*"


def checks_alignment(sweep):
    return dict(sweep.overrides).get(OVERRIDE_RFLAGS, 0) & ALIGNMENT_CHECK != 0


def is_slide(sweep):
    return sweep.slide != NO_SLIDE and any(page != WRITE for page in sweep.layout[:4])


PACKED_ALIGNMENT = ("AMD's manual lists #AC for unaligned packed operands of 16 bytes and more, "
                    "which Intel exempts")
MASKED_STORE_CR2 = ("a masked store with an element across the boundary reports the last byte of "
                    "the operand on Intel, not the first byte that faults")
IMAGE_ALIGNMENT = "#AC or #GP for a misaligned image is implementation-specific (SDM vol. 3, 6.15)"
AMD_POINTERS = "AMD does not store FOP, FIP and FDP without a pending x87 exception"

# (form names, which sweeps, what is not compared there, why). What the manuals leave to the
# processor, or say differently for Intel and AMD; everything is recorded all the same.
NOT_COMPARED = [
    (LONG_IMAGE, lambda s: is_slide(s) or s.slide == NO_SLIDE, IGNORE_CR2,
     "which byte of a memory image is touched first, and so CR2, is up to the processor"),
    (r"fx(save|rstor).*|xsave.*|xrstor.*", checks_alignment, IGNORE_ALL,
     IMAGE_ALIGNMENT),
    (r"xrstor.*", is_slide, IGNORE_ALL,
     "whether the bytes of a component in its initial state are touched is up to the processor"),
    (r"v?maskmovdqu(_(?!ones).*)?", is_slide, IGNORE_ALL,
     "faults of bytes that are not selected are implementation-dependent (SDM, APM: MASKMOVDQU)"),
    (r"v?maskmovdqu_ones", is_slide, IGNORE_CR2,
     "Intel checks the upper half first"),
    (r"maskmovq", is_slide, IGNORE_ALL,
     "faults of bytes that are not selected are implementation-dependent (SDM, APM: MASKMOVQ)"),
    (r"maskmovq", checks_alignment, IGNORE_STATE,
     "Intel has already marked every x87 register valid when maskmovq faults"),
    (r"popa", is_slide, IGNORE_STATE,
     "the registers loaded before the fault are loaded again by the restart"),
    (r"retf", is_slide, IGNORE_ALL,
     "how many bytes of the CS slot are read, and in which order, is up to the processor"),
    (r"iret", is_slide, IGNORE_CR2, "the order of the frame's reads is not defined"),
]


def mark(forms, rules):
    """Notes on every result what is not to be compared."""
    for form in forms:
        for pattern, applies, what, why in rules:
            if re.fullmatch(pattern, form.name):
                for result in form.results:
                    if applies(result.sweep) and not result.ignored & IGNORE_ALL:
                        result.ignored, result.reason = result.ignored | what, why


def mark_footprints(forms):
    mark(forms, NOT_COMPARED)
    for form in forms:
        # Only the EVEX and vmaskmov stores have sweeps over the mask. The first of a slide's
        # layouts has the unwritable page above.
        if selecting_bits(form) and extent(form)[1]:
            mark([form], [(".*", lambda s: is_slide(s) and s.layout[1] == WRITE, IGNORE_CR2,
                           MASKED_STORE_CR2)])
        if re.fullmatch(r"fxsave.*|xsave.*", form.name):
            form.ignored, form.reason = IGNORE_WRITTEN, AMD_POINTERS
        first, last = next((e for e in extent(form) if e), (0, 0))
        for result in form.results:
            if last - first >= 15 and checks_alignment(result.sweep) and \
                    all(o.completed for o in result.outcomes()):
                result.ignored, result.reason = IGNORE_ALL, PACKED_ALIGNMENT


def unmasked_slides(form):
    """{which of SIDES: result} of the slides in the form's own state."""
    return {SIDES.index(list(result.sweep.layout)): result for result in form.results
            if result.sweep.step and not result.sweep.overrides
            and list(result.sweep.layout) in SIDES}


def faulting_slides(result):
    """The values of the slide register at which the operand itself page-faulted."""
    return [result.sweep.value(i) for i, o in enumerate(result.outcomes())
            if o.vector == PF_VECTOR and o.rip is None]


def extent(form):
    """[(first, last) byte accessed at all, (first, last) byte written], relative to the slide
    register, None for what is not accessed; from the slides alone. An operand that had to be
    aligned was only slid by that much: its extent is the largest the slides allow."""
    found = unmasked_slides(form)
    answer = []
    for above, below in ((0, 1), (2, 3)):
        if above not in found:
            answer.append(None)
            continue
        upper, lower = faulting_slides(found[above]), faulting_slides(found[below])
        if not upper and not lower:
            answer.append(None)
            continue
        step = found[above].sweep.step
        answer.append((BOUNDARY - max(lower, default=BOUNDARY - step) - step,
                       BOUNDARY - min(upper, default=BOUNDARY + step) + step - 1))
    return answer


def checked_alignment(form, flags):
    """The smallest power of two all of whose multiples complete, or fault only for what the
    operand holds, with RFLAGS.AC as in `flags`."""
    for result in form.results:
        sweep = result.sweep
        if list(sweep.layout) == ALL_WRITABLE and checks_alignment(sweep) == bool(flags):
            wrong = [o.vector == AC_VECTOR or o.vector == GP_VECTOR and not any(o.changed)
                     for o in result.outcomes()]
            if all(wrong):
                return None
            return next(a for a in (1, 2, 4, 8, 16, 32, 64) if not any(wrong[::a]))
    return None


def selecting_bits(form):
    """Of a masked form, [bits of the mask that select an element], and whether it faults with no
    element selected."""
    for result in form.results:
        if list(result.sweep.layout) == ABSENT:
            none, *bits = result.outcomes()
            return [i for i, o in enumerate(bits) if not o.completed], not none.completed
    return None


def table_line(group, form):
    """One line of `--table`."""
    def span(pair):
        return "-" if pair is None else f"{pair[0]}..{pair[1]}"

    accessed, written = extent(form)
    mask = selecting_bits(form)
    return "\t".join((
        group, form.name, form.source, form.code.hex(), span(accessed), span(written),
        str(checked_alignment(form, 0)), str(checked_alignment(form, ALIGNMENT_CHECK)),
        "-" if mask is None else f"{len(mask[0])}{' always' if mask[1] else ''}"))


TABLE_HEADER = "\t".join(("group", "name", "instruction", "code", "accessed", "written",
                          "alignment", "alignment_ac", "mask_elements"))


def describe(form):
    lines = [f"{form.name}: {form.source}  [{form.code.hex()}]",
             f"  any {extent(form)[0]} write {extent(form)[1]} changed {form.written}"]
    for result in form.results:
        sweep = result.sweep
        name = "".join("nrw"[p] for p in sweep.layout[1:3])
        lines.append(f"  {name} {dict(sweep.overrides)} {show(result.runs)[:300]}")
    return "\n".join(lines)


def groups(only):
    """[(test name, forms)]."""
    spaces = [
        ("legacy", lambda: surveyed(legacy_space(MODE_USER64), MODE_USER64)),
        ("legacy_32", lambda: surveyed(legacy_space(MODE_COMPAT32), MODE_COMPAT32)),
        ("vex", lambda: surveyed(vex_space(), MODE_USER64)),
        ("vex_32", lambda: surveyed(vex_space(), MODE_COMPAT32, True)),
        ("evex", lambda: surveyed(evex_space(), MODE_USER64)),
        ("evex_32", lambda: surveyed(evex_space(), MODE_COMPAT32, True)),
        ("implicit", implicit_forms),
    ]
    return [(name, forms()) for name, forms in spaces if only.match(name)]


COMMITTED = os.path.join(OUT, "data", "footprint.bin")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=COMMITTED)
    parser.add_argument("--groups", default="", help="regular expression over the groups")
    parser.add_argument("--only", default="", help="regular expression over mnemonics")
    parser.add_argument("--print", action="store_true")
    parser.add_argument("--table", metavar="FILE",
                        help="record nothing: print what FILE says of every form, tab-separated")
    options = parser.parse_args()
    if options.table:
        print(TABLE_HEADER)
        for name, forms in read_file(options.table)[1]:
            for form in forms:
                print(table_line(name, form))
        return
    check_host(options.out, COMMITTED)
    only = re.compile(options.only)
    made = []
    for name, forms in groups(re.compile(options.groups)):
        forms = supported(form for form in forms if only.match(form.name))
        record_footprints(forms)
        mark_footprints(forms)
        if options.print:
            for form in forms:
                print(describe(form))
        made.append((name, forms))
    write_file(options.out, BASE_STATE, made)


if __name__ == "__main__":
    main()
