"""16-bit protected-mode code: the encodings of the 32-bit sweep (opcode_space.py) again in a
16-bit code segment, where 66 and 67 mean the opposite, with 16- and 32-bit addressing, segment
overrides, a 16-bit stack and segments that all have a base; and every 16-bit ModRM form.

Left out, besides what sweep.py leaves out: control transfers and the instructions that load a
segment register from memory, which segments.py has."""

from hwcorpus import (ARITH, DF, MODE_COMPAT32, OVERRIDE_FCW, OVERRIDE_MXCSR, OVERRIDE_RFLAGS,
                      SCRATCH, Rng, Case)
from opcode_space import (FILL, INVALID_OPCODE, LOCK, MAP_0F, MAP_0F38, MAP_1BYTE, MAP_BYTES,
                          VSIB_OPCODES, Disassembler, encode_probe, evex_prefix, evex_space,
                          exists, legacy_space, probe, vex_prefix, vex_space)
from categories_misc import fcw
from categories_vec import mxcsr
from segment_state import (CODE16, CODE_PAGE, DATA, DOWN_READ_WRITE, EXECUTE_READ, NOT_COMPARED, RAX, RBP, RBX, RCX,
                           RDI, READ_WRITE, RSI, RSP, STACK, descriptor, ldt, segment_overrides, thinned)
import sweep

COMMITTED_SEED = 0xC16

# es, fs and gs reach other parts of scratch than ds, so an ignored override shows.
EXTRA, SMALL, DOWN = 4, 5, 6
# A return to offset 0, which is what an empty stack gives, has to fault rather than run through
# zeroes back to the case: nothing is mapped at the segment's first 0x2000 bytes.
TABLE = {CODE16: descriptor(CODE_PAGE - 0x2000, 0xFFFF, EXECUTE_READ, big=0),
         EXTRA: descriptor(SCRATCH + 0x3000, 0xBFFF, READ_WRITE),
         SMALL: descriptor(SCRATCH + 0x1000, 0x7FFF, READ_WRITE),
         DOWN: descriptor(SCRATCH + 0x800, 0x0FFF, DOWN_READ_WRITE, big=0)}
SEGMENTS = {"cs": ldt(CODE16), "ss": ldt(STACK), "ds": ldt(DATA), "es": ldt(EXTRA), "fs": ldt(SMALL),
            "gs": ldt(DOWN), "table": TABLE}
OVERRIDES = {"es": 0x26, "cs": 0x2E, "ss": 0x36, "ds": 0x3E, "fs": 0x64, "gs": 0x65}
# Offsets memory operands aim at, in every segment.
WINDOW, WINDOW_BYTES = 0x4000, 0x2000
STACK_POINTER = 0xABCDFF00
ADDRESS16 = ((RBX, RSI), (RBX, RDI), (RBP, RSI), (RBP, RDI), (RSI,), (RDI,), (RBP,), (RBX,))
CODE16_TRIPLE = b"i386-unknown-none-code16"
MOFFS = range(0xA0, 0xA4)
BIT_STRINGS = sweep.BIT_STRINGS
STRING_OPS = (*range(0x6C, 0x70), *range(0xA4, 0xA8), *range(0xAA, 0xB0))


def probe16(codes):
    # [bx + 0x40], which is what encode_probe's 32-bit [edi + 0x40] is here
    state = {**segment_overrides(**SEGMENTS), RBX: WINDOW, RSI: WINDOW, RDI: WINDOW, RCX: 1, RBP: WINDOW,
             RSP: STACK_POINTER}
    return probe(codes, MODE_COMPAT32, state)


def is_bswap(e):
    """sweep.py leaves out the one with 66, whose result is undefined in 32-bit code. Here that is
    the one without; `bswap_cases` has the other."""
    return e.space == "legacy" and e.map == MAP_0F and 0xC8 <= e.op <= 0xCF


def survey16(space, disassemble):
    encodings = [e for e in space if not sweep.half_precision(e) and not is_bswap(e)]
    for e in encodings:
        e.code = encode_probe(e, MODE_COMPAT32)
        if e.space != "legacy" and e.map == MAP_0F38 and e.op in VSIB_OPCODES and e.memory:
            e.code = b"\x67" + e.code  # no SIB byte, so no such operand, without it
    for e, (stop, vector, rip) in zip(encodings, probe16([e.code + FILL for e in encodings])):
        e.stop, e.vector, e.rip = stop, vector, rip
    encodings = [e for e in encodings if exists(e)]
    for e in encodings:
        e.text, e.size = disassemble(e.code + FILL)
    return encodings


def vector_like(e):
    return e.space != "legacy" or e.map not in (MAP_1BYTE, MAP_0F) or \
        e.map == MAP_0F and (0x10 <= e.op < 0x18 or 0x28 <= e.op < 0x30 or 0x50 <= e.op < 0x80 or
                             0xC2 <= e.op < 0xC7 or 0xD0 <= e.op)


def committed_forms(forms):
    """Every integer form under every prefix that changes it; one in three of the vector and x87 opcodes,
    with a memory operand if it can have one: only the addressing and the prefix decoding of those
    can differ from 32-bit code."""
    kept, groups = [], {}
    for form in forms:
        e = form.first
        if vector_like(e) or sweep.is_x87(e):
            groups.setdefault((e.space, e.map, e.op, form.name), []).append(form)
        elif e.pp in (b"", b"\x66", LOCK) or e.op in STRING_OPS and e.map == MAP_1BYTE or \
                b"\x66" not in e.pp and e.map == MAP_0F and 0xB8 <= e.op <= 0xBD:
            kept.append(form)
    for turn, group in enumerate(groups.values()):
        memory = [form for form in group if form.first.memory] or group
        if turn % 3 == 0:
            kept.append(memory[turn // 3 % len(memory)])
    return kept


class Disassembler16(Disassembler):
    """libLLVM takes a lock prefix in 16-bit code for an instruction of its own."""

    def __init__(self):
        super().__init__(MODE_COMPAT32, CODE16_TRIPLE)

    def __call__(self, code):
        prefixes = code[:len(code) - len(code.lstrip(b"\x26\x2e\x36\x3e\x64\x65\x67\xf0"))]
        if LOCK not in prefixes:
            return super().__call__(code)
        text, size = super().__call__(code.replace(LOCK, b"", 1))
        return (f"lock {text}", size + 1) if text else (None, 0)


class Instruction16:
    """Random operands for one form in 16-bit code: `code` up to an immediate, and the registers
    that put its memory operand in the window."""

    def __init__(self, form, rng, wide_address):
        self.form, self.rng, self.wide_address = form, rng, wide_address
        self.registers = {}
        self.setup = []
        e = form.first
        self.has_modrm = sweep.legacy_modrm(e.map, e.op) if e.space == "legacy" else \
            (e.space, e.map, e.op) != ("vex", MAP_0F, sweep.EMMS)
        self.vsib = e.space != "legacy" and e.map == MAP_0F38 and e.op in VSIB_OPCODES and e.memory
        reg = rng.choice(sorted(form.regs))
        if e.space == "evex" and len(form.regs) == 1 and not sweep.evex_group(e):
            reg = rng.below(8)
        tail = b""
        if self.has_modrm and e.memory:
            tail = self.memory(reg)
        elif self.has_modrm:
            rm = rng.choice(sorted(form.rms, key=str))
            tail = bytes([0xC0 | reg << 3 | (rng.below(8) if form.rms <= {None, 2} else rm)])
        self.implicit_operands(e)
        prefixes = b"\x67" if wide_address else b""
        self.segment = None
        touches_memory = e.memory and self.has_modrm or e.space == "legacy" and \
            e.map == MAP_1BYTE and (e.op in STRING_OPS or e.op in MOFFS or e.op == 0xD7)
        if touches_memory and rng.chance(1, 3):
            self.segment = rng.choice(sorted(OVERRIDES))
            prefixes += bytes([OVERRIDES[self.segment]])
        if e.space == "legacy":
            head = e.pp + MAP_BYTES[e.map] + bytes([e.op])
            if e.map == MAP_0F and e.op in BIT_STRINGS and e.memory and reg not in self.registers:
                self.registers[reg] = rng.below(0x8000) - 0x4000
        elif e.space == "vex":
            vvvv = 0 if rng.chance(1, 2) else rng.below(8)
            head = vex_prefix(0, 0, 0, e.map, e.w, vvvv, e.length, e.pp) + bytes([e.op])
        else:
            vvvv = 0 if self.vsib or rng.chance(1, 2) else rng.below(8)
            mask = rng.below(7) + 1 if self.vsib or rng.chance(1, 2) else 0
            zero = int(bool(mask) and not self.vsib and form.zero_allowed and rng.chance(1, 2))
            head = evex_prefix(reg, 0, 0, e.map, e.w, vvvv, e.length, e.pp, mask, zero,
                               e.broadcast) + bytes([e.op])
        self.code = prefixes + head + tail

    def register_value(self, value):
        """A register whose low half is what a 16-bit address uses: the rest is noise."""
        return value % (1 << 32) if self.wide_address else self.rng.next() << 16 | value & 0xFFFF

    def memory(self, reg):
        rng = self.rng
        alignment = 64 if rng.chance(3, 4) else 1
        target = (WINDOW + rng.below(WINDOW_BYTES)) // alignment * alignment
        size = rng.choice([0, 1, 1, 2])  # of the displacement, in ModRM.mod's terms
        width = {0: 0, 1: 1, 2: 4 if self.wide_address else 2}[size]
        displacement = {0: 0, 1: rng.below(256) - 128, 2: rng.below(0x2000) - 0x1000}[size]
        displacement = displacement // min(alignment, 16) * min(alignment, 16)
        encoded = (displacement % (1 << 8 * width)).to_bytes(width, "little")
        if self.vsib:
            index = rng.below(8)
            self.registers[RBX] = target
            bits = 23 if not self.form.first.op & 1 else 0
            self.setup = [f"vpslld zmm{index}, zmm{index}, {bits}", f"vpsrld zmm{index}, zmm{index}, {bits}"] \
                if bits else [f"vpsrlq zmm{index}, zmm{index}, 55"]
            return bytes([size << 6 | reg << 3 | 4, index << 3 | RBX]) + encoded
        if self.wide_address:
            return self.memory32(reg, target, size, displacement, encoded)
        rm = rng.below(8)
        if size == 0 and rm == 6:
            return bytes([reg << 3 | 6]) + target.to_bytes(2, "little")
        bases = ADDRESS16[rm]
        # two registers whose sum wraps at 64 KiB, half of the time
        first = target if len(bases) == 1 else rng.below(0x10000) & ~63
        self.registers[bases[0]] = self.register_value(first)
        if len(bases) == 2:
            self.registers[bases[1]] = self.register_value(target - first)
        return bytes([size << 6 | reg << 3 | rm]) + encoded

    def memory32(self, reg, target, size, displacement, encoded):
        rng = self.rng
        base = rng.choice([RAX, RCX, RBX, RBP, RSI, RDI])
        if rng.chance(1, 8):
            return bytes([reg << 3 | 5]) + target.to_bytes(4, "little")
        if base == RBP and size == 0:
            size, encoded = 1, b"\0"
        if rng.chance(1, 2):
            self.registers[base] = target
            return bytes([size << 6 | reg << 3 | base]) + encoded
        index = rng.choice([r for r in (RAX, RCX, RBX, RBP, RSI, RDI) if r != base])
        scale = rng.below(4)
        self.registers[index] = rng.next() & 0xFFFFFFC0
        self.registers[base] = (target - (self.registers[index] << scale)) % (1 << 32)
        return bytes([size << 6 | reg << 3 | 4, scale << 6 | index << 3 | base]) + encoded

    def implicit_operands(self, e):
        rng = self.rng
        if e.space != "legacy":
            pass
        elif e.map == MAP_1BYTE and e.op in STRING_OPS:
            # now and then the count or the index wraps on the way
            self.registers[RSI] = self.register_value(rng.choice([WINDOW + rng.below(64), 0xFFF8]))
            self.registers[RDI] = self.register_value(WINDOW + 0x1000 + rng.below(64))
            self.registers[RCX] = self.register_value(rng.choice([0, 1, 2, 5, rng.below(40)]))
        elif e.map == MAP_1BYTE and e.op == 0xD7:
            self.registers[RBX] = self.register_value(WINDOW)
        elif e.map == MAP_1BYTE and e.op in (0xC8, 0xC9):
            self.registers[RBP] = 0x7E578000
        if e.op == 0xF7 and e.map == MAP_0F:
            self.registers[RDI] = self.register_value(WINDOW + rng.below(0x400))


OVERLONG_SHIFT = "the result of a double shift by more than the width of its operand is undefined"


def shift_result(name, e, code, seed, overrides):
    """(flags mask, whether the result is undefined) of a shift or rotate. sweep.py's masks take the
    operand for a 32-bit one without 66, which here has it."""
    bits = 8 if e.map == MAP_1BYTE and not e.op & 1 else 32 if b"\x66" in e.pp else 16
    rcx = overrides[RCX] if RCX in overrides else sweep.initial_registers(seed)[RCX]
    count = sweep.shift_count(e, code, rcx)
    return (ARITH | DF) & ~sweep.undefined_after_shift(name, bits, count), \
        name in ("shld", "shrd") and count > bits


def finish16(t, size, rng, disassemble):
    e, form = t.form.first, t.form
    immediate = size - len(t.code)
    code = t.code
    if e.space == "legacy" and e.map == MAP_1BYTE and e.op in MOFFS:
        code += (WINDOW + rng.below(WINDOW_BYTES)).to_bytes(immediate, "little")
    elif sweep.conditional_branch(e):
        code += (1).to_bytes(immediate, "little")  # over the inc that follows
    elif immediate > 0:
        code += (rng.next() if rng.chance(3, 4) else -1).__and__((1 << 8 * immediate) - 1).to_bytes(
            immediate, "little")
    text, _size = disassemble(code)
    lines = [".code16"] + t.setup
    if sweep.is_x87(e):
        for _ in range(rng.below(4)):
            lines.append(f"fld {rng.choice(['dword', 'qword'])} ptr [{8 * rng.below(0x700)}]")
    lines.append(f"{sweep.bytes_line(code)} # {text or 'unnamed'}")
    if sweep.conditional_branch(e):
        lines.append("inc ax")
    overrides = {**segment_overrides(**SEGMENTS), RSP: STACK_POINTER, **t.registers}
    overrides[RSP] &= 0xFFFFFFFF
    overrides[OVERRIDE_RFLAGS] = rng.next() & ARITH
    if sweep.uses_mxcsr(e):
        overrides[OVERRIDE_MXCSR] = mxcsr(rng)
    if sweep.is_x87(e):
        overrides[OVERRIDE_FCW] = fcw(rng)
    seed, undefined = rng.next(), False
    if form.name in sweep.SHIFTS:
        mask, undefined = shift_result(form.name, e, code, seed, overrides)
    else:
        mask = sweep.flags_mask(form, code, seed, overrides)
    case = Case(form.name, "\n".join(lines), seed, overrides, mask)
    if text:
        case.source = "\n".join(lines[1:]).replace(f"{sweep.bytes_line(code)} # ", "")
    if undefined:
        case.source = f"{NOT_COMPARED}{OVERLONG_SHIFT}\n{case.source or case.asm}"
    return case


def sweep16(space, seed, repeats, select=lambda forms: forms):
    """`repeats` cases of each form of `space`, twice that for memory operands: with 16-bit and
    with 32-bit addresses."""
    rng = Rng(seed)
    disassemble = Disassembler16()
    wanted = []
    for form in select(sweep.forms_of(survey16(space, disassemble))):
        e = form.first
        vsib = e.space != "legacy" and e.map == MAP_0F38 and e.op in VSIB_OPCODES and e.memory
        implicit = e.space == "legacy" and e.map == MAP_1BYTE and (
            e.op in STRING_OPS or e.op in MOFFS or e.op == 0xD7 or 0xE0 <= e.op < 0xE4)
        both = e.memory or implicit
        if vsib:
            widths = [True]
        elif both and not vector_like(e):
            widths = [False, True]
        else:
            widths = [both and rng.chance(1, 3)]
        wanted += [(form, width) for width in widths for _ in range(repeats)]
    cases = [None] * len(wanted)
    for _round in range(40):
        tries = [(at, Instruction16(form, rng, width)) for at, (form, width) in enumerate(wanted)
                 if cases[at] is None]
        if not tries:
            break
        for (at, t), (stop, vector, rip) in zip(tries, probe16([t.code + FILL for _at, t in tries])):
            if stop == 1 and vector == INVALID_OPCODE:
                continue
            text, size = disassemble(t.code + FILL)
            if text is None:
                if sweep.conditional_branch(t.form.first):
                    continue  # a stray prefix LLVM does not name: how long it is would be a guess
                size = rip - 1 if stop == 0 else len(t.code)
            if t.form.first.text and sweep.mnemonic_of(text).replace("jecxz", "jcxz") != t.form.name:
                continue
            cases[at] = finish16(t, size, rng, disassemble)
    for case, (form, _width) in zip(cases, wanted):
        if case is None:
            print(f"  no operands found for {form.name} ({form.first.code.hex()})")
    return [case for case in cases if case is not None]


def addressing_cases(seed, every):
    """Every ModRM form of 16-bit addressing, through every segment or through two of them."""
    rng = Rng(seed)
    cases = []
    for mod in range(3):
        for rm in range(8):
            chosen = list(OVERRIDES) if every else \
                [list(OVERRIDES)[(mod * 8 + rm + turn) % 6] for turn in (0, 3)]
            for override in (None, *chosen):
                for name, opcode in (("lea", 0x8D), ("mov", 0x8B), ("mov", 0x89)):
                    if name == "lea" and override:
                        continue
                    if opcode == 0x89 and override == "cs":
                        continue
                    registers = {r: rng.next() << 16 | rng.below(0x3000) + 0x1000
                                 for r in (RBX, RBP, RSI, RDI)}
                    absolute = mod == 0 and rm == 6
                    width = 2 if absolute else mod
                    displacement = (rng.below(0x2000) if width == 2 else rng.next()) & \
                        (1 << 8 * width) - 1
                    code = (bytes([OVERRIDES[override]]) if override else b"") + \
                        bytes([opcode, mod << 6 | RCX << 3 | rm]) + displacement.to_bytes(width, "little")
                    overrides = {**segment_overrides(**SEGMENTS), RSP: STACK_POINTER, **registers}
                    cases.append(Case(f"modrm16_{name}", f".code16\n{sweep.bytes_line(code)}",
                                      rng.next(), overrides))
    return cases


def bswap_cases(seed):
    rng = Rng(seed)
    return [Case("bswap", f".code16\n.byte 0x66, 0x0f, {0xC8 | register:#x}", rng.next(),
                 {**segment_overrides(**SEGMENTS), RSP: STACK_POINTER}) for register in range(8)]


def spaces():
    """The points of the 32-bit opcode space that name a form; which of the others are #UD is the
    opcode map's business."""
    yield from legacy_space(MODE_COMPAT32)
    yield from (e for e in vex_space() if not e.vvvv)
    yield from (e for e in evex_space()
                if not e.vvvv and not e.zero and bool(e.mask) == (e.op in VSIB_OPCODES))


# At most so many cases of one mnemonic.
COMMITTED_MOST = 16


def code16_cases(seed=COMMITTED_SEED, repeats=1, select=committed_forms, most=COMMITTED_MOST):
    """What is committed, or, with `select` the identity and no `most`, everything there is."""
    cases = sweep16(spaces(), seed, repeats, select)
    if most:
        cases = thinned(cases, Rng(seed), most)
    cases += addressing_cases(seed, every=not most) + bswap_cases(seed)
    return sorted(cases, key=lambda case: case.name), []


CATEGORIES = {
    "code16": ("Legacy, VEX and EVEX encodings in 16-bit protected-mode code.", code16_cases),
}
