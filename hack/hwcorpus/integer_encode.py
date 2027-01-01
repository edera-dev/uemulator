"""Forms of integer instructions, encoded by hand (an assembler picks one of several encodings and
refuses the odd ones), and the addresses and inputs they run with. integer_forms.py lists the
instructions; integer.py records and replays them."""

import struct
from collections import Counter

import undefined_table
from hwcorpus import AF, ARITH, CF, OF, PF, Rng, SF, ZF

SCRATCH, SCRATCH_BYTES = 0x400000, 0x10000
STACK_TOP = 0x800000
STACK_END = 0x801000
CODE_BASE = 0x1000200
CODE_PAGE, CODE_BYTES = 0x1000000, 0x4000

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = range(8)
RFLAGS = 16
CELL = 17
MODE64, MODE32 = 1, 2
# Beside the arithmetic flags in a mask: registers and memory are defined.
RESULTS = 2
# And so are the upper halves of rcx, rsi and rdi.
STRING_UPPER_HALVES = 0x20
DEFINED = ARITH | RESULTS | STRING_UPPER_HALVES

M64 = 2**64 - 1
M32 = 2**32 - 1


def truncate(value, bits):
    return value & ((1 << bits) - 1)


def signed(value, bits):
    value = truncate(value, bits)
    return value - (1 << bits) if value >> (bits - 1) else value


def boundaries(bits):
    """The values where carries, signs and extensions change, for one operand size."""
    top = 1 << (bits - 1)
    values = [0, 1, 2, 0x7F, 0x80, 0xFF, top - 1, top, top + 1, 2 * top - 2, 2 * top - 1]
    if bits > 8:
        values += [0x100, 0x7FFF, 0x8000, 0xFFFF]
    if bits > 16:
        values += [0x10000, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF]
    if bits > 32:
        values += [0x100000000, 0xFFFFFFFF80000000]
    return sorted({truncate(value, bits) for value in values})


def draw(seed, row, target):
    """The value an input without a column has, as integer_runner.c computes it."""
    rng = Rng(seed << 32 | row << 8 | target)
    if target == RFLAGS:
        return rng.next() & ARITH
    pick = rng.next() % 16
    if pick < 3:
        return (0, 1, M64)[pick]
    if pick < 6:
        return rng.next() & (0xFF, 0xFFFF, M32)[pick - 3]
    if pick == 6:
        return BOUNDARIES[rng.next() % 16]
    if pick == 7:
        boundary = BOUNDARIES[rng.next() % 16]
        return (boundary + rng.next() % 3 - 1) & M64
    if pick == 8:
        return (rng.next() % 512 - 256) & M64
    return rng.next()


BOUNDARIES = [
    0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000,
    0xFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0x100000000,
    0xFFFFFFFF00000000, 0x8000000000000001, 0x8080808080808080, 0x0101010101010101,
]


class Reg:
    """A register operand. Bytes 4 to 7 are ah to bh, or with `rex` spl to dil."""

    def __init__(self, number, bits, rex=False):
        self.number, self.bits, self.rex = number, bits, rex

    @property
    def high(self):
        return self.bits == 8 and 4 <= self.number < 8 and not self.rex

    @property
    def target(self):
        """The register a column has to set."""
        return self.number & 3 if self.high else self.number

    def place(self, values):
        """Register values that put `values` in this operand and junk around it."""
        shift = 8 if self.high else 0
        junk = Rng(self.bits * 2 + self.high)
        mask = (1 << self.bits) - 1 << shift
        return [junk.next() & ~mask & M64 | truncate(value, self.bits) << shift
                for value in values]


class Mem:
    """An address: base and index register or None, scale, displacement and its size (0, 1, 2, 4
    or "rip"), and the address size."""

    def __init__(self, base, index, scale, disp, disp_bytes, asize):
        self.base, self.index, self.scale = base, index, scale
        self.disp, self.disp_bytes, self.asize = disp, disp_bytes, asize


class Fixed:
    """An instruction without a ModRM byte."""


def insn(mode, bits, opcode, reg=0, rm=Fixed, imm=b"", *, prefix=b"", lock=False, w=None,
         rex=False):
    """The bytes of a legacy instruction. `bits` picks the 66 prefix and REX.W; `w` overrides REX.W
    for instructions that have their own idea of it. `reg` is a Reg or an opcode extension."""
    legacy = bytearray(prefix)
    if lock:
        legacy.append(0xF0)
    if bits == 16:
        legacy.append(0x66)
    wide = bits == 64 if w is None else w
    r = reg.number if isinstance(reg, Reg) else reg
    x = b = 0
    tail = b""
    needs_rex = rex or any(isinstance(o, Reg) and o.bits == 8 and o.rex for o in (reg, rm))
    if rm is Fixed:
        pass
    elif isinstance(rm, Reg):
        b = rm.number
        tail = bytes([0xC0 | (r & 7) << 3 | b & 7])
    else:
        if rm.asize != (64 if mode == MODE64 else 32):
            legacy.append(0x67)
        tail, x, b = modrm_memory(mode, r & 7, rm)
    bits4 = 0x40 | wide << 3 | (r >> 3 & 1) << 2 | (x >> 3 & 1) << 1 | b >> 3 & 1
    out = bytes(legacy)
    if bits4 != 0x40 or needs_rex:
        assert mode == MODE64
        out += bytes([bits4])
    return out + opcode + tail + imm


def modrm_memory(mode, reg, m):
    """ModRM, SIB and displacement, and the index and base numbers for REX."""
    if m.asize == 16:
        return modrm_memory16(reg, m), 0, 0
    if m.disp_bytes == "rip":
        return bytes([reg << 3 | 5]) + struct.pack("<I", m.disp & M32), 0, 0
    mod = {0: 0, 1: 1, 4: 2}[m.disp_bytes]
    disp = b"" if mod == 0 else struct.pack("<I", m.disp & M32)[:m.disp_bytes]
    if m.base is None and m.index is None:
        disp = struct.pack("<I", m.disp & M32)
        if mode == MODE32:
            return bytes([reg << 3 | 5]) + disp, 0, 0
        return bytes([reg << 3 | 4, 0x25]) + disp, 0, 0
    if m.index is None and m.base & 7 != 4 and m.scale == 1:
        assert mod or m.base & 7 != 5
        return bytes([mod << 6 | reg << 3 | m.base & 7]) + disp, 0, m.base
    scale = {1: 0, 2: 1, 4: 2, 8: 3}[m.scale] << 6
    index = 4 if m.index is None else m.index
    if m.base is None:
        return (bytes([reg << 3 | 4, scale | (index & 7) << 3 | 5]) +
                struct.pack("<I", m.disp & M32), index, 0)
    assert mod or m.base & 7 != 5
    return bytes([mod << 6 | reg << 3 | 4, scale | (index & 7) << 3 | m.base & 7]) + disp, \
        index, m.base


BASES16 = [(RBX, RSI), (RBX, RDI), (RBP, RSI), (RBP, RDI), (RSI, None), (RDI, None), (RBP, None),
           (RBX, None)]


def modrm_memory16(reg, m):
    if m.base is None:
        return bytes([reg << 3 | 6]) + struct.pack("<H", m.disp & 0xFFFF)
    rm = BASES16.index((m.base, m.index))
    mod = {0: 0, 1: 1, 2: 2}[m.disp_bytes]
    assert mod or rm != 6
    return bytes([mod << 6 | reg << 3 | rm]) + struct.pack("<H", m.disp & 0xFFFF)[:m.disp_bytes]


def vex(mode, map_, pp, w, opcode, reg, vvvv, rm, imm=b"", length=0):
    """A VEX instruction, by the three-byte prefix."""
    prefix = b""
    if isinstance(rm, Reg):
        x, b, tail = 0, rm.number, bytes([0xC0 | (reg & 7) << 3 | rm.number & 7])
    else:
        if rm.asize != (64 if mode == MODE64 else 32):
            prefix = b"\x67"
        tail, x, b = modrm_memory(mode, reg & 7, rm)
    first = (~reg >> 3 & 1) << 7 | (~x >> 3 & 1) << 6 | (~b >> 3 & 1) << 5 | map_
    second = w << 7 | (~vvvv & 15) << 3 | length << 2 | pp
    return prefix + bytes([0xC4, first, second, opcode]) + tail + imm


def imm_bytes(value, bits):
    return struct.pack("<Q", value & M64)[:bits // 8]


class Form:
    def __init__(self, group, mode, code, rows):
        self.group, self.mode, self.code, self.rows = group, mode, code, rows
        self.seed = 0
        self.first_row = 0
        self.cells = []     # (address, bytes)
        self.columns = []   # (target, values, stride)
        # The mask most rows have, and each row's.
        self.masks = DEFINED, [DEFINED] * rows
        self.record = b""
        self.needs = None   # a feature that not every recording host has

    def set(self, target, values, stride=1):
        self.columns.append((target, tuple(value & M64 for value in values), stride))
        return self

    def operand(self, reg, values, stride=1):
        return self.set(reg.target, reg.place(values), stride)

    def cell(self, address, size, values=None, stride=1):
        """Memory with an input of its own; returns its target."""
        self.cells.append((address, size))
        target = CELL + len(self.cells) - 1
        if values is not None:
            self.set(target, values, stride)
        return target

    def value(self, target, row):
        found = None
        for column, values, stride in self.columns:
            if column == target:
                found = values[row // stride % len(values)]
        if found is None:
            found = STACK_TOP if target == RSP else draw(self.seed, row, target)
        return found & M32 if self.mode == MODE32 and target < 16 else found

    def leave_undefined(self, undefined):
        """`undefined` is a mask, or a function from the row to one that sees the inputs set so
        far."""
        if callable(undefined):
            masks = [DEFINED & ~undefined(row)
                     for row in range(self.first_row, self.first_row + self.rows)]
        else:
            masks = [DEFINED & ~undefined] * self.rows
        self.masks = Counter(masks).most_common(1)[0][0], masks
        return self


def undefined_flags(mnemonic, **operands):
    """What either manual leaves undefined."""
    return undefined_table.undefined_flags(mnemonic, undefined_table.Operands(**operands))


assert ARITH == CF | PF | AF | ZF | SF | OF
