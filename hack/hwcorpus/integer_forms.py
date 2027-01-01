"""Which integer instructions integer.py records, in which encodings and with which inputs. Every
group here is a group of data/integer.bin and a test. With another seed the registers, addresses,
immediates and inputs are others; what is enumerated (conditions, counts, register numbers, the
addressing forms) stays."""

import struct

from hwcorpus import AF, ARITH, CF, DF, OF, PF, Rng, SF, ZF
from integer_encode import (
    CODE_BASE, CODE_BYTES, CODE_PAGE, Form, M32, M64, MODE32, MODE64, Mem, RAX,
    RBP, RBX, RCX, RDI, RDX, RESULTS, RFLAGS, RSI, RSP, Reg, SCRATCH, SCRATCH_BYTES, STACK_END,
    STACK_TOP, STRING_UPPER_HALVES, boundaries, draw, imm_bytes, insn, signed, truncate, undefined_flags, vex)

MODES = (MODE64, MODE32)
ALU = ["add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"]
SHIFTS = ["rol", "ror", "rcl", "rcr", "shl", "shr", "sal6", "sar"]
CONDITIONS = range(16)
# Every value of the five flags a condition can read.
FLAG_COMBINATIONS = [sum(flag for bit, flag in enumerate((CF, PF, ZF, SF, OF)) if n >> bit & 1)
                     for n in range(32)]
# What the stack pointer holds where it is an operand like any other.
STACK_POINTERS = [STACK_TOP, 0, M64, 0x123456789ABCDEF0, 0x7FFFFFFF, 0x80000000, 1, 0x8000,
                  0xFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFEDCBA9876543210]
NONCANONICAL = [0x0000800000000000, 0x8000000000000000, 0xFFFF7FFFFFFFFFF0, 0x123456789ABCDEF0]
GROUPS = {}
# How many times the rows its function asks for a group gets: more where an input tells something
# new, one where the form is what is enumerated.
DENSITY = {"alu": 3, "unary": 2, "multiply": 2, "divide": 2, "exchange": 3, "exchange_wide": 3,
           "carries": 4, "chain": 2, "checksum": 4, "bmi": 3, "strings": 2, "lock": 2,
           "bit_tests": 4, "bit_scans": 2, "moves": 2, "double_shifts": 3, "shifts": 2}


def group(function):
    GROUPS[function.__name__] = function
    return function


def widths(mode, bytes_too=True):
    return ([8] if bytes_too else []) + [16, 32] + ([64] if mode == MODE64 else [])


def op(wide_opcode, bits):
    """The opcode of an instruction whose low bit says that it is not the byte form."""
    return bytes([*wide_opcode[:-1], wide_opcode[-1] & ~(bits == 8)])


class Generator:
    def __init__(self, seed, scale):
        self.seed, self.scale = seed, scale
        self.rng = Rng(seed)
        self.group = ""
        self.forms = []

    def begin(self, name):
        self.group = name
        self.rng = Rng(self.seed * 0x1000193 + sum(byte << 8 * (i % 7)
                                                   for i, byte in enumerate(name.encode())))

    def rows(self, count):
        return count * self.scale * DENSITY.get(self.group, 1)

    def new(self, mode, code, rows, operands=()):
        assert len(code) <= 15 or self.group == "chain"
        form = Form(self.group, mode, code, min(self.rows(rows), 0xFFFF))
        form.seed = self.rng.next() & M32
        if any(isinstance(o, Reg) and o.target == RSP for o in operands):
            form.set(RSP, STACK_POINTERS)
        self.forms.append(form)
        return form

    # Operands

    def reg(self, mode, bits, rex=False, avoid=()):
        count = 16 if mode == MODE64 and (bits != 8 or rex) else 8
        while True:
            reg = Reg(self.rng.below(count), bits, rex)
            if reg.target not in avoid:
                return reg

    def style(self, mode, bits, n):
        """Whether the n-th form of a byte instruction has a REX prefix."""
        return mode == MODE64 and bits == 8 and n % 2 == 1

    def integer(self, bits):
        pick = self.rng.below(4)
        if pick == 0:
            return self.rng.choice(boundaries(bits))
        if pick == 1:
            return truncate(self.rng.below(512) - 256, bits)
        return truncate(self.rng.next(), bits)

    def immediate(self, bits, n):
        """The first few are the ones that matter most."""
        fixed = [0, 1, -1, 1 << (bits - 1), (1 << (bits - 1)) - 1]
        return truncate(fixed[n], bits) if n < len(fixed) else self.integer(bits)

    def place(self, size):
        """Where an operand lies: often misaligned, at times across a cache line or a page."""
        at = SCRATCH + 0x100 + self.rng.below(0xD000)
        pick = self.rng.below(8)
        if pick < 4:
            at &= ~15
        elif pick == 4:
            at = (at | 0xFFF) + 1 - self.rng.below(size + 1)
        elif pick == 5:
            at = (at | 63) + 1 - self.rng.below(size + 1)
        return at

    def address(self, mode, places, avoid=(), low=False, asize=None, stack=True):
        """An addressing form and columns that make it reach `places`, one a row in turn.
        Returns the Mem and [(register, values)]; a rip-relative one is finished in `fix`."""
        rng = self.rng
        if asize is None:
            asize = 64 if mode == MODE64 else 32
            if mode == MODE64 and rng.chance(1, 8) and all(p <= M32 for p in places):
                asize = 32
        numbers = [n for n in range(16 if mode == MODE64 and not low else 8)
                   if n not in avoid and (stack or n != RSP)]
        if len(places) == 1 and rng.chance(1, 8):
            if mode == MODE64 and rng.chance(1, 2):
                return Mem(None, None, 1, places[0], "rip", asize), []
            return Mem(None, None, 1, places[0], 4, asize), []
        disp_bytes = rng.choice([0, 1, 1, 4])
        disp = 0
        if disp_bytes == 1:
            disp = rng.choice([-128, 127, -1, rng.below(256) - 128])
        elif disp_bytes == 4:
            disp = rng.choice([-(1 << 31), (1 << 31) - 1, signed(rng.next(), 32),
                               signed(rng.next(), 32)])
        kind = rng.below(6)
        scale = rng.choice([1, 2, 4, 8])
        indexes = [n for n in numbers if n != RSP]
        if kind < 3:
            base = rng.choice(numbers)
            index = None
            scale = 1
        elif kind < 5:
            base, index = rng.choice(numbers), rng.choice(indexes)
        else:
            base, index, disp_bytes = None, rng.choice(indexes), 4
            disp = signed(rng.next(), 32) & ~7 | places[0] & (scale - 1)
            if any((p - disp) % scale for p in places):
                index, base, scale = None, index, 1
        if base is not None and base & 7 == 5 and disp_bytes == 0:
            disp_bytes, disp = 1, 0
        return self.solve(Mem(base, index, scale, disp, disp_bytes, asize), places)

    def solve(self, m, places):
        """Register values with which `m` reaches each of `places`."""
        rng = self.rng
        bits = m.asize
        junk = (lambda: rng.next() << bits & M64) if bits < 64 else (lambda: 0)
        rest = [truncate(p - m.disp, bits) for p in places]
        if m.base is None and m.index is None:
            return m, []
        if m.base is None:
            shift = m.scale.bit_length() - 1
            assert all(r % m.scale == 0 for r in rest)
            return m, [(m.index, [junk() | r >> shift | truncate(rng.next() << (bits - shift), bits)
                                  for r in rest])]
        if m.index is None:
            return m, [(m.base, [junk() | r for r in rest])]
        if m.base == m.index:
            if m.scale == 1:
                if any(r & 1 for r in rest):
                    # Twice a register is even.
                    if m.disp_bytes == 0:
                        m.disp_bytes = 1
                    m.disp ^= 1
                    rest = [truncate(p - m.disp, bits) for p in places]
                    assert not any(r & 1 for r in rest)
                return m, [(m.base, [junk() | r >> 1 | (rng.below(2) << (bits - 1))
                                     for r in rest])]
            inverse = pow(1 + m.scale, -1, 1 << bits)
            return m, [(m.base, [junk() | truncate(r * inverse, bits) for r in rest])]
        index = self.integer(64)
        return m, [(m.base, [junk() | truncate(r - index * m.scale, bits) for r in rest]),
                   (m.index, [index])]

    def places(self, mode, size, faults=True):
        """Mostly one place; one form in four has a last row out of eight that faults."""
        at = self.place(size)
        if not faults or self.rng.chance(3, 4):
            return [at]
        bad = [SCRATCH + SCRATCH_BYTES - self.rng.below(size) if size > 1
               else SCRATCH + SCRATCH_BYTES, SCRATCH - self.rng.below(size + 1) - 1, 0x10000]
        if mode == MODE64:
            bad += [self.rng.choice(NONCANONICAL)]
        bad = self.rng.choice(bad)
        # The solver wants one parity.
        return [at] * 7 + [bad if (bad ^ at) & 1 == 0 else bad ^ 1]

    def flush_places(self, size):
        """One row in eight ends with the last byte that can be read: what reads more faults."""
        end = SCRATCH + SCRATCH_BYTES - size
        at = self.place(size) & ~1 | end & 1
        return [at, end] + [at] * 6

    def memory_form(self, mode, make, size, rows, *, operands=(), avoid=(), low=False,
                    places=None, asize=None, cell_bytes=None, stack=True, faults=True):
        """A form whose memory operand has an input of its own. `make` turns the Mem into code.
        Returns the form and the target of the operand's (first) cell."""
        if places is None:
            places = self.places(mode, size, faults)
        low = low or any(isinstance(o, Reg) and o.high for o in operands)
        for _ in range(100):
            # The register operand as the base too, now and then.
            taken = set(avoid)
            if not self.rng.chance(1, 8):
                taken |= {o.target for o in operands if isinstance(o, Reg)}
            m, columns = self.address(mode, places, taken, low, asize, stack)
            if len(places) == 1 or all((p ^ places[0]) & 1 == 0 for p in places) or \
                    m.base != m.index:
                break
        form = self.new(mode, self.fix(m, make), rows, operands)
        target = None
        for offset in range(0, cell_bytes or size, 8):
            cell = form.cell(places[0] + offset, min(8, (cell_bytes or size) - offset))
            target = cell if target is None else target
        form.address_columns = columns
        for register, values in columns:
            form.set(register, values)
        return form, target

    def fix(self, m, make):
        """The code, with a rip-relative displacement counted from its end."""
        if m.disp_bytes != "rip":
            return make(m)
        place = m.disp
        length = len(make(m))
        m.disp = place - (CODE_BASE + length)
        return make(m)

    def put(self, form, operand, values, stride=1):
        """Inputs for a register or a cell. An address register keeps its value."""
        if isinstance(operand, Reg):
            form.operand(operand, values, stride)
            for register, addresses in getattr(form, "address_columns", ()):
                if register == operand.target:
                    form.set(register, addresses)
        else:
            form.set(operand, values, stride)

    def modrm(self, mode, bits, opcode, *, reg=None, reg_bits=None, rm_bits=None, imm=b"",
              regs=2, mems=2, rows=8, undefined=0, lock=False, prefix=b"", w=None, avoid=(),
              setup=None, mem_bytes=None, faults=True, operand_avoid=()):
        """Forms of an instruction with a ModRM byte: `regs` with a register operand and `mems`
        with memory. `reg` is an opcode extension, or None for a register of `reg_bits`. The first
        register form has the same register twice. `setup(form, reg, rm)` adds inputs."""
        reg_bits = reg_bits or bits
        rm_bits = rm_bits or bits
        byte = 8 if 8 in (rm_bits, reg_bits if reg is None else 0) else bits
        made = []
        for n in range(regs + mems):
            rex = self.style(mode, byte, n)
            second = self.reg(mode, reg_bits, rex, operand_avoid) if reg is None else reg
            immediate = imm(n) if callable(imm) else imm
            encode = dict(imm=immediate, lock=lock, prefix=prefix, w=w,
                          rex=rex and byte == 8)
            if n < regs:
                first = self.reg(mode, rm_bits, rex, operand_avoid)
                if n == 0 and reg is None and rm_bits == reg_bits:
                    first = second
                form = self.new(mode, insn(mode, bits, opcode, second, first, **encode), rows,
                                (first, second))
                target = first
            else:
                size = mem_bytes or rm_bits // 8
                form, target = self.memory_form(
                    mode, lambda m: insn(mode, bits, opcode, second, m, **encode), size, rows,
                    operands=(second,), avoid=avoid,
                    low=byte == 8 and not rex and mode == MODE64, faults=faults,
                    places=self.flush_places(size) if n == regs and faults else None)
            if setup:
                setup(form, second, target)
            form.leave_undefined(undefined(form, second, target) if callable(undefined)
                                 else undefined)
            made.append(form)
        return made

    def fixed(self, mode, code, rows, undefined=0):
        return self.new(mode, code, rows).leave_undefined(undefined)


def always_undefined(mnemonic, bits=64):
    return undefined_flags(mnemonic, bits=bits)


def pairs(bits):
    """Two columns with every pair of boundary values."""
    values = boundaries(bits)
    return values, len(values)


# The groups


@group
def alu(g):
    """add or adc sbb and sub xor cmp test, in every encoding."""
    for mode in MODES:
        for number, mnemonic in enumerate(ALU):
            undefined = always_undefined(mnemonic)
            for bits in widths(mode):
                for direction in (0, 2):
                    g.modrm(mode, bits, op([number << 3 | direction | 1], bits), regs=4,
                            mems=3, rows=8, undefined=undefined)
                immediates = min(bits, 32)
                g.modrm(mode, bits, op([0x81], bits), reg=number, regs=5, mems=3, rows=6,
                        imm=lambda n: imm_bytes(g.immediate(immediates, n), immediates),
                        undefined=undefined)
                if bits > 8:
                    g.modrm(mode, bits, b"\x83", reg=number, regs=4, mems=3, rows=6,
                            imm=lambda n: imm_bytes(g.immediate(8, n), 8), undefined=undefined)
                elif mode == MODE32:
                    g.modrm(mode, bits, b"\x82", reg=number, regs=2, mems=1, rows=6,
                            imm=lambda n: imm_bytes(g.immediate(8, n), 8), undefined=undefined)
                for n in range(4):
                    imm = imm_bytes(g.immediate(immediates, 7 - n), immediates)
                    g.fixed(mode, insn(mode, bits, op([number << 3 | 5], bits), imm=imm), 6,
                            undefined)
        undefined = always_undefined("test")
        for bits in widths(mode):
            immediates = min(bits, 32)
            g.modrm(mode, bits, op([0x85], bits), regs=4, mems=3, rows=8, undefined=undefined)
            for extension in (0, 1):
                g.modrm(mode, bits, op([0xF7], bits), reg=extension, regs=4, mems=2, rows=6,
                        imm=lambda n: imm_bytes(g.immediate(immediates, n), immediates),
                        undefined=undefined)
            for n in range(4):
                g.fixed(mode, insn(mode, bits, op([0xA9], bits),
                                   imm=imm_bytes(g.immediate(immediates, 7 - n), immediates)), 6,
                        undefined)


@group
def alu_boundaries(g):
    """The two-operand instructions on every pair of boundary values."""
    for number, mnemonic in enumerate(ALU):
        for bits in widths(MODE64):
            values, count = pairs(bits)
            for carry in (0, CF) if mnemonic in ("adc", "sbb") else (None,):
                a = g.reg(MODE64, bits)
                b = g.reg(MODE64, bits, avoid=(a.target,))
                form = g.new(MODE64, insn(MODE64, bits, op([number << 3 | 1], bits), b, a),
                             count * count, (a, b))
                form.leave_undefined(always_undefined(mnemonic))
                form.operand(a, values, count).operand(b, values)
                if carry is not None:
                    form.set(RFLAGS, [carry])


@group
def unary(g):
    """inc dec not neg, and the one-byte inc and dec of 32-bit code."""
    for mode in MODES:
        for bits in widths(mode):
            for opcode, extension in ((0xFF, 0), (0xFF, 1), (0xF7, 2), (0xF7, 3)):
                def setup(form, _reg, rm):
                    g.put(form, rm, boundaries(bits) + [g.integer(bits) for _ in range(5)])
                g.modrm(mode, bits, op([opcode], bits), reg=extension, regs=3, mems=3, rows=16,
                        setup=setup)
    for opcode in range(0x40, 0x50):
        for bits in (16, 32):
            g.fixed(MODE32, insn(MODE32, bits, bytes([opcode])), 8).set(RSP, STACK_POINTERS)


@group
def register_numbers(g):
    """Every pair of register numbers, for one instruction that reads and writes both widths."""
    for mode in MODES:
        count = 16 if mode == MODE64 else 8
        for bits in widths(mode):
            for rex in (False, True) if bits == 8 and mode == MODE64 else (False,):
                for a in range(8 if bits == 8 and not rex else count):
                    for b in range(8 if bits == 8 and not rex else count):
                        operands = Reg(a, bits, rex), Reg(b, bits, rex)
                        code = insn(mode, bits, op([0x01], bits), *operands, rex=rex)
                        g.new(mode, code, 1, operands)


@group
def shifts(g):
    """Shifts and rotates by 1, by cl and by an immediate, every count from 0 to 255."""
    def undefined_for(mnemonic, bits):
        masked = 63 if bits == 64 else 31
        known = {}

        def by_count(count):
            count &= masked
            if count not in known:
                known[count] = undefined_flags(mnemonic, bits=bits, count=count)
            return known[count]
        return by_count

    for mode in MODES:
        for extension, mnemonic in enumerate(SHIFTS):
            for bits in widths(mode):
                by_count = undefined_for(mnemonic, bits)
                g.modrm(mode, bits, op([0xD1], bits), reg=extension, regs=2, mems=2, rows=8,
                        undefined=by_count(1))

                def by_cl(form, _reg, _rm):
                    return lambda row: by_count(form.value(RCX, row))
                # The whole byte in 64-bit code; 32-bit code decodes the same count.
                counts = [n if n < 128 else n - 256 for n in range(256)]
                form = g.modrm(mode, bits, op([0xD3], bits), reg=extension, regs=1, mems=0,
                               rows=256 if mode == MODE64 else 72, operand_avoid=(RCX,),
                               setup=lambda form, _reg, _rm: form.set(RCX, counts))[0]
                form.leave_undefined(by_cl(form, None, None))
                g.modrm(mode, bits, op([0xD3], bits), reg=extension, regs=3, mems=3, rows=12,
                        undefined=by_cl)
                limit = bits + 8 if mode == MODE64 else 34
                for count in [*range(limit), 63, 64, 65, 127, 128, 255]:
                    memory = g.rng.chance(1, 4)
                    g.modrm(mode, bits, op([0xC1], bits), reg=extension, regs=not memory,
                            mems=int(memory), rows=2, imm=bytes([count]),
                            undefined=by_count(count))


@group
def double_shifts(g):
    """shld and shrd."""
    for mode in MODES:
        for mnemonic, opcode in (("shld", 0xA4), ("shrd", 0xAC)):
            for bits in widths(mode, False):
                def undefined_at(count):
                    count &= 63 if bits == 64 else 31
                    flags = undefined_flags(mnemonic, bits=bits, count=count)
                    # A 16-bit operand and a count above 16: the result is undefined too.
                    return flags | (RESULTS if count > bits else 0)

                def by_cl(form, _reg, _rm):
                    return lambda row: undefined_at(form.value(RCX, row))
                for count in [*range(bits + 4), 127, 128, 255]:
                    memory = g.rng.chance(1, 4)
                    g.modrm(mode, bits, bytes([0x0F, opcode]), regs=2 * (not memory),
                            mems=int(memory), rows=2, imm=bytes([count]),
                            undefined=undefined_at(count))
                g.modrm(mode, bits, bytes([0x0F, opcode + 1]), regs=2, mems=1, rows=72,
                        operand_avoid=(RCX,), avoid=(RCX,), undefined=by_cl,
                        setup=lambda form, _reg, _rm: form.set(RCX, range(256)))
                g.modrm(mode, bits, bytes([0x0F, opcode + 1]), regs=3, mems=3, rows=10,
                        undefined=by_cl)


@group
def bit_tests(g):
    """bt bts btr btc: a register's bit, and a bit string in memory that reaches far outside the
    operand."""
    names = {4: "bt", 5: "bts", 6: "btr", 7: "btc"}
    undefined = always_undefined("bt")
    for mode in MODES:
        for extension in names:
            for bits in widths(mode, False):
                opcode = bytes([0x0F, 0x83 | extension << 3])
                g.modrm(mode, bits, opcode, regs=4, mems=0, rows=12, undefined=undefined)
                for count in [0, 1, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 128, 255]:
                    memory = g.rng.chance(1, 2)
                    g.modrm(mode, bits, b"\x0f\xba", reg=extension, regs=not memory,
                            mems=int(memory), rows=2, imm=bytes([count]), undefined=undefined)
                for n in range(6):
                    bit_string(g, mode, bits, opcode, undefined, far=n >= 3)


def bit_string(g, mode, bits, opcode, undefined, far, lock=False):
    """bt [base + disp], reg: with `far` offsets the base makes up for it."""
    rng = g.rng
    index = g.reg(mode, bits, avoid=(RSP,))
    size = bits // 8
    asize = 64 if mode == MODE64 else 32
    base = rng.choice([n for n in range(16 if mode == MODE64 else 8)
                       if n != index.number and n & 7 != 5])
    disp = signed(rng.next(), 32) if rng.chance(1, 2) else 0
    bases, offsets = [], []
    middle = SCRATCH + SCRATCH_BYTES // 2
    for _ in range(12):
        if far:
            offset = signed(g.integer(bits), bits)
        else:
            reach = min(1 << (bits - 1), 8 * 0x7000)
            offset = rng.below(2 * reach) - reach
        place = middle + rng.below(0x800) & (~(size - 1) if rng.chance(1, 2) else M64)
        start = place - (offset >> {16: 4, 32: 5, 64: 6}[bits]) * size if far else place
        bases.append(truncate(start - disp, asize))
        offsets.append(offset)
    m = Mem(base, None, 1, disp, 4 if disp else 0, asize)
    form = g.new(mode, insn(mode, bits, opcode, index, m, lock=lock), 12)
    form.leave_undefined(undefined)
    form.set(base, bases)
    form.operand(index, offsets)


@group
def bit_scans(g):
    """bsf bsr tzcnt lzcnt popcnt."""
    names = [(b"", 0xBC, "bsf"), (b"", 0xBD, "bsr"), (b"\xf3", 0xBC, "tzcnt"),
             (b"\xf3", 0xBD, "lzcnt"), (b"\xf3", 0xB8, "popcnt")]
    for mode in MODES:
        for prefix, opcode, mnemonic in names:
            for bits in widths(mode, False):
                def undefined(form, _reg, rm):
                    target = rm.target if isinstance(rm, Reg) else rm

                    def at(row):
                        source = truncate(form.value(target, row), bits)
                        flags = undefined_flags(mnemonic, bits=bits, b=source)
                        # The destination, which only the APM says is left alone.
                        none = mnemonic in ("bsf", "bsr") and source == 0
                        return flags | (RESULTS if none else 0)
                    return at

                def setup(form, _reg, rm):
                    ones = [1 << n for n in range(bits)]
                    g.put(form, rm, [0, *ones, *[truncate(M64 << n, bits) for n in range(bits)]]
                          if form.rows > g.rows(16) else [0, *(g.integer(bits) for _ in range(15))])
                # mandatory prefixes come after 66
                code = dict(prefix=prefix)
                g.modrm(mode, bits, bytes([0x0F, opcode]), regs=2, mems=0, rows=2 * bits + 1,
                        undefined=undefined, setup=setup, faults=False, **code)
                g.modrm(mode, bits, bytes([0x0F, opcode]), regs=2, mems=4, rows=16,
                        undefined=undefined, setup=setup, faults=False, **code)


@group
def multiply(g):
    """mul and imul with one, two and three operands."""
    for mode in MODES:
        for bits in widths(mode):
            values, count = pairs(bits)
            for extension, mnemonic in ((4, "mul"), (5, "imul")):
                undefined = always_undefined(mnemonic)
                g.modrm(mode, bits, op([0xF7], bits), reg=extension, regs=5, mems=4, rows=14,
                        undefined=undefined)
                rm = g.reg(mode, bits, avoid=(RAX, RSP))
                form = g.new(mode, insn(mode, bits, op([0xF7], bits), extension, rm),
                             count * count if mode == MODE64 else 60)
                form.leave_undefined(undefined)
                form.set(RAX, values, count)
                form.operand(rm, values)
            if bits == 8:
                continue
            undefined = always_undefined("imul")
            g.modrm(mode, bits, b"\x0f\xaf", regs=5, mems=4, rows=14, undefined=undefined)
            for opcode, size in ((0x69, min(bits, 32)), (0x6B, 8)):
                g.modrm(mode, bits, bytes([opcode]), regs=7, mems=4, rows=8, undefined=undefined,
                        imm=lambda n: imm_bytes(g.immediate(size, n), size))


def dividends(g, bits, is_signed, count):
    """(high half, low half, divisor) around the quotients that fit and the ones that do not."""
    rng = g.rng
    out = []
    low, high = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if is_signed else (0, (1 << bits) - 1)
    for n in range(count):
        divisor = 0
        if n % 16:
            divisor = rng.choice([1, 2, 3, high, high - 1, low + 1, g.integer(bits) or 1,
                                  g.integer(bits // 2) or 1])
            if is_signed:
                divisor = signed(divisor, bits) or 1
                if rng.chance(1, 2):
                    divisor = signed(-divisor, bits)
            else:
                divisor = truncate(divisor, bits) or 1
        quotient = rng.choice([high, high, high + 1, low, low - 1, 0, 1, high - 1,
                               signed(rng.next(), bits) if is_signed else truncate(rng.next(), bits)])
        rest = rng.choice([0, abs(divisor) - 1, rng.below(abs(divisor) or 1)])
        dividend = quotient * divisor
        if is_signed and dividend < 0:
            rest = -rest
        dividend = truncate(dividend + rest, 2 * bits)
        out.append((dividend >> bits, truncate(dividend, bits), truncate(divisor, bits)))
    return out


@group
def divide(g):
    """div and idiv at and past the point where the quotient does not fit."""
    for mode in MODES:
        for bits in widths(mode):
            for extension, mnemonic in ((6, "div"), (7, "idiv")):
                def setup(form, _reg, rm):
                    if isinstance(rm, Reg) and rm.target in (RAX, RDX):
                        return
                    cases = dividends(g, bits, mnemonic == "idiv", g.rows(48))
                    junk = [g.rng.next() for _ in cases]
                    if bits == 8:
                        form.set(RAX, [j & ~0xFFFF | hi << 8 | lo
                                       for j, (hi, lo, _d) in zip(junk, cases)])
                    else:
                        keep = M64 << bits
                        form.set(RAX, [j & keep | c[1] for j, c in zip(junk, cases)])
                        form.set(RDX, [j >> 7 & keep | c[0] for j, c in zip(junk, cases)])
                    g.put(form, rm, [c[2] for c in cases])
                g.modrm(mode, bits, op([0xF7], bits), reg=extension, regs=5, mems=5, rows=48,
                        undefined=always_undefined(mnemonic), setup=setup, avoid=(RAX, RDX),
                        faults=False)
                for number in (RAX, RDX):
                    code = insn(mode, bits, op([0xF7], bits), extension, Reg(number, bits))
                    g.fixed(mode, code, 16, always_undefined(mnemonic))


@group
def decimal(g):
    """daa das aaa aas aam aad and the undocumented salc, in 32-bit code."""
    values = [n for n in range(256) if n & 15 in (0, 4, 5, 8, 9, 10, 15) or n in (0x99, 0x9A)]
    for opcode, mnemonic in ((0x27, "daa"), (0x2F, "das"), (0x37, "aaa"), (0x3F, "aas")):
        for flags in (0, CF, AF, CF | AF):
            form = g.fixed(MODE32, bytes([opcode]), len(values), always_undefined(mnemonic))
            junk = [g.rng.next() & 0xFFFFFF00 for _ in values]
            form.set(RAX, [j | v for j, v in zip(junk, values)]).set(RFLAGS, [flags])
    for opcode, mnemonic in ((0xD4, "aam"), (0xD5, "aad")):
        for base in range(256):
            g.fixed(MODE32, bytes([opcode, base]), 3 if base != 10 else 64,
                    always_undefined(mnemonic))
    g.fixed(MODE32, b"\xd6", 16)


@group
def conditions(g):
    """cmov, setcc and jcc for every condition and every value of the flags."""
    for mode in MODES:
        for condition in CONDITIONS:
            def setup(form, _reg, _rm):
                form.set(RFLAGS, FLAG_COMBINATIONS)
            for bits in widths(mode, False):
                g.modrm(mode, bits, bytes([0x0F, 0x40 | condition]), regs=2, mems=1, rows=32,
                        setup=setup)
            g.modrm(mode, 8, bytes([0x0F, 0x90 | condition]), reg=0, regs=2, mems=1, rows=32,
                    setup=setup)
            for code in (bytes([0x70 | condition, 0x10]), bytes([0x70 | condition, 0x80]),
                         bytes([0x0F, 0x80 | condition]) + struct.pack("<i", 0x1234),
                         bytes([0x0F, 0x80 | condition]) + struct.pack("<i", -0x200)):
                g.fixed(mode, code, 32).set(RFLAGS, FLAG_COMBINATIONS)


@group
def moves(g):
    """mov in every encoding, movzx movsx movsxd movbe bswap movnti cbw and cwd."""
    for mode in MODES:
        for bits in widths(mode):
            for opcode in (0x89, 0x8B):
                g.modrm(mode, bits, op([opcode], bits), regs=5, mems=8, rows=4)
            size = min(bits, 32)
            g.modrm(mode, bits, op([0xC7], bits), reg=0, regs=5, mems=5, rows=3,
                    imm=lambda n: imm_bytes(g.immediate(size, n), size))
            for number in range(16 if mode == MODE64 else 8):
                for rex in (False, True) if mode == MODE64 and bits == 8 else (False,):
                    register = Reg(number, bits, rex)
                    if register.number > 7 and bits == 8 and not rex:
                        continue
                    # B0+r and B8+r take REX.B for the register.
                    base = 0xB0 if bits == 8 else 0xB8
                    legacy = b"\x66" if bits == 16 else b""
                    prefix = 0x40 | (bits == 64) << 3 | number >> 3
                    code = legacy + (bytes([prefix]) if prefix != 0x40 or rex else b"")
                    code += bytes([base | number & 7]) + imm_bytes(g.integer(bits), bits)
                    g.new(mode, code, 2, (register,))
        for bits in widths(mode, False):
            for source in (8, 16):
                for opcode in (0xB6, 0xBE):
                    g.modrm(mode, bits, op([0x0F, opcode | 1], source), rm_bits=source, regs=4,
                            mems=4, rows=5)
            for opcode in (0xF0, 0xF1):
                g.modrm(mode, bits, bytes([0x0F, 0x38, opcode]), regs=0, mems=6, rows=5)
            g.fixed(mode, insn(mode, bits, b"\x98"), 16)
            g.fixed(mode, insn(mode, bits, b"\x99"), 16)
            if bits > 16:
                g.modrm(mode, bits, b"\x0f\xc3", regs=0, mems=5, rows=5)
            for number in range(16 if mode == MODE64 else 8):
                prefix = 0x40 | (bits == 64) << 3 | number >> 3
                code = (b"\x66" if bits == 16 else b"") + (
                    bytes([prefix]) if prefix != 0x40 else b"") + bytes([0x0F, 0xC8 | number & 7])
                g.new(mode, code, 4, (Reg(number, bits),)).leave_undefined(
                    RESULTS if bits == 16 else 0)
        if mode == MODE64:
            for bits in (16, 32, 64):
                g.modrm(mode, bits, b"\x63", rm_bits=16 if bits == 16 else 32, regs=6, mems=6,
                        rows=6)


@group
def direct_stores(g):
    """movdiri."""
    for mode in MODES:
        for bits in widths(mode, False)[1:]:
            for form in g.modrm(mode, bits, b"\x0f\x38\xf9", regs=0, mems=5, rows=5):
                form.needs = "movdiri"


@group
def absolute_moves(g):
    """mov between the accumulator and an address in the instruction."""
    for mode in MODES:
        for bits in widths(mode):
            for asize in (64, 32) if mode == MODE64 else (32, 16):
                for store in (0, 2):
                    for n in range(4):
                        place = g.place(bits // 8)
                        if n == 3:
                            place = SCRATCH + SCRATCH_BYTES - 1 + (bits == 8)
                        legacy = b"\x67" if asize == (32 if mode == MODE64 else 16) else b""
                        code = legacy + insn(mode, bits, op([0xA1 | store], bits),
                                             imm=imm_bytes(place, asize))
                        form = g.fixed(mode, code, 4)
                        if asize != 16 and n != 3:
                            form.cell(place, bits // 8)


ADDRESS_DISPLACEMENTS = [(0, 0), (1, -128), (1, 0x35), (4, -0x12345678), (4, 0x7FFFFFFF)]


def every_address(mode, asize):
    """Every base, index, scale and displacement size, with the encodings that need a SIB byte or
    have no base."""
    if asize == 16:
        from integer_encode import BASES16
        for base, index in BASES16:
            for size, disp in ((0, 0), (1, -128), (2, 0x4321), (2, -2)):
                if size or (base, index) != (RBP, None):
                    yield Mem(base, index, 1, disp, size, 16)
        yield Mem(None, None, 1, 0x1234, 2, 16)
        return
    registers = range(16 if mode == MODE64 else 8)
    yield Mem(None, None, 1, 0x12345678, 4, asize)
    yield Mem(None, None, 1, -0x12345678, 4, asize)
    if mode == MODE64:
        yield Mem(None, None, 1, 0x12345678, "rip", asize)
        yield Mem(None, None, 1, -0x7FFFFFFF, "rip", asize)
    for index in [None, *(n for n in registers if n != RSP)]:
        for scale in (1, 2, 4, 8):
            for base in [None, *registers]:
                if base is None and index is None:
                    continue
                for size, disp in ADDRESS_DISPLACEMENTS:
                    if size == 0 and base is not None and base & 7 == 5:
                        continue
                    if base is None and size != 4:
                        continue
                    # An absent index has four encodings too, of which scale 1 needs no SIB byte.
                    yield Mem(base, index, scale, disp, size, asize)


@group
def addresses(g):
    """lea of every addressing form, at both address sizes."""
    for mode, asize, bits, rows in ((MODE64, 64, 64, 2), (MODE64, 32, 64, 1), (MODE32, 32, 32, 1),
                                    (MODE32, 16, 32, 4)):
        for n, m in enumerate(every_address(mode, asize)):
            if asize != 16 and g.scale == 1 and asize != 64 and n % 2:
                continue
            register = g.reg(mode, bits, avoid=(RSP,))
            form = g.new(mode, insn(mode, bits, b"\x8d", register, m), rows)
            if RSP in (m.base, m.index):
                form.set(RSP, STACK_POINTERS[1:])


@group
def lea(g):
    """lea at every operand size: the address is cut or extended to it."""
    for mode in MODES:
        for bits in widths(mode, False):
            for asize in (64, 32) if mode == MODE64 else (32, 16):
                forms = list(every_address(mode, asize))
                for _ in range(24):
                    m = g.rng.choice(forms)
                    register = g.reg(mode, bits, avoid=(RSP,))
                    g.new(mode, insn(mode, bits, b"\x8d", register, m), 6)


@group
def loads(g):
    """A load through every addressing form, with registers that make it reach memory."""
    for mode, asize in ((MODE64, 64), (MODE64, 32), (MODE32, 32)):
        for n, m in enumerate(every_address(mode, asize)):
            if g.scale == 1 and n % (2 if asize == 64 else 4):
                continue
            place = g.place(4)
            if m.index is None and m.base is None:
                m.disp = place
                place_columns = []
            elif m.base is None:
                place += (m.disp - place) % m.scale
                m, place_columns = g.solve(m, [place])
            else:
                if m.base == m.index and m.scale == 1:
                    place += (m.disp - place) & 1
                m, place_columns = g.solve(m, [place])
            register = g.reg(mode, 32, avoid=(RSP,))
            code = g.fix(m, lambda m: insn(mode, 32, b"\x8b", register, m))
            form = g.new(mode, code, 1)
            for target, values in place_columns:
                form.set(target, values)
    # 16-bit addresses in 32-bit code: nothing is mapped there, so the fault tells the address.
    for m in every_address(MODE32, 16):
        register = g.reg(MODE32, 32, avoid=(RSP,))
        g.new(MODE32, insn(MODE32, 32, b"\x8b", register, m), 3)


@group
def exchange(g):
    """xchg xadd cmpxchg, whose registers and memory are both results."""
    for mode in MODES:
        for bits in widths(mode):
            g.modrm(mode, bits, op([0x87], bits), regs=6, mems=5, rows=6)
            g.modrm(mode, bits, op([0x0F, 0xC1], bits), regs=6, mems=5, rows=10)

            def setup(form, _reg, rm):
                if isinstance(rm, Reg) and rm.target == RAX:
                    return
                values = [g.integer(bits) for _ in range(12)]
                other = [v if n % 2 else truncate(v + g.rng.choice([1, -1, 1 << (bits - 1)]), bits)
                         for n, v in enumerate(values)]
                form.set(RAX, Reg(RAX, bits).place(values))
                g.put(form, rm, other)
            g.modrm(mode, bits, op([0x0F, 0xB1], bits), regs=6, mems=6, rows=12, setup=setup,
                    avoid=(RAX,))
            if bits > 8:
                for number in range(16 if mode == MODE64 else 8):
                    prefix = 0x40 | (bits == 64) << 3 | number >> 3
                    code = (b"\x66" if bits == 16 else b"") + (
                        bytes([prefix]) if prefix != 0x40 else b"") + bytes([0x90 | number & 7])
                    g.new(mode, code, 3, (Reg(number, bits),))


@group
def exchange_wide(g):
    """cmpxchg8b and cmpxchg16b: equal, different, and misaligned."""
    for mode in MODES:
        for bits in (32, 64) if mode == MODE64 else (32,):
            for n in range(24):
                size = bits // 4
                place = g.place(size) & ~15
                if n % 6 == 5:
                    place += g.rng.below(15) + 1
                lock = n % 3 == 0
                form, cell = g.memory_form(
                    mode, lambda m: insn(mode, bits, b"\x0f\xc7", 1, m, lock=lock), size, 12,
                    places=[place], avoid=(RAX, RDX, RBX, RCX))
                low = [g.integer(bits) for _ in range(12)]
                high = [g.integer(bits) for _ in range(12)]
                form.set(RAX, Reg(RAX, bits).place(low)).set(RDX, Reg(RDX, bits).place(high))
                same = [low[k] ^ (k % 4 == 1) for k in range(12)]
                other = [high[k] ^ (k % 4 == 2) for k in range(12)]
                if bits == 32:
                    form.set(cell, [a | b << 32 for a, b in zip(same, other)])
                else:
                    form.set(cell, same).set(cell + 1, other)


@group
def carries(g):
    """adcx and adox, which each have a carry of their own."""
    for mode in MODES:
        for bits in (32, 64) if mode == MODE64 else (32,):
            for prefix in (b"\x66", b"\xf3"):
                g.modrm(mode, bits, b"\x0f\x38\xf6", prefix=prefix, regs=6, mems=5, rows=20)


@group
def chain(g):
    """Multiply-and-add steps as big-number code has them: mulx, adcx, adox, and adc after them."""
    for n in range(48):
        mode = MODE64 if n % 4 else MODE32
        bits = 64 if mode == MODE64 else 32
        code = b""
        for _ in range(3 + g.rng.below(4)):
            a, b, c = (g.reg(mode, bits, avoid=(RSP,)) for _ in range(3))
            pick = g.rng.below(4)
            if pick == 0:
                code += vex(mode, 2, 3, int(bits == 64), 0xF6, a.number, b.number, c)
            elif pick == 1:
                code += insn(mode, bits, b"\x0f\x38\xf6", a, b, prefix=b"\x66")
            elif pick == 2:
                code += insn(mode, bits, b"\x0f\x38\xf6", a, b, prefix=b"\xf3")
            else:
                code += insn(mode, bits, bytes([g.rng.choice([0x11, 0x19])]), a, b)
        g.new(mode, code, 16)


@group
def checksum(g):
    """crc32."""
    for mode in MODES:
        for bits in widths(mode):
            for destination in (32, 64) if bits in (8, 64) and mode == MODE64 else (32,):
                if bits == 64 and destination == 32:
                    continue
                g.modrm(mode, 16 if bits == 16 else 32,
                        bytes([0x0F, 0x38, 0xF0 | (bits != 8)]), reg_bits=32, rm_bits=bits,
                        prefix=b"\xf2", w=destination == 64, regs=6, mems=5, rows=14)


def vex_forms(g, mode, map_, pp, w, opcode, extension=None, rows=12, regs=3, mems=3, imm=None,
              undefined=0, setup=None, second=True):
    """A VEX instruction with a register, a second one in vvvv (unless not `second`) and r/m."""
    bits = 64 if w and mode == MODE64 else 32
    for n in range(regs + mems):
        a = extension if extension is not None else g.reg(mode, bits)
        v = g.reg(mode, bits) if second else None
        named = [o for o in (a, v) if isinstance(o, Reg)]
        number = a if extension is not None else a.number
        immediate = imm(n) if imm else b""
        vvvv = v.number if second else 0

        def make(rm):
            return vex(mode, map_, pp, w, opcode, number, vvvv, rm, immediate)
        if n < regs:
            rm = g.reg(mode, bits)
            if n == 0:
                rm = named[0]
            form = g.new(mode, make(rm), rows, (*named, rm))
        else:
            form, rm = g.memory_form(mode, make, bits // 8, rows, operands=named)
        if setup:
            setup(form, bits, a, v, rm)
        form.leave_undefined(undefined)


@group
def bmi(g):
    """andn bextr blsi blsmsk blsr bzhi mulx pdep pext rorx sarx shlx shrx."""
    controls = [0, 1, 7, 8, 31, 32, 33, 63, 64, 65, 127, 128, 255, 0x100, 0x1FF, 0xFFFFFF00]
    bextr_controls = [start | length << 8 for start in (0, 1, 31, 32, 63, 64, 255)
                      for length in (0, 1, 8, 31, 32, 63, 64, 255)]
    for mode in MODES:
        for w in (0, 1):
            vex_forms(g, mode, 2, 0, w, 0xF2, undefined=always_undefined("andn"), rows=14)
            for extension, mnemonic in ((1, "blsr"), (2, "blsmsk"), (3, "blsi")):
                vex_forms(g, mode, 2, 0, w, 0xF3, extension=extension, rows=14,
                          undefined=always_undefined(mnemonic))

            def control(values):
                def setup(form, bits, _a, v, _rm):
                    g.put(form, v, values if bits == 64 else [value & M32 for value in values])
                return setup
            # The control is in vvvv for all of these.
            vex_forms(g, mode, 2, 0, w, 0xF7, undefined=always_undefined("bextr"), rows=56,
                      setup=control(bextr_controls))
            vex_forms(g, mode, 2, 0, w, 0xF7, undefined=always_undefined("bextr"), rows=8)
            vex_forms(g, mode, 2, 0, w, 0xF5, undefined=always_undefined("bzhi"), rows=80,
                      regs=2, mems=1, setup=control([*range(70), *controls]))
            for pp in (1, 2, 3):
                vex_forms(g, mode, 2, pp, w, 0xF7, rows=80, regs=2, mems=1,
                          setup=control([*range(70), *controls]))
                vex_forms(g, mode, 2, pp, w, 0xF7, rows=8)
            for pp in (2, 3):
                vex_forms(g, mode, 2, pp, w, 0xF5, rows=20, regs=4, mems=3)
            vex_forms(g, mode, 2, 3, w, 0xF6, rows=16, regs=5, mems=4)
            counts = [*range(66), 127, 128, 255]
            vex_forms(g, mode, 3, 3, w, 0xF0, rows=2, regs=len(counts), mems=8, second=False,
                      imm=lambda n: bytes([counts[n % len(counts)]]))


@group
def stack(g):
    """push and pop of every register, of memory and of immediates, pusha popa pushf popf enter
    and leave."""
    for mode in MODES:
        natural = 64 if mode == MODE64 else 32
        pointers = [STACK_TOP - 0x800, STACK_TOP + 0x7F1, STACK_TOP + 0x123, STACK_TOP]
        for bits in (16, natural):
            legacy = b"\x66" if bits == 16 else b""
            for number in range(16 if mode == MODE64 else 8):
                rex = b"\x41" if number > 7 else b""
                for opcode in (0x50, 0x58):
                    form = g.fixed(mode, legacy + rex + bytes([opcode | number & 7]), 4)
                    form.set(RSP, pointers)
            for size, opcode in ((8, 0x6A), (min(bits, 32), 0x68)):
                for n in range(6):
                    g.fixed(mode, legacy + bytes([opcode]) + imm_bytes(g.immediate(size, n), size),
                            2).set(RSP, pointers)
            for opcode, extension in ((b"\xff", 6), (b"\x8f", 0)):
                w = False  # 64 bits wide without REX.W
                for n in range(8):
                    form, _cell = g.memory_form(
                        mode, lambda m: insn(mode, bits, opcode, extension, m, w=w), bits // 8, 4,
                        avoid=(RSP,), stack=False)
                    register = g.reg(mode, bits, avoid=(RSP,))
                    form = g.fixed(mode, insn(mode, bits, opcode, extension, register, w=w), 3)
                # Through rsp itself: push reads its operand before rsp moves, pop after.
                for index in (None, RSI):
                    for size, disp in ((0, 0), (1, 0x18), (4, -0x40)):
                        m = Mem(RSP, index, 2 if index else 1, disp, size, natural)
                        form = g.fixed(mode, insn(mode, bits, opcode, extension, m, w=w), 4)
                        form.set(RSP, pointers).set(RSI, [0, 8, 0x10, -0x20])
            # At the edges of the stack's mapping and where no address can be.
            # Not across the end of 4 GiB in 32-bit code: whether that breaks a limit of 4 GiB is
            # the processor's choice (SDM vol. 3 6.3).
            edges = [STACK_END, STACK_END - 1, 0x7FF000, 0x7FF001, 0, 0x7FF004, STACK_END - 2]
            if mode == MODE64:
                edges += [0x800000000000, 0x7FFFFFFFFFFF, 0x8000000000000000, 0xFFFF7FFFFFFFFFFF]
            for code in (b"\x50", b"\x58", b"\x9c", b"\x9d", b"\x6a\xff", b"\xc9",
                         b"\xc8\x10\x00\x00"):
                form = g.fixed(mode, legacy + code, len(edges)).set(RSP, edges)
                if code == b"\xc9":
                    form.set(RBP, edges[1:] + edges[:1])
            if mode == MODE32:
                for code in (b"\x60", b"\x61"):
                    g.fixed(mode, legacy + code, 8).set(RSP, pointers)
                    form = g.fixed(mode, legacy + code, 8).set(RSP, [
                        STACK_END - 6, 0x7FF00A, STACK_END - 0x11, 0x7FF000, 0, 0x20, 0x7FF013,
                        STACK_END - 0x20])
                    if code == b"\x61":
                        # No manual says which registers popa has loaded when a later one faults.
                        form.leave_undefined(lambda row: RESULTS if STACK_END - bits
                                             < form.value(RSP, row) < STACK_END else 0)
            g.fixed(mode, legacy + b"\xc9", 6).set(RBP, [STACK_TOP + n for n in (0, -8, 8, 0x101)])
            for size in (0, 1, 8, 0x20, 0x7FF, 0x800, 0x1000, 0xFFFF):
                for level in (0, 1, 2, 3, 8, 30, 31, 32, 33, 255):
                    if g.scale == 1 and level > 3 and size not in (8, 0x7FF):
                        continue
                    code = legacy + b"\xc8" + struct.pack("<HB", size, level)
                    g.fixed(mode, code, 2).set(RBP, [SCRATCH + 0x3000, STACK_TOP + 0x107]) \
                        .set(RSP, [STACK_TOP + 0x400])


# popf in ring 3 changes these and nothing else.
POPF_BITS = [1 << n for n in range(22) if n != 8]


@group
def flags(g):
    """pushf popf sahf lahf clc stc cmc cld std, over the bits each may change."""
    for mode in MODES:
        for bits in (16, 64 if mode == MODE64 else 32):
            legacy = b"\x66" if bits == 16 else b""
            g.fixed(mode, legacy + b"\x9c", 64).set(
                RFLAGS, FLAG_COMBINATIONS + [f | AF | DF for f in FLAG_COMBINATIONS])
            form = g.fixed(mode, legacy + b"\x9d", 64).set(RSP, [STACK_TOP + 0x100])
            form.cell(STACK_TOP + 0x100, bits // 8, [
                0, 0x3FFEFF, *POPF_BITS, *[0x3FFEFF ^ bit for bit in POPF_BITS],
                *[g.rng.next() & ~0x100 for _ in range(20)]])
        for code in (b"\x9e", b"\x9f"):
            form = g.fixed(mode, code, 256 if code == b"\x9e" else 64)
            if code == b"\x9e":
                form.set(RAX, [n << 8 | 0x5A for n in range(256)])
        for code in (b"\xf8", b"\xf9", b"\xf5", b"\xfc", b"\xfd"):
            g.fixed(mode, code, 16).set(RFLAGS, [
                f | extra for f in (0, ARITH, CF, ARITH & ~CF) for extra in (0, DF)] * 2)


@group
def translate(g):
    """xlat."""
    for mode in MODES:
        natural = 64 if mode == MODE64 else 32
        for asize in (natural, natural // 2):
            legacy = b"\x67" if asize != natural else b""
            for _ in range(4):
                form = g.fixed(mode, legacy + b"\xd7", 16)
                if asize > 16:
                    form.set(RBX, [g.place(1) | (g.rng.next() << asize & M64) for _ in range(14)] +
                             [SCRATCH + SCRATCH_BYTES - 0x80, M32 >> 1])


@group
def control_flow(g):
    """jmp call ret loop and jcxz: every operand size and addressing form, and the targets."""
    # Everything in the code pages but the instruction is hlt.
    targets = [CODE_BASE + 0x40, CODE_PAGE, CODE_PAGE + CODE_BYTES - 1, CODE_BASE - 1,
               CODE_PAGE + 0x1FFF, CODE_PAGE + 0x2ABC]
    # Memory that is not executable, and none at all.
    bad = [SCRATCH + 0x123, CODE_PAGE + CODE_BYTES, CODE_PAGE - 1, 0x12345678]
    for mode in MODES:
        natural = 64 if mode == MODE64 else 32
        rels = [0, 5, 0x40, 0x7F, -0x40, -0x80]
        far = rels + [0x1000, 0x3000, -0x150, -0x200, 0x3DFF, 0x3E00, -0x1000]
        for rel in rels:
            g.fixed(mode, b"\xeb" + struct.pack("<b", rel), 2)
            for opcode in (0xE0, 0xE1, 0xE2, 0xE3):
                for prefix in (b"", b"\x67"):
                    counts = [0, 1, 2, M32, M32 + 1, M32 + 2, 1 << 63, M64, 0x10000, 0x10001,
                              0xFFFF0000, 0x100010000]
                    g.fixed(mode, prefix + bytes([opcode]) + struct.pack("<b", rel), 24).set(
                        RCX, counts).set(RFLAGS, [0, ZF, ARITH, ARITH & ~ZF, CF], 12)
        for rel in far:
            for opcode in (b"\xe9", b"\xe8"):
                g.fixed(mode, opcode + struct.pack("<i", rel), 2)
        for extension in (4, 2):
            for bits in (natural,) if mode == MODE64 else (32, 16):
                def setup(form, _reg, rm):
                    g.put(form, rm, targets + bad if bits > 16 else [*targets, 0, 0xFFFF])
                g.modrm(mode, bits, b"\xff", reg=extension, regs=0, mems=60, rows=10, w=False,
                        setup=setup, avoid=(RSP,))
                for number in range(16 if mode == MODE64 else 8):
                    register = Reg(number, bits)
                    code = insn(mode, bits, b"\xff", extension, register, w=False)
                    form = g.new(mode, code, 10)
                    if number != RSP:
                        form.operand(register, targets + bad)
                # Through rsp: the address is computed before the return address is pushed.
                for disp in (0, 8, -8):
                    m = Mem(RSP, None, 1, disp, 1, natural)
                    form = g.fixed(mode, insn(mode, bits, b"\xff", extension, m, w=False), 6)
                    form.set(RSP, [STACK_TOP - 0x100])
                    form.cell(STACK_TOP - 0x100 + disp, bits // 8, targets)
        for bits in (natural,) if mode == MODE64 else (32, 16):
            legacy = b"\x66" if bits == 16 else b""
            for pop in (None, 0, 1, 8, 0x10, 0x7FFF, 0x8000, 0xFFFF):
                code = b"\xc3" if pop is None else b"\xc2" + struct.pack("<H", pop)
                form = g.fixed(mode, legacy + code, 20 if pop is None else 10)
                form.set(RSP, [STACK_TOP + 0x205])
                form.cell(STACK_TOP + 0x205, bits // 8, targets + bad)
        # A stack that cannot be read or written.
        edges = [STACK_END, STACK_END - 3, 0x7FF000, 0x7FF00B, 0]
        if mode == MODE64:
            edges += [0x800000000000, 0x8000000000000000, 0x7FFFFFFFFFFD]
        for code in (b"\xc3", b"\xc2\x08\x00", b"\xe8\x40\x00\x00\x00", b"\xff\xd0"):
            form = g.fixed(mode, code, len(edges)).set(RSP, edges).set(RAX, targets)
            # Return addresses at the two places that can be read.
            form.cell(0x7FF000, 8, [targets[0]])
            form.cell(0x7FF00B, 8, [targets[0]])


STRINGS = [("movs", 0xA5), ("cmps", 0xA7), ("stos", 0xAB), ("lods", 0xAD), ("scas", 0xAF)]
ZEROS = SCRATCH + 0xF000
# A byte in them that is not.
MARKER = ZEROS + 0x900


@group
def strings(g):
    """movs cmps stos lods scas: prefixes, both directions, overlaps, counts of zero, and faults
    part way through."""
    rng = g.rng
    for mode in MODES:
        natural = 64 if mode == MODE64 else 32
        for name, opcode in STRINGS:
            for bits in widths(mode):
                size = bits // 8
                for prefix in (b"", b"\xf3", b"\xf2"):
                    if prefix == b"\xf2" and name not in ("cmps", "scas"):
                        continue
                    for asize in (natural, natural // 2):
                        if asize == 16 and prefix == b"\xf3":
                            # Nothing is mapped at a 16-bit address: one fault, or no iteration.
                            rows = 4
                        else:
                            rows = 24 if prefix else 6
                        for down in (0, DF):
                            code = prefix + (b"\x67" if asize != natural else b"") + insn(
                                mode, bits, op([opcode], bits))
                            form = g.fixed(mode, code, rows)
                            string_inputs(rng, form, name, size, down, asize, g.rows(rows))


REPEATS = b"\xf2\xf3"


def string_inputs(rng, form, name, size, down, asize, rows):
    """Pointers and counts, one of these a row: apart, overlapping by less than an element or by a
    few, the same, over zeros (which compare equal), and up to the end of the memory."""
    step = -size if down else size
    first, last = SCRATCH, SCRATCH + SCRATCH_BYTES
    si, di, cx, ax = [], [], [], []
    for n in range(rows):
        count = rng.choice([0, 1, 2, 3, 5, 8, 17])
        source = SCRATCH + 0x4000 + rng.below(0x1000)
        target = SCRATCH + 0x6000 + rng.below(0x1000)
        kind = n % 6
        if kind == 1:
            target = source + rng.choice([-1, 1, step, -step, 2 * size, -2 * size, size // 2 or 1])
        elif kind == 2:
            target = source
        elif kind == 3:
            source, target = ZEROS + 0x400 + rng.below(0x100), ZEROS + 0x600 + rng.below(0x100)
        elif kind == 4:
            # `whole` elements are left before the edge, and perhaps a part of one.
            whole, part = rng.below(4), rng.below(size)
            edge = first - size + whole * size + part if down else last - whole * size - part
            if rng.chance(1, 2) and name in ("movs", "cmps"):
                source = edge
                if name == "cmps":
                    target = edge if not down else target
            else:
                target = source = edge
            count = rng.choice([4, 7, 1 << 20, 1 << (asize - 1), (1 << asize) - 1])
        elif kind == 5 and name in ("cmps", "scas"):
            # Equal for a few elements, then the marker.
            source = ZEROS + 0x700
            target = MARKER - rng.below(5) * step - rng.below(size)
            count = 9
        junk = rng.next() << asize & M64 if asize < 64 else 0
        si.append(junk | truncate(source, asize))
        di.append(junk ^ junk >> 1 & ~((1 << asize) - 1) & M64 | truncate(target, asize))
        cx.append(junk | truncate(count, asize))
        ax.append(0 if kind == 5 else rng.choice([0, 0, M64, rng.next()]))
    form.cell(MARKER, 1, [0x5A])
    form.set(RSI, si).set(RDI, di).set(RCX, cx).set(RAX, ax)
    if form.mode == MODE64 and asize == 32 and form.code[0] in REPEATS:
        # Intel's processors cut the registers to 32 bits before the first element, so also when
        # there is none, or when it faults; AMD's as they advance them (KVM's emulator has the
        # same difference, in string_registers_quirk).
        used = [*([si] if name in ("movs", "cmps", "lods") else []),
                *([di] if name != "lods" else [])]

        def undefined(row):
            row %= rows
            inside = all(first <= places[row] & M32 <= last - size for places in used)
            return 0 if inside and cx[row] & M32 else STRING_UPPER_HALVES
        form.leave_undefined(undefined)
    # Only DF of the flags matters to the loop; the rest are the draw's.
    form.set(RFLAGS, [draw(form.seed, row, RFLAGS) | down for row in range(min(rows, 8))])


LOCKABLE = [(number, op_) for number, op_ in enumerate(ALU) if op_ != "cmp"]


@group
def lock(g):
    """LOCK on every instruction that takes it."""
    for mode in MODES:
        for bits in widths(mode):
            size = min(bits, 32)
            for number, mnemonic in LOCKABLE:
                undefined = always_undefined(mnemonic)
                g.modrm(mode, bits, op([number << 3 | 1], bits), regs=0, mems=3, rows=10,
                        lock=True, undefined=undefined)
                g.modrm(mode, bits, op([0x81], bits), reg=number, regs=0, mems=3, rows=6,
                        lock=True, undefined=undefined,
                        imm=lambda n: imm_bytes(g.integer(size), size))
                if bits > 8:
                    g.modrm(mode, bits, b"\x83", reg=number, regs=0, mems=3, rows=6, lock=True,
                            undefined=undefined, imm=lambda n: imm_bytes(g.integer(8), 8))
            for opcode, extension in ((0xFF, 0), (0xFF, 1), (0xF7, 2), (0xF7, 3)):
                g.modrm(mode, bits, op([opcode], bits), reg=extension, regs=0, mems=3, rows=10,
                        lock=True)
            g.modrm(mode, bits, op([0x87], bits), regs=0, mems=3, rows=8, lock=True)
            g.modrm(mode, bits, op([0x0F, 0xC1], bits), regs=0, mems=4, rows=10, lock=True)

            def setup(form, _reg, rm):
                values = [g.integer(bits) for _ in range(12)]
                form.set(RAX, Reg(RAX, bits).place(values))
                g.put(form, rm, [v ^ (n % 2) for n, v in enumerate(values)])
            g.modrm(mode, bits, op([0x0F, 0xB1], bits), regs=0, mems=4, rows=12, lock=True,
                    setup=setup, avoid=(RAX,))
            if bits == 8:
                continue
            undefined = always_undefined("bts")
            for extension in (5, 6, 7):
                opcode = bytes([0x0F, 0x83 | extension << 3])
                for n in range(4):
                    bit_string(g, mode, bits, opcode, undefined, far=n >= 2, lock=True)
                g.modrm(mode, bits, b"\x0f\xba", reg=extension, regs=0, mems=3, rows=5, lock=True,
                        undefined=undefined, imm=lambda n: imm_bytes(g.integer(8), 8))


@group
def lock_refused(g):
    """LOCK on everything else: #UD, before any memory is touched."""
    seen = set()
    for form in list(g.forms):
        code = bytes(form.code)
        if form.needs or form.group in ("lock", "exchange_wide", "chain", "addresses", "loads", "lea",
                          "register_numbers", "control_flow") or code[0] in (0xC4, 0xF0):
            continue
        opcode, modrm = split(form.mode, code)
        memory = modrm is not None and modrm < 0xC0
        kind = (form.mode, len(code) - len(opcode) > 9, opcode, memory,
                None if modrm is None else modrm >> 3 & 7 if extended(opcode) else 0)
        if kind in seen or memory and takes_lock(opcode, modrm >> 3 & 7):
            continue
        seen.add(kind)
        g.new(form.mode, b"\xf0" + code[:14], 1)


def split(mode, code):
    """The prefixes and opcode of one of our own encodings, and its ModRM byte if it has one."""
    at = 0
    while code[at] in (0x66, 0x67, 0xF2, 0xF3) or mode == MODE64 and code[at] >> 4 == 4:
        at += 1
    start = at
    if code[at] == 0x0F:
        at += 2 if code[at + 1] == 0x38 else 1
        two = code[start:at + 1]
        has = not (two[1] & 0xF0 == 0x80 or two[1] & 0xF8 == 0xC8)
    else:
        byte = code[at]
        has = (byte < 0x40 and byte & 7 < 4 or byte in (0x63, 0x69, 0x6B) or 0x80 <= byte < 0x90
               or byte in (0xC0, 0xC1, 0xC6, 0xC7, 0xD0, 0xD1, 0xD2, 0xD3, 0xF6, 0xF7, 0xFE, 0xFF))
    prefixes = bytes(b for b in code[:start] if b in (0x66, 0xF2, 0xF3))
    return prefixes + code[start:at + 1], code[at + 1] if has else None


def extended(opcode):
    return opcode[-1] in (0x80, 0x81, 0x82, 0x83, 0xC0, 0xC1, 0xD0, 0xD1, 0xD2, 0xD3, 0xF6, 0xF7,
                          0xFE, 0xFF) and 0x0F not in opcode[:-1] or opcode[-2:] == b"\x0f\xba"


def takes_lock(opcode, reg):
    last = opcode[-1]
    if opcode[-2:-1] == b"\x0f":
        return last in (0xAB, 0xB3, 0xBB, 0xB0, 0xB1, 0xC0, 0xC1) or last == 0xBA and reg > 4
    if 0x38 in opcode[:-1]:
        return False
    return (last < 0x38 and last & 7 < 2 or last in (0x80, 0x81, 0x82, 0x83) and reg != 7 or
            last in (0xFE, 0xFF) and reg < 2 or last in (0xF6, 0xF7) and reg in (2, 3) or
            last in (0x86, 0x87))


@group
def traps(g):
    """The instructions whose result is an exception, and the ones ring 3 may not execute."""
    for mode in MODES:
        codes = [b"\xcc", b"\xcd\x03", b"\xf1", b"\x0f\x0b", b"\x0f\xb9\xc0", b"\x0f\xff\xc0",
                 b"\xfa", b"\xfb", b"\xe4\x80", b"\xe5\x80", b"\xe6\x80", b"\xe7\x80", b"\xec",
                 b"\xed", b"\xee", b"\xef", b"\x6c", b"\x6d", b"\x6e", b"\x6f", b"\xf3\x6c",
                 b"\xf3\x6e", b"\x0f\x06", b"\x0f\x08", b"\x0f\x09", b"\x0f\x30", b"\x0f\x32"]
        for code in codes:
            g.fixed(mode, code, 3).set(RCX, [0, 1, 5])
    g.fixed(MODE32, b"\xce", 32).set(RFLAGS, FLAG_COMBINATIONS)
    for bits in (16, 32):
        for _ in range(8):
            index = g.reg(MODE32, bits, avoid=(RSP,))
            form, cell = g.memory_form(
                MODE32, lambda m: insn(MODE32, bits, b"\x62", index, m), bits // 4, 16)
            low = [signed(g.integer(bits), bits) for _ in range(16)]
            high = [signed(v + g.rng.below(100), bits) for v in low]
            g.put(form, index, [g.rng.choice([a, a - 1, b, b + 1]) for a, b in zip(low, high)])
            form.set(cell, [truncate(a, bits) | truncate(b, bits) << bits
                            for a, b in zip(low, high)])
        # Only the lower bound can be read: an index below it needs no more.
        index = g.reg(MODE32, bits, avoid=(RSP,))
        form, cell = g.memory_form(
            MODE32, lambda m: insn(MODE32, bits, b"\x62", index, m), bits // 8, 6,
            places=[SCRATCH + SCRATCH_BYTES - bits // 8], avoid=(index.target,))
        g.put(form, index, [4, 5, 6, M64, 1 << (bits - 1), 0])
        form.set(cell, [5])


@group
def no_operation(g):
    """nop, its hints with an address nothing reads, the prefetches and the fences."""
    for mode in MODES:
        for bits in (16, 32):
            g.modrm(mode, bits, b"\x0f\x1f", reg=0, regs=2, mems=3, rows=2)
        for reg in (0, 1, 2, 3):
            g.modrm(mode, 32, b"\x0f\x18", reg=reg, regs=0, mems=2, rows=2)
        g.modrm(mode, 32, b"\x0f\x0d", reg=1, regs=0, mems=3, rows=8)
        for code in (b"\x90", b"\xf3\x90", b"\x66\x90", b"\x0f\xae\xe8", b"\x0f\xae\xf0",
                     b"\x0f\xae\xf8", b"\x9b"):
            g.fixed(mode, code, 2)


def generate(seed, scale, only=None):
    g = Generator(seed, scale)
    for name, function in GROUPS.items():
        if only and not only(name) and name != "lock_refused":
            continue
        if only and name == "lock_refused" and not only(name):
            continue
        g.begin(name)
        function(g)
    return g.forms
