"""The generator of sequences.py: a random program of one profile, valid by construction. Memory
operands stay in a small window because the generator knows the range of every register it builds an
address from; loops end because their counters are out of reach of everything else; flags the manuals
leave undefined are read by nothing."""

import math
import random
import re

from hwcorpus import (AF, ARITH, CF, DF, MODE_COMPAT32, MODE_USER64, OF, PF, SCRATCH, SF, STACK_TOP, ZF,
                      OVERRIDE_FCW, OVERRIDE_MODE, OVERRIDE_MXCSR)
from sequences_forms import CODES, is_x87_form, vector_forms
from sequences_program import (BRANCH, CALL, HALT, JUMP, LABEL, PLAIN, RETURN, SWITCH, Atom, link,
                               undefined_at)

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = range(8)
SCRATCH_END = SCRATCH + 0x100000
# Loop counters and jump targets in memory, away from the window.
SLOTS = SCRATCH + 0x8000
WINDOW_PAGE = SCRATCH + 0x4000
STACK_BOTTOM = 0x700000
SZP = SF | ZF | PF
# By the low four bits of a condition's opcode.
CONDITION_READS = [OF, CF, ZF, CF | ZF, SF, PF, SF | OF, SF | OF | ZF]
UNREACHABLE_HIGH = 0x8000000000000000


class Profile:
    def __init__(self, **values):
        self.length = (5, 200)
        self.window = 1024
        # Relative odds of what comes next.
        self.alu, self.moves, self.shifts, self.wide, self.bits, self.flags = 30, 20, 8, 4, 5, 6
        self.setcc = 6
        self.vector, self.x87, self.mmx, self.modes, self.strings = 10, 2, 2, 1, 2
        self.pointers, self.stack = 8, 6
        self.branches, self.loops, self.calls = 7, 2, 3
        self.memory = 35            # percent of operands
        self.registers = (4, 9)     # how many general registers a program works with
        self.vectors = (3, 8)
        self.widths = (1, 2, 6, 6)  # odds of 8, 16, 32 and 64 bits
        self.iterations = (2, 12)
        self.hot = 0                # percent of loops that run for thousands of instructions
        self.common = 60            # percent of vector instructions that compilers emit
        self.constants = 25         # percent of moves that are constants or zeroing idioms
        self.faults = 25            # percent of programs that end in one
        self.__dict__.update(values)


PROFILES = {
    "mixed": Profile(),
    "flags": Profile(alu=25, shifts=20, bits=10, flags=20, setcc=30, branches=14, vector=3, moves=14,
                     wide=6, memory=15, registers=(3, 6), widths=(2, 2, 4, 4)),
    "aliasing": Profile(window=96, memory=75, vector=25, moves=35, strings=4, stack=10, mmx=4, x87=4,
                        widths=(3, 3, 3, 3), registers=(4, 7)),
    "vectors": Profile(vector=120, common=45, alu=8, moves=8, vectors=(3, 6), modes=2, memory=25),
    "compiled": Profile(vector=80, common=97, vectors=(3, 6), memory=30, loops=4),
    "widths": Profile(widths=(5, 5, 4, 3), registers=(2, 4), moves=45, alu=40, vector=4, memory=25,
                      constants=35),
    "x87": Profile(x87=60, mmx=30, vector=8, modes=6, memory=30, faults=20),
    "hot": Profile(length=(8, 60), loops=16, hot=60, branches=12, calls=6, vector=14, faults=15),
    "calls": Profile(calls=20, stack=25, branches=12, loops=4, memory=30),
    "constants": Profile(constants=80, moves=50, alu=50, shifts=20, bits=10, memory=10,
                         registers=(3, 6)),
}

# What compilers emit, and what the JIT lowers itself.
COMMON = re.compile(
    r"v?(mov(aps|apd|ups|upd|dqa|dqu|dqa32|dqa64|dqu8|dqu16|dqu32|dqu64|d|q|ss|sd|hlps|lhps|lps|hps|"
    r"lpd|hpd|ddup|shdup|sldup|msk..|q2dq|dq2q)|p?(and|andn|or|xor)[a-z]*|p(add|sub)\w+|(add|sub|mul|div|"
    r"min|max|sqrt)[ps][sd]|pmul\w+|pmadd\w+|p(min|max)\w+|pcmp(eq|gt)\w+|cmp[a-z]*[ps][sd]|"
    r"p(sll|srl|sra)\w+|p?shuf\w+|p?unpck\w+|pack\w+|p?blend\w+|pabs\w+|palignr|cvt\w+|p?broadcast\w+|"
    r"p?insert\w+|p?extr\w+|p?extract\w+|perm\w+|pmovmskb|pmov[sz]x\w+|ptest|u?comis[sd]|round\w+|"
    r"fn?m(add|sub)\w+|aes\w+|pclmul\w+|psadbw|zeroupper|pternlog\w+)|k(mov|or|and|xor|test|ortest|"
    r"not|shift)\w*|sha\w+|pshufw")


class FormTable:
    """The forms of a mode by what a profile asks for, evenly over mnemonics."""

    def __init__(self, mode):
        groups = {"common": {}, "vector": {}, "x87": {}, "mmx": {}, "bmi": {}}
        for form in vector_forms(mode):
            if is_x87_form(form):
                groups["x87"].setdefault(form.name, []).append(form)
            elif form.space == "legacy" and form.pp == b"" and form.name.startswith("p") and \
                    not form.alignment > 1 or form.name in ("emms", "movq2dq", "movdq2q", "movntq") or \
                    form.space == "legacy" and form.name in ("movd", "movq") and form.pp == b"":
                groups["mmx"].setdefault(form.name, []).append(form)
            elif form.undefines & ARITH or form.name in ("mulx", "pdep", "pext", "rorx", "sarx", "shlx",
                                                         "shrx"):
                groups["bmi"].setdefault(form.name, []).append(form)
            else:
                groups["vector"].setdefault(form.name, []).append(form)
                if COMMON.fullmatch(form.name):
                    groups["common"].setdefault(form.name, []).append(form)
        groups["x87 loads"] = {name: group for name, group in groups["x87"].items()
                               if re.match(r"fi?ld|fbld", name)}
        self.groups = {name: list(group.values()) for name, group in groups.items()}


TABLES = {}


def table_of(mode):
    if mode not in TABLES:
        TABLES[mode] = FormTable(mode)
    return TABLES[mode]


class Program:
    def __init__(self, atoms, mode, seed, overrides, entry, profile):
        self.atoms, self.mode, self.seed = atoms, mode, seed
        self.overrides, self.entry, self.profile = overrides, entry, profile


class Retry(Exception):
    """An instruction that cannot be made here, such as one that needs a reserved register."""


class Generator:
    def __init__(self, seed, profile_name, mode):
        self.random = random.Random(seed).random
        self.p = PROFILES[profile_name]
        self.profile_name = profile_name
        self.mode = mode or MODE_USER64
        self.privileged = not mode
        self.compat = mode == MODE_COMPAT32
        self.tables = table_of(self.mode)
        self.atoms = []
        self.labels = 0
        self.slots = 0
        self.functions = []
        self.depth = 0          # bytes this frame has pushed
        self.floor = 0          # and how many of them this block may not pop
        self.nesting = 0
        self.multiplier = 1     # how often the current place runs, about
        self.bad_address = False
        self.count = 8 if self.compat else 16
        registers = [r for r in range(self.count) if r != RSP]
        # The base keeps the window's address; loops reserve more.
        self.base = self.choice([r for r in registers if r != RCX])
        self.reserved = {RSP, self.base}
        registers.remove(self.base)
        wanted = self.between(*self.p.registers)
        while len(registers) > wanted:
            registers.pop(self.below(len(registers)))
        self.work = registers
        limit = 8 if self.compat else 32
        self.vectors = [self.below(8 if self.chance(50) else limit) for _ in range(
            self.between(*self.p.vectors))]
        # Near a page's end as often as not.
        self.window = WINDOW_PAGE + (self.below(32) * 64 if self.chance(50) else
                                     0x1000 - self.below(self.p.window // 32 + 1) * 32)
        self.base_value = self.window + self.below(3) * 64
        self.bounded = {self.base: (self.base_value, self.base_value, 64)}
        self.wide_mask = 0xFFFFFFFF if self.compat else 0xFFFFFFFFFFFFFFFF
        kinds = {name: getattr(self.p, name) for name in (
            "alu", "moves", "shifts", "wide", "bits", "flags", "setcc", "vector", "x87", "mmx",
            "modes", "strings", "pointers", "stack")}
        self.kinds, self.odds, total = [], [], 0
        for name, odds in kinds.items():
            total += odds
            self.kinds.append(getattr(self, "make_" + name))
            self.odds.append(total)

    # Randomness.

    def below(self, n):
        return int(self.random() * n)

    def between(self, low, high):
        return low + int(self.random() * (high - low + 1))

    def choice(self, items):
        return items[int(self.random() * len(items))]

    def chance(self, percent):
        return self.random() * 100 < percent

    # Registers. A byte register is a number, or 16 to 19 for ah, ch, dh and bh.

    def register(self):
        """A general register the program may overwrite."""
        for _ in range(8):
            r = self.choice(self.work) if self.chance(92) else self.below(self.count)
            if r not in self.reserved:
                return r
        raise Retry

    def source(self):
        """Any register but rsp; the base and counters can be read."""
        return self.choice(self.work) if self.chance(90) else self.choice(
            [r for r in range(self.count) if r != RSP])

    def byte_of(self, r):
        """A way to name r's low byte or, when it has one, its second byte."""
        if r < 4 and self.chance(35):
            return 16 + r
        if self.compat and r > 3:
            raise Retry
        return r

    def killed(self, *registers):
        for r in registers:
            if r not in self.reserved:
                self.bounded.pop(r, None)

    def need(self, *registers):
        """The implicit operands an instruction overwrites."""
        for r in registers:
            if r in self.reserved:
                raise Retry

    # Addresses.

    def address(self, size, alignment=1, slack=0, no_rip=0):
        """((ModRM without reg, SIB, displacement), X, B, fix) for `size` bytes in the window. The fix
        is for a rip-relative operand: `no_rip` is how many bytes of immediate follow it."""
        if self.bad_address:
            self.bad_address = False
            return self.unmapped(size, alignment)
        span = self.p.window
        target = self.window + self.below(max(1, span - size + 1))
        alignment = max(alignment, 1)
        if alignment > 1:
            target &= -alignment
        elif self.chance(60) and size > 1:
            target &= -min(size, 64) if size & size - 1 == 0 else -4
        if target < self.window:
            target += alignment
        pick = self.random()
        if pick < 0.06:
            absolute = (target & 0xFFFFFFFF).to_bytes(4, "little")
            if self.compat:
                return bytes((5,)) + absolute, 0, 0, None
            if pick < 0.03 or no_rip is None:
                return bytes((4, 0x25)) + absolute, 0, 0, None
            return bytes((5,)) + b"\0\0\0\0", 0, 0, (target, 4 + no_rip)
        if pick < 0.12 and slack == 0 and alignment <= 16 and size <= 64:
            # The stack: below rsp, or what this frame has pushed.
            low, high = -128, self.depth - size
            if high >= low:
                displacement = self.between(low, high) & -min(alignment, 16)
                if alignment == 1 or self.aligned_stack():
                    return self.encode_base(RSP, displacement)
        bases, indices = [], []
        for r, (low, high, _align) in self.bounded.items():
            if low >= SCRATCH:
                bases.append(r)
            elif high < 0x1000 and r != RSP:
                indices.append(r)
        if indices and self.chance(55):
            index = self.choice(indices)
            low, high, step = self.bounded[index]
            scale = self.below(4)
            if alignment > 1 and (step << scale) % alignment:
                raise Retry
            if (high << scale) + size > 0x1400:
                scale = 0
            if alignment > 1 and (step << scale) % alignment:
                raise Retry
            if self.chance(80):
                base = self.choice(bases)
                displacement = target - self.bounded[base][0] - (low << scale)
                if self.bounded[base][2] % alignment or not self.fits(base):
                    raise Retry
                return self.encode_sib(base, index, scale, displacement)
            return self.encode_sib(None, index, scale, target - (low << scale))
        base = self.choice(bases)
        low, high, step = self.bounded[base]
        if step % alignment or not self.fits(base):
            base = self.base
            low = high = self.base_value
        return self.encode_base(base, target - low)

    def fits(self, base):
        low, high, _step = self.bounded[base]
        return high - low < 0x1000

    def aligned_stack(self):
        return self.depth % 16 == 0 and not self.in_function

    in_function = False

    def encode_base(self, base, displacement):
        """[base + displacement], in the shortest form or not."""
        low = base & 7
        if displacement == 0 and low != RBP and self.chance(90):
            mod, tail = 0, b""
        elif -128 <= displacement < 128 and self.chance(92):
            mod, tail = 0x40, bytes((displacement & 0xFF,))
        else:
            mod, tail = 0x80, (displacement & 0xFFFFFFFF).to_bytes(4, "little")
        if low == RSP:
            return bytes((mod | 4, 0x24)) + tail, 0, base >> 3, None
        return bytes((mod | low,)) + tail, 0, base >> 3, None

    def encode_sib(self, base, index, scale, displacement):
        if base is None:
            return bytes((4, scale << 6 | (index & 7) << 3 | 5)) + (displacement & 0xFFFFFFFF).to_bytes(
                4, "little"), index >> 3, 0, None
        if displacement == 0 and base & 7 != RBP:
            mod, tail = 0, b""
        elif -128 <= displacement < 128:
            mod, tail = 0x40, bytes((displacement & 0xFF,))
        else:
            mod, tail = 0x80, (displacement & 0xFFFFFFFF).to_bytes(4, "little")
        return bytes((mod | 4, scale << 6 | (index & 7) << 3 | base & 7)) + tail, index >> 3, base >> 3, \
            None

    def unmapped(self, size, alignment):
        """An operand that is not all mapped: over the end of scratch, below it, or well outside."""
        pick = self.below(4)
        if pick == 0 and size > 1 and alignment == 1:
            target = SCRATCH_END - self.between(1, size - 1)
        elif pick == 1 and size > 1 and alignment == 1:
            target = SCRATCH - self.between(1, size - 1)
        elif pick == 2:
            target = SCRATCH_END + self.below(64) * 64
        else:
            target = 0x1000 + self.below(64) * 64
        if self.chance(50):
            absolute = target.to_bytes(4, "little")
            return bytes((5,) if self.compat else (4, 0x25)) + absolute, 0, 0, None
        return self.encode_base(self.base, target - self.base_value)

    # Encoding.

    def emit(self, code, reads=0, defines=0, undefines=0, fixes=()):
        self.atoms.append(Atom(PLAIN, code, reads, defines, undefines, None, fixes))

    def legacy(self, opcode, reg, rm, width, immediate=b"", prefix=b"", byte_reg=False, byte_rm=None,
               memory_size=None):
        """The bytes of opcode /reg with `rm` a register number or "m", at `width` bits. byte_reg and
        byte_rm say which operands are byte registers. Returns (code, fixes)."""
        if byte_rm is None:
            byte_rm = width == 8
        w = width == 64
        high = rex = False
        if byte_reg:
            if reg >= 16:
                high, reg = True, reg - 12
            elif 4 <= reg < 8:
                rex = True
        fix = None
        if rm == "m":
            tail, x, b, fix = self.address(memory_size or width // 8, 1, 0, len(immediate))
            tail = bytes((tail[0] | (reg & 7) << 3,)) + tail[1:]
        else:
            if byte_rm:
                if rm >= 16:
                    high, rm = True, rm - 12
                elif 4 <= rm < 8:
                    rex = True
            tail = bytes((0xC0 | (reg & 7) << 3 | rm & 7,))
            x, b = 0, rm >> 3
        bits = 0x40 | w << 3 | (reg >> 3) << 2 | x << 1 | b
        if self.compat:
            if bits != 0x40:
                raise Retry
            head = b""
        elif bits != 0x40 or rex:
            if high:
                raise Retry
            head = bytes((bits,))
        else:
            head = b""
        code = prefix + (b"\x66" if width == 16 else b"") + head + opcode
        at = len(code) + 1
        code += tail + immediate
        return code, ((at, fix[0], fix[1]),) if fix else ()

    def width(self):
        a, b, c, d = self.p.widths
        if self.compat:
            d = 0
        pick = self.below(a + b + c + d)
        return 8 if pick < a else 16 if pick < a + b else 32 if pick < a + b + c else 64

    def immediate(self, width):
        """A constant of up to 32 bits, sign-extended to 64 like the instructions do."""
        bits = min(width, 32)
        pick = self.below(8)
        if pick < 3:
            value = self.between(-128, 127)
        elif pick < 5:
            value = self.choice([0, 1, -1, 0x7F, 0x80, 0xFF, 0x100, 0x7FFF, 0x8000, 0xFFFF,
                                 0x7FFFFFFF, -0x80000000, -0x8000, -0x80])
        else:
            value = self.below(1 << 32)
        return value & (1 << bits) - 1

    # Instructions.

    def make_alu(self):
        op = self.choice((0, 0, 1, 2, 3, 4, 5, 5, 6, 7, 7, 8, 9, 10, 11, 12))
        width = self.width()
        size = width // 8
        byte = width == 8
        lock = b""
        if op == 8:       # test
            reads, defines, undefines = 0, ARITH & ~AF, AF
        elif op in (1, 4, 6):
            reads, defines, undefines = 0, ARITH & ~AF, AF
        elif op in (2, 3):
            reads, defines, undefines = CF, ARITH, 0
        elif op in (9, 10):  # inc, dec
            reads, defines, undefines = 0, ARITH & ~CF, 0
        elif op == 11:    # neg
            reads, defines, undefines = 0, ARITH, 0
        elif op == 12:    # not
            reads = defines = undefines = 0
        else:
            reads, defines, undefines = 0, ARITH, 0
        writes = op not in (7, 8)
        memory = self.chance(self.p.memory)
        if op >= 9:
            r = "m" if memory else self.register()
            if memory and self.chance(10):
                lock = b"\xf0"
            if self.compat and not memory and op < 11 and width > 8 and self.chance(60):
                self.killed(r)
                return self.emit((b"\x66" if width == 16 else b"") + bytes((
                    (0x40 if op == 9 else 0x48) + r,)), reads, defines, undefines)
            opcode, extension = {9: (0xFE, 0), 10: (0xFE, 1), 11: (0xF6, 3), 12: (0xF6, 2)}[op]
            code, fixes = self.legacy(bytes((opcode | (not byte),)), extension,
                                      self.byte_of(r) if byte and not memory else r, width, b"", lock)
            if not memory:
                self.killed(r)
            return self.emit(code, reads, defines, undefines, fixes)
        form = self.below(10)
        if form < 4:
            # An immediate.
            r = "m" if memory else self.register() if writes else self.source()
            if memory and writes and self.chance(10):
                lock = b"\xf0"
            operand = self.byte_of(r) if byte and not memory else r
            value = self.immediate(width)
            if op == 8:
                opcode, extension, data = 0xF6 | (not byte), 0, value.to_bytes(min(size, 4), "little")
            elif byte:
                opcode, extension, data = 0x80, op, value.to_bytes(1, "little")
            elif self.chance(60):
                opcode, extension, data = 0x83, op, bytes((value & 0xFF,))
            else:
                opcode, extension, data = 0x81, op, value.to_bytes(min(size, 4), "little")
            if r == RAX and operand == RAX and self.chance(40) and opcode != 0x83:
                short = (0xA8 if op == 8 else op << 3 | 4) | (not byte)
                code = (b"\x66" if width == 16 else b"") + (b"\x48" if width == 64 else b"") + bytes(
                    (short,)) + data
                fixes = ()
            else:
                code, fixes = self.legacy(bytes((opcode,)), extension, operand, width, data, lock)
            if writes and not memory:
                self.killed(r)
            return self.emit(code, reads, defines, undefines, fixes)
        same = self.chance(self.p.constants // 4) and op in (0, 3, 5, 6, 7, 8)
        if op == 8:
            opcode, to_memory = 0x84, True
        else:
            to_memory = self.chance(50)
            opcode = op << 3 | (0 if to_memory else 2)
        if memory:
            r = self.source() if to_memory else self.register()
            if to_memory and writes and self.chance(10):
                lock = b"\xf0"
            code, fixes = self.legacy(bytes((opcode | (not byte),)), self.byte_of(r) if byte else r, "m",
                                      width, b"", lock, byte)
            if not to_memory and writes:
                self.killed(r)
            return self.emit(code, reads, defines, undefines, fixes)
        destination = self.register() if writes else self.source()
        other = destination if same else self.source()
        reg, rm = (other, destination) if to_memory else (destination, other)
        if byte:
            reg, rm = self.byte_of(reg), self.byte_of(rm)
        code, fixes = self.legacy(bytes((opcode | (not byte),)), reg, rm, width, b"", b"", byte)
        if writes:
            self.killed(destination)
        if same and op == 6 and width == 32:
            self.bounded[destination] = (0, 0, 64)
        self.emit(code, reads, defines, undefines, fixes)

    def make_moves(self):
        width = self.width()
        size = width // 8
        byte = width == 8
        pick = self.below(100)
        if pick < self.p.constants:
            return self.constant(width)
        pick = self.below(20)
        memory = self.chance(self.p.memory + 15)
        if pick < 10:
            if memory:
                store = self.chance(50)
                if store and self.chance(25):
                    data = self.immediate(width).to_bytes(min(size, 4), "little")
                    code, fixes = self.legacy(bytes((0xC6 | (not byte),)), 0, "m", width, data)
                    return self.emit(code, fixes=fixes)
                r = self.source() if store else self.register()
                code, fixes = self.legacy(bytes(((0x88 if store else 0x8A) | (not byte),)),
                                          self.byte_of(r) if byte else r, "m", width, b"", b"", byte)
                if not store:
                    self.killed(r)
                return self.emit(code, fixes=fixes)
            destination, other = self.register(), self.source()
            to_rm = self.chance(50)
            reg, rm = (other, destination) if to_rm else (destination, other)
            if byte:
                reg, rm = self.byte_of(reg), self.byte_of(rm)
            code, _ = self.legacy(bytes(((0x88 if to_rm else 0x8A) | (not byte),)), reg, rm, width, b"",
                                  b"", byte)
            known = self.bounded.get(other)
            self.killed(destination)
            if known and width >= 32:
                self.bounded[destination] = known
            return self.emit(code)
        if pick < 14:
            # movzx, movsx and movsxd
            r = self.register()
            source = 8 if self.chance(60) else 16
            signed = self.chance(50)
            if width == 8 or width <= source:
                width = 32
            if width == 64 and self.chance(30):
                source, opcode = 32, b"\x63"
            else:
                opcode = bytes((0x0F, 0xB6 | signed << 3 | source >> 4))
            rm = "m" if memory else self.source()
            if source == 8 and not memory:
                rm = self.byte_of(rm)
            code, fixes = self.legacy(opcode, r, rm, width, b"", b"", False, source == 8, source // 8)
            self.killed(r)
            if source == 8 and not signed and width >= 32:
                self.bounded[r] = (0, 255, 1)
            return self.emit(code, fixes=fixes)
        if pick == 14:
            # xchg
            a = self.register()
            if memory:
                code, fixes = self.legacy(bytes((0x86 | (not byte),)), self.byte_of(a) if byte else a,
                                          "m", width, b"", b"", byte)
                self.killed(a)
                return self.emit(code, fixes=fixes)
            b = self.register()
            if not byte and RAX in (a, b) and self.chance(60):
                r = a + b
                code = (b"\x66" if width == 16 else b"") + (bytes((
                    0x40 | (width == 64) << 3 | r >> 3,)) if width == 64 or r > 7 else b"") + bytes(
                        (0x90 + (r & 7),))
                if r == 0:
                    raise Retry
            else:
                code, _ = self.legacy(bytes((0x86 | (not byte),)), self.byte_of(a) if byte else a,
                                      self.byte_of(b) if byte else b, width, b"", b"", byte)
            self.killed(a, b)
            return self.emit(code)
        if pick == 15:
            r = self.register()
            if width < 32:
                width = 32
            self.killed(r)
            rex = 0x40 | (width == 64) << 3 | r >> 3
            return self.emit((bytes((rex,)) if rex != 0x40 else b"") + bytes((0x0F, 0xC8 + (r & 7))))
        if pick == 16:
            # movbe
            if byte:
                raise Retry
            store = self.chance(50)
            r = self.source() if store else self.register()
            code, fixes = self.legacy(b"\x0f\x38" + bytes((0xF0 | store,)), r, "m", width)
            if not store:
                self.killed(r)
            return self.emit(code, fixes=fixes)
        if pick == 17:
            # xadd and cmpxchg
            compare = self.chance(50)
            if compare:
                self.need(RAX)
            r = self.register()
            rm = "m" if memory else self.register()
            code, fixes = self.legacy(
                bytes((0x0F, (0xB0 if compare else 0xC0) | (not byte))), self.byte_of(r) if byte else r,
                self.byte_of(rm) if byte and not memory else rm, width, b"",
                b"\xf0" if memory and self.chance(40) else b"", byte)
            self.killed(r, RAX)
            if not memory:
                self.killed(rm)
            return self.emit(code, 0, ARITH, 0, fixes)
        if pick == 18:
            # lea of anything
            r, a, b = self.register(), self.source(), self.source()
            if byte:
                width = 32
            if b == RSP:
                raise Retry
            displacement = self.between(-300, 300)
            tail, x, base_bit, _ = self.encode_sib(a, b, self.below(4), displacement)
            rex = 0x40 | (width == 64) << 3 | (r >> 3) << 2 | x << 1 | base_bit
            code = (b"\x66" if width == 16 else b"") + (bytes((rex,)) if rex != 0x40 else b"") + \
                b"\x8d" + bytes((tail[0] | (r & 7) << 3,)) + tail[1:]
            if self.compat and rex != 0x40:
                raise Retry
            self.killed(r)
            return self.emit(code)
        # cbw and cwd families
        self.need(RAX)
        prefix = {8: b"\x66", 16: b"\x66", 32: b"", 64: b"\x48"}[width]
        if self.chance(50):
            self.need(RDX)
            self.killed(RDX)
            return self.emit(prefix + b"\x99")
        self.killed(RAX)
        self.emit(prefix + b"\x98")

    def constant(self, width):
        r = self.register()
        if width == 8:
            target = self.byte_of(r)
            code, _ = self.legacy(b"\xc6", 0, target, 8, bytes((self.below(256),)))
            self.killed(r)
            return self.emit(code)
        pick = self.below(6)
        self.killed(r)
        if pick == 0:
            rex = 0x45 if r > 7 else 0
            self.bounded[r] = (0, 0, 64)
            code = bytes((0x31, 0xC0 | (r & 7) * 9))
            return self.emit(bytes((rex,)) + code if rex else code, 0, ARITH & ~AF, AF)
        if width == 64 and pick < 3:
            value = self.random_quadword()
            return self.emit(bytes((0x48 | r >> 3, 0xB8 + (r & 7))) + value.to_bytes(8, "little"))
        if width == 64:
            code, _ = self.legacy(b"\xc7", 0, r, 64, self.immediate(32).to_bytes(4, "little"))
            return self.emit(code)
        value = self.immediate(width)
        if width == 32 and value < 0x100:
            self.bounded[r] = (value, value, 1)
        self.emit((b"\x66" if width == 16 else b"") + (b"\x41" if r > 7 else b"") + bytes(
            (0xB8 + (r & 7),)) + value.to_bytes(width // 8, "little"))

    def random_quadword(self):
        pick = self.below(4)
        if pick == 0:
            return self.choice([0, 1, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF,
                                0x100000000, 0xFFFFFFFF, 0x8000000080000000])
        if pick == 1:
            return 1 << self.below(64)
        return self.below(1 << 32) << 32 | self.below(1 << 32)

    def make_shifts(self):
        width = self.width()
        op = self.below(8)
        memory = self.chance(self.p.memory // 2)
        r = "m" if memory else self.register()
        pick = self.below(10)
        if pick < 2 and width > 8:
            # shld and shrd
            by_register = self.chance(40)
            if by_register and width == 16:
                raise Retry
            other = self.source()
            left = self.chance(50)
            count = self.below(width)
            opcode = bytes((0x0F, (0xA4 if left else 0xAC) | by_register))
            code, fixes = self.legacy(opcode, other, r, width, b"" if by_register else bytes((count,)))
            flags = (0, 0, OF | AF) if by_register else self.shift_flags(4, width, count)
        else:
            target = self.byte_of(r) if width == 8 and not memory else r
            byte = width != 8
            if pick < 5:
                code, fixes = self.legacy(bytes((0xD2 | byte,)), op, target, width)
                flags = self.shift_flags(op, width, None)
            elif pick < 7:
                code, fixes = self.legacy(bytes((0xD0 | byte,)), op, target, width)
                flags = self.shift_flags(op, width, 1)
            else:
                count = self.choice((self.below(width), self.below(width), self.below(256)))
                code, fixes = self.legacy(bytes((0xC0 | byte,)), op, target, width, bytes((count,)))
                flags = self.shift_flags(op, width, count)
        if not memory:
            self.killed(r)
        self.emit(code, *flags, fixes)

    @staticmethod
    def shift_flags(op, width, count):
        """(read, defined, undefined) for a shift or rotate; count None is cl."""
        rotate = op < 4
        carry = CF if op in (2, 3) else 0
        if count is None:
            # Perhaps by zero, which leaves every flag alone: nothing is sure to be defined.
            if rotate:
                return carry, 0, OF
            return 0, 0, OF | AF | (CF if width < 32 else 0)
        count &= 63 if width == 64 else 31
        if rotate:
            turns = count % (width + 1) if op in (2, 3) and width < 32 else count
            if count == 0:
                return carry, 0, 0
            if count == 1:
                return carry, OF | CF, 0
            # A count of a multiple of the width still sets CF (rol, ror) or leaves it (rcl, rcr).
            return carry, CF if turns else 0, OF
        if count == 0:
            return 0, 0, 0
        defined = SZP
        if count < width:
            defined |= CF
        if count == 1:
            defined |= OF
        return 0, defined, ARITH & ~defined

    def make_wide(self):
        """Multiplications and divisions."""
        width = self.width()
        pick = self.below(10)
        memory = self.chance(self.p.memory)
        flags = (0, OF | CF, ARITH & ~(OF | CF))
        if pick < 5 and width > 8:
            r = self.register()
            rm = "m" if memory else self.source()
            if pick < 3:
                code, fixes = self.legacy(b"\x0f\xaf", r, rm, width)
            elif pick == 3:
                code, fixes = self.legacy(b"\x6b", r, rm, width, bytes((self.below(256),)))
            else:
                code, fixes = self.legacy(b"\x69", r, rm, width, self.immediate(width).to_bytes(
                    min(width // 8, 4), "little"))
            self.killed(r)
            return self.emit(code, *flags, fixes)
        self.need(RAX)
        if width > 8:
            self.need(RDX)
        rm = "m" if memory else self.source()
        opcode = bytes((0xF6 | (width != 8),))
        if pick < 8:
            code, fixes = self.legacy(opcode, 4 | pick & 1, self.byte_of(rm) if width == 8 and
                                      not memory else rm, width)
            self.killed(RAX, RDX)
            return self.emit(code, *flags, fixes)
        # A division that does not overflow: the high half is cleared and the divisor is not zero.
        divisor = self.register()
        if divisor in (RAX, RDX):
            raise Retry
        signed = self.chance(50)
        head = b""
        if width == 8:
            head = b"\x0f\xb6\xc0"
            divisor_byte = divisor
            if self.compat and divisor > 3:
                raise Retry
            force, _ = self.legacy(b"\x80", 1, divisor_byte, 8, b"\x01")
            if signed:
                # al of up to 127 cannot overflow whatever divides it but by -1, which negates it
                head = b"\x24\x7f" + head
            code, _ = self.legacy(opcode, 6 | signed, divisor_byte, 8)
        else:
            force, _ = self.legacy(b"\x83", 1, divisor, width, b"\x01")
            if signed:
                clear, _ = self.legacy(b"\xd1", 5, RAX, width)
                prefix = b"\x66" if width == 16 else b"\x48" if width == 64 else b""
                head = clear + prefix + b"\x99"
            else:
                head = b"\x31\xd2"
            code, _ = self.legacy(opcode, 6 | signed, divisor, width)
        self.killed(RAX, RDX, divisor)
        self.emit(force + head + code, 0, 0, ARITH)

    def make_bits(self):
        width = max(16, self.width())
        memory = self.chance(self.p.memory)
        pick = self.below(12)
        r = self.register()
        if pick < 4:
            # bt and its family; ZF is preserved on Intel and not promised by AMD
            op = self.below(4)
            flags = (0, CF, ARITH & ~CF)
            lock = b"\xf0" if memory and op and self.chance(30) else b""
            target = "m" if memory else r
            if self.chance(50):
                code, fixes = self.legacy(b"\x0f\xba", 4 | op, target, width, bytes((self.below(256),)),
                                          lock)
            else:
                index = self.source()
                if memory:
                    # Reaches past the operand, up to the index / 8.
                    if self.bounded.get(index, (0, 1 << 32, 1))[1] > 0x400:
                        raise Retry
                code, fixes = self.legacy(bytes((0x0F, 0xA3 | op << 3)), index, target, width, b"", lock)
            if not memory and op:
                self.killed(r)
            return self.emit(code, *flags, fixes)
        if pick < 6:
            # bsf and bsr of something that is not zero
            source = self.register()
            force, _ = self.legacy(b"\x83", 1, source, width, bytes((1 << self.below(8),)))
            code, _ = self.legacy(bytes((0x0F, 0xBC | self.below(2))), r, source, width)
            self.killed(source, r)
            self.bounded[r] = (0, 63, 1) if width > 16 and source != r else self.bounded.get(r)
            if self.bounded[r] is None:
                self.killed(r)
            return self.emit(force + code, 0, ZF, ARITH & ~ZF)
        rm = "m" if memory else self.source()
        if pick < 8:
            code, fixes = self.legacy(bytes((0x0F, 0xBC | self.below(2))), r, rm, width, b"", b"\xf3")
            self.killed(r)
            if width > 16:
                self.bounded[r] = (0, 64, 1)
            return self.emit(code, 0, CF | ZF, ARITH & ~(CF | ZF), fixes)
        if pick == 8:
            code, fixes = self.legacy(b"\x0f\xb8", r, rm, width, b"", b"\xf3")
            self.killed(r)
            if width > 16:
                self.bounded[r] = (0, 64, 1)
            return self.emit(code, 0, ARITH, 0, fixes)
        if pick == 9:
            # crc32
            width = self.width()
            if width == 16:
                raise Retry
            if width == 8 and not memory:
                rm = self.byte_of(rm)
            code, fixes = self.legacy(bytes((0x0F, 0x38, 0xF0 | (width != 8))), r, rm, width, b"",
                                      b"\xf2")
            self.killed(r)
            return self.emit(code, fixes=fixes)
        if pick == 10:
            width = max(32, width)
            carry = self.chance(50)
            code, fixes = self.legacy(b"\x0f\x38\xf6", r, rm, width, b"", b"\x66" if carry else b"\xf3")
            self.killed(r)
            flag = CF if carry else OF
            return self.emit(code, flag, flag, 0, fixes)
        self.form("bmi")

    def make_flags(self):
        pick = self.below(8)
        if pick < 3:
            code, reads, defines = self.choice(((b"\xf8", 0, CF), (b"\xf9", 0, CF), (b"\xf5", CF, CF)))
            return self.emit(code, reads, defines)
        if pick == 3:
            self.need(RAX)
            self.killed(RAX)
            return self.emit(b"\x9f", ARITH & ~OF)
        if pick == 4:
            return self.emit(b"\x9e", 0, ARITH & ~OF)
        if pick == 5 and self.compat:
            self.need(RAX)
            self.killed(RAX)
            code, reads, defines, undefines = self.choice((
                (b"\xd6", CF, 0, 0), (b"\x27", AF | CF, ARITH & ~OF, OF),
                (b"\x2f", AF | CF, ARITH & ~OF, OF), (b"\x37", AF, AF | CF, ARITH & ~(AF | CF)),
                (b"\x3f", AF, AF | CF, ARITH & ~(AF | CF)),
                (b"\xd4" + bytes((self.between(1, 255),)), 0, SZP, ARITH & ~SZP),
                (b"\xd5" + bytes((self.below(256),)), 0, SZP, ARITH & ~SZP)))
            return self.emit(code, reads, defines, undefines)
        if self.privileged:
            raise Retry
        if pick == 6:
            # pushf keeps the image in memory: every flag in it must be defined
            r = self.register()
            self.killed(r)
            pop = (b"\x41" if r > 7 else b"") + bytes((0x58 + (r & 7),))
            return self.emit(b"\x9c" + pop, ARITH)
        value = self.below(0x1000) & (ARITH | DF) | 2
        if self.chance(80):
            value &= ~DF
        self.emit(b"\x68" + value.to_bytes(4, "little") + b"\x9d", 0, ARITH)

    def make_setcc(self):
        condition = self.below(16)
        reads = CONDITION_READS[condition >> 1]
        memory = self.chance(self.p.memory // 2)
        if self.chance(50):
            r = "m" if memory else self.register()
            target = r if memory else self.byte_of(r)
            code, fixes = self.legacy(bytes((0x0F, 0x90 + condition)), 0, target, 8)
            if not memory:
                self.killed(r)
            return self.emit(code, reads, fixes=fixes)
        if self.chance(30):
            # adc or sbb of a register with itself, or of zero
            r, width = self.register(), max(16, self.width())
            opcode = self.choice((0x11, 0x19))
            code, _ = self.legacy(bytes((opcode,)), r, r, width) if self.chance(60) else \
                self.legacy(b"\x83", 2 | opcode >> 3 & 1, r, width, b"\0")
            self.killed(r)
            return self.emit(code, CF, ARITH)
        width = max(16, self.width())
        r = self.register()
        code, fixes = self.legacy(bytes((0x0F, 0x40 + condition)), r, "m" if memory else self.source(),
                                  width)
        self.killed(r)
        self.emit(code, reads, fixes=fixes)

    def make_vector(self):
        self.form("common" if self.chance(self.p.common) else "vector")

    def make_x87(self):
        # Enough loads that most instructions find something on the stack.
        self.form("x87 loads" if self.chance(35) else "x87")

    def make_mmx(self):
        self.form("mmx")

    def vector_register(self, allowed):
        if self.chance(95):
            r = self.choice(self.vectors)
            if r in allowed or (r := r & 7) in allowed:
                return r
        return self.choice(allowed)

    def form(self, group):
        form = self.choice(self.choice(self.tables.groups[group]))
        if form.memory and not self.bad_address and not self.chance(self.p.memory + 15):
            form = self.choice(self.choice(self.tables.groups[group]))
        fields = form.gpr_fields
        if form.killed:
            self.need(*[r for r in range(16) if form.killed >> r & 1])

        def pick(field, allowed):
            if len(allowed) == 1:
                return allowed[0]
            if field in fields:
                r = self.register()
                if r not in allowed:
                    raise Retry
                return r
            return self.vector_register(allowed)

        reg, vvvv = pick("reg", form.regs), pick("vvvv", form.vvvvs)
        if len(form.vvvvs) > 1 and self.chance(self.p.constants // 3) and "vvvv" not in fields:
            vvvv = reg if reg in form.vvvvs else vvvv
        mask = zero = 0
        if form.mask_required or form.maskable and self.chance(40):
            mask = self.between(1, 7)
            zero = int(form.zeroing and self.chance(50))
        immediate = bytes(self.below(256) for _ in range(form.immediate))
        rex = self.chance(4) and not self.compat
        kills = [r for r in range(16) if form.killed >> r & 1]
        if "reg" in fields:
            kills.append(reg)
        if "vvvv" in fields:
            kills.append(vvvv)
        prologue, fixes = b"", ()
        if not form.modrm:
            code = form.encode(0, None, 0, 0, 0, b"", 0, 0, 0, b"")
        elif not form.memory:
            rm = pick("rm", form.rms)
            if "vvvv" not in fields and "rm" not in fields and self.chance(self.p.constants // 3) and \
                    vvvv in form.rms and len(form.vvvvs) > 1:
                rm = vvvv
            if "rm" in fields:
                kills.append(rm)
            code = form.encode(reg, rm, vvvv, mask, zero, None, 0, 0, rex, immediate)
        elif form.vsib:
            if form.space == "vex":
                vvvv = self.below(8)
            index = self.choice([r for r in range(8 if self.compat else 32 if form.space == "evex" else 16)
                                 if r != reg and r != vvvv])
            # Both halves of every element masked, so dword and qword indices alike are in range.
            prologue = self.mask_vector(index)
            target = self.window + self.below(self.p.window // 8) * 8 - self.base_value
            tail = bytes((0x84, self.below(3) << 6 | (index & 7) << 3 | self.base & 7)) + (
                target & 0xFFFFFFFF).to_bytes(4, "little")
            code = form.encode(reg, None, index & 16 if form.space == "evex" else vvvv, mask, zero, tail,
                               index >> 3 & 1, self.base >> 3, 0, b"")
            if form.space == "vex" and len({reg, vvvv, index}) < 3:
                raise Retry
        else:
            compressed = form.space == "evex"
            if self.bad_address or not compressed:
                tail, x, b, fix = self.address(min(form.bytes, 64) or 64, form.alignment, 0,
                                               len(immediate))
                if compressed and tail[0] & 0xC0 == 0x40:
                    # An 8-bit displacement would be scaled.
                    displacement = tail[-1] - 256 if tail[-1] > 127 else tail[-1]
                    tail = bytes((tail[0] ^ 0xC0,)) + tail[1:-1] + (displacement & 0xFFFFFFFF).to_bytes(
                        4, "little")
                    if fix:
                        raise Retry
            else:
                tail, x, b, fix = self.address(form.bytes or 64, form.alignment, 0, len(immediate))
                if tail[0] & 0xC0 == 0x40:
                    if self.chance(50) and self.window_fits_scaled(tail[-1]):
                        pass
                    else:
                        displacement = tail[-1] - 256 if tail[-1] > 127 else tail[-1]
                        tail = bytes((tail[0] ^ 0xC0,)) + tail[1:-1] + (
                            displacement & 0xFFFFFFFF).to_bytes(4, "little")
            code = form.encode(reg, None, vvvv, mask, zero, tail, x, b, rex, immediate)
            if fix:
                at = len(code) - len(immediate) - 4
                fixes = ((at, fix[0], fix[1]),)
        self.killed(*kills)
        self.emit(prologue + code, form.reads, form.defines, form.undefines, fixes)

    def window_fits_scaled(self, byte):
        """A displacement byte times up to 64 stays near the window, whatever the operand size."""
        return byte < 8 or byte > 251

    def mask_vector(self, index):
        """Shifts that leave 0 to 0x3ff in each dword, or each qword, of zmm`index`."""
        r = index & 7
        extended = 0 if index & 8 else 0x20
        high = 0 if index & 16 else 0x08
        source = 0x40 if index & 16 else 0
        x = 0x40 ^ source
        # vpslld zmm, zmm, 22 ; vpsrld zmm, zmm, 22: EVEX.NDD names the destination in vvvv.
        p0 = 0x90 | x | extended | 1
        p1 = (~(index & 15) & 15) << 3 | 5
        p2 = 0x40 | high
        head = bytes((0x62, p0, p1, p2))
        code = head + bytes((0x72, 0xC0 | 6 << 3 | r, 22)) + head + bytes((0x72, 0xC0 | 2 << 3 | r, 22))
        # and out the odd dwords, so that a qword index is in range too: vpsrlq after vpsllq by 32
        # would lose dword indices of the odd elements, which is fine: they become zero.
        wide = bytes((0x62, p0, p1 | 0x80, p2))
        return code + wide + bytes((0x73, 0xC0 | 6 << 3 | r, 32)) + wide + bytes(
            (0x73, 0xC0 | 2 << 3 | r, 32))

    def make_modes(self):
        """Instructions that change how later ones work."""
        pick = self.below(10)
        if pick < 3:
            value = 0x1F80 | self.below(4) << 13
            if self.chance(30):
                value |= 0x8000
            if self.chance(30):
                value |= 0x40
            if self.chance(20):
                value |= self.below(64)
            if self.chance(6):
                value &= ~(1 << self.between(7, 12))
            return self.load_control(value, b"\x0f\xae", 2, 4)
        if pick < 6:
            value = 0x37F & ~0xF00 | self.choice((0, 2, 3, 3, 3)) << 8 | self.below(4) << 10
            if self.chance(8):
                value &= ~(1 << self.below(6))
            return self.load_control(value, b"\xd9", 5, 2)
        if pick == 6:
            return self.emit(self.choice((b"\xc5\xf8\x77", b"\xc5\xf8\x77", b"\xc5\xfc\x77")))
        if pick == 7:
            return self.emit(self.choice((b"\x0f\x77", b"\xdb\xe2")), 0, 0,
                             CODES)
        if pick == 8:
            return self.emit(b"\xdb\xe3", 0, CODES)
        # stmxcsr and fnstcw
        if self.chance(50):
            code, fixes = self.legacy(b"\x0f\xae", 3, "m", 32)
        else:
            code, fixes = self.legacy(b"\xd9", 7, "m", 32, memory_size=2)
        self.emit(code, fixes=fixes)

    def load_control(self, value, opcode, extension, size):
        """mov [slot], value ; ldmxcsr or fldcw [slot]"""
        slot = SLOTS + 0x800
        address = slot.to_bytes(4, "little")
        operand = bytes((extension << 3 | 5,)) + address if self.compat else \
            bytes((extension << 3 | 4, 0x25)) + address
        store = bytes((5,)) + address if self.compat else bytes((4, 0x25)) + address
        self.emit(b"\xc7" + store + value.to_bytes(4, "little") + opcode + operand, 0, 0,
                  CODES if size == 2 else 0)

    def make_strings(self):
        self.need(RSI, RDI, RCX, RAX)
        op = self.choice((0xA4, 0xA4, 0xAA, 0xAA, 0xAC, 0xA6, 0xAE))
        width = self.width()
        size = width // 8
        repeat = self.choice((b"", b"\xf3", b"\xf3", b"\xf2"))
        if op in (0xA4, 0xAA, 0xAC) and repeat == b"\xf2":
            repeat = b"\xf3"
        backward = self.chance(20)
        count = self.choice((0, 1, 2, 3, 5, 8, self.below(24)))
        middle = self.window + self.p.window // 2
        head = b""
        for r in (RSI, RDI):
            address = middle + self.between(-64, 64)
            if self.bad_address:
                self.bad_address = False
                address = SCRATCH_END - self.below(size * max(count, 1) + 1)
                backward = False
            head += bytes((0xB8 + r,)) + address.to_bytes(4, "little")
        head += bytes((0xB8 + RCX,)) + count.to_bytes(4, "little")
        code = repeat + (b"\x66" if width == 16 else b"") + (b"\x48" if width == 64 else b"") + bytes(
            (op | (width != 8),))
        code = head + (b"\xfd" if backward else b"") + code + (b"\xfc" if backward or
                                                              self.chance(20) else b"")
        self.killed(RSI, RDI, RCX, RAX)
        self.bounded[RCX] = (0, 32, 1)
        if op in (0xA6, 0xAE):
            # None if the count is zero, all of them otherwise.
            if repeat and count == 0:
                return self.emit(code)
            return self.emit(code, 0, ARITH)
        self.emit(code)

    def make_pointers(self):
        """Address arithmetic whose result stays known: what later operands are built from."""
        r = self.register()
        pick = self.below(10)
        rex_b = r >> 3
        if pick < 3:
            address = self.window + self.below(self.p.window // 2)
            if self.chance(50):
                address &= -16
            if self.chance(50):
                code = (b"\x41" if rex_b else b"") + bytes((0xB8 + (r & 7),)) + address.to_bytes(4, "little")
            else:
                tail, _x, b, _fix = self.encode_base(self.base, address - self.base_value)
                rex = 0x48 | rex_b << 2 | b
                code = (b"" if self.compat else bytes((rex,))) + b"\x8d" + bytes(
                    (tail[0] | (r & 7) << 3,)) + tail[1:]
            self.emit(code)
            self.bounded[r] = (address, address, address & -address if address & 63 else 64)
            return
        if pick < 6:
            mask = self.choice((0x7, 0xF, 0x1F, 0x3F, 0x7F, 0xF8, 0xF0, 0xFF, 0xFC, 0x1F8, 0x1F0))
            width = 32 if self.compat or self.chance(60) else 64
            code, _ = self.legacy(b"\x81", 4, r, width, mask.to_bytes(4, "little")) if \
                mask > 0x7F or self.chance(30) else self.legacy(b"\x83", 4, r, width, bytes((mask,)))
            self.bounded[r] = (0, mask, mask & -mask)
            return self.emit(code, 0, ARITH & ~AF, AF)
        known = [k for k in self.bounded if k not in (self.base,) and k not in self.reserved]
        if not known:
            raise Retry
        r = self.choice(known)
        low, high, step = self.bounded[r]
        width = 32 if self.compat or self.chance(50) else 64
        if pick < 9:
            amount = self.between(-32, 32) & (-8 if self.chance(60) else -1)
            if low < SCRATCH:
                amount = abs(amount)
                if high + amount > 0x400:
                    raise Retry
            elif not self.window <= low + amount <= self.window + self.p.window:
                raise Retry
            pick = self.below(3)
            if pick == 0 and amount in (1, -1):
                code, _ = self.legacy(b"\xff", 0 if amount == 1 else 1, r, width)
                flags = 0, ARITH & ~CF
            elif pick == 1:
                tail, _x, b, _fix = self.encode_base(r, amount)
                rex = 0x40 | (width == 64) << 3 | (r >> 3) << 2 | b
                code = (bytes((rex,)) if rex != 0x40 else b"") + b"\x8d" + bytes(
                    (tail[0] | (r & 7) << 3,)) + tail[1:]
                flags = 0, 0
            else:
                subtract = self.chance(40)
                value = -amount if subtract else amount
                code, _ = self.legacy(b"\x83", 5 if subtract else 0, r, width, bytes((value & 0xFF,)))
                flags = 0, ARITH
            self.bounded[r] = (low + amount, high + amount, math.gcd(step, amount) or 64)
            return self.emit(code, *flags)
        if high > 0xFF:
            raise Retry
        scale = self.between(1, 2)
        code, _ = self.legacy(b"\xc1", 4, r, width, bytes((scale,)))
        self.bounded[r] = (low << scale, high << scale, min(64, step << scale))
        self.emit(code, *self.shift_flags(4, width, scale))

    def make_stack(self):
        pick = self.below(10)
        word = 4 if self.compat else 8
        if self.depth > 512:
            pick = 5
        if pick < 5:
            kind = self.below(5)
            if kind < 3:
                r = self.source()
                code, fixes = (b"\x41" if r > 7 else b"") + bytes((0x50 + (r & 7),)), ()
            elif kind == 3:
                code, fixes = self.choice((b"\x6a" + bytes((self.below(256),)),
                                           b"\x68" + self.immediate(32).to_bytes(4, "little"))), ()
            else:
                code, fixes = self.legacy(b"\xff", 6, "m", 32, memory_size=word)
            self.depth += word
            return self.emit(code, fixes=fixes)
        if self.depth - self.floor < word:
            raise Retry
        if pick < 8:
            r = self.register()
            self.killed(r)
            self.depth -= word
            return self.emit((b"\x41" if r > 7 else b"") + bytes((0x58 + (r & 7),)))
        if pick == 8:
            # Below rsp the operand's address would be computed after the pop, which only an
            # operand based on rsp can tell.
            code, fixes = self.legacy(b"\x8f", 0, "m", 32, memory_size=word)
            tail = code[1:] if code[0] == 0x8F else code[2:]
            if tail[0] & 7 == 4 and len(tail) > 1 and tail[1] == 0x24:
                raise Retry
            self.depth -= word
            return self.emit(code, fixes=fixes)
        self.release(word * self.between(1, (self.depth - self.floor) // word))

    def release(self, amount):
        """add rsp, amount, or lea, which leaves the flags alone"""
        self.depth -= amount
        rex = b"" if self.compat else b"\x48"
        if self.chance(50):
            return self.emit(rex + b"\x81\xc4" + amount.to_bytes(4, "little"), 0, ARITH)
        self.emit(rex + b"\x8d\xa4\x24" + amount.to_bytes(4, "little"))

    # Structure.

    def label(self):
        self.labels += 1
        return f"L{self.labels}"

    def place(self, name, note=None):
        self.atoms.append(Atom(LABEL, target=name, note=note))

    def branch(self, target, condition=None, note=None):
        """jcc or jmp."""
        if condition is None:
            self.atoms.append(Atom(JUMP, target=target, fixes=0xEB, note=note))
        else:
            self.atoms.append(Atom(BRANCH, reads=CONDITION_READS[condition >> 1], target=target,
                                   fixes=0x70 + condition, note=note))

    def condition(self, forbidden=0):
        """A condition that reads no flag undefined so far; a new comparison if there is none."""
        undefined = self.track(len(self.atoms))
        good = [c for c in range(16) if not CONDITION_READS[c >> 1] & (undefined | forbidden)]
        if not good or self.chance(25):
            for _ in range(20):
                try:
                    self.comparison()
                    return self.below(16)
                except Retry:
                    pass
            raise Retry
        return self.choice(good)

    def comparison(self):
        r, width = self.source(), max(16, self.width())
        if self.chance(50):
            code, fixes = self.legacy(b"\x39", self.source(), r, width)
        else:
            code, fixes = self.legacy(b"\x83", 7, r, width, bytes((self.below(256),)))
        self.emit(code, 0, ARITH, 0, fixes)

    def join(self, *states):
        """The addresses known on every way to a label."""
        first, rest = states[0], states[1:]
        merged = {}
        for r, known in first.items():
            others = [state.get(r) for state in rest]
            if None in others:
                continue
            low = min([known[0]] + [o[0] for o in others])
            high = max([known[1]] + [o[1] for o in others])
            if (low >= SCRATCH) == (high >= SCRATCH) and high - low < 0x400:
                merged[r] = (low, high, math.gcd(known[2], *[o[2] for o in others],
                                                 *[known[0] - o[0] for o in others]) or 64)
        merged[self.base] = (self.base_value, self.base_value, 64)
        self.bounded = merged

    def balance(self, depth):
        """Gives back what was pushed since `depth`."""
        if self.depth > depth:
            self.release(self.depth - depth)

    def if_then(self, budget):
        end = self.label()
        condition = self.condition()
        depth = self.depth
        self.branch(end, condition)
        known = dict(self.bounded)
        if self.chance(40):
            other = self.label()
            self.atoms[-1].target = other
            self.block(budget // 2)
            self.balance(depth)
            self.branch(end)
            taken, self.bounded = self.bounded, dict(known)
            self.place(other)
            self.block(budget // 2)
            self.balance(depth)
            self.place(end)
            return self.join(taken, self.bounded)
        # What a skipped block pops is not popped on the other way, so it must be balanced.
        self.block(budget)
        self.balance(depth)
        self.place(end)
        self.join(known, self.bounded)

    def indirect_jump(self):
        """jmp through a register or memory to a label further on, over a block nothing reaches."""
        r, end = self.register(), self.label()
        self.killed(r)
        code = (b"\x41" if r > 7 else b"") + bytes((0xB8 + (r & 7),)) + b"\0\0\0\0"
        jump = (b"\x41" if r > 7 else b"") + bytes((0xFF, 0xE0 + (r & 7)))
        self.atoms.append(Atom(SWITCH, code + jump, target=[end], fixes=((len(code) - 4, end, 0),)))
        depth, known = self.depth, dict(self.bounded)
        if self.chance(50):
            self.block(3)
        self.depth, self.bounded = depth, known
        self.place(end)

    def switch(self, budget):
        """A jump table on a register's low bits."""
        ways = self.choice((2, 4))
        r = self.register()
        labels, end = [self.label() for _ in range(ways)], self.label()
        width = 4 if self.compat else 8
        masked, _ = self.legacy(b"\x83", 4, r, 32, bytes((ways - 1,)))
        # jmp [table + r * width]
        prefix = b"\x42" if r > 7 else b""
        code = masked + prefix + bytes((0xFF, 0x24, (2 if self.compat else 3) << 6 | (r & 7) << 3 | 5)) + \
            b"\0\0\0\0"
        self.atoms.append(Atom(SWITCH, code, 0, ARITH & ~AF, AF, labels,
                               ((len(code) - 4, "table", 0),), width))
        self.bounded[r] = (0, ways - 1, 1)
        depth, known, states = self.depth, dict(self.bounded), []
        for label in labels:
            self.bounded = dict(known)
            self.place(label)
            self.block(max(1, budget // ways))
            self.balance(depth)
            self.branch(end)
            states.append(self.bounded)
        self.place(end)
        self.join(*states)

    def loop(self, budget):
        if self.nesting >= 2:
            raise Retry
        iterations = self.between(*self.p.iterations)
        if self.chance(self.p.hot):
            iterations = self.between(40, 1500)
        iterations = max(2, min(iterations, 20_000 // (self.multiplier * max(budget, 4))))
        start, end = self.label(), self.label()
        in_memory = self.chance(20) or len(self.work) < 4
        counter, slot = None, None
        width = 32 if self.compat or self.chance(60) else 64
        up = self.chance(35)
        first = 0 if up else iterations
        if in_memory:
            slot = SLOTS + 16 * self.slots
            self.slots += 1
            operand = lambda reg: (bytes((reg << 3 | 5,)) if self.compat else bytes(
                (reg << 3 | 4, 0x25))) + slot.to_bytes(4, "little")
            self.emit(b"\xc7" + operand(0) + first.to_bytes(4, "little"))
        else:
            counter = self.register()
            self.killed(counter)
            self.emit((b"\x41" if counter > 7 else b"") + bytes((0xB8 + (counter & 7),)) +
                      first.to_bytes(4, "little"))
            self.reserved.add(counter)
            if counter in self.work:
                self.work.remove(counter)
        # A pointer that walks: the loop reserves it too.
        walker, stride = None, 0
        if iterations <= 40 and self.chance(50) and len(self.work) > 3 and self.p.window > 200:
            walker = self.register()
            stride = self.choice((1, 2, 4, 8, 16, 32))
            address = self.window + self.below(8) * 16
            self.emit((b"\x41" if walker > 7 else b"") + bytes((0xB8 + (walker & 7),)) +
                      address.to_bytes(4, "little"))
            self.reserved.add(walker)
            if walker in self.work:
                self.work.remove(walker)
            self.bounded[walker] = (address, address + stride * iterations, min(16, stride))
        depth = self.depth
        fixed = {r: known for r, known in self.bounded.items() if r in self.reserved}
        self.bounded = dict(fixed)
        self.place(start)
        before, self.multiplier = self.multiplier, self.multiplier * iterations
        self.nesting += 1
        self.block(budget)
        if self.chance(25):
            self.balance(depth)
            self.branch(end, self.condition())
            self.block(max(1, budget // 3))
        self.balance(depth)
        self.nesting -= 1
        self.multiplier = before
        if walker is not None:
            code, _ = self.legacy(b"\x83", 0, walker, 32 if self.compat else 64, bytes((stride,)))
            self.emit(code, 0, ARITH)
        self.close_loop(start, end, counter, slot, up, iterations, width)
        self.place(end)
        for r in (counter, walker):
            if r is not None:
                self.reserved.discard(r)
                self.work.append(r)
        # Left from the middle or the bottom.
        self.bounded = {r: known for r, known in fixed.items() if r in self.reserved}

    def close_loop(self, start, end, counter, slot, up, iterations, width):
        limit = iterations.to_bytes(4, "little")
        if slot is not None:
            tail = bytes((5,)) if self.compat else bytes((4, 0x25))
            tail += slot.to_bytes(4, "little")
            operand = lambda reg: bytes((tail[0] | reg << 3,)) + tail[1:]
            if up:
                self.emit(b"\x83" + operand(0) + b"\x01", 0, ARITH)
                self.emit(b"\x81" + operand(7) + limit, 0, ARITH)
                return self.branch(start, self.choice((2, 5, 12)))
            self.emit(b"\xff" + operand(1), 0, ARITH & ~CF)
            return self.branch(start, self.choice((5, 15)))
        if up:
            code, _ = self.legacy(b"\xff", 0, counter, width) if self.chance(50) else \
                self.legacy(b"\x83", 0, counter, width, b"\x01")
            self.emit(code, 0, ARITH & ~CF)
            code, _ = self.legacy(b"\x81", 7, counter, width, limit)
            self.emit(code, 0, ARITH)
            return self.branch(start, self.choice((2, 5, 12)))
        if counter == RCX and self.chance(60):
            # loop and jecxz reach 127 bytes; a long body goes the other way round
            again = self.label()
            if self.chance(50):
                self.atoms.append(Atom(BRANCH, reads=0, target=again, fixes=0xE2, note="short"))
            else:
                self.emit(b"\x8d\x49\xff" if self.compat else b"\x48\x8d\x49\xff")
                self.atoms.append(Atom(BRANCH, reads=0, target=end, fixes=0xE3, note="short"))
                return self.branch(start)
            self.branch(end)
            self.place(again)
            return self.branch(start)
        pick = self.below(4)
        if pick == 0:
            code, _ = self.legacy(b"\xff", 1, counter, width)
            self.emit(code, 0, ARITH & ~CF)
            return self.branch(start, self.choice((5, 15)))
        if pick == 1:
            code, _ = self.legacy(b"\x83", 5, counter, width, b"\x01")
            self.emit(code, 0, ARITH)
            return self.branch(start, self.choice((5, 7, 15)))
        rex = 0x40 | (width == 64) << 3 | (counter >> 3) * 5
        tail = b"\x64\x24\xff" if counter & 7 == 4 else bytes((0x40 | (counter & 7) * 9, 0xFF))
        self.emit((bytes((rex,)) if rex != 0x40 else b"") + b"\x8d" + tail)
        code, _ = self.legacy(b"\x85", counter, counter, width)
        self.emit(code, 0, ARITH & ~AF, AF)
        self.branch(start, self.choice((5, 15)))

    def call(self):
        if self.in_function:
            choices = [f for f in self.functions if f[2] > self.level]
        else:
            choices = self.functions
        if not choices:
            raise Retry
        name, arguments, _level, cost = self.choice(choices)
        if self.multiplier * cost > 20_000:
            raise Retry
        # The function may write any register but the base.
        saved = [r for r in sorted(self.reserved) if r not in (RSP, self.base)]
        for r in saved + [self.source() for _ in range(arguments)]:
            self.emit((b"\x41" if r > 7 else b"") + bytes((0x50 + (r & 7),)))
        pick = self.below(10)
        if pick < 6:
            atom = Atom(CALL, b"\xe8\0\0\0\0", target=name, fixes=((1, name, 4),))
        elif pick < 8:
            r = self.register()
            prefix = b"\x41" if r > 7 else b""
            load = prefix + bytes((0xB8 + (r & 7),))
            atom = Atom(CALL, load + b"\0\0\0\0" + prefix + bytes((0xFF, 0xD0 + (r & 7))), target=name,
                        fixes=((len(load), name, 0),))
        else:
            # Through memory.
            slot = SLOTS + 0x700
            operand = (bytes((5,)) if self.compat else bytes((4, 0x25))) + slot.to_bytes(4, "little")
            store = (b"" if self.compat else b"\x48") + b"\xc7" + operand
            atom = Atom(CALL, store + b"\0\0\0\0\xff" + bytes((operand[0] | 2 << 3,)) + operand[1:],
                        target=name, fixes=((len(store), name, 0),))
        self.atoms.append(atom)
        for r in reversed(saved):
            self.emit((b"\x41" if r > 7 else b"") + bytes((0x58 + (r & 7),)))
        self.bounded = {r: known for r, known in self.bounded.items() if r in self.reserved}

    def finish_function(self, arguments):
        """ret, ret with arguments to drop, or a pop and a jump, which no return predictor expects."""
        self.balance(0)
        word = 4 if self.compat else 8
        if arguments:
            return self.atoms.append(Atom(RETURN, b"\xc2" + (arguments * word).to_bytes(2, "little")))
        if self.chance(12):
            r = self.register()
            prefix = b"\x41" if r > 7 else b""
            return self.atoms.append(Atom(RETURN, prefix + bytes((0x58 + (r & 7),)) + prefix + bytes(
                (0xFF, 0xE0 + (r & 7)))))
        self.atoms.append(Atom(RETURN, b"\xf3\xc3" if self.chance(10) else b"\xc3"))

    def frame(self, budget):
        """push rbp ; mov rbp, rsp ; ... ; leave, or enter"""
        if RBP in self.reserved:
            raise Retry
        word = 4 if self.compat else 8
        rex = b"" if self.compat else b"\x48"
        local = self.below(5) * 16
        if self.chance(25):
            self.emit(b"\xc8" + local.to_bytes(2, "little") + b"\0")
        else:
            self.emit(b"\x55" + rex + b"\x89\xe5")
            self.emit(rex + b"\x83\xec" + bytes((local,)), 0, ARITH)
        self.killed(RBP)
        self.reserved.add(RBP)
        was_working = RBP in self.work
        if was_working:
            self.work.remove(RBP)
        depth, self.depth = self.depth, self.depth + word + local
        self.block(budget)
        self.emit(b"\xc9" if self.chance(70) else rex + b"\x89\xec\x5d")
        self.depth = depth
        self.reserved.discard(RBP)
        if was_working:
            self.work.append(RBP)

    def instruction(self):
        """One instruction, of a kind drawn by the profile's odds."""
        for _ in range(60):
            pick = self.random() * self.odds[-1]
            for make, odds in zip(self.kinds, self.odds):
                if pick < odds:
                    break
            size = len(self.atoms)
            try:
                make()
            except Retry:
                del self.atoms[size:]
                continue
            except OverflowError:
                del self.atoms[size:]
                continue
            atom = self.atoms[-1]
            if atom.reads and self.track(len(self.atoms) - 1) & atom.reads:
                # Better one that writes them than none.
                del self.atoms[size:]
                if self.chance(50):
                    self.comparison()
                continue
            return
        raise Retry

    def track(self, end):
        """The flags undefined before atom `end`, looking back only as far as straight code goes.
        Labels stop it: `undefined_at` has the last word."""
        undefined = settled = 0
        for index in range(end - 1, -1, -1):
            atom = self.atoms[index]
            if atom.kind != PLAIN:
                break
            undefined |= atom.undefines & ~settled
            settled |= atom.defines | atom.undefines
        return undefined

    def block(self, budget):
        """About `budget` instructions, with structure among them. Whether it runs or not, what was
        on the stack stays there."""
        floor, self.floor = self.floor, self.depth
        try:
            self.fill(budget)
        finally:
            self.floor = floor

    def fill(self, budget):
        while budget > 0:
            pick = self.random() * 100
            inner = self.between(1, max(1, min(budget, 24)))
            size = len(self.atoms)
            saved = (dict(self.bounded), self.depth, set(self.reserved), list(self.work), self.nesting,
                     self.multiplier, self.floor)
            try:
                if pick < self.p.branches and budget > 2:
                    if self.chance(12):
                        self.switch(inner)
                    elif self.chance(12):
                        self.indirect_jump()
                    else:
                        self.if_then(inner)
                elif pick < self.p.branches + self.p.loops and budget > 3:
                    self.loop(inner)
                elif pick < self.p.branches + self.p.loops + self.p.calls:
                    if self.chance(20) and budget > 3:
                        self.frame(inner)
                    else:
                        inner = 1
                        self.call()
                else:
                    inner = 1
                    self.instruction()
            except Retry:
                del self.atoms[size:]
                (self.bounded, self.depth, self.reserved, self.work, self.nesting,
                 self.multiplier, self.floor) = saved
                inner = 1
            budget -= inner

    def fault(self):
        """An instruction that faults, unless its mask keeps it from it."""
        pick = self.below(16)
        if pick < 10:
            for _ in range(60):
                self.bad_address = True
                size = len(self.atoms)
                make = self.choice((self.make_alu, self.make_moves, self.make_vector, self.make_vector,
                                    self.make_shifts, self.make_x87, self.make_mmx, self.make_strings,
                                    self.make_setcc, self.make_bits, self.make_stack, self.make_wide))
                try:
                    make()
                    if not self.bad_address and not self.atoms[-1].reads:
                        return
                except (Retry, OverflowError):
                    pass
                del self.atoms[size:]
                self.bad_address = False
            return
        r = self.register()
        if pick == 10:
            zero, _ = self.legacy(b"\x31", r, r, 32)
            divide, _ = self.legacy(b"\xf7", 6 | self.below(2), r, 32)
            return self.emit(zero + divide, 0, 0, ARITH)
        if pick == 11:
            return self.emit(b"\x0f\x0b")
        if pick == 12:
            return self.emit(self.choice((b"\xfa", b"\x0f\x20\xc0", b"\xec", b"\x0f\x09")))
        if pick == 13:
            # A misaligned movaps store or load.
            address = (self.window + self.below(64) * 16 + 8).to_bytes(4, "little")
            operand = bytes((5,)) if self.compat else bytes((4, 0x25))
            return self.emit(b"\x0f" + self.choice((b"\x28", b"\x29")) + operand + address)
        if pick == 14:
            # A push with no stack left.
            target = STACK_BOTTOM + self.choice((0, 2, 4, 8, 16))
            return self.emit(b"\xbc" + target.to_bytes(4, "little") + self.choice(
                (b"\x50", b"\x6a\x01", b"\xe8\0\0\0\0", b"\xc8\x10\0\0")))
        if self.compat or self.chance(50):
            # A jump to data, or to nothing.
            target = self.choice((self.window, SCRATCH_END, 0x2000)).to_bytes(4, "little")
            prefix = b"\x41" if r > 7 else b""
            return self.emit(prefix + bytes((0xB8 + (r & 7),)) + target + prefix + bytes(
                (0xFF, self.choice((0xE0, 0xD0)) + (r & 7))))
        # A non-canonical address, whose fault is #SS through rbp.
        value = (UNREACHABLE_HIGH | self.below(1 << 32)).to_bytes(8, "little")
        load = bytes((0x48 | r >> 3, 0xB8 + (r & 7))) + value
        tail = b"\x64\x24\x08" if r & 7 == 4 else bytes((0x40 | 0 << 3 | r & 7, 8))
        self.emit(load + bytes((0x48 | r >> 3, self.choice((0x8B, 0x89)))) + tail)

    def program(self, length):
        """The whole of it: what is called is made first, so calls know what they cost."""
        main_atoms = []
        bodies = []
        if self.chance(self.p.calls * 5):
            levels = self.between(1, 3)
            for level in range(levels, 0, -1):
                name, arguments = self.label(), self.choice((0, 0, 0, 1, 2))
                self.atoms, self.in_function, self.level = [], True, level
                self.bounded = {self.base: (self.base_value, self.base_value, 64)}
                self.depth, self.multiplier = 0, 40
                self.place(name, "function")
                size = self.between(1, max(1, min(12, length // 3)))
                self.block(size)
                self.finish_function(arguments)
                cost = 60 + 4 * size
                self.functions.append((name, arguments, level, cost))
                bodies.append(self.atoms)
        self.atoms, self.in_function, self.multiplier, self.depth = main_atoms, False, 1, 0
        self.bounded = {self.base: (self.base_value, self.base_value, 64)}
        faulting = not self.privileged and self.chance(self.p.faults)
        first = self.between(0, length) if faulting else length
        self.fill(first)
        if faulting:
            self.fault()
            self.fill(length - first)
        self.atoms.append(Atom(HALT, b"\xf4"))
        for body in bodies:
            if any(atom.kind == CALL and atom.target == body[0].target
                   for atoms in (main_atoms, *bodies) for atom in atoms):
                self.atoms.extend(body)
        return self.atoms


COMPARISON = Atom(PLAIN, b"\x38\xe0", 0, ARITH)  # cmp al, ah


def generate(seed, profile, mode):
    """The Program of a seed. Mode None runs at CPL 0 in the replay, on the harness's identity map."""
    made = Generator(seed, profile, mode)
    low, high = made.p.length
    # As many short programs as long ones.
    length = round(low * (high / low) ** made.random())
    atoms = made.program(length)
    while True:
        _before, bad = undefined_at(atoms)
        if bad is None:
            break
        # Around a loop, or into a function: compare something first, or go without.
        if atoms[bad].reads & CODES or bad and atoms[bad - 1] is COMPARISON:
            del atoms[bad]
        else:
            atoms.insert(bad, COMPARISON)
    overrides = {made.base: made.base_value}
    if mode:
        overrides[OVERRIDE_MODE] = mode
    if made.compat:
        # The upper halves are not architectural; start them at zero and they stay that.
        for r in range(8):
            if r != RSP:
                overrides.setdefault(r, made.random_quadword() & 0xFFFFFFFF)
    if made.chance(30):
        overrides[OVERRIDE_MXCSR] = 0x1F80 | made.below(4) << 13 | made.choice((0, 0x8000, 0x40, 0x8040))
    if made.chance(20):
        overrides[OVERRIDE_FCW] = 0x7F | made.below(4) << 10 | made.choice((0, 0x200, 0x300))
    # Now and then over a page's end.
    entry = 0
    if made.chance(10):
        size = len(link(atoms)[0])
        entry = max(0, 0xE00 - made.below(max(1, size)))
    return Program(atoms, mode, seed, overrides, entry, profile)


assert STACK_TOP > STACK_BOTTOM
