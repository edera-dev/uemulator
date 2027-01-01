"""The sweeps: at least one case for every instruction encoding the recording host and the modelled
CPU share, found by enumeration (opcode_space.py) instead of from a list of mnemonics. Each case
is one instruction with random registers, addressing form, displacement, immediate, mask, broadcast
and rounding, run in the ring-3 process `environment.rs` rebuilds."""

import re

from hwcorpus import (Case, Rng, AF, ARITH, CF, DF, MODE_COMPAT32, MODE_USER64, OF, OVERRIDE_FCW,
                      OVERRIDE_MODE, OVERRIDE_MXCSR, OVERRIDE_RFLAGS, PF, SCRATCH, SF, ZF, stop_of)
from opcode_space import (FILL, INVALID_OPCODE, LOCK, MAP_0F, MAP_0F38, MAP_0F3A, MAP_1BYTE, MAP_BYTES,
                          PRIVILEGED_MOVES, VSIB_OPCODES, Disassembler, evex_prefix, evex_space,
                          encode_probe, exists, legacy_space, probe, survey, vex_prefix, vex_space)
from categories_misc import FSW_IGNORE_SHIFT, C0, C1, C2, C3, fcw
from categories_vec import mxcsr

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = range(8)
# A window of scratch that every displacement the sweep makes, including EVEX's disp8*64, stays
# inside of.
WINDOW = SCRATCH + 0x4000
WINDOW_BYTES = 0x2000
STACK_FRAME = 0x7FF000
STOP_FAULT, PAGE_FAULT, SIMD_EXCEPTION = 1, 14, 19

# Instructions whose result is not a function of the starting state, or that leave user mode.
NOT_REPRODUCIBLE = set(
    "rdtsc rdtscp cpuid rdrand rdseed rdpid rdpmc xgetbv syscall sysenter "
    # Linux emulates these under UMIP instead of delivering the #GP
    "sgdt sidt smsw sldt str sgdtd sidtd sgdtw sidtw "
    # the recorder's own FS and GS bases
    "rdfsbase rdgsbase op_0fae_0 op_0fae_1 "
    # 48 or 57 canonical address bits, by processor
    "wrfsbase wrgsbase op_0fae_2 op_0fae_3 "
    # the recorder's kernel's GDT; `system` has selectors that are the same everywhere
    "lar lsl verr verw "
    # delivered through the IDT, which the replay does not have
    "int int3 into int1".split())
# State images hold the last x87 instruction's address and the CPU's own MXCSR_MASK and XSTATE_BV
# rules; the `state` category compares the architectural parts.
STATE_IMAGES = re.compile(r"f?x(save|rstor)|fn?stenv|fldenv|fn?save|frstor|xsave|xrstor")
# These end up somewhere else; the flow categories run them with real targets.
CONTROL = set("jmp call ret retf iret iretd iretq retfq retn retw retfw iretw ljmp lcall lret "
              "callw jmpw popf popfd popfq popfw".split())
# Approximations whose low bits are up to the processor, within an error bound.
APPROXIMATE = re.compile(r"v?(rcp|rsqrt)(14|11)?[ps][sdh]$|"
                         r"f(sin|cos|sincos|ptan|patan|2xm1|yl2x|yl2xp1)$")
# Intel instructions the modelled CPU (Zen 5) does not have.
NOT_ON_AMD = re.compile(
    # not F16C's two, whose names fit the FP16 patterns
    r"(?!vcvt(ph2ps|ps2ph)$)(xbegin|xend|xabort|xtest|xacquire|xrelease|serialize|xsusldtrk|xresldtrk|cldemote|"
    r"enqcmds?|ptwrite.*|hreset|pconfig|tile.*|ld?sttilecfg|ldtilecfg|sttilecfg|td[a-z]+ps?d?|"
    r"v?u?comish|v.*(ph|sh)$|v.*(ph|sh)2.*|v.*2(ph|sh)x?|vfc?m(add|ul)csh|vfc?m(add|ul)cph|vmovw|"
    r"wrmsrns|enclu|encls|enclv|sysret.*|sysexit.*|getsec)")

UNDEFINED_FLAGS = {
    "and": AF, "or": AF, "xor": AF, "test": AF,
    "test1": AF,
    "mul": SF | ZF | PF | AF, "imul": SF | ZF | PF | AF, "div": ARITH, "idiv": ARITH,
    "bt": OF | SF | AF | PF, "bts": OF | SF | AF | PF, "btr": OF | SF | AF | PF,
    "btc": OF | SF | AF | PF, "bsf": ARITH & ~ZF, "bsr": ARITH & ~ZF,
    "lzcnt": OF | SF | PF | AF, "tzcnt": OF | SF | PF | AF,
    "andn": AF | PF, "bextr": AF | SF | PF, "blsi": AF | PF, "blsmsk": AF | PF, "blsr": AF | PF,
    "bzhi": AF | PF, "aaa": OF | SF | ZF | PF, "aas": OF | SF | ZF | PF, "aam": OF | AF | CF,
    "aad": OF | AF | CF, "daa": OF, "das": OF,
}
C_UNDEFINED = C0 | C2 | C3
# x87 instructions that define all of C0, C2 and C3.
C_DEFINED = re.compile(r"fu?comp?p?$|ficomp?$|ftst|fxam|fprem1?|fld1|fnstsw|fstsw|fnclex|fninit")


def mnemonic_of(text):
    words = (text or "unnamed").split()
    while words[0] in ("rep", "repne", "lock", "{evex}", "{vex}", "data16", "rex64", "notrack",
                       "bnd", "addr32", "xacquire", "xrelease") and len(words) > 1:
        words = words[1:]
    return words[0]


def wanted(e):
    """Whether a surveyed encoding belongs in the sweep: the host has it and Zen 5 does too."""
    if half_precision(e):
        return False
    name = name_of(e)
    return (exists(e) and name not in NOT_REPRODUCIBLE and name not in CONTROL and
            not STATE_IMAGES.match(name) and not APPROXIMATE.match(name) and
            not NOT_ON_AMD.fullmatch(name) and
            not vendor_specific(e, name))


def half_precision(e):
    """AVX512-FP16: its own maps, and map 0F3A without a prefix."""
    return e.space == "evex" and (e.map > MAP_0F3A or e.map == MAP_0F3A and e.pp == 0)


def vendor_specific(e, name):
    """Encodings Intel and AMD define differently."""
    if e.space != "legacy":
        return False
    if e.pp == LOCK and e.map == MAP_0F and e.op in PRIVILEGED_MOVES:
        return True
    # 66 on a near branch: Intel ignores it in 64-bit code, AMD truncates rip to 16 bits.
    if b"\x66" in e.pp and (name.startswith("j") or name.startswith("loop") or "xbegin" in name):
        return True
    # bswap of a 16-bit register is undefined.
    if e.map == MAP_0F and 0xC8 <= e.op <= 0xCF and b"\x66" in e.pp and not e.w:
        return True
    # enqcmd and enqcmds, which LLVM does not name under two prefixes
    if e.map == MAP_0F38 and e.op == 0xF8 and e.pp != b"\x66":
        return True
    # A far pointer load with REX.W reads 16:64 on Intel only (APM vol. 3, LFS).
    return name in ("lss", "lfs", "lgs", "lds", "les")


class Form:
    """The encodings one case generator varies: one opcode, prefix, W, length and operand kind.
    `regs` are the ModRM.reg values that mean this instruction, `rms` the rm ones."""

    def __init__(self, first, name):
        self.first, self.name = first, name
        self.key = first.key()
        self.regs, self.rms = set(), set()
        self.encodings = {}  # one per ModRM.reg
        self.mask_optional = self.zero_allowed = False


def forms_of(encodings):
    """Groups the wanted encodings into forms, in opcode order."""
    forms = {}
    for e in encodings:
        if not wanted(e):
            continue
        name = name_of(e)
        form = forms.setdefault(e.key() + (name,), None)
        if form is None:
            form = forms[e.key() + (name,)] = Form(e, name)
        form.regs.add(e.reg)
        form.encodings.setdefault(e.reg, e)
        form.rms.add(e.rm)
        form.zero_allowed |= bool(e.zero)
    return list(forms.values())


class Instruction:
    """Random operands for one form: `code` (up to where an immediate starts) and the register
    overrides that keep its memory operands in scratch."""

    def __init__(self, form, rng, mode):
        self.form, self.rng, self.mode = form, rng, mode
        self.compat = mode == MODE_COMPAT32
        self.overrides = {}
        self.setup = []
        e = form.first
        self.has_modrm = legacy_modrm(e.map, e.op) if e.space == "legacy" else \
            (e.space, e.map, e.op) != ("vex", MAP_0F, EMMS)
        self.group = len(form.regs) < 8 and e.space != "evex" or len(form.regs) > 1 and \
            e.space == "evex" and len(form.regs) < 8
        self.build(e)

    def register(self, limit):
        return self.rng.below(8 if self.compat else limit)

    def build(self, e):
        rng = self.rng
        evex = e.space == "evex"
        reg = rng.choice(sorted(self.form.regs))
        if len(self.form.regs) == 8 or (evex and len(self.form.regs) == 1 and
                                        not evex_group(e)):
            # half the time a low register, which is all an opmask operand can name
            reg = self.register(32 if evex else 16) if rng.chance(1, 2) else rng.below(8)
        if e.space == "legacy" and segment_register_operand(e):
            reg &= 7
        x = b = 0
        prefix67 = False
        vsib = e.space != "legacy" and e.map == MAP_0F38 and e.op in VSIB_OPCODES and e.memory
        index_high = 0
        if e.memory and self.has_modrm:
            modrm_tail, x, b, index_high = self.memory(reg, vsib, e)
        elif self.has_modrm:
            rm = rng.choice(sorted(self.form.rms, key=str))
            if self.form.rms == {None} or self.form.rms == {2}:
                rm = self.register(32 if evex else 16) if rng.chance(1, 2) else rng.below(8)
            if rm is None:
                rm = 2
            b, x = rm >> 3 & 1, rm >> 4 & 1
            modrm_tail = bytes([0xC0 | (reg & 7) << 3 | (rm & 7)])
        else:
            modrm_tail = b""
            # the register the opcode's low bits name can still be extended
            b = 0 if self.compat else rng.below(2)
        self.implicit_operands(e)
        mask = zero = 0
        if e.space == "legacy":
            rex = 0x40 | (e.w << 3) | (reg >> 3 & 1) << 2 | x << 1 | b
            rex_bytes = bytes([rex]) if not self.compat and (rex != 0x40 or rng.chance(1, 8)) \
                else b""
            head = e.pp + rex_bytes + MAP_BYTES[e.map] + bytes([e.op])
        else:
            vvvv = 0 if rng.chance(1, 2) else self.register(32 if evex else 16)
            if e.space == "vex":
                if (e.map == 1 and not e.w and not x and not b and rng.chance(1, 2)):
                    # the two-byte form
                    head = bytes([0xC5, (~(reg >> 3) & 1) << 7 | (~vvvv & 15) << 3 |
                                  e.length << 2 | e.pp, e.op])
                else:
                    head = vex_prefix(reg >> 3 & 1, x, b, e.map, e.w, vvvv, e.length, e.pp) + \
                        bytes([e.op])
            else:
                if vsib:
                    vvvv = index_high << 4
                    mask = rng.below(7) + 1
                elif rng.chance(1, 2):
                    mask = rng.below(7) + 1
                    zero = int(self.form.zero_allowed and rng.chance(1, 2))
                head = evex_prefix(reg, x, b, e.map, e.w, vvvv, e.length, e.pp, mask, zero,
                                   e.broadcast) + bytes([e.op])
        if e.space == "legacy" and e.map == MAP_0F and e.op in BIT_STRINGS and e.memory and \
                reg not in self.overrides:
            self.overrides[reg] = rng.below(0x8000) - 0x4000
        self.code = head + modrm_tail
        self.reg = reg

    def memory(self, reg, vsib, e):
        """(ModRM and what follows, X, B, index bit 4) for an address inside the window."""
        rng = self.rng
        base = self.register(16)
        displacement_size = rng.choice([0, 1, 1, 4])
        aligned = rng.chance(3, 4)
        address = WINDOW + rng.below(WINDOW_BYTES)
        displacement = rng.below(128) - 64 if displacement_size == 1 else \
            rng.below(0x1000) - 0x800 if displacement_size == 4 else 0
        if aligned:
            address &= ~63
            displacement &= ~15
        shape = rng.below(10)
        if vsib:
            index = rng.below(8 if self.compat else 32 if e.space == "evex" else 16)
            if base == RSP or base & 7 == RBP and displacement_size == 0:
                base = RBX
            self.overrides[base] = address
            self.index_vector = index
            sib = rng.below(4) << 6 | (index & 7) << 3 | base & 7
            mod = {0: 0, 1: 1, 4: 2}[displacement_size]
            tail = bytes([mod << 6 | (reg & 7) << 3 | 4, sib]) + (
                displacement % (1 << 8 * displacement_size)).to_bytes(displacement_size, "little")
            self.vsib_setup(e, index)
            return tail, index >> 3 & 1, base >> 3, index >> 4
        if shape == 0:
            # absolute: through a SIB byte in 64-bit code, where plain mod 0 rm 5 is rip-relative
            absolute = (address + displacement).to_bytes(4, "little")
            if self.compat:
                return bytes([(reg & 7) << 3 | 5]) + absolute, 0, 0, 0
            return bytes([(reg & 7) << 3 | 4, 0x25]) + absolute, 0, 0, 0
        if base & 7 == RSP:
            base = RDI if self.compat else 15
        if base & 7 == RBP and displacement_size == 0:
            displacement_size, displacement = 1, 0
        mod = {0: 0, 1: 1, 4: 2}[displacement_size]
        encoded = (displacement % (1 << 8 * displacement_size)).to_bytes(displacement_size,
                                                                         "little")
        self.overrides[base] = address
        if shape < 7:
            return bytes([mod << 6 | (reg & 7) << 3 | base & 7]) + encoded, 0, base >> 3, 0
        index = self.register(16)
        while index == RSP or index == base:
            index = self.register(16)
        self.overrides[index] = rng.below(16) * 16 if aligned else rng.below(256)
        sib = rng.below(4) << 6 | (index & 7) << 3 | base & 7
        return bytes([mod << 6 | (reg & 7) << 3 | 4, sib]) + encoded, index >> 3, base >> 3, 0

    def vsib_setup(self, e, index):
        """Masks the index vector so every element's address stays in scratch."""
        if self.compat:
            # no rip-relative addressing; the case starts at CODE_BASE
            self.setup.append(f"vpslld zmm{index}, zmm{index}, 22")
            self.setup.append(f"vpsrld zmm{index}, zmm{index}, 22" if not e.op & 1 else
                              f"vpsrlq zmm{index}, zmm{index}, 54")
        elif e.space == "vex":
            self.setup.append(f"vpand ymm{index}, ymm{index}, ymmword ptr [rip + {{L}}mask]")
        else:
            self.setup.append(f"vpandd zmm{index}, zmm{index}, zmmword ptr [rip + {{L}}mask]")

    def implicit_operands(self, e):
        rng = self.rng
        if e.space == "legacy" and e.map == MAP_1BYTE:
            if e.op in (*range(0x6C, 0x70), *range(0xA4, 0xA8), *range(0xAA, 0xB0)):
                self.overrides[RSI] = WINDOW + rng.below(0x400)
                self.overrides[RDI] = WINDOW + 0x1000 + rng.below(0x400)
                self.overrides[RCX] = rng.choice([0, 1, 2, 5, rng.below(40)])
            elif e.op == 0xD7:
                self.overrides[RBX] = WINDOW
            elif e.op in (0xC8, 0xC9):
                self.overrides[RBP] = STACK_FRAME
        mask_moves = e.op == 0xF7 and e.map == MAP_0F
        if mask_moves:
            self.overrides[RDI] = WINDOW + rng.below(0x400)


EMMS = 0x77
OP_ENTER = 0xC8
# bt, bts, btr and btc with a register offset, which reaches outside the operand
BIT_STRINGS = (0xA3, 0xAB, 0xB3, 0xBB)


def evex_group(e):
    return (e.map == 1 and e.op in (0x71, 0x72, 0x73)) or (e.map == 2 and e.op in (0xC6, 0xC7))


def segment_register_operand(e):
    return e.map == MAP_1BYTE and e.op in (0x8C, 0x8E)


# Opcodes without a ModRM byte. The probe's trailing bytes were immediates or instructions of
# their own for these.
NO_MODRM_1BYTE = {op for op in range(0x40) if op & 7 >= 4} | set(range(0x40, 0x62)) | {
    0x68, 0x6A, *range(0x6C, 0x80), *range(0x90, 0xC0), 0xC2, 0xC3, *range(0xC8, 0xD0),
    0xD4, 0xD5, 0xD6, 0xD7, *range(0xE0, 0xF0), 0xF1, 0xF4, 0xF5, *range(0xF8, 0xFE)}
NO_MODRM_0F = {0x05, 0x06, 0x07, 0x08, 0x09, 0x0B, 0x0E, *range(0x30, 0x38), 0x77,
               *range(0x80, 0x90), 0xA0, 0xA1, 0xA2, 0xA8, 0xA9, 0xAA, *range(0xC8, 0xD0)}


def legacy_modrm(map_, op):
    if map_ == MAP_1BYTE:
        return op not in NO_MODRM_1BYTE
    return map_ != MAP_0F or op not in NO_MODRM_0F


def name_of(e):
    """The mnemonic, or a name of our own for what LLVM does not know: the undocumented aliases of
    shl and test, and the opcode for the rest."""
    if e.text is not None:
        return mnemonic_of(e.text)
    if e.map == MAP_1BYTE and e.op in (0xC0, 0xC1, 0xD0, 0xD1, 0xD2, 0xD3) and e.reg == 6:
        return "sal6"
    if e.map == MAP_1BYTE and e.op in (0xF6, 0xF7) and e.reg == 1:
        return "test1"
    if e.map == MAP_1BYTE and e.op == 0xF1:
        return "int1"
    group = f"_{e.reg}" if legacy_modrm(e.map, e.op) else ""
    return f"op_{(MAP_BYTES[e.map] + bytes([e.op])).hex()}{group}"


def is_x87(e):
    return e.space == "legacy" and e.map == MAP_1BYTE and 0xD8 <= e.op <= 0xDF


SHIFTS = ("shl", "sal6", "sal", "shr", "sar", "rol", "ror", "rcl", "rcr", "shld", "shrd")


def operand_bits(e):
    if e.map == MAP_1BYTE and not e.op & 1:
        return 8
    return 64 if e.w else 16 if b"\x66" in e.pp else 32


def shift_count(e, code, case_rcx):
    """The masked count of a shift or rotate, whose encoding is `code`."""
    if e.map == MAP_1BYTE and e.op in (0xC0, 0xC1) or e.map == MAP_0F and e.op in (0xA4, 0xAC):
        count = code[-1]
    elif e.map == MAP_1BYTE and e.op in (0xD0, 0xD1):
        count = 1
    else:
        count = case_rcx & 0xFF
    return count & (63 if e.w else 31)


def undefined_after_shift(name, bits, count):
    """The flags a shift or rotate by a masked count leaves undefined (SDM vol. 2, SAL/SAR/SHL/SHR,
    RCL/RCR/ROL/ROR, SHLD and SHRD)."""
    if count == 0:
        return 0
    undefined = 0 if count == 1 else OF
    if name[0] == "r":
        return undefined
    if name in ("shld", "shrd"):
        return undefined | AF if count <= bits else ARITH
    return undefined | AF | (CF if name != "sar" and count >= bits else 0)


def flags_mask(form, code, seed, overrides):
    e = form.first
    name = form.name.removeprefix("lock_")
    mask = ARITH | DF
    if name in SHIFTS:
        rcx = overrides[RCX] if RCX in overrides else initial_registers(seed)[RCX]
        mask &= ~undefined_after_shift(name, operand_bits(e), shift_count(e, code, rcx))
    else:
        mask &= ~UNDEFINED_FLAGS.get(name if name in UNDEFINED_FLAGS else name.rstrip("bwlq"), 0)
    if is_x87(e) and not C_DEFINED.match(form.name):
        mask |= C_UNDEFINED << FSW_IGNORE_SHIFT
    return mask


BOUNDARIES = (0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF,
              0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0x100000000, 0xFFFFFFFF00000000,
              0x8000000000000001, 0x8080808080808080, 0x0101010101010101)


def initial_registers(seed):
    """The general registers a seed gives (docs/spec/hardware-corpus-format.md), but for rsp."""
    rng = Rng(seed)

    def integer():
        pick = rng.below(16)
        if pick < 3:
            return (0, 1, -1)[pick]
        if pick < 6:
            return rng.next() & (0xFF, 0xFFFF, 0xFFFFFFFF)[pick - 3]
        if pick < 8:
            boundary = BOUNDARIES[rng.below(16)]
            return boundary if pick == 6 else boundary + rng.below(3) - 1
        return rng.below(512) - 256 if pick == 8 else rng.next()

    return [integer() % 2**64 for _ in range(16)]


def bytes_line(code):
    return ".byte " + ", ".join(f"{byte:#04x}" for byte in code)


def sweep(space, mode, seed, repeats, select=lambda forms: forms):
    """`repeats` cases of each form of `space` that `select` keeps."""
    disassemble = Disassembler(mode)
    forms = select(forms_of(survey(space, mode)))
    cases = make_cases(forms, mode, Rng(seed), repeats, disassemble)
    second = make_cases(second_pass_forms(forms, cases, mode, disassemble), mode,
                        Rng(seed ^ SECOND_PASS), repeats, disassemble, careful=True)
    for case in cases:
        case.replaced = needs_second_pass(case, mode)
    return cases + second


# The first pass gives some forms no useful case. Its draws are one sequence, so it still makes those
# cases, for the sake of the committed cases after them, and they keep their numbers in the names
# until `unwanted` drops them; the second pass replaces them.
SECOND_PASS = 0x2ED
LOCK_ALONE = "lock"
LOCK_BYTE = 0xF0
# Legacy instructions that use the stack, but for the control flow and leave, which loads esp.
STACK_1BYTE = {0x06, 0x07, 0x0E, 0x16, 0x17, 0x1E, 0x1F, *range(0x50, 0x62), 0x68, 0x6A, 0x9C, OP_ENTER}
STACK_0F = {0xA0, 0xA1, 0xA8, 0xA9}
SEGMENT_PUSHES = {(MAP_1BYTE, op) for op in (0x06, 0x0E, 0x16, 0x1E)} | {(MAP_0F, 0xA0), (MAP_0F, 0xA8)}
SEGMENT_POPS = {(MAP_1BYTE, 0x07), (MAP_1BYTE, 0x17), (MAP_1BYTE, 0x1F), (MAP_0F, 0xA1), (MAP_0F, 0xA9)}


def uses_stack(e, reg):
    if e.space != "legacy":
        return False
    return (e.map == MAP_1BYTE and (e.op in STACK_1BYTE or (e.op, reg & 7) in ((0x8F, 0), (0xFF, 6))) or
            e.map == MAP_0F and e.op in STACK_0F)


def unnamed_immediate(e, reg):
    """The immediate bytes of the instructions LLVM does not name: shl /6 and test /1, and vpalignr
    with W1 among map 0F3A."""
    if e.space != "legacy":
        return int(e.map == MAP_0F3A)
    if e.map != MAP_1BYTE:
        return 0
    if e.op in (0xC0, 0xC1) and reg & 7 == 6 or e.op == 0xF6 and reg & 7 == 1:
        return 1
    return min(operand_bits(e) // 8, 4) if e.op == 0xF7 and reg & 7 == 1 else 0


def undefined_result(t, code, seed, overrides):
    """shld and shrd by more than the width."""
    if t.form.name.removeprefix("lock_") not in ("shld", "shrd"):
        return False
    rcx = overrides[RCX] if RCX in overrides else initial_registers(seed)[RCX]
    return shift_count(t.form.first, code, rcx) > operand_bits(t.form.first)


def needs_second_pass(case, mode):
    """Whether the first pass gets a case wrong: LLVM takes `lock` for an instruction of its own, so
    every locked instruction of an opcode is one form, without its immediate; an unnamed instruction
    whose probe faulted has no immediate either; esp is random in 32-bit code; and the result of a
    double shift by more than the width is undefined."""
    e = case.form.first
    return (case.form.name == LOCK_ALONE or case.lost_immediate or case.undefined_result or
            mode == MODE_COMPAT32 and uses_stack(e, case.reg))


def second_pass_forms(forms, cases, mode, disassemble):
    """The forms of the cases that need a second pass, the locked ones by what is locked, and the x87
    memory forms that share an opcode and a mnemonic with one that has a case."""
    made, again = {}, set()
    for case in cases:
        made.setdefault(id(case.form), set()).add(case.reg & 7)
        if needs_second_pass(case, mode):
            again.add(id(case.form))
    result = []
    for form in forms:
        e = form.first
        if id(form) in again:
            for reg in sorted(form.regs):
                name = form.name
                if name == LOCK_ALONE:
                    text, _size = disassemble(encode_probe(form.encodings[reg], mode)[1:] + FILL)
                    name = f"lock_{mnemonic_of(text)}"
                split = next((s for s in result if (s.key, s.name) == (form.key, name)), None)
                if split is None:
                    split = Form(form.encodings[reg], name)
                    split.zero_allowed, split.rms = form.zero_allowed, form.rms
                    result.append(split)
                split.regs.add(reg)
        elif is_x87(e) and e.memory:
            for reg in sorted(form.regs - made[id(form)]):
                split = Form(form.encodings[reg], form.name)
                split.regs, split.rms = {reg}, form.rms
                result.append(split)
    return result


def make_cases(forms, mode, rng, repeats, disassemble, careful=False):
    """The cases of one pass. `careful`: the second one, which knows what LLVM does not."""
    # (form, wanted count, cases made); random operands an instruction rejects are drawn again
    pending = [(form, repeats) for form in forms]
    made = {id(form): [] for form, _count in pending}
    for _round in range(40):
        tries = []
        for form, count in pending:
            for _ in range(count - len(made[id(form)])):
                tries.append(Instruction(form, rng, mode))
        if not tries:
            break
        results = probe([t.code + FILL for t in tries], mode)
        for t, (stop, vector, rip) in zip(tries, results):
            if stop == 1 and vector == INVALID_OPCODE:
                continue
            text, size = disassemble(t.code + FILL)
            if careful and t.code[0] == LOCK_BYTE:
                text, size = disassemble(t.code[1:] + FILL)
                text, size = f"lock {text}", size + 1
            if careful and text is None:
                size = len(t.code) + unnamed_immediate(t.form.first, t.reg)
            elif text is None:
                # a fault leaves rip at the instruction; LLVM knows all that take an immediate
                size = rip - 1 if stop == 0 else len(t.code)
            if t.form.first.text and mnemonic_of(text) != t.form.name.removeprefix("lock_"):
                continue
            case = finish(t, text, size, rng, mode, disassemble, careful)
            if careful and case.undefined_result:
                continue
            made[id(t.form)].append(case)
        pending = [(form, count) for form, count in pending if len(made[id(form)]) < count]
    for form, count in pending:
        print(f"  no operands found for {form.name} ({form.first.code.hex()})")
    return [case for form in forms for case in made[id(form)]]


def finish(t, text, size, rng, mode, disassemble, careful):
    """The Case for an instruction the host accepted: a random immediate, the setup its operands
    need and the starting state."""
    e, form = t.form.first, t.form
    immediate = size - len(t.code)
    code = t.code
    if e.space == "legacy" and e.map == MAP_1BYTE and 0xA0 <= e.op <= 0xA3:
        code += (WINDOW + rng.below(WINDOW_BYTES)).to_bytes(immediate, "little")
    elif conditional_branch(e):
        # over the three-byte lea that follows
        code += (3).to_bytes(immediate, "little")
    elif immediate == 1 or rng.chance(1, 2):
        code += bytes(rng.below(256) for _ in range(immediate))
    else:
        value = rng.choice([0, 1, -1, 127, -128, 0x7FFF, -0x8000])
        if immediate > 0:
            code += (value % (1 << 8 * immediate)).to_bytes(immediate, "little")
    text, _size = disassemble(code)
    if careful and code[0] == LOCK_BYTE:
        text = f"lock {disassemble(code[1:])[0]}"
    lines = ([".code32"] if mode == MODE_COMPAT32 else []) + t.setup
    if is_x87(e):
        for _ in range(rng.below(4)):
            size_name = rng.choice(["dword", "qword"])
            lines.append(f"fld {size_name} ptr [{SCRATCH + 8 * rng.below(0x700)}]")
    lines.append(f"{bytes_line(code)} # {text or 'unnamed'}")
    if conditional_branch(e):
        lines.append("lea ecx, [rcx + 1]" if mode != MODE_COMPAT32 else "lea ecx, [ecx + 1]")
    overrides = dict(t.overrides)
    overrides[OVERRIDE_MODE] = mode
    if mode == MODE_COMPAT32:
        if careful and uses_stack(e, t.reg):
            # Random bytes to pop, but null selectors, and room for enter's frame. A 32-bit push of a
            # selector lands on zeros: Intel's processors write only 16 bits (SDM vol. 2, PUSH), AMD's
            # all 32, zero-extended.
            zeroed = (e.map, e.op) in SEGMENT_POPS | SEGMENT_PUSHES or e.op == OP_ENTER
            overrides[RSP] = (STACK_FRAME if zeroed else WINDOW) + 4 * rng.below(0x100)
            overrides.setdefault(RBP, STACK_FRAME)
        # An interrupt that arrives during the case returns with rsp[63:32] cleared.
        overrides[RSP] = overrides.get(RSP, rng.next()) & 0xFFFFFFFF
    overrides[OVERRIDE_RFLAGS] = rng.next() & ARITH
    if uses_mxcsr(e):
        overrides[OVERRIDE_MXCSR] = mxcsr(rng)
    if is_x87(e):
        overrides[OVERRIDE_FCW] = fcw(rng)
    if e.space != "legacy" and e.map == MAP_0F38 and e.op in VSIB_OPCODES and e.memory \
            and mode != MODE_COMPAT32:
        # even opcodes index with dwords, odd ones with qwords
        element = ".quad" if e.op & 1 else ".long"
        count = 8 if e.op & 1 else 16
        lines += ["hlt", ".balign 64", "{L}mask:", f".rept {count}", f"{element} 0x3ff", ".endr"]
    seed = rng.next()
    case = Case(form.name, "\n".join(lines), seed, overrides, flags_mask(form, code, seed, overrides))
    case.form, case.reg = form, t.reg
    case.lost_immediate = text is None and len(code) - len(t.code) != unnamed_immediate(e, t.reg)
    case.undefined_result = undefined_result(t, code, seed, overrides)
    if text:
        # The bytes are in the case's blob.
        case.source = case.asm.replace(f"{bytes_line(code)} # ", "")
    return case


def conditional_branch(e):
    return e.space == "legacy" and (e.map == MAP_1BYTE and (0x70 <= e.op < 0x80 or
                                                            0xE0 <= e.op < 0xE4) or
                                    e.map == MAP_0F and 0x80 <= e.op < 0x90)


def uses_mxcsr(e):
    return e.space != "legacy" or e.map != MAP_1BYTE


SPACES = {
    "sweep64": (lambda: legacy_space(MODE_USER64), MODE_USER64),
    "sweep32": (lambda: legacy_space(MODE_COMPAT32), MODE_COMPAT32),
    "sweep_vex": (vex_space, MODE_USER64),
    "sweep_vex32": (vex_space, MODE_COMPAT32),
    "sweep_evex": (evex_space, MODE_USER64),
    "sweep_evex32": (evex_space, MODE_COMPAT32),
}


def unwanted(case):
    """Whether a sweep drops the recorded case: the second pass replaced it, or what the host did is
    not architectural."""
    # Intel enters MMX state before the #XM of an unmasked exception; the SDM has only the order
    # in which the checks are made.
    to_mmx = case.name.startswith(("cvtps2pi", "cvttps2pi", "cvtpd2pi", "cvttpd2pi"))
    return getattr(case, "replaced", False) or page_fault(case) or to_mmx and stop_of(case) == (STOP_FAULT, SIMD_EXCEPTION)


def page_fault(case):
    """Whether the host took a #PF. What else is mapped in the recorder's process decides that, so
    it does not go in the corpus; `faults` has page faults at addresses that are known to be unmapped."""
    return stop_of(case) == (STOP_FAULT, PAGE_FAULT)


COMMITTED_SEED = 0x5EEB


def one_per_opcode(forms):
    """One form of each opcode, prefix and W, taking turns between lengths and operand kinds: for
    VEX and EVEX in 32-bit code, whose operations are the 64-bit ones and only the decoding is
    different."""
    groups = {}
    for form in forms:
        e = form.first
        groups.setdefault((e.map, e.op, e.pp, e.w, form.name), []).append(form)
    return [group[turn % len(group)] for turn, group in enumerate(groups.values())]


def committed(name, select=lambda forms: forms):
    """The generator of a sweep's corpus: its cases by mnemonic, for one test each."""
    def generate():
        space, mode = SPACES[name]
        cases = sweep(space(), mode, COMMITTED_SEED, 1, select)
        return sorted(cases, key=lambda case: case.name), []
    return generate


CATEGORIES = {
    "sweep64": ("Every legacy encoding, in 64-bit code.", committed("sweep64")),
    "sweep32": ("Every legacy encoding, in 32-bit code.", committed("sweep32")),
    "sweep_vex": ("Every VEX encoding, in 64-bit code.", committed("sweep_vex")),
    "sweep_vex32": ("Every VEX opcode, in 32-bit code.", committed("sweep_vex32", one_per_opcode)),
    "sweep_evex": ("Every EVEX encoding, in 64-bit code.", committed("sweep_evex")),
    "sweep_evex32": ("Every EVEX opcode, in 32-bit code.",
                     committed("sweep_evex32", one_per_opcode)),
}
