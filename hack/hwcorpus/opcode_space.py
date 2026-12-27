"""The x86 opcode space, enumerated: every legacy map under every mandatory prefix and REX.W, every
VEX and EVEX map under every pp, W and vector length, the register and the memory form, and each
ModRM.reg value (or the whole ModRM byte where the opcode needs it). `runner --probe` asks the host
CPU which of them exist and libLLVM names them, so the sweep categories cover instructions nobody
thought to list, and the undefined encodings are known too."""

import ctypes
import glob
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor

from hwcorpus import (CODE_BASE, GPR_INDEX, MODE_COMPAT32, MODE_USER64, OVERRIDE_MODE, SCRATCH, runner_path)

INVALID_OPCODE = 6
PRIVILEGED_MOVES = (0x20, 0x22)  # mov to and from control registers, in map 0f
# After every probed encoding: hlt, so the byte the host halts at says how long the instruction
# was, and any immediate it took is made of these.
FILL = b"\xf4" * 12
JOBS = 4

MAP_1BYTE, MAP_0F, MAP_0F38, MAP_0F3A = 0, 1, 2, 3
MAP_BYTES = {MAP_1BYTE: b"", MAP_0F: b"\x0f", MAP_0F38: b"\x0f\x38", MAP_0F3A: b"\x0f\x3a"}
PP_NAMES = ["np", "66", "f3", "f2"]
LOCK = b"\xf0"
LEGACY_PREFIXES = [b"", b"\x66", b"\xf3", b"\xf2", b"\x66\xf3", b"\x66\xf2", LOCK]

# One-byte opcodes that are prefixes or escapes: 2e/36/3e/26/64/65 segment overrides, 66, 67,
# lock, rep, and 0f; REX (64-bit), VEX and EVEX separately.
PREFIX_BYTES = {0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x66, 0x67, 0xF0, 0xF2, 0xF3, 0x0F}
# Opcodes whose whole ModRM byte (register form) selects the instruction.
MODRM_SELECTED = {(MAP_1BYTE, op) for op in (*range(0xD8, 0xE0), 0xC6, 0xC7)} | {
    (MAP_0F, 0x01), (MAP_0F, 0xAE), (MAP_0F, 0x1E), (MAP_0F, 0xC7)}
VSIB_OPCODES = {0x90, 0x91, 0x92, 0x93, 0xA0, 0xA1, 0xA2, 0xA3, 0xC6, 0xC7}


class Encoding:
    """One point of the opcode space. `code` is the instruction without an immediate."""

    __slots__ = ("space", "map", "op", "pp", "w", "length", "memory", "reg", "rm", "vvvv",
                 "broadcast", "mask", "zero", "code", "text", "size", "stop", "vector",
                 "rip")

    def __init__(self, space, map_, op, pp, w, memory, reg, rm=None, length=0, vvvv=None,
                 broadcast=0, mask=0, zero=0):
        self.space, self.map, self.op, self.pp, self.w = space, map_, op, pp, w
        self.memory, self.reg, self.rm, self.length = memory, reg, rm, length
        self.vvvv, self.broadcast, self.mask, self.zero = vvvv, broadcast, mask, zero

    def key(self):
        return (self.space, self.map, self.op, self.pp, self.w, self.length, self.memory,
                self.broadcast)


def vex_prefix(r, x, b, map_, w, vvvv, length, pp):
    return bytes([0xC4, (~r & 1) << 7 | (~x & 1) << 6 | (~b & 1) << 5 | map_,
                  w << 7 | (~vvvv & 15) << 3 | length << 2 | pp])


def evex_prefix(reg, x, b, map_, w, vvvv, length, pp, mask, zero, broadcast):
    return bytes([0x62,
                  (~(reg >> 3) & 1) << 7 | (~x & 1) << 6 | (~b & 1) << 5 | (~(reg >> 4) & 1) << 4
                  | map_,
                  w << 7 | (~vvvv & 15) << 3 | 4 | pp,
                  zero << 7 | length << 5 | broadcast << 4 | (~(vvvv >> 4) & 1) << 3 | mask])


# VEX and EVEX carry the mandatory prefix as a number: none, 66, f3, f2.
PP_OF_PREFIX = {b"": 0, b"\x66": 1, b"\xf3": 2, b"\xf2": 3}


def encode_probe(e, mode):
    """The bytes the probe runs: memory operands are [r15 + 0x40] ([edi + 0x40] in 32-bit code),
    vector-indexed ones [r15 + xmm4 + 0x40]."""
    compat = mode == MODE_COMPAT32
    base = 7  # r15 with REX.B, edi without
    extend = 0 if compat else 1
    if e.memory:
        if e.space != "legacy" and e.map == MAP_0F38 and e.op in VSIB_OPCODES:
            tail = bytes([0x44 | (e.reg & 7) << 3, 4 << 3 | base, 0x40])
        else:
            tail = bytes([0x40 | (e.reg & 7) << 3 | base, 0x40])
    else:
        extend = 0
        tail = bytes([0xC0 | (e.reg & 7) << 3 | (e.rm if e.rm is not None else 2)])
    if e.space == "legacy":
        rex = (0x48 if e.w else 0x40) | extend
        rex_bytes = bytes([rex]) if rex != 0x40 and not compat else b""
        return e.pp + rex_bytes + MAP_BYTES[e.map] + bytes([e.op]) + tail
    vvvv = e.vvvv or 0
    if e.space == "vex":
        return vex_prefix(0, 0, extend, e.map, e.w, vvvv, e.length, e.pp) + bytes([e.op]) + tail
    return (evex_prefix(e.reg & 7, 0, extend, e.map, e.w, vvvv, e.length, e.pp, e.mask, e.zero,
                        e.broadcast) + bytes([e.op]) + tail)


def legacy_space(mode):
    for prefix in LEGACY_PREFIXES:
        for w in ((0,) if mode == MODE_COMPAT32 else (0, 1)):
            for map_ in range(4):
                for op in range(256):
                    if map_ == MAP_1BYTE:
                        if op in PREFIX_BYTES or op in (0x62, 0xC4, 0xC5):
                            continue
                        if mode != MODE_COMPAT32 and (0x40 <= op < 0x50 or op == 0xD5):
                            continue
                    if map_ == MAP_0F and op in (0x38, 0x3A):
                        continue
                    if skipped(map_, op):
                        continue
                    for reg in range(8):
                        yield Encoding("legacy", map_, op, prefix, w, True, reg)
                        rms = range(8) if (map_, op) in MODRM_SELECTED else (2,)
                        for rm in rms:
                            if map_ == MAP_0F and op == 0x01 and hypercall(reg, rm):
                                continue
                            yield Encoding("legacy", map_, op, prefix, w, False, reg, rm)


def skipped(map_, op):
    """syscall and sysenter would call the host's kernel."""
    return map_ == MAP_0F and op in (0x05, 0x34)


def hypercall(reg, rm):
    """0f 01 c0-c7, cc-cf, d4 and d9: VMX, SGX, TDX and SVM calls into the host's hypervisor."""
    modrm = 0xC0 | reg << 3 | rm
    return modrm <= 0xC7 or 0xCC <= modrm <= 0xCF or modrm in (0xD4, 0xD9)


def vex_space():
    for map_ in (1, 2, 3):
        for op in range(256):
            for pp in range(4):
                for w in (0, 1):
                    for length in (0, 1):
                        for memory in (False, True):
                            for vvvv in (0, 5):
                                for reg in range(8):
                                    yield Encoding("vex", map_, op, pp, w, memory, reg,
                                                   length=length, vvvv=vvvv)


def evex_space():
    for map_ in (1, 2, 3, 5, 6):
        for op in range(256):
            group = (map_ == 1 and op in (0x71, 0x72, 0x73)) or (map_ == 2 and op in (0xC6, 0xC7))
            vsib = map_ == 2 and op in VSIB_OPCODES
            for pp in range(4):
                for w in (0, 1):
                    for length in range(4):
                        for memory in (False, True):
                            for broadcast in (0, 1):
                                for vvvv in (0, 5):
                                    for reg in range(8) if group else (1,):
                                        for mask in (0, 1):
                                            for zero in (0, 1):
                                                yield Encoding(
                                                    "evex", map_, op, pp, w, memory, reg,
                                                    length=length, vvvv=vvvv,
                                                    broadcast=broadcast, mask=mask, zero=zero)


def probe_state(mode):
    return {GPR_INDEX["r15"]: SCRATCH + 0x8000, GPR_INDEX["rdi"]: SCRATCH + 0x8000,
            GPR_INDEX["rsi"]: SCRATCH + 0x4000, GPR_INDEX["rbx"]: SCRATCH + 0x2000,
            GPR_INDEX["rcx"]: 1, GPR_INDEX["rbp"]: 0x7F0000, OVERRIDE_MODE: mode}


def probe(codes, mode, overrides=None):
    """[(stop, vector, rip offset)] for each byte string, from the host CPU."""
    overrides = overrides or probe_state(mode)
    packed = struct.pack("<B", len(overrides)) + b"".join(
        struct.pack("<BQ", reg, value) for reg, value in sorted(overrides.items()))

    def run(part):
        jobs = b"".join(struct.pack("<I", len(code)) + code + struct.pack("<IQ", 0, 1) + packed
                        for code in part)
        done = subprocess.run([runner_path(), "--probe"], input=jobs, capture_output=True)
        if done.returncode != 0 or len(done.stdout) != 10 * len(part):
            at = len(done.stdout) // 10
            raise SystemExit(f"probe stopped at {part[min(at, len(part) - 1)].hex()} "
                             f"({done.returncode}): {done.stderr.decode()}")
        return [(stop, vector, rip - CODE_BASE)
                for stop, vector, rip in struct.iter_unpack("<BBQ", done.stdout)]

    runner_path()
    size = len(codes) // (JOBS * 4) + 1
    parts = [codes[at:at + size] for at in range(0, len(codes), size)]
    with ThreadPoolExecutor(JOBS) as pool:
        return [result for part in pool.map(run, parts) for result in part]


class Disassembler:
    """libLLVM's C disassembler, Intel syntax."""

    def __init__(self, mode, triple=None):
        paths = [p for version in (18, 19, 20, 17) for p in glob.glob(
            f"/usr/lib/llvm-{version}/lib/libLLVM*.so*") + glob.glob(
            f"/usr/lib/*-linux-gnu/libLLVM-{version}.so*")]
        if not paths:
            raise SystemExit("libLLVM is needed to name the encodings (apt install libllvm18)")
        self.library = ctypes.CDLL(paths[0])
        for part in ("TargetInfo", "TargetMC", "Disassembler"):
            getattr(self.library, f"LLVMInitializeX86{part}")()
        create = self.library.LLVMCreateDisasm
        create.restype = ctypes.c_void_p
        create.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                           ctypes.c_void_p]
        triple = triple or (b"i386-unknown-none" if mode == MODE_COMPAT32 else
                            b"x86_64-unknown-none")
        self.context = create(triple, None, 0, None, None)
        self.library.LLVMSetDisasmOptions.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        intel_syntax = 4
        self.library.LLVMSetDisasmOptions(self.context, intel_syntax)
        self.decode = self.library.LLVMDisasmInstruction
        self.decode.restype = ctypes.c_size_t
        self.decode.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64,
                                ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t]
        self.buffer = ctypes.create_string_buffer(256)

    def __call__(self, code, address=CODE_BASE):
        """(text, length), or (None, 0) for bytes LLVM does not know."""
        length = self.decode(self.context, code, len(code), address, self.buffer, 256)
        if length == 0:
            return None, 0
        text = self.buffer.value.decode().replace("\t", " ").strip()
        return " ".join(text.split()), length


def survey(space, mode):
    """Probes and names every encoding of an iterable; returns the list."""
    encodings = list(space)
    for e in encodings:
        e.code = encode_probe(e, mode)
    results = probe([e.code + FILL for e in encodings], mode)
    disassemble = Disassembler(mode)
    for e, (stop, vector, rip) in zip(encodings, results):
        e.stop, e.vector, e.rip = stop, vector, rip
        e.text, e.size = disassemble(e.code + FILL)
        if e.text is None and stop == 0:
            e.size = rip - 1
    return encodings


def exists(e):
    """Whether the host executed it: any outcome but #UD, unless that was the next instruction's
    (the probe's operand bytes, after an opcode that takes none)."""
    return not (e.stop == 1 and e.vector == INVALID_OPCODE and e.rip == 0)
