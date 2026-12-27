"""Runs one instruction over many register vectors on the host, through undefined_probe.c."""

import os
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor

from hwcorpus import BUILD, HERE

VECTOR = struct.Struct("<6QQII16s16sI108s")
FCW_RESET, MXCSR_RESET = 0x37F, 0x1F80
JOBS = 4


def probe_path():
    os.makedirs(BUILD, exist_ok=True)
    binary, source = os.path.join(BUILD, "undefined_probe"), os.path.join(HERE, "undefined_probe.c")
    if not os.path.exists(binary) or os.path.getmtime(source) > os.path.getmtime(binary):
        subprocess.run(["gcc", "-O2", "-no-pie", "-Wall", "-Wextra", "-o", binary, source], check=True)
    return binary


def x87_image(registers=(), codes=0, fcw=FCW_RESET):
    """An frstor image with `registers` (80-bit integers) as ST(0) on and the condition codes set."""
    top = 8 - len(registers) & 7
    tags = 0xFFFF
    for position in range(len(registers)):
        tags &= ~(3 << 2 * (top + position))
    image = struct.pack("<7I", 0xFFFF0000 | fcw, 0xFFFF0000 | top << 11 | codes, 0xFFFF0000 | tags,
                        0, 0, 0, 0xFFFF0000)
    for position in range(8):
        value = registers[position] if position < len(registers) else 0
        image += value.to_bytes(10, "little")
    return image


NO_X87 = x87_image()


class After:
    """What a vector looks like after the instruction."""

    __slots__ = ("gpr", "rflags", "fault", "xmm", "mxcsr", "x87")

    def __init__(self, fields):
        self.gpr, self.rflags, self.fault = fields[:6], fields[6], fields[8]
        self.xmm, self.mxcsr, self.x87 = fields[9:11], fields[11], fields[12]

    def fsw(self):
        return int.from_bytes(self.x87[4:6], "little")

    def st(self, position):
        return int.from_bytes(self.x87[28 + 10 * position:38 + 10 * position], "little")


def pack(gpr=(0,) * 6, rflags=2, noise=0, xmm=(bytes(16), bytes(16)), mxcsr=MXCSR_RESET, x87=NO_X87):
    return VECTOR.pack(*gpr, rflags | 2, noise, 0, *xmm, mxcsr, x87)


def run(code, vectors, bits=64):
    """The `After` of each packed vector. `code` must not touch memory or the stack."""
    binary = probe_path()

    def one(part):
        job = struct.pack("<III", len(code), bits, len(part)) + code + b"".join(part)
        done = subprocess.run([binary], input=job, capture_output=True, check=True)
        assert len(done.stdout) == VECTOR.size * len(part)
        return [After(fields) for fields in VECTOR.iter_unpack(done.stdout)]

    size = max(len(vectors) // JOBS + 1, 1000)
    parts = [vectors[at:at + size] for at in range(0, len(vectors), size)]
    with ThreadPoolExecutor(JOBS) as pool:
        return [after for part in pool.map(one, parts) for after in part]
