"""Which encodings are #UD: the whole surveyed opcode space (opcode_space.py) as one run-length
coded string of outcomes per space, which `hwcorpus/opcode_map.rs` walks in the same order."""

import os
import re

from hwcorpus import OUT, MODE_COMPAT32, MODE_USER64
from opcode_space import (LOCK, MAP_0F, MAP_0F38, MAP_0F3A, PRIVILEGED_MOVES, evex_space, exists, legacy_space, survey, vex_space)
from sweep import NOT_ON_AMD, mnemonic_of

UNDEFINED, DEFINED, NOT_COMPARED = 0, 1, 2
OP_SYSRET = 0x07

# What Zen 5 has and the recording host does not.
ONLY_ON_AMD = re.compile(
    r"extrq|insertq|movnts[sd]|clzero|monitorx|mwaitx|rdpru|mcommit|vp2intersect[dq]|invlpgb|"
    r"tlbsync|vmrun|vmload|vmsave|stgi|clgi|skinit|invlpga|psmash|pvalidate|rmp.*|"
    # protection keys: Linux leaves CR4.PKE clear on this host
    r"rdpkru|wrpkru")
# Hint encodings (0f 1c /0 and f3 0f ae /4) that are NOPs or #UD by CPU generation.
HINTS = re.compile(r"cldemote|ptwrite.*|xacquire|xrelease")


def expectation(e):
    name = mnemonic_of(e.text)
    if e.space == "legacy" and e.pp == LOCK and e.map == MAP_0F and e.op in PRIVILEGED_MOVES:
        return NOT_COMPARED  # AMD's lock mov cr0 is mov cr8 (APM vol. 3, MOV CRn)
    if e.map == MAP_0F and e.op == OP_SYSRET and e.space == "legacy":
        # AMD's works in compatibility mode too
        return DEFINED if exists(e) else NOT_COMPARED
    if HINTS.fullmatch(name):
        return NOT_COMPARED
    if ONLY_ON_AMD.fullmatch(name):
        return NOT_COMPARED
    fp16 = e.space == "evex" and (e.map > MAP_0F3A or e.map == MAP_0F3A and e.pp == 0)
    if fp16 or NOT_ON_AMD.fullmatch(name):
        # AVX512-FP16, AMX, TSX and the rest are #UD on a CPU without them
        return UNDEFINED
    if e.map == MAP_0F38 and e.op == 0xF8 and e.space == "legacy" and e.pp != b"\x66":
        return UNDEFINED  # enqcmd, enqcmds
    return DEFINED if exists(e) else UNDEFINED


SPACES = [("legacy64", lambda: legacy_space(MODE_USER64), MODE_USER64),
          ("legacy32", lambda: legacy_space(MODE_COMPAT32), MODE_COMPAT32),
          ("vex64", vex_space, MODE_USER64), ("vex32", vex_space, MODE_COMPAT32),
          ("evex64", evex_space, MODE_USER64), ("evex32", evex_space, MODE_COMPAT32)]


def run_lengths(values):
    """(value | length << 2) as LEB128, one per run."""
    out = bytearray()
    at = 0
    while at < len(values):
        end = at
        while end < len(values) and values[end] == values[at]:
            end += 1
        number = values[at] | (end - at) << 2
        while number >= 0x80:
            out.append(number & 0x7F | 0x80)
            number >>= 7
        out.append(number)
        at = end
    return bytes(out)


def write():
    for name, space, mode in SPACES:
        values = [expectation(e) for e in survey(space(), mode)]
        data = run_lengths(values)
        with open(os.path.join(OUT, "data", f"opcodes_{name}.bin"), "wb") as f:
            f.write(data)
        print(f"opcodes_{name}: {len(values)} encodings, {values.count(DEFINED)} defined, "
              f"{values.count(NOT_COMPARED)} not compared, {len(data)} bytes")


if __name__ == "__main__":
    write()
