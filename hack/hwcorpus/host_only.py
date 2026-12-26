#!/usr/bin/env python3
"""What the recording host executes and the emulated CPU does not have: AVX512-FP16, AMX, TSX,
serialize, cldemote and the load-tracking hints. The emulator's answer to all of them is #UD, which
the opcode map checks, so nothing here is replayed in Rust: this is for a formal model.

    host_only.py record [--seed N --scale N --output DIRECTORY]
    host_only.py check       runs what is recorded again and compares; needs a processor with them

host_only/fp16.bin and host_only/misc.bin are HWC1 files like the crate's. host_only/amx.bin
("HWT1", u32 count) has for each case: u8 length and name, u8 length and assembly, u8 length and
code, the 64-byte tile configuration, tiles 0 to 2 before it and then u8 trap number (0 when it
finished, the others then absent), u32 MXCSR, the configuration as sttilecfg stores it, and tiles 0
to 7 afterwards, each as u16 length and its rows packed; tile 7 stands for the memory an
instruction stored to, without the zeros at its end. No tile is there after a configuration under
which they cannot be stored (a start_row past the rows, a width that is no multiple of 4). The code finds the configuration at rdi, tile 1's bytes at rsi, 32 in rdx
and that memory at rcx. host_only/provenance.json is the processor they come from."""

import argparse
import json
import os
import struct
import subprocess

import provenance
import sweep
from hwcorpus import (ARITH, BUILD, Case, DF, HERE, MODE_COMPAT32, MODE_USER64, OVERRIDE_MODE, OVERRIDE_RFLAGS, Rng,
                      SCRATCH, assemble, corpus_bytes, run_on_host)
from opcode_space import evex_space, exists

DIRECTORY = os.path.join(HERE, "host_only")
COMMITTED_SEED = 0x7404
RAX, RCX, RDX, RBX, RSI = 0, 1, 2, 3, 6


def fp16_cases(seed, scale):
    """The sweep, over the encodings it leaves out."""
    ordinary = sweep.wanted
    sweep.wanted = lambda e: sweep.half_precision(e) and exists(e) and bool(e.text)
    try:
        cases = sweep.sweep(evex_space(), MODE_USER64, seed, scale)
    finally:
        sweep.wanted = ordinary
    return sorted(cases, key=lambda case: case.name)


# A transaction may abort for no reason of its own, so they are tried until one commits; ebx says
# that one did, and what the last abort left in eax is dropped.
def transaction(inside, after=""):
    return (f"mov ecx, 1000000\n1:\nxbegin 2f\n{inside}\nxend\n{after}\nmov ebx, 1\njmp 3f\n2:\ndec ecx\njnz 1b\n"
            f"xor ebx, ebx\n3:\nxor ecx, ecx\nxor eax, eax")


# These always abort, with a status that says why; the retry bit and what an interrupt leaves are
# not the program's doing, so the first abort with the explicit bit counts.
def aborted(inside):
    return (f"mov ecx, 1000000\n1:\nxbegin 2f\nmov qword ptr [rsi], rdx\n{inside}\n2:\ntest al, 1\njnz 3f\ndec ecx\n"
            f"jnz 1b\n3:\nmov rdx, qword ptr [rsi]\nxor ecx, ecx")


MISC = [
    ("serialize", "serialize"), ("cldemote", "cldemote byte ptr [rsi]"), ("cldemote", "cldemote byte ptr [0x100]"),
    ("xsusldtrk", "xsusldtrk"), ("xresldtrk", "xresldtrk"),
    ("xtest", "xtest"), ("xend", "xend"), ("xabort", "xabort 0x5a"),
    ("xbegin_commits", transaction("mov qword ptr [rsi], rdx\nadd qword ptr [rsi + 8], 5")),
    ("xbegin_commits", transaction("xtest\nsetnz byte ptr [rsi]")),
    ("xbegin_commits", transaction("xbegin 2f\nxend\nxtest\nsetnz byte ptr [rsi]", "xtest\nsetnz byte ptr [rsi + 1]")),
    ("xabort_undoes", aborted("xabort 0x5a")), ("xabort_undoes", aborted("xabort 0xff")),
    ("xabort_undoes", aborted("xbegin 2f\nxabort 0x11")),
    ("hle", "xacquire lock add dword ptr [rsi], 7\nxrelease lock sub dword ptr [rsi], 7"),
    ("tilerelease", "tilerelease"),
]


def misc_cases(seed):
    rng = Rng(seed)
    cases = []
    for name, asm in MISC:
        for mode in (MODE_USER64, MODE_COMPAT32):
            if mode == MODE_COMPAT32 and ("[rsi" in asm or "[0x" in asm or name == "tilerelease"):
                continue
            overrides = {RSI: SCRATCH + 0x4000, OVERRIDE_MODE: mode, OVERRIDE_RFLAGS: rng.next() & ARITH}
            if mode == MODE_COMPAT32:
                overrides[4] = 0x7FF000
            cases.append(Case(name, (".code32\n" if mode == MODE_COMPAT32 else "") + asm, rng.next(), overrides,
                              ARITH | DF))
    return cases


def tile_config(shapes, palette=1, start_row=0):
    config = bytearray(64)
    config[0], config[1] = palette, start_row
    for tile, (rows, row_bytes) in enumerate(shapes):
        struct.pack_into("<H", config, 16 + 2 * tile, row_bytes)
        config[48 + tile] = rows
    return config


TILE_BYTES, ROW_BYTES, TILES = 1024, 64, 8
JOB = struct.Struct("<64s1024s1024s1024sII64s")
ANSWER = struct.Struct("<IIII64s8192s")
PRODUCTS = ["tdpbssd", "tdpbsud", "tdpbusd", "tdpbuud", "tdpbf16ps"]
BF16 = [0x0000, 0x8000, 0x3F80, 0xBF80, 0x0001, 0x007F, 0x0080, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0, 0x7F81, 0x4049, 0xC2F7]


class TileCase:
    def __init__(self, name, asm, config, rng, floats=False, load_first=True):
        self.name, self.asm, self.config, self.load_first = name, asm, bytes(config), load_first
        self.sources = []
        for tile in range(3):
            rows, row_bytes = self.config[48 + tile], self.config[16 + 2 * tile]
            size = rows * row_bytes if load_first else 0
            if floats and tile:
                words = [rng.choice(BF16) if rng.chance(1, 3) else 0x3000 + rng.below(0x2000) | rng.below(2) << 15
                         for _ in range(size // 2)]
                self.sources.append(struct.pack(f"<{len(words)}H", *words))
            elif floats:
                self.sources.append(b"".join(struct.pack("<I", rng.choice([0, 0x3F800000, 0x7F800000, 0x00000001]) if rng.chance(1, 3)
                                                         else 0x30000000 + rng.below(0x20000000)) for _ in range(size // 4)))
            else:
                self.sources.append(bytes(rng.choice([0, 0x7F, 0x80, 0xFF]) if rng.chance(1, 4) else rng.below(256)
                                          for _ in range(size)))
        self.code = None


def tile_cases(seed, scale):
    rng = Rng(seed)
    cases = []
    for name in PRODUCTS:
        shapes = [(1, 1, 1), (4, 4, 4), (3, 5, 2), (16, 16, 16), (2, 16, 3), (16, 1, 1), (1, 16, 16)]
        shapes += [tuple(1 + rng.below(6) for _ in range(3)) for _ in range(9 * scale)]
        for rows, inner, columns in shapes:
            config = tile_config([(rows, 4 * columns), (rows, 4 * inner), (inner, 4 * columns)])
            cases.append(TileCase(name, f"{name} tmm0, tmm1, tmm2", config, rng, "bf16" in name))
        # Shapes that do not fit each other, a tile without rows, and the same tile twice are #UD.
        good = [(4, 16), (4, 16), (4, 16)]
        for bad in ([(3, 16), *good[1:]], [(4, 12), *good[1:]], [good[0], (4, 12), good[2]], [good[0], good[1], (0, 0)]):
            cases.append(TileCase(name, f"{name} tmm0, tmm1, tmm2", tile_config(bad), rng))
        cases.append(TileCase(name, f"{name} tmm0, tmm1, tmm1", tile_config(good), rng))
        cases.append(TileCase(name, f"{name} tmm0, tmm1, tmm2", tile_config(good), rng, load_first=False))
    small = [(3, 8), (3, 8), (2, 12), (5, 64)]
    for asm in ("tilezero tmm0", "tilezero tmm3", "tilezero tmm5", "tilerelease", "tileloadd tmm3, [rsi + rdx]",
                "tileloadd tmm0, [rsi + rdx*2]", "tileloaddt1 tmm3, [rsi + rdx]", "tileloadd tmm0, [rsi + riz]",
                "tileloadd tmm5, [rsi + rdx]", "tilestored [rcx + rdx], tmm0", "tilestored [rcx + rdx*2], tmm1",
                "neg rdx\ntileloadd tmm0, [rsi + rdx + 128]", "neg rdx\ntilestored [rcx + rdx + 128], tmm2",
                "tileloadd tmm0, [0x100 + rdx]", "sttilecfg [rcx]", "ldtilecfg [rdi]"):
        cases.append(TileCase(asm.split("\n")[-1].split()[0], asm, tile_config(small), rng))
    # start_row: a load or store begins there and leaves it zero; the products need it zero.
    for start in (1, 2, 4):
        for asm in ("tileloadd tmm3, [rsi + rdx]", "tilestored [rcx + rdx], tmm3", "tdpbssd tmm0, tmm1, tmm2",
                    "tilezero tmm3", "tileloadd tmm0, [rsi + rdx]"):
            cases.append(TileCase("start_row", "ldtilecfg [rdi]\n" + asm, tile_config([(4, 16)] * 4, start_row=start), rng,
                                  load_first=False))
    # Configurations ldtilecfg refuses (#GP), and palette 0, which releases.
    for config in (tile_config(small, palette=0), tile_config(small, palette=2), tile_config([(17, 64)]), tile_config([(1, 65)]),
                   tile_config([(1, 0)]), tile_config([(0, 4)]), tile_config([(16, 64)] * 8), tile_config(small, start_row=16),
                   tile_config([(4, 6)]), tile_config([]), bytes([1, 0, 1]) + bytes(61), bytes([1] + [0] * 31 + [4] + [0] * 31),
                   bytes([1] + [0] * 55 + [1] + [0] * 7)):
        cases.append(TileCase("ldtilecfg", "ldtilecfg [rdi]", config, rng, load_first=False))
    snippets = [Case(case.name, case.asm, 0) for case in cases]
    assemble(snippets, ["-mamx-tile", "-mamx-int8", "-mamx-bf16"])
    assert len(snippets) == len(cases)
    for case, snippet in zip(cases, snippets):
        case.code = snippet.code[:-1]
    return cases


def amx_runner():
    os.makedirs(BUILD, exist_ok=True)
    binary, source = os.path.join(BUILD, "amx_runner"), os.path.join(HERE, "amx_runner.c")
    if not os.path.exists(binary) or os.path.getmtime(source) > os.path.getmtime(binary):
        subprocess.run(["gcc", "-O2", "-mamx-tile", "-Wall", "-Wextra", "-o", binary, source], check=True)
    return binary


def run_tiles(jobs):
    """[(trap, mxcsr, configuration, tiles)] for (code, config, sources, load_first) jobs."""
    stream = b""
    for code, config, sources, load_first in jobs:
        padded = []
        for tile, source in enumerate(sources):
            row_bytes = config[16 + 2 * tile]
            rows = [source[at:at + row_bytes].ljust(ROW_BYTES, b"\0") for at in range(0, len(source), row_bytes or 1)]
            padded.append(b"".join(rows).ljust(TILE_BYTES, b"\0"))
        stream += JOB.pack(config, *padded, load_first, len(code), code)
    done = subprocess.run([amx_runner()], input=stream, capture_output=True, check=True)
    answers = []
    for signal, trap, mxcsr, lost, config, data in ANSWER.iter_unpack(done.stdout):
        assert (signal == 0) == (trap == 0)
        tiles = []
        for tile in range(TILES):
            image = data[tile * TILE_BYTES:(tile + 1) * TILE_BYTES]
            row_bytes = config[16 + 2 * tile]
            packed = b"".join(image[row * ROW_BYTES:row * ROW_BYTES + row_bytes] for row in range(config[48 + tile]))
            tiles.append(image.rstrip(b"\0") if tile == 7 else b"" if lost else packed)
        answers.append((trap, mxcsr, config, tiles))
    assert len(answers) == len(jobs)
    return answers


def amx_bytes(cases):
    answers = run_tiles([(case.code, case.config, case.sources, case.load_first) for case in cases])
    out = b"HWT1" + struct.pack("<I", len(cases))
    for case, answer in zip(cases, answers):
        for text in (case.name.encode(), case.asm.encode(), case.code):
            out += struct.pack("<B", len(text)) + text
        out += case.config + struct.pack("<B", case.load_first)
        for source in case.sources:
            out += struct.pack("<H", len(source)) + source
        out += answer_bytes(answer)
    return out


def answer_bytes(answer):
    trap, mxcsr, config, tiles = answer
    if trap:
        return struct.pack("<B", trap)
    return struct.pack("<BI", trap, mxcsr) + config + b"".join(struct.pack("<H", len(tile)) + tile for tile in tiles)


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, size):
        self.at += size
        assert self.at <= len(self.data)
        return self.data[self.at - size:self.at]

    def number(self, size):
        return int.from_bytes(self.take(size), "little")


def recorded_cases(data):
    """The Cases of an HWC1 file, with their recorded outcomes."""
    r = Reader(data)
    assert r.take(4) == b"HWC1"
    blobs = [r.take(r.number(4)) for _ in range(r.number(4))]
    cases = []
    for _ in range(r.number(4)):
        name, source = r.take(r.number(2)).decode(), r.take(r.number(4)).decode()
        blob, entry, seed = r.number(4), r.number(4), r.number(8)
        overrides = {r.number(1): r.number(8) for _ in range(r.number(1))}
        case = Case(name, source, seed, overrides, r.number(4), entry=entry)
        case.code = blobs[blob]
        case.expected = r.take(r.number(4))
        cases.append(case)
    assert r.at == len(data)
    return cases


def check_cases(path):
    cases = recorded_cases(open(path, "rb").read())
    recorded = [case.expected for case in cases]
    run_on_host(cases, [])
    different = [case.name for case, before in zip(cases, recorded) if case.expected != before]
    print(f"{os.path.basename(path)}: {len(cases)} cases, {len(different)} differ {different[:10]}")
    return not different


def check_tiles(path):
    r = Reader(open(path, "rb").read())
    assert r.take(4) == b"HWT1"
    names, jobs, recorded = [], [], []
    for _ in range(r.number(4)):
        names.append(r.take(r.number(1)).decode())
        r.take(r.number(1))
        code, config, load_first = r.take(r.number(1)), r.take(64), r.number(1)
        jobs.append((code, config, [r.take(r.number(2)) for _ in range(3)], load_first))
        start = r.at
        if not r.number(1):
            r.take(4 + 64)
            for _tile in range(TILES):
                r.take(r.number(2))
        recorded.append(r.data[start:r.at])
    assert r.at == len(r.data)
    different = [name for name, answer, before in zip(names, run_tiles(jobs), recorded) if answer_bytes(answer) != before]
    print(f"{os.path.basename(path)}: {len(names)} cases, {len(different)} differ {different[:10]}")
    return not different


def record(directory, seed, scale):
    os.makedirs(directory, exist_ok=True)
    fp16 = fp16_cases(seed, scale)
    misc = misc_cases(seed)
    assemble(fp16)
    assemble(misc)
    for name, cases in (("fp16", fp16), ("misc", misc)):
        run_on_host(cases, [])
        if name == "fp16":
            cases = [case for case in cases if not sweep.page_fault(case)]
        write(directory, name, corpus_bytes(cases, []), len(cases))
    tiles = tile_cases(seed, scale)
    write(directory, "amx", amx_bytes(tiles), len(tiles))
    with open(os.path.join(directory, "provenance.json"), "w") as f:
        json.dump(provenance.identity(), f, indent=1)
        f.write("\n")


def write(directory, name, data, count):
    with open(os.path.join(directory, name + ".bin"), "wb") as f:
        f.write(data)
    print(f"{name}: {count} cases, {len(data)} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("record", "check"))
    parser.add_argument("--seed", type=int, default=COMMITTED_SEED)
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--output", default=DIRECTORY)
    options = parser.parse_args()
    if options.command == "record":
        record(options.output, options.seed, options.scale)
        return
    with open(os.path.join(options.output, "provenance.json")) as f:
        if json.load(f) != provenance.identity():
            print("another processor recorded these; approximations and NaN choices may differ")
    results = [check_cases(os.path.join(options.output, name + ".bin")) for name in ("fp16", "misc")]
    raise SystemExit(not all([*results, check_tiles(os.path.join(options.output, "amx.bin"))]))


if __name__ == "__main__":
    main()
