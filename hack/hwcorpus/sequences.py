#!/usr/bin/env python3
"""Random programs of 5 to 200 instructions, recorded on this host and replayed on the emulator: how
instructions work together, which cases of one instruction cannot show.

    python3 hack/hwcorpus/sequences.py hunt --count 1000000 [--seed N] [--profile flags] [--mode 32]
    python3 hack/hwcorpus/sequences.py minimise PROFILE:MODE:SEED...   # to the shortest that still differs
    python3 hack/hwcorpus/sequences.py show PROFILE:MODE:SEED
    python3 hack/hwcorpus/sequences.py triage target/hwcorpus/sequences/failures-N.txt
    python3 hack/hwcorpus/gen.py sequences                             # the committed corpus

`hunt` keeps nothing but the names of the programs that differ (in target/hwcorpus/sequences/): a
program's profile, mode and seed are all it takes to make it again. `minimise` records every
candidate on the host, so what it ends with is a disagreement with hardware like the first."""

import argparse
import heapq
import multiprocessing
import os
import re
import struct
import subprocess
import time

from hwcorpus import (ARITH, BUILD, CODE_BASE, DF, MODE_COMPAT32, MODE_USER64, REPO, Case, Rng,
                      corpus_bytes, run_on_host, runner_path)
from opcode_space import Disassembler
from sequences_cases import kept_cases, x87_cases
from sequences_forms import CODES, host_name, vector_forms
from sequences_generate import PROFILES, generate
from sequences_program import BRANCH, CALL, HALT, JUMP, LABEL, SWITCH, link, mask_at, undefined_at

DIRECTORY = os.path.join(BUILD, "sequences")
MODES = {"0": None, "64": MODE_USER64, "32": MODE_COMPAT32}
MODE_NAMES = {value: name for name, value in MODES.items()}
STOP_HALT, STOP_FAULT, STOP_TIMEOUT = 0, 1, 2
INVALID_OPCODE, PAGE_FAULT, SIMD_ERROR = 6, 14, 19
UD2 = b"\x0f\x0b"
PREFIXES = rb"[\x26\x2e\x36\x3e\x64-\x67\xf2\xf3]*[\x40-\x4f]?"
MMX_STORE = re.compile(rb"[\x40-\x4f]?\x0f[\x7e\x7f\xe7\xf7]", re.S)
MMX_CONVERSION = re.compile(rb"\x66?[\x40-\x4f]?\x0f[\x2a\x2c\x2d]", re.S)
X87_STORE = re.compile(PREFIXES + rb"[\xd9\xdb\xdd\xdf][\x30-\x3f\x70-\x7f\xb0-\xbf]", re.S)
MASKED_MOVE = re.compile(rb"\xc4..[\x2c-\x2f\x8c\x8e]", re.S)
X87_COMPARE = re.compile(PREFIXES + rb"[\xdb\xdf][\xe8-\xf7]", re.S)
FSW_ERROR_SUMMARY = 1 << 7
IDENTITY_MAPPED = 32 << 20  # HARNESS_RAM_BYTES in testkit.rs
# A program's batch in one recorder and one replayed file.
BATCH = 500
FILE_CASES = 16_000


def make_case(program, name="program"):
    """The Case of a Program, or None if a flag nobody defined is read or a branch does not reach."""
    before, bad = undefined_at(program.atoms)
    code, offsets = link(program.atoms, program.entry)
    if bad is not None or code is None:
        return None
    case = Case(name, "", program.seed, program.overrides, 0, None, program.entry)
    case.code, case.offsets, case.before, case.program = code, offsets, before, program
    return case


def error_pending(expected):
    """Whether an unmasked x87 exception was pending at the end."""
    at = 14
    (changed,) = struct.unpack_from("<H", expected, at)
    at += 2 + 8 * bin(changed).count("1") + 8 + 4
    return expected[at] and struct.unpack_from("<H", expected, at + 3)[0] & FSW_ERROR_SUMMARY


def finish(case):
    """Sets what may be compared, now that it is known where the program stopped. Returns why it
    cannot be used, or None."""
    stop, vector = case.expected[0], case.expected[1]
    if stop == STOP_TIMEOUT:
        return "ran out of time"
    (rip,) = struct.unpack_from("<Q", case.expected, 6)
    if stop == STOP_FAULT and vector == PAGE_FAULT:
        (address,) = struct.unpack_from("<Q", case.expected, len(case.expected) - 8)
        if address >> 32:
            return "page fault above 4 GiB"
        if case.program.mode is None and address < IDENTITY_MAPPED:
            return "page fault where the emulator's machine has memory"
        if case.program.mode == MODE_COMPAT32 and address >= 0xFFFFFF00:
            # Whether an access over the end of a 4 GiB segment wraps or faults is up to the
            # processor (SDM vol. 3, 5.3).
            return "wraps around the segment"
    at = rip - CODE_BASE
    if not 0 <= at < len(case.code):
        # A jump into the void: which atom it was cannot be told from here.
        undefined = ARITH | CODES
    else:
        index, undefined = mask_at(at, stop == STOP_HALT, case.offsets, case.before)
        if undefined is None:
            return "stopped where no path leads"
        atom = case.program.atoms[index]
        if stop == STOP_FAULT and vector == INVALID_OPCODE and atom.code != UD2:
            # Operands the instruction refuses. A feature this processor lacks would look the same,
            # and must not be recorded as an encoding that does not exist.
            return "invalid opcode"
        if stop == STOP_FAULT and vector == PAGE_FAULT:
            if MMX_STORE.match(atom.code):
                # the recording host has already put the x87 unit in MMX state when the store faults,
                # which no manual says.
                return "page fault in an MMX store"
            if atom.code[0] == 0x62 and atom.code[3] & 7 or MASKED_MOVE.match(atom.code):
                # CR2 may be the last byte of a masked access that crosses pages (on the recording host), not
                # the first that is missing.
                return "page fault under a mask"
            if X87_STORE.match(atom.code):
                # Of 10 bytes across a page's end the recording host has written the first 8.
                return "page fault in an x87 store"
        if stop == STOP_FAULT and vector == SIMD_ERROR and MMX_CONVERSION.match(atom.code):
            # As for a store: the x87 unit is in MMX state already.
            return "floating-point fault in an MMX conversion"
        if error_pending(case.expected):
            # A comparison with an empty register sets the condition codes on the recording host although
            # the exception is not masked; the manuals only say what a masked one does.
            undefined |= CODES
            if any(X87_COMPARE.match(a.code) for a in case.program.atoms):
                return "unmasked comparison into the flags"
        if stop == STOP_FAULT and at != case.offsets[index]:
            undefined |= atom.undefines
    case.flags_mask = ARITH & ~undefined | DF | undefined & CODES
    return None


def seeds(seed, count, profile, mode):
    """(profile, mode, seed) of each program of a hunt."""
    rng = Rng(seed)
    profiles = [profile] if profile else sorted(PROFILES)
    for _ in range(count):
        name = rng.choice(profiles)
        pick = rng.below(10)
        chosen = MODES[mode] if mode else None if pick < 2 else MODE_USER64 if pick < 7 else \
            MODE_COMPAT32
        yield name, chosen, rng.next()


def record_batch(names):
    """(the cases that can be compared, how many were dropped and why)."""
    cases, dropped = [], {}
    for profile, mode, seed in names:
        case = make_case(generate(seed, profile, mode))
        if case is None:
            dropped["not linked"] = dropped.get("not linked", 0) + 1
            continue
        case.name = f"{profile}:{MODE_NAMES[mode]}:{seed:x}"
        cases.append(case)
    run_on_host(cases, [], "--quick")
    kept = []
    for case in cases:
        reason = finish(case)
        if reason:
            dropped[reason] = dropped.get(reason, 0) + 1
        else:
            kept.append(case)
    return kept, dropped


def hunt_batch(names):
    """The same for the workers of a hunt: a corpus file, names, what was dropped, faults."""
    kept, dropped = record_batch(names)
    return (corpus_bytes(kept, []), [case.name for case in kept], dropped,
            sum(case.expected[0] for case in kept))


def join_files(parts):
    """One corpus file from several: blobs and records are renumbered."""
    blobs, records, blob_count, case_count = bytearray(), bytearray(), 0, 0
    for data in parts:
        (count,) = struct.unpack_from("<I", data, 4)
        at = 8
        for _ in range(count):
            at += 4 + struct.unpack_from("<I", data, at)[0]
        blobs += data[8:at]
        (cases,) = struct.unpack_from("<I", data, at)
        body = bytearray(data[at + 4:])
        at = 0
        for _ in range(cases):
            at += 2 + struct.unpack_from("<H", body, at)[0]
            at += 4 + struct.unpack_from("<I", body, at)[0]
            struct.pack_into("<I", body, at, struct.unpack_from("<I", body, at)[0] + blob_count)
            at += 16
            at += 1 + 9 * body[at] + 4
            at += 4 + struct.unpack_from("<I", body, at)[0]
        records += body
        blob_count += count
        case_count += cases
    return b"HWC1" + struct.pack("<I", blob_count) + blobs + struct.pack("<I", case_count) + records


FAILED = re.compile(r"^FAILED (\d+) (\S+) (\S+)\n((?:    .*\n)*)", re.M)


def replay(path, options):
    """{case index: (engines, details)} of the programs in a file that differ from the hardware."""
    command = [options.test] if options.test else \
        ["cargo", "test", "--release", "-p", "uemulator", "--lib", "--"]
    done = subprocess.run(command + ["--ignored", "--nocapture", "--exact",
                                     "cpu::hwcorpus::sequences_hunt::replay"], cwd=REPO, check=False,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                          env={**os.environ, "UEMULATOR_SEQUENCES": path,
                               "UEMULATOR_SEQUENCES_THREADS": str(options.jobs)})
    if "REPLAYED" not in done.stdout:
        raise SystemExit(f"the replay of {path} ended early: {done.stdout[-2000:]}")
    return {int(m[1]): (m[3], m[4]) for m in FAILED.finditer(done.stdout)}


def hunt(options):
    os.makedirs(DIRECTORY, exist_ok=True)
    runner_path()
    recording = host_name()
    print(f"recording on {recording}", flush=True)
    for mode in {"32": [MODE_COMPAT32], None: [MODE_USER64, MODE_COMPAT32]}.get(options.mode,
                                                                                  [MODE_USER64]):
        vector_forms(mode)
    start, total, failed, dropped, faults = time.time(), 0, 0, {}, 0
    log = os.path.join(DIRECTORY, f"failures-{options.seed:x}.txt")
    names = seeds(options.seed, options.count, options.profile, options.mode)
    with multiprocessing.Pool(options.jobs) as pool, open(log, "a") as failures:
        while True:
            chunk = [name for _, name in zip(range(FILE_CASES), names)]
            if not chunk:
                break
            parts, case_names = [], []
            for data, kept, reasons, stops in pool.imap(
                    hunt_batch, [chunk[at:at + BATCH] for at in range(0, len(chunk), BATCH)]):
                parts.append(data)
                case_names += kept
                faults += stops
                for reason, count in reasons.items():
                    dropped[reason] = dropped.get(reason, 0) + count
            if host_name() != recording:
                raise SystemExit(f"the processor changed to {host_name()}: start again")
            path = os.path.join(DIRECTORY, f"hunt-{options.seed:x}.bin")
            with open(path, "wb") as f:
                f.write(join_files(parts))
            found = replay(path, options)
            for index, (engines, details) in sorted(found.items()):
                failures.write(f"{case_names[index]} {engines}\n{details}")
            failures.flush()
            total += len(case_names)
            failed += len(found)
            print(f"{total} programs, {faults} ended in a fault, {failed} differ, dropped {dropped}, "
                  f"{time.time() - start:.0f} s", flush=True)
            os.remove(path)
    print(f"the ones that differ are in {log}")


def parse_name(name):
    profile, mode, seed = name.split(":")
    return generate(int(seed, 16), profile, MODES[mode])


def disassemble(case):
    """The program as text, one instruction a line, with the offsets that branches name."""
    mode = MODE_COMPAT32 if case.program.mode == MODE_COMPAT32 else MODE_USER64
    decode = Disassembler(mode)
    lines = [".code32"] if mode == MODE_COMPAT32 else []
    targets = {case.offsets[i] for i, atom in enumerate(case.program.atoms) if atom.kind == LABEL}
    for atom, start in zip(case.program.atoms, case.offsets):
        if atom.kind == LABEL:
            continue
        end = start + len(atom.code)
        if atom.kind in (BRANCH, JUMP):
            end = start + 1
        at = start
        while at < end:
            text, size = decode(case.code[at:at + 15], CODE_BASE + at)
            if text is None:
                text, size = f".byte {case.code[at]:#04x}", 1
            mark = f"{CODE_BASE + at:#x}: " if at in targets else ""
            targets.discard(at)
            lines.append(mark + text)
            at += size
    return "\n".join(lines)


class Minimiser:
    """Removes atoms as long as the program still differs from the hardware on the same engines."""

    def __init__(self, options):
        self.options = options
        self.path = os.path.join(DIRECTORY, f"minimise-{os.getpid()}.bin")
        self.tried = 0

    def failing(self, programs):
        """The indices of the programs that differ, with what the replay said."""
        cases = []
        for index, program in enumerate(programs):
            case = make_case(program, str(index))
            if case is not None:
                cases.append(case)
        self.tried += len(cases)
        if not cases:
            return {}
        run_on_host(cases, [], "--quick")
        cases = [case for case in cases if finish(case) is None]
        with open(self.path, "wb") as f:
            f.write(corpus_bytes(cases, []))
        return {int(cases[index].name): report
                for index, report in replay(self.path, self.options).items()}

    def without(self, program, removed):
        atoms = [atom for index, atom in enumerate(program.atoms) if index not in removed]
        used = set()
        for atom in atoms:
            if atom.kind in (JUMP, BRANCH, CALL):
                used.add(atom.target)
            elif atom.kind == SWITCH:
                used.update(atom.target)
        placed = {atom.target for atom in atoms if atom.kind == LABEL}
        if used - placed or not any(atom.kind == HALT for atom in atoms):
            return None
        atoms = [atom for atom in atoms if atom.kind != LABEL or atom.target in used]
        return self.variant(program, atoms)

    @staticmethod
    def variant(program, atoms, overrides=None, entry=None):
        made = type(program)(atoms, program.mode, program.seed,
                             program.overrides if overrides is None else overrides,
                             program.entry if entry is None else entry, program.profile)
        return made

    def minimise(self, program):
        found = self.failing([program])
        if not found:
            return None, None
        engines, details = found[0]
        kind = lambda text: re.sub(r"hardware.*|0x\w+", "", text.split("\n", 1)[0])
        same = lambda report: report[0] == engines and kind(report[1]) == kind(details)
        size = max(1, len(program.atoms) // 2)
        while True:
            chunks = [set(range(at, min(at + size, len(program.atoms))))
                      for at in range(0, len(program.atoms), size)]
            programs = [self.without(program, chunk) for chunk in chunks]
            tried = [(chunk, made) for chunk, made in zip(chunks, programs) if made]
            found = {index for index, report in self.failing([made for _, made in tried]).items()
                     if same(report)}
            good = [tried[index][0] for index in sorted(found)]
            if good:
                # As many of them at once as still fail.
                together = [set().union(*good[:count]) for count in
                            sorted({len(good), len(good) // 2, len(good) // 4, 1} - {0},
                                   reverse=True)]
                made = [self.without(program, chunk) for chunk in together]
                made = [m for m in made if m]
                reports = {i: r for i, r in self.failing(made).items() if same(r)}
                program = made[min(reports)] if reports else self.without(program, good[0])
                size = min(size, max(1, len(program.atoms) // 2))
                continue
            if size == 1:
                break
            size = max(1, size // 2)
        # A jump over nothing, padding and settings that do not matter.
        for made in (self.variant(program, program.atoms, entry=0),
                     *(self.variant(program, program.atoms, overrides={
                         k: v for k, v in program.overrides.items() if k != key})
                       for key in (17, 18))):
            if any(same(report) for report in self.failing([made]).values()):
                program = made
        return program, self.failing([program]).get(0)


def minimise(options):
    minimiser = Minimiser(options)
    for name in options.names:
        program, report = minimiser.minimise(parse_name(name))
        if program is None:
            print(f"{name}: no longer differs")
            continue
        case = make_case(program)
        print(f"=== {name}: {report[0]}, {len(program.atoms)} atoms, {len(case.code)} bytes, "
              f"overrides {program.overrides}\n{disassemble(case)}\n{report[1]}", flush=True)


def shape(case):
    """What is left of a minimised program, without operands: two of the same shape are probably the
    same bug."""
    words = []
    for line in disassemble(case).split("\n"):
        line = re.sub(r"^0x[0-9a-f]+: ", "", line)
        if not line.startswith("."):
            words.append(line.split()[0] + (" m" if "[" in line else ""))
    return "; ".join(words[-8:])


def triage(options):
    """Minimises the programs a hunt logged and groups them by shape, with one example of each."""
    minimiser = Minimiser(options)
    groups = {}
    with open(options.log) as f:
        names = [line.split()[0] for line in f if line[0] != " "]
    for name in names[:options.count]:
        program, report = minimiser.minimise(parse_name(name))
        if program is None:
            groups.setdefault("no longer differs", []).append(name)
            continue
        case = make_case(program)
        key = f"{report[0]}: {shape(case)}"
        if key not in groups:
            print(f"=== {name}, overrides {program.overrides}\n{disassemble(case)}\n{report[1]}",
                  flush=True)
        groups.setdefault(key, []).append(name)
    for key, members in sorted(groups.items(), key=lambda item: -len(item[1])):
        print(f"{len(members):5} {key}   {members[0]}")


def show(options):
    for name in options.names:
        case = make_case(parse_name(name), name)
        run_on_host([case], [])
        why = finish(case)
        print(f"=== {name}: overrides {case.overrides}, entry {case.entry:#x}, stop {case.expected[0]} "
              f"vector {case.expected[1]}, mask {case.flags_mask:#x} {why or ''}\n{disassemble(case)}")


# The committed corpus: the kept cases, and as many programs out of a pool as add most to what the
# others have. For more, raise these or hunt.
POOL, POOL_SEED, SELECTED = 30_000, 0x5EC, 1500


class Shapes:
    """What a program covers: each instruction with the kinds of its operands, each pair that
    follow each other, and what it stopped at."""

    def __init__(self):
        self.decoders = {mode: Disassembler(mode) for mode in (MODE_USER64, MODE_COMPAT32)}
        self.known = {}

    def of(self, mode, code):
        found = self.known.get((mode, code))
        if found is None:
            text, _size = self.decoders[mode](code + bytes(15), CODE_BASE)
            text = re.sub(r"\[[^]]*\]", "m", text or "?")
            text = re.sub(r"\b(st|[xyz]?mm|k)\(?\d+\)?", r"\1", text)
            text = re.sub(r"\b(r\d+|[re][a-ds][xpi]|[re]?[bs]p|[re]?[sd]i)([dwb]?)\b", r"r\2", text)
            text = re.sub(r"-?\b\d+\b", "i", text)
            found = self.known[(mode, code)] = (mode, text, text.split()[0])
        return found

    def program(self, case):
        program = case.program
        mode = MODE_COMPAT32 if program.mode == MODE_COMPAT32 else MODE_USER64
        covered, previous = set(), None
        for atom in program.atoms:
            if atom.kind == LABEL or not atom.code:
                continue
            _mode, text, mnemonic = shape = self.of(mode, atom.code)
            covered.add(shape)
            covered.add((previous, mnemonic))
            previous = mnemonic
        stop = case.expected[0], case.expected[1]
        covered.add((program.profile, program.mode, stop, len(program.atoms) // 40))
        return covered


def committed_cases():
    pool = []
    names = list(seeds(POOL_SEED, POOL, None, None))
    for at in range(0, POOL, BATCH):
        pool += record_batch(names[at:at + BATCH])[0]
    shapes = Shapes()
    covered = [shapes.program(case) for case in pool]
    # Greedy: the most that is new for the bytes. What a program adds only shrinks, so one whose
    # last count is still the best after counting again is the best.
    size = [len(case.code) + len(case.expected) for case in pool]
    seen, chosen = set(), []
    for profile in sorted(PROFILES):
        queue = [(-len(covered[index]) / size[index], index) for index, case in enumerate(pool)
                 if case.program.profile == profile]
        heapq.heapify(queue)
        wanted = len(chosen) + SELECTED // len(PROFILES)
        while queue and len(chosen) < wanted:
            _gain, index = heapq.heappop(queue)
            gain = -len(covered[index] - seen) / size[index]
            if queue and gain > queue[0][0]:
                heapq.heappush(queue, (gain, index))
                continue
            seen |= covered[index]
            chosen.append(pool[index])
    chosen.sort(key=lambda case: case.name)
    blobs = []
    for case in chosen:
        case.source = f"python3 hack/hwcorpus/sequences.py show {case.name}"
        case.name = "_".join(case.name.split(":")[:2])
        case.blob = len(blobs)
        blobs.append(case.code)
    return kept_cases() + chosen, blobs


CATEGORIES = {
    "sequences": ("Random programs, chosen for the instructions and pairs of them that no other has, and "
                  "what hunting with more of them found.", committed_cases),
    "sequences_x87": ("x87 instructions on a full stack with an empty operand, and fscale far out of range, "
                      "found by hunting with random programs.", lambda: (x87_cases(), [])),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--test", help="a test binary to run instead of cargo test")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("hunt")
    command.add_argument("--count", type=int, default=100_000)
    command.add_argument("--seed", type=lambda text: int(text, 0), default=1)
    command.add_argument("--profile", choices=sorted(PROFILES))
    command.add_argument("--mode", choices=sorted(MODES), help="0 is 64-bit code at CPL 0")
    for name in ("minimise", "show"):
        command = commands.add_parser(name)
        command.add_argument("names", nargs="+", metavar="PROFILE:MODE:SEED")
    command = commands.add_parser("triage")
    command.add_argument("log", help="a failures-*.txt that hunt wrote")
    command.add_argument("--count", type=int, default=100)
    options = parser.parse_args()
    {"hunt": hunt, "minimise": minimise, "show": show, "triage": triage}[options.command](options)


if __name__ == "__main__":
    main()
