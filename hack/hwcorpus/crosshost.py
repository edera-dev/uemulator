#!/usr/bin/env python3
"""Runs the recorded cases again on this host and says where it differs from the processor that
recorded them. Nothing is written: the point is to run it on another processor than
provenance.json names for the file, where a difference in a compared result is either undefined by
the manuals or a mistake in the corpus.

    python3 hack/hwcorpus/crosshost.py [--list] [category...]
"""

import argparse
import collections
import multiprocessing
import struct

from coverage import data_files, is_corpus
from hwcorpus import run_on_host, runner_path

INVALID_OPCODE, PAGE_FAULT = 6, 14
RESUME_FLAG = 1 << 16
FLAG_NAMES = {0x1: "CF", 0x4: "PF", 0x10: "AF", 0x40: "ZF", 0x80: "SF", 0x400: "DF", 0x800: "OF"}
# Fixed part of a record before the changed registers: stop, vector, error code, rip, bitmap.
HEAD = struct.Struct("<BBIQH")
BATCH = 500


class Replay:
    """What `run_on_host` needs of a case, and what the file expected."""


def cases_of(data):
    at = 4

    def number(form):
        nonlocal at
        values = struct.unpack_from("<" + form, data, at)
        at += struct.calcsize("<" + form)
        return values[0] if len(values) == 1 else values

    def take(size):
        nonlocal at
        at += size
        return data[at - size:at]

    blobs = [take(number("I")) for _ in range(number("I"))]
    cases = []
    for _ in range(number("I")):
        case = Replay()
        case.name = take(number("H")).decode()
        case.source = take(number("I")).decode()
        case.blob, case.entry, case.seed, overrides = number("IIQB")
        case.overrides = dict(number("BQ") for _ in range(overrides))
        case.flags_mask = number("I")
        case.recorded = take(number("I"))
        cases.append(case)
    return blobs, cases


def split_flags(record):
    """(the record without RFLAGS, RFLAGS)."""
    at = HEAD.size + 8 * HEAD.unpack_from(record)[4].bit_count()
    return record[:at] + record[at + 8:], struct.unpack_from("<Q", record, at)[0] & ~RESUME_FLAG


def compare(case):
    """(what kind of difference there is, detail)."""
    if case.recorded == case.expected:
        return "same", ""
    if case.expected[:2] == bytes([1, INVALID_OPCODE]) != case.recorded[:2]:
        return "missing here", ""
    if case.recorded[:2] == bytes([1, INVALID_OPCODE]) != case.expected[:2]:
        return "missing there", ""
    (then, old_flags), (now, new_flags) = split_flags(case.recorded), split_flags(case.expected)
    changed = old_flags ^ new_flags
    names = "".join(f" {name}" for bit, name in FLAG_NAMES.items() if changed & bit)
    if then == now:
        kind = "compared flags" if changed & case.flags_mask & 0xffff else "uncompared flags"
        return kind, names.strip()
    return "result", f"stop {then[:2].hex()} then, {now[:2].hex()} now{names}"


def batch_result(job):
    category, blobs, batch = job
    run_on_host(batch, blobs)
    return category, [(case.name, case.source, *compare(case)) for case in batch]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true", help="every differing case, not a few")
    parser.add_argument("category", nargs="*")
    options = parser.parse_args()
    jobs = []
    for category, data in data_files():
        if options.category and category not in options.category or not is_corpus(data):
            continue
        blobs, cases = cases_of(data)
        jobs += [(category, blobs, cases[start:start + BATCH]) for start in range(0, len(cases), BATCH)]
    runner_path()  # built once, before there are several of us
    found = collections.defaultdict(lambda: collections.defaultdict(list))
    with multiprocessing.Pool() as pool:
        for category, results in pool.imap(batch_result, jobs):
            for name, source, kind, detail in results:
                found[category][kind].append((name, source, detail))
    for category, kinds in found.items():
        print(f"{category}: " + ", ".join(f"{len(of)} {kind}" for kind, of in sorted(kinds.items())))
        for kind, of in kinds.items():
            if kind == "same" or kind.startswith("missing") and not options.list:
                continue
            for name, source, detail in of[:None if options.list else 6]:
                print(f"  {kind}: {name}: {source[:90]!r} {detail}")


if __name__ == "__main__":
    main()
