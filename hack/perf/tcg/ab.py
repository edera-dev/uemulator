#!/usr/bin/env python3
"""Times two or more uemulator builds against each other on the guest image.py built, interleaved,
and prints a Markdown table of each row's median, with every build's ratio to the first.

    hack/perf/tcg/ab.py [--rounds 5] [--only a,b] [--counters] [--random-layout] [--json FILE] NAME=BINARY NAME=BINARY...

A BINARY ending in .wasm is a uemulator_web.wasm, run under Node (hack/wasm/boot.mjs): --counters then
counts all of Node, V8's compiler threads included.
Rows, timing and result checks are run.py's. The order of the builds rotates every round, so a
host that slows down over a run does not always slow the same build. The `range` columns are
(max - min) over the value: a median ratio smaller than them is noise.

Four copies of one binary, six rounds each on a quiet M5 Max: medians up to 5% apart, the fastest
rounds' cycles 1 to 3%, and the lowest instruction counts 0.03%. Two rounds of times say nothing.

Every boot has the guest at the same addresses (run.py's FIXED_LAYOUT), so run.py's times, with them
random, are not comparable with these. --random-layout leaves them random, as a user's guest has them.
Use it for what a row costs in practice and for the shell rows: at the fixed addresses the stack and a
libc data page share a soft TLB slot in every process, which multiplied shell-builtins' time by 12
before 7c8dbe0.

--counters (macOS) adds tables of the host instructions and cycles the emulator retired in each row,
in billions. The instructions hold on a busy machine, but they are not exact: the guest's clock is the
host's, so timer interrupts and what they interrupt differ from boot to boot. Use the range column to
tell a change from that. Times and cycles need the machine to themselves: run under `hack/perf/lock.py quiet --`.

env: IMAGE (default target/tcg-bench)."""
import argparse
import json
import statistics
import sys
import tempfile

import run as bench


def print_table(samples, builds, summarize=statistics.median):
    first = builds[0][0]
    print("| row | " + " | ".join(f"{name} | range" + ("" if name == first else f" | vs {first}") for name, _ in builds) + " |")
    print("|---|" + "---:|" * (3 * len(builds) - 1))
    for row in samples[first]:
        cells = []
        reference = summarize(samples[first][row])
        for name, _ in builds:
            values = samples[name].get(row)
            if not values:
                cells += ["n/a", ""] + ([] if name == first else [""])
                continue
            middle = summarize(values)
            cells += [f"{middle:.2f}", f"{(max(values) - min(values)) / middle:.0%}"]
            if name != first:
                cells.append(f"{reference / middle:.3f}x")
        print(f"| {row} | " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--only", default="")
    parser.add_argument("--json")
    parser.add_argument("--counters", action="store_true")
    parser.add_argument("--random-layout", action="store_true")
    parser.add_argument("builds", nargs="+", metavar="NAME=BINARY")
    args = parser.parse_args()
    builds = [build.split("=", 1) for build in args.builds]
    if len(builds) < 2 or any(len(build) != 2 for build in builds):
        parser.error("give at least two NAME=BINARY")

    base = "console=ttyS0 quiet" + ("" if args.random_layout else f" {bench.FIXED_LAYOUT}")
    suite = f"{base} bench.mode=all bench.ia32cap={bench.IA32CAP}" + (f" bench.only={args.only}" if args.only else "")
    samples = {name: {} for name, _ in builds}
    instructions, cycles = ({name: {} for name, _ in builds} for _ in range(2))
    if args.counters and not bench.hostcounters.available():
        parser.error("--counters needs macOS")

    def add_counters(name, counters):
        for line, end in counters.items():
            if line == "BENCH init" and end and not args.only:
                row, begin = "boot", (0, 0)
            elif line.startswith("END ") and line.endswith(" 0"):
                row = line[4:-2]
                begin = counters.get(f"BEGIN {row}")
            else:
                continue
            if begin and end:
                for table, before, after in zip((instructions, cycles), begin, end):
                    table[name].setdefault(row, []).append((after - before) / 1e9)

    results = {}
    with tempfile.TemporaryDirectory() as scratch:
        for index in range(args.rounds):
            shift = index % len(builds)
            for name, binary in builds[shift:] + builds[:shift]:
                bench.UEMU = binary
                if not args.only:
                    command = bench.uemu_command(f"{base} bench.mode=boot", False, scratch)
                    times, _, _ = bench.parse(bench.run(command, bench.BOOT_TIMEOUT))
                    samples[name].setdefault("boot", []).append(times["boot"])
                counters = {} if args.counters else None
                lines = bench.run(bench.uemu_command(suite, False, scratch), bench.RUN_TIMEOUT, counters)
                times, outputs, _ = bench.parse(lines)
                add_counters(name, counters or {})
                for row, seconds in times.items():
                    if row not in ("boot", "clock"):
                        samples[name].setdefault(row, []).append(seconds)
                for row, text in outputs.items():
                    results.setdefault(row, set()).add(tuple(text))
                print(f"round {index + 1} {name} done", file=sys.stderr, flush=True)

    for row, texts in results.items():
        if len(texts) > 1:
            print(f"ab: {row} printed different results: {texts}", file=sys.stderr)
    print("Seconds, median:\n")
    print_table(samples, builds)
    print("\nSeconds, fastest round:\n")
    print_table(samples, builds, min)
    if args.counters:
        print("\nHost instructions (G), lowest round:\n")
        print_table(instructions, builds, min)
        print("\nHost cycles (G), lowest round:\n")
        print_table(cycles, builds, min)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"seconds": samples, "instructions": instructions, "cycles": cycles} if args.counters else samples,
                      f, indent=1)


if __name__ == "__main__":
    main()
