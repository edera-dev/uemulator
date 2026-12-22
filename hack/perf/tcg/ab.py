#!/usr/bin/env python3
"""Times two or more uemulator builds against each other on the guest image.py built, interleaved,
and prints a Markdown table of each row's median, with every build's ratio to the first.

    hack/perf/tcg/ab.py [--rounds 5] [--only a,b] [--json FILE] NAME=BINARY NAME=BINARY...

Rows, timing and result checks are run.py's. The order of the builds rotates every round, so a
host that slows down over a run does not always slow the same build. The `range` columns are
(max - min) / median: a ratio smaller than them is noise.

env: IMAGE (default target/tcg-bench)."""
import argparse
import json
import statistics
import sys
import tempfile

import run as bench


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--only", default="")
    parser.add_argument("--json")
    parser.add_argument("builds", nargs="+", metavar="NAME=BINARY")
    args = parser.parse_args()
    builds = [build.split("=", 1) for build in args.builds]
    if len(builds) < 2 or any(len(build) != 2 for build in builds):
        parser.error("give at least two NAME=BINARY")

    base = "console=ttyS0 quiet"
    suite = f"{base} bench.mode=all bench.ia32cap={bench.IA32CAP}" + (f" bench.only={args.only}" if args.only else "")
    samples = {name: {} for name, _ in builds}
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
                times, outputs, _ = bench.parse(bench.run(bench.uemu_command(suite, False, scratch), bench.RUN_TIMEOUT))
                for row, seconds in times.items():
                    if row not in ("boot", "clock"):
                        samples[name].setdefault(row, []).append(seconds)
                for row, text in outputs.items():
                    results.setdefault(row, set()).add(tuple(text))
                print(f"round {index + 1} {name} done", file=sys.stderr, flush=True)

    for row, texts in results.items():
        if len(texts) > 1:
            print(f"ab: {row} printed different results: {texts}", file=sys.stderr)
    first = builds[0][0]
    print("| row | " + " | ".join(f"{name} | range" + ("" if name == first else f" | vs {first}") for name, _ in builds) + " |")
    print("|---|" + "---:|" * (3 * len(builds) - 1))
    for row in samples[first]:
        cells = []
        reference = statistics.median(samples[first][row])
        for name, _ in builds:
            values = samples[name].get(row)
            if not values:
                cells += ["n/a", ""] + ([] if name == first else [""])
                continue
            median = statistics.median(values)
            cells += [f"{median:.2f}", f"{(max(values) - min(values)) / median:.0%}"]
            if name != first:
                cells.append(f"{reference / median:.2f}x")
        print(f"| {row} | " + " | ".join(cells) + " |")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(samples, f, indent=1)


if __name__ == "__main__":
    main()
