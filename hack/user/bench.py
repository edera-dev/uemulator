#!/usr/bin/env python3
"""Times programs under `uemulator run` against the host and qemu-user, on an x86-64 Linux host.

    cargo build --release -p uemulator-cli
    python3 hack/perf/lock.py quiet -- python3 hack/user/bench.py [--no-jit] [--rows gzip,awk]
    hack/user/bench.py --uemulator OLD --uemulator NEW --rows startup --rounds 40   # A/B

Each cell is the median user + system CPU time of the interleaved rounds in milliseconds (wall time
with --wall), and ± half the interquartile range in percent of it. CPU time leaves out waiting
for a CPU, but not what neighbours do to the caches and to a hyperthread's other half: compare only
within one run, and distrust a difference smaller than the spread. Every output and exit status has to be
the native run's; a cell that differs says FAILS and the exit status is 1.

--instructions counts host instructions in valgrind instead (once, and x50 slower, so the short
rows only by default). They do not depend on the load. The JIT sees valgrind's CPU, without AVX-512.

Needs busybox (static), musl-gcc, and qemu-x86_64 for its column."""
import argparse
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.path.join(REPOSITORY, "target", "user-bench")
AWK = 'BEGIN{for(i=0;i<400000;i++){a[i%997]=a[i%997]+i;s=s substr(i,1,1);if(length(s)>99)s=""}print a[5]}'
TEXT_BYTES = 24_000_000
LINES_BYTES = 3_000_000
# Short enough to take many rounds of, and to count in valgrind; the interpreter gets them too.
SHORT = ["startup", "startup-dynamic"]
# The interpreter needs seconds for the others.
INTERPRETED = SHORT + ["getppid", "sort", "spawn"]


def prepare(busybox):
    """The inputs and the C rows, made once; the same bytes on every machine."""
    os.makedirs(WORK, exist_ok=True)
    text, lines, program = (os.path.join(WORK, name) for name in ("text", "lines", "bench"))
    if not os.path.exists(lines):
        rng = random.Random(1)
        words = ["".join(rng.choices("etaoinshrdlucmfw", k=rng.randint(2, 9))) for _ in range(5000)]
        content = bytearray()
        while len(content) < TEXT_BYTES:
            content += " ".join(rng.choices(words, k=rng.randint(4, 14))).encode() + b"\n"
        for path, size in ((text, TEXT_BYTES), (lines, LINES_BYTES)):
            with open(path + ".new", "wb") as file:
                file.write(content[:size])
            os.rename(path + ".new", path)
    source = os.path.join(REPOSITORY, "hack", "user", "bench.c")
    if not os.path.exists(program) or os.path.getmtime(program) < os.path.getmtime(source):
        subprocess.run(["musl-gcc", "-O2", "-static", "-o", program, source], check=True)
    rows = {
        "startup": [busybox, "true"],
        "startup-dynamic": ["/bin/true"],
        "gzip": [busybox, "gzip", "-c", text],
        "awk": [busybox, "awk", AWK],
        "sort": [busybox, "sort", "-r", lines],
        "sha256sum": [busybox, "sha256sum", text],
        "spawn": [program, "spawn", busybox],
    }
    for name in ("tree", "matrix", "integer", "calls", "getppid", "ping-pong"):
        rows[name] = [program, name]
    return rows


def run(command):
    """CPU and wall seconds, and what must match."""
    with tempfile.TemporaryFile() as output:
        started = time.perf_counter()
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.DEVNULL)
        _, status, usage = os.wait4(process.pid, 0)
        wall = time.perf_counter() - started
        process.returncode = os.waitstatus_to_exitcode(status)
        output.seek(0)
        return usage.ru_utime + usage.ru_stime, wall, (process.returncode, output.read())


def instructions(command):
    with tempfile.NamedTemporaryFile() as log:
        subprocess.run(
            ["valgrind", "--tool=callgrind", "--callgrind-out-file=/dev/null", "--smc-check=all",
             f"--log-file={log.name}", *command],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        found = re.search(rb"Collected : (\d+)", log.read())
        return int(found.group(1)) if found else None


def spread(samples):
    if len(samples) < 4:
        return (max(samples) - min(samples)) / statistics.median(samples) * 100
    low, _, high = statistics.quantiles(samples, n=4)
    return (high - low) / statistics.median(samples) * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--uemulator", action="append", metavar="PATH", help="the CLI; again for each to compare [default: target/release/uemulator]")
    parser.add_argument("--option", action="append", default=[], metavar="OPTION", help="passed to every `uemulator run`, as --option=--jit-cache=F")
    parser.add_argument("--rows", help="comma-separated [default: all]")
    parser.add_argument("--rounds", type=int, help="of every row [default: 3, and 20 of the short ones]")
    parser.add_argument("--no-jit", action="store_true", help="a column for the interpreter, on the rows it can bear")
    parser.add_argument("--no-qemu", action="store_true", help="leave qemu-user out")
    parser.add_argument("--wall", action="store_true", help="wall time instead of CPU time")
    parser.add_argument("--instructions", action="store_true", help="count instructions in valgrind")
    args = parser.parse_args()
    busybox = shutil.which("busybox") or sys.exit("bench: no busybox")
    rows = prepare(busybox)
    names = args.rows.split(",") if args.rows else SHORT if args.instructions else list(rows)
    if unknown := set(names) - set(rows):
        parser.error(f"no rows {', '.join(sorted(unknown))}: there are {', '.join(rows)}")
    emulators = args.uemulator or [os.path.join(REPOSITORY, "target", "release", "uemulator")]
    for path in emulators:
        if not os.access(path, os.X_OK):
            sys.exit(f"bench: {path} is not there: cargo build --release -p uemulator-cli")
    columns = {"native": []}
    if not args.no_qemu and shutil.which("qemu-x86_64"):
        columns["qemu-user"] = ["qemu-x86_64", "-cpu", "max"]
    for index, path in enumerate(emulators):
        suffix = f" {index + 1}" if len(emulators) > 1 else ""
        columns["uemulator" + suffix] = [path, "run", *args.option]
        if args.no_jit:
            columns["no JIT" + suffix] = [path, "run", *args.option, "--no-jit"]
    unit = "million host instructions" if args.instructions else f"{'wall' if args.wall else 'CPU'} ms"
    print(f"{unit}; load {os.getloadavg()[0]:.1f} on {os.cpu_count()} CPUs")
    print("row".ljust(16), *(name.rjust(16) for name in columns), flush=True)
    failed = False
    for name in names:
        shown = {column: prefix for column, prefix in columns.items()
                 if not column.startswith("no JIT") or name in INTERPRETED}
        cells = {}
        if args.instructions:
            for column, prefix in shown.items():
                count = instructions(prefix + rows[name])
                cells[column] = f"{count / 1e6:.2f}" if count else "FAILS"
        else:
            samples, outcomes = {column: [] for column in shown}, {column: [] for column in shown}
            for _ in range(args.rounds or (20 if name in SHORT else 3)):
                for column, prefix in shown.items():
                    cpu, wall, outcome = run(prefix + rows[name])
                    samples[column].append(1000 * (wall if args.wall else cpu))
                    outcomes[column].append(outcome)
            expected = outcomes["native"][0]
            for column, values in samples.items():
                same = all(outcome == expected for outcome in outcomes[column])
                cells[column] = f"{statistics.median(values):.1f} ±{spread(values) / 2:2.0f}%" if same else "FAILS"
        failed |= "FAILS" in cells.values()
        print(name.ljust(16), *(cells.get(column, "-").rjust(16) for column in columns), flush=True)
    if not args.instructions:
        print(f"load {os.getloadavg()[0]:.1f} at the end")
    sys.exit(failed)


if __name__ == "__main__":
    main()
