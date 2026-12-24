#!/usr/bin/env python3
"""Lets several checkouts share one machine without spoiling each other's timings.

    hack/perf/lock.py work  -- cargo test --release ...     # builds, tests: a few at a time
    hack/perf/lock.py quiet -- hack/perf/tcg/ab.py ...      # timing: alone on the machine

`work` commands run side by side, at most WORK_SLOTS of them (each is a parallel cargo job).
A `quiet` command waits for the running ones, keeps new ones from starting, waits for the load to
settle and then runs alone. Waiting `quiet` commands go before new `work`, one after another.
The locks are flocks in the git directory all worktrees share, so a killed command releases its
own. `quiet` is ended after --limit seconds, since everyone else is waiting for it.

Only times and cycles need `quiet`. Host instruction counts (ab.py --counters,
hack/perf/jit/expansion.py) do not depend on how busy the machine is: run those as `work`.

env: PERF_LOCK_DIR (default GIT_COMMON_DIR/perf-lock), WORK_SLOTS (default half the CPUs)."""
import argparse
import fcntl
import os
import subprocess
import sys
import time

SETTLED_LOAD = 3.0
SETTLE_TIMEOUT = 60


def lock_directory():
    path = os.environ.get("PERF_LOCK_DIR")
    if not path:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(common.stdout.strip(), "perf-lock")
    os.makedirs(path, exist_ok=True)
    return path


def hold(path, mode):
    handle = open(path, "a")
    fcntl.flock(handle, mode)
    return handle


def work_slot(directory, slots):
    # One waiter at a time looks for a free slot, the rest queue in flock's order: when all of
    # them polled, a newcomer could keep taking the slot a job had waited a quarter of an hour for.
    with hold(os.path.join(directory, "queue"), fcntl.LOCK_EX):
        return free_slot(directory, slots)


def free_slot(directory, slots):
    while True:
        for index in range(slots):
            handle = open(os.path.join(directory, f"slot{index}"), "a")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return handle
            except BlockingIOError:
                handle.close()
        time.sleep(0.5)


def busy_cpus():
    """CPUs in use by everything now; the load average takes a minute to forget a build."""
    listing = subprocess.run(["ps", "-A", "-o", "%cpu="], capture_output=True, text=True).stdout
    return sum(float(value.replace(",", ".")) for value in listing.split()) / 100


def settle():
    deadline = time.monotonic() + SETTLE_TIMEOUT
    while (busy := busy_cpus()) > SETTLED_LOAD:
        if time.monotonic() > deadline:
            print(f"lock: still {busy:.1f} CPUs busy after {SETTLE_TIMEOUT} s, measuring anyway", file=sys.stderr)
            return
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["work", "quiet"])
    parser.add_argument("--limit", type=int, default=900, help="seconds a quiet command may run")
    # Split by hand: argparse.REMAINDER would take a --limit after the mode for the command.
    split = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    args = parser.parse_args(sys.argv[1:split])
    command = sys.argv[split + 1:]
    if not command:
        parser.error("give a command after --")
    directory = lock_directory()
    gate, machine = os.path.join(directory, "gate"), os.path.join(directory, "machine")
    asked = time.monotonic()
    # A quiet command holds the gate while it waits for the machine, so new work queues behind it.
    # Work takes its slot first: waiting for one while holding the gate would block quiet ones.
    if args.mode == "work":
        held = [work_slot(directory, int(os.environ.get("WORK_SLOTS", max(4, (os.cpu_count() or 0) // 2))))]
        with hold(gate, fcntl.LOCK_SH):
            held.append(hold(machine, fcntl.LOCK_SH))
    else:
        held = [hold(gate, fcntl.LOCK_EX), hold(machine, fcntl.LOCK_EX)]
        settle()
    waited = time.monotonic() - asked
    if waited > 1:
        print(f"lock: waited {waited:.0f} s for {args.mode}", file=sys.stderr)
    process = subprocess.Popen(command)
    try:
        code = process.wait(timeout=args.limit if args.mode == "quiet" else None)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait()
        sys.exit(f"lock: ended after {args.limit} s of quiet: measure fewer rows or rounds")
    except KeyboardInterrupt:
        process.terminate()
        code = process.wait()
    del held
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
