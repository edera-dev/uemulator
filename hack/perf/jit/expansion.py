#!/usr/bin/env python3
"""How many host instructions the aarch64 JIT runs per guest instruction, on the guest
hack/perf/tcg/image.py built (docs/plans/49-jit-one-to-one.md).

    cargo build --release -p uemulator-cli --features jit-profile
    hack/perf/jit/expansion.py [--only ROW] [--binary UEMU] [--repeat N] [--save FILE] [--load FILE]
        [--against FILE] [--forms 40] [--blocks 0] [--grep REGEX]

Boots the guest once for the benchmark row and once for `bench.only=none` (boot and making the
corpus, about 11.7G guest instructions), and prints the difference: guest instructions by form,
with executions, host instructions each, and what those are for (`Role` in jit/profile.rs), then
the out-of-line exits. `--blocks N` adds the N costliest blocks, guest and host code side by side.
The `none` runs are kept beside the binary as BINARY.none until the binary changes.
`--save` keeps the row's profile and `--against` compares with one saved from another build.

Counts need no quiet machine, but they are not exact. The guest's clock is the host's, so timer
interrupts and scheduling differ from boot to boot, and with them a row's guest instructions and what
they cost. `--repeat N` boots N times (and `none` N times) and gives the median and range of host per
guest instruction; the tables are the median run's. Do that before believing a small difference, or
one in a form or exit the change does not touch. The guest's addresses are the same in every boot
(FIXED_LAYOUT in ../tcg/run.py); files saved before that was so do not compare.

Counts cover block code only, and every instruction emitted for a guest one, run or jumped over
(jit/profile.rs)."""
import argparse
import collections
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tcg"))
import run as bench  # noqa: E402

LLVM_MC = next((path for path in ("/opt/homebrew/opt/llvm/bin/llvm-mc", "/usr/local/opt/llvm/bin/llvm-mc", "/usr/bin/llvm-mc")
                if os.path.exists(path)), "llvm-mc")
TIMEOUT = 1800


def command_line(only):
    return f"console=ttyS0 quiet {bench.FIXED_LAYOUT} bench.mode=all bench.ia32cap={bench.IA32CAP} bench.only={only}"


def profile(binary, only):
    bench.UEMU = binary
    command = bench.uemu_command(command_line(only), False, "")
    result = subprocess.run(command + ["--debug"], stdin=subprocess.DEVNULL, capture_output=True, timeout=TIMEOUT)
    rows, roles, blocks = {}, [], {}
    for line in (result.stdout + result.stderr).decode(errors="replace").splitlines():
        if not line.startswith("jitprofile\t"):
            continue
        _, kind, *fields = line.rstrip("\r").split("\t")
        if kind == "roles":
            roles = fields
        elif kind in ("form", "tail"):
            rows[f"{kind} {fields[0]}"] = [int(value) for value in fields[1:]]
        elif kind == "block":
            spans = [span.rsplit(":", 3) for span in fields[2:]]
            # The same guest code at the same page offset: the physical page differs between runs.
            key = fields[1] + ":" + "".join(span[0] for span in spans)
            counts = [int(span[1]) for span in spans]
            if key in blocks:
                blocks[key][1] = [a + b for a, b in zip(blocks[key][1], counts)]
            else:
                blocks[key] = [[[span[0], span[2], span[3]] for span in spans], counts]
    if not rows:
        sys.exit(f"expansion: no profile in the output of {binary}; build it with --features jit-profile")
    return {"roles": roles, "rows": rows, "blocks": blocks}


def baselines(binary, count):
    path = binary + ".none"
    key = {"stamp": os.stat(binary).st_mtime, "command_line": command_line("none")}
    profiles = []
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)
        if saved.get("key") == key:
            profiles = saved["profiles"]
    if len(profiles) < count:
        profiles += [profile(binary, "none") for _ in range(count - len(profiles))]
        with open(path, "w") as f:
            json.dump({"key": key, "profiles": profiles}, f)
    return profiles[:count]


def measure(binary, only, count):
    """The run with the median host per guest instruction of `count`, and all of theirs in `ratios`."""
    results = [profile(binary, only) for _ in range(count)]
    if only != "none":
        results = [subtract(result, none) for result, none in zip(results, baselines(binary, count))]
    results.sort(key=ratio)
    return results[(count - 1) // 2] | {"ratios": [ratio(result) for result in results],
                                        "command_line": command_line(only)}


def subtract(row, none):
    rows = {}
    for name, values in row["rows"].items():
        difference = [max(0, a - b) for a, b in zip(values, none["rows"].get(name, [0] * len(values)))]
        if difference[0]:
            rows[name] = difference
    blocks = {}
    for key, (spans, counts) in row["blocks"].items():
        before = none["blocks"].get(key, [None, [0] * len(counts)])[1]
        if len(before) != len(counts):
            before = [0] * len(counts)
        blocks[key] = [spans, [max(0, a - b) for a, b in zip(counts, before)]]
    return {"roles": row["roles"], "rows": rows, "blocks": blocks}


def disassemble(triple, chunks):
    """The text of each chunk of code (hex), one list of instructions per chunk."""
    lines = []
    for chunk in chunks:
        data = bytes.fromhex(chunk)
        lines.append(" ".join(f"0x{byte:02x}" for byte in data) or "")
    arguments = [LLVM_MC, "--disassemble", f"--triple={triple}", "--mattr=+all" if triple.startswith("aarch64") else "--output-asm-variant=1"]
    output = []
    for line in lines:
        text = subprocess.run(arguments, input=line, capture_output=True, text=True).stdout
        output.append([re.sub(r"\s+", " ", instruction).strip() for instruction in text.splitlines()
                       if instruction.strip() and not instruction.strip().startswith(".")])
    return output


def host_words(text):
    """aarch64 words are printed as numbers; the disassembler wants memory order."""
    return "".join(bytes.fromhex(text[at:at + 8])[::-1].hex() for at in range(0, len(text), 8))


def print_blocks(result, count, pattern):
    ranked = sorted(result["blocks"].values(), key=lambda block: -block_cost(block))
    shown = 0
    for spans, counts in ranked:
        if shown == count:
            break
        guest = disassemble("x86_64", [span[0] if not span[0].startswith("tail") else "" for span in spans])
        if pattern and not any(re.search(pattern, " ".join(text)) for text in guest):
            continue
        host = disassemble("aarch64", [host_words(span[1]) for span in spans])
        shown += 1
        print(f"\nblock {shown}: {block_cost([spans, counts]) / 1e6:.0f}M host instructions")
        for span, executions, guest_text, host_text in zip(spans, counts, guest, host):
            name = span[0] if span[0].startswith("tail") else "; ".join(guest_text) or span[0]
            print(f"  {name}    [{executions / 1e6:.1f}M x {len(span[2])}]")
            for role, instruction in zip(span[2], host_text):
                print(f"        {result['roles'][int(role)]:<12} {instruction}")


def block_cost(block):
    return sum(len(span[2]) * count for span, count in zip(*block))


def totals(result):
    guest = sum(values[0] for name, values in result["rows"].items() if name.startswith("form "))
    return guest, sum(values[1] for values in result["rows"].values())


def ratio(result):
    guest, host = totals(result)
    return host / guest


def spread(result):
    ratios = result.get("ratios", [ratio(result)])
    if len(ratios) == 1:
        return f"{ratios[0]:.3f} (one run)"
    return f"{ratio(result):.3f} (median of {len(ratios)}, {min(ratios):.3f} to {max(ratios):.3f})"


def print_summary(result, forms):
    guest, host = totals(result)
    print(f"guest instructions {guest / 1e9:.3f}G, host instructions in blocks {host / 1e9:.3f}G: {spread(result)} per guest instruction\n")
    roles = collections.Counter()
    for values in result["rows"].values():
        for name, value in zip(result["roles"], values[2:]):
            roles[name] += value
    print("| role | host per guest | share |\n|---|---:|---:|")
    for name, value in roles.most_common():
        print(f"| {name} | {value / guest:.3f} | {value / host:.1%} |")
    print("\n| guest form or exit | executions (M) | host each | share of host | made of |\n|---|---:|---:|---:|---|")
    for name, values in sorted(result["rows"].items(), key=lambda item: -item[1][1])[:forms]:
        made_of = ", ".join(f"{role} {value / values[0]:.1f}" for value, role in
                            sorted(zip(values[2:], result["roles"]), reverse=True) if value / values[0] >= 0.05)
        print(f"| {name.removeprefix('form ')} | {values[0] / 1e6:.1f} | {values[1] / values[0]:.2f} | {values[1] / host:.1%} | {made_of} |")


def print_comparison(result, other, forms):
    if result.get("command_line") != other.get("command_line"):
        print("expansion: the two runs had different guest command lines (or one was saved by an older "
              "expansion.py), so their counts do not compare", file=sys.stderr)
    print(f"host per guest instruction: {spread(other)} -> {spread(result)}\n")
    print("| guest form or exit | executions (M) | host each before | after | saved (M) |\n|---|---:|---:|---:|---:|")
    changes = []
    for name in set(result["rows"]) | set(other["rows"]):
        now, before = result["rows"].get(name, [0, 0]), other["rows"].get(name, [0, 0])
        changes.append((before[1] - now[1], name, now, before))
    for saved, name, now, before in sorted(changes, key=lambda change: -abs(change[0]))[:forms]:
        each = [f"{values[1] / values[0]:.2f}" if values[0] else "-" for values in (before, now)]
        print(f"| {name.removeprefix('form ')} | {max(now[0], before[0]) / 1e6:.1f} | {each[0]} | {each[1]} | {saved / 1e6:.0f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="cpu-int")
    parser.add_argument("--binary", default=bench.UEMU)
    parser.add_argument("--repeat", type=int, default=1, metavar="N", help="boot N times and report the median and range")
    parser.add_argument("--save")
    parser.add_argument("--load")
    parser.add_argument("--against")
    parser.add_argument("--forms", type=int, default=40)
    parser.add_argument("--blocks", type=int, default=0)
    parser.add_argument("--grep", help="only blocks with a guest instruction matching this")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat needs at least 1")
    if args.load:
        with open(args.load) as f:
            result = json.load(f)
    else:
        result = measure(args.binary, args.only, args.repeat)
    if args.save:
        with open(args.save, "w") as f:
            json.dump(result, f)
    if args.against:
        with open(args.against) as f:
            print_comparison(result, json.load(f), args.forms)
    else:
        print_summary(result, args.forms)
    if args.blocks:
        print_blocks(result, args.blocks, args.grep)


if __name__ == "__main__":
    main()
