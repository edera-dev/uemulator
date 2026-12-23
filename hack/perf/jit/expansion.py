#!/usr/bin/env python3
"""How many host instructions the JIT runs per guest instruction, on the guest
hack/perf/tcg/image.py built (docs/plans/49-jit-one-to-one.md, 50-jit-three-backends.md).

    cargo build --release -p uemulator-cli --features jit-profile [--target x86_64-apple-darwin]
    cargo build --release -p uemulator-web --features jit-profile --target wasm32-unknown-unknown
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

BINARY is an aarch64 or x86-64 uemulator, or a uemulator_web.wasm, which runs under Node through
hack/wasm/boot.mjs. On x86-64 the counts are of the x86-64 instructions the JIT emitted, whether or not
Rosetta translates them again. On WebAssembly they are wasm operators, NOT host instructions: V8 makes
no code of most `local.get`s and constants and several instructions of others, so they say what a change
to the generator did, not what it costs (ab.py --counters does), and compare only with another wasm
build's. `block`, `loop`, `else` and `end` are listed (`-`) and not counted.

A form whose "made of" says `interpreter` has no inline lowering on that backend: the count is only of the
call, and the interpreter runs a hundred instructions and more behind it (`--debug`'s histogram has the
forms that go there).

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
    rows, roles, blocks, host = {}, [], {}, "aarch64"
    for line in (result.stdout + result.stderr).decode(errors="replace").splitlines():
        if not line.startswith("jitprofile\t"):
            continue
        _, kind, *fields = line.rstrip("\r").split("\t")
        if kind == "host":
            host = fields[0]
        elif kind == "roles":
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
    return {"host": host, "roles": roles, "rows": rows, "blocks": blocks}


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
    return {"host": row["host"], "roles": row["roles"], "rows": rows, "blocks": blocks}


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


def wasm_names():
    """{opcode: name} and the same for the SIMD opcodes, from the encoder's own constants."""
    with open(os.path.join(bench.ROOT, "crates/uemulator/src/jit/wasm_encode.rs")) as f:
        source = f.read()
    tables = []
    for module in ("op", "simd"):
        body = source.split(f"pub(crate) mod {module} {{", 1)[1].split("\n}", 1)[0]
        constants = re.findall(r"pub const (\w+): u(?:8|32) = (0x[0-9a-f]+);", body)
        tables.append({int(value, 16): re.sub(r"^(local|[iv]\d+(?:x\d+)?|f\d+(?:x\d+)?)_", r"\1.", name.lower())
                       for name, value in constants})
    return tables


def wasm_operators(text, names):
    """The operators of `text` (hex), one string each, split as `measure_operator` does."""
    code, at, output = bytes.fromhex(text), 0, []

    def leb(signed=False):
        nonlocal at
        value = shift = 0
        while True:
            byte = code[at]
            at += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                return value - (1 << shift) if signed and byte & 0x40 else value

    while at < len(code):
        opcode = code[at]
        at += 1
        name, operands = names[0].get(opcode, f"op_{opcode:02x}"), []
        if opcode in (0x02, 0x03, 0x04):
            at += 1
        elif opcode in (0x0C, 0x0D, 0x10, 0x12, 0x20, 0x21, 0x22, 0x23, 0x24):
            operands = [leb()]
        elif opcode in (0x41, 0x42):
            operands = [leb(True)]
        elif opcode in (0x11, 0x13):
            operands = [leb()]
            leb()
        elif 0x28 <= opcode <= 0x3E:
            leb()
            operands = [f"+{leb()}"]
        elif opcode == 0x0E:
            operands = [leb() for _ in range(leb() + 1)]
        elif opcode == 0x43 or opcode == 0x44:
            size = 4 if opcode == 0x43 else 8
            operands, at = ["0x" + code[at:at + size][::-1].hex()], at + size
        elif opcode == 0xFC:
            operands = [leb()]
            at += {10: 2, 11: 1}.get(operands[0], 0)
        elif opcode == 0xFE:
            operands = [f"atomic_{leb():02x}"]
            if operands[0] == "atomic_03":
                at += 1
            else:
                leb()
                operands.append(f"+{leb()}")
        elif opcode == 0xFD:
            simd = leb()
            name = names[1].get(simd, f"simd_{simd:02x}")
            if simd <= 0x0B or simd in (0x5C, 0x5D) or 0x54 <= simd <= 0x5B:
                leb()
                operands = [f"+{leb()}"]
            if 0x15 <= simd <= 0x22 or 0x54 <= simd <= 0x5B:
                operands.append(code[at])
                at += 1
            elif simd in (0x0C, 0x0D):
                data, at = code[at:at + 16], at + 16
                operands = ["0x" + data[::-1].hex()] if simd == 0x0C else list(data)
        output.append(" ".join([name] + [str(operand) for operand in operands]))
    return output


def disassemble_host(host, chunks):
    if host == "wasm32":
        names = wasm_names()
        return [wasm_operators(chunk, names) for chunk in chunks]
    return disassemble(host, chunks)


def print_blocks(result, count, pattern):
    ranked = sorted(result["blocks"].values(), key=lambda block: -block_cost(block))
    if "host" not in result:
        sys.exit("expansion: saved by an expansion.py that kept host code another way; its blocks cannot be shown")
    shown = 0
    for spans, counts in ranked:
        if shown == count:
            break
        guest = disassemble("x86_64", [span[0] if not span[0].startswith("tail") else "" for span in spans])
        if pattern and not any(re.search(pattern, " ".join(text)) for text in guest):
            continue
        host = disassemble_host(result["host"], [span[1] for span in spans])
        shown += 1
        print(f"\nblock {shown}: {block_cost([spans, counts]) / 1e6:.0f}M {unit(result)}")
        for span, executions, guest_text, host_text in zip(spans, counts, guest, host):
            name = span[0] if span[0].startswith("tail") else "; ".join(guest_text) or span[0]
            print(f"  {name}    [{executions / 1e6:.1f}M x {counted(span[2])}]")
            for role, instruction in zip(span[2], host_text):
                print(f"        {'-' if role == '-' else result['roles'][int(role, 16)]:<12} {instruction}")


def counted(roles):
    return len(roles) - roles.count("-")


def block_cost(block):
    return sum(counted(span[2]) * count for span, count in zip(*block))


def totals(result):
    guest = sum(values[0] for name, values in result["rows"].items() if name.startswith("form "))
    return guest, sum(values[1] for values in result["rows"].values())


def ratio(result):
    guest, host = totals(result)
    return host / guest


def unit(result):
    return "wasm operators" if result.get("host") == "wasm32" else "host instructions"


def spread(result):
    ratios = result.get("ratios", [ratio(result)])
    if len(ratios) == 1:
        return f"{ratios[0]:.3f} (one run)"
    return f"{ratio(result):.3f} (median of {len(ratios)}, {min(ratios):.3f} to {max(ratios):.3f})"


def print_summary(result, forms):
    guest, host = totals(result)
    print(f"guest instructions {guest / 1e9:.3f}G, {unit(result)} in blocks {host / 1e9:.3f}G: {spread(result)} per guest instruction\n")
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
    if result.get("host", "aarch64") != other.get("host", "aarch64"):
        sys.exit("expansion: the two are of different backends")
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
