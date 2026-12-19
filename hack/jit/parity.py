#!/usr/bin/env python3
"""Lines up the JIT parity census of each backend (`jit/parity_tests.rs`, written by
hack/jit/parity.sh) and prints Markdown for docs/plans/48-jit-lowering-layer.md: a summary per
backend and every instruction form whose treatment differs between the backends.

    hack/jit/parity.py DIR
    hack/jit/parity.py --code DIR     # the digest of the code each census compiled

DIR holds a directory per backend (aarch64, x86_64, wasm32; any missing one is left out) with a
file per corpus category, which are added up. A form is
"inline" on a backend when the JIT never sent it to the interpreter, "interpreter" when it sent
every execution there, and "partial" when only some (an inline form's fallback: a page
crossing, a misaligned operand, an operand value the lowering refuses)."""
import os
import sys

BACKENDS = ["aarch64", "x86_64", "wasm32"]
TOP_EVERYWHERE = 30
HLT = "op=0x0f4 "


def load(directory):
    forms, header = {}, []
    for name in sorted(os.listdir(directory)):
        with open(os.path.join(directory, name)) as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("# code "):
                    continue
                if line.startswith("#"):
                    if line[2:] not in header:
                        header.append(line[2:])
                    continue
                form, executed, interpreted, example = line.split("\t")
                had = forms.get(form, (0, 0, example))
                forms[form] = (had[0] + int(executed), had[1] + int(interpreted), had[2])
    return forms, header


def treatment(form, executed, interpreted):
    if interpreted == 0:
        return "inline"
    # A repeated string instruction is executed once per iteration but interpreted once per
    # call, so the two counts cannot be compared.
    if " rep=" in form:
        return "partial (rep)"
    if executed == 0 or interpreted >= executed:
        return "interpreter"
    return f"partial {100 * interpreted // executed}%"


def code_digests(directory):
    """`backend/category: bytes, hash` for every census file: what the translations emitted,
    for diffing two censuses of a change that should leave generated code alone."""
    for backend in BACKENDS:
        path = os.path.join(directory, backend)
        if not os.path.isdir(path):
            continue
        for name in sorted(os.listdir(path)):
            with open(os.path.join(path, name)) as f:
                for line in f:
                    if line.startswith("# code "):
                        print(f"{backend}/{name[:-4]}: {line[7:].strip()}")


def main():
    if sys.argv[1] == "--code":
        code_digests(sys.argv[2])
        return
    directory = sys.argv[1]
    present = [b for b in BACKENDS if os.path.isdir(os.path.join(directory, b))]
    data = {b: load(os.path.join(directory, b)) for b in present}
    forms = sorted(set().union(*(data[b][0] for b in present)))
    print("| backend | census | forms | inline | partial | interpreter | executions interpreted |")
    print("|---|---|---:|---:|---:|---:|---:|")
    rows = {}
    for b in present:
        table, header = data[b]
        counts = {"inline": 0, "partial": 0, "interpreter": 0}
        executed_total = interpreted_total = 0
        for form, (executed, interpreted, _) in table.items():
            t = treatment(form, executed, interpreted)
            rows.setdefault(form, {})[b] = t
            counts[t.split()[0]] += 1
            executed_total += executed
            interpreted_total += min(interpreted, executed)
        print(f"| {b} | {header[0]} | {len(table)} | {counts['inline']} | {counts['partial']} | "
              f"{counts['interpreter']} | {100 * interpreted_total / max(executed_total, 1):.2f}% |")
    print()
    differing = []
    for form in forms:
        treatments = [rows.get(form, {}).get(b, "-") for b in present]
        kinds = {t.split()[0] for t in treatments if t != "-"}
        if len(kinds) > 1:
            executed = max(data[b][0].get(form, (0, 0, ""))[0] for b in present)
            example = next(data[b][0][form][2] for b in present if form in data[b][0])
            differing.append((form, treatments, executed, example))
    differing.sort(key=lambda row: row[0])
    print("| form | " + " | ".join(present) + " | executed | example case |")
    print("|---|" + "---|" * len(present) + "---:|---|")
    for form, treatments, executed, example in differing:
        print(f"| `{form}` | " + " | ".join(treatments) + f" | {executed} | {example} |")
    print(f"\n{len(differing)} forms differ.", file=sys.stderr)
    # The forms no backend lowers, most executed first: coverage rather than drift.
    everywhere = []
    for form in forms:
        treatments = [rows.get(form, {}).get(b, "-") for b in present]
        # hlt ends every case; it always leaves the block for the run loop.
        if all(t == "interpreter" for t in treatments) and not form.startswith(HLT):
            executed = max(data[b][0][form][0] for b in present)
            example = data[present[0]][0][form][2]
            everywhere.append((executed, form, example))
    everywhere.sort(reverse=True)
    print(f"\n{len(everywhere)} forms go to the interpreter on every backend; the most executed:\n")
    print("| form | executed | example case |")
    print("|---|---:|---|")
    for executed, form, example in everywhere[:TOP_EVERYWHERE]:
        print(f"| `{form}` | {executed} | {example} |")


if __name__ == "__main__":
    main()
