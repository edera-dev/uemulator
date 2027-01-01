#!/usr/bin/env python3
"""The general-register instruction set, dense per form: records data/integer.bin on this host, or
fresh cases for a hunt. The format is docs/spec/hardware-corpus-format.md, "Integer forms".

    python3 hack/hwcorpus/integer.py record                 # the committed file
    python3 hack/hwcorpus/integer.py check                  # record again and compare the bytes
    python3 hack/hwcorpus/integer.py compare                # run the committed forms on another host
    python3 hack/hwcorpus/integer.py hunt --seed N [--scale N] [--only REGEX] [--test BINARY]
    python3 hack/hwcorpus/integer.py show [--only REGEX]    # rows and bytes per group, by outcome
"""

import argparse
import os
import re
import struct
import subprocess
import sys
from collections import Counter, namedtuple

import integer_forms
import provenance
from hwcorpus import ARITH, BUILD, HERE, OUT, REPO
from integer_encode import DEFINED, Form, RESULTS, STRING_UPPER_HALVES

MAGIC = b"HWI1"
MEMORY_SEED = 1
COMMITTED_SEED, COMMITTED_SCALE = 1, 1
DATA = os.path.join(OUT, "data", "integer.bin")
GROUP_LIST = os.path.join(OUT, "integer_groups.rs")


def runner_path():
    os.makedirs(BUILD, exist_ok=True)
    binary = os.path.join(BUILD, "integer_runner")
    source = os.path.join(HERE, "integer_runner.c")
    if not os.path.exists(binary) or os.path.getmtime(source) > os.path.getmtime(binary):
        subprocess.run(["gcc", "-O2", "-mfsgsbase", "-fno-stack-protector", "-Wall", "-Wextra",
                        "-fPIE", "-pie", "-o", binary, source], check=True)
    return binary


class Tables:
    """The columns' values, each distinct list once."""

    def __init__(self):
        self.index = {}

    def number(self, values):
        return self.index.setdefault(values, len(self.index))

    def bytes(self):
        out = bytearray(struct.pack("<I", len(self.index)))
        for values in self.index:
            width = next(w for w in (1, 2, 4, 8) if max(values) >> 8 * w == 0)
            out += struct.pack("<BH", width, len(values))
            for value in values:
                out += value.to_bytes(width, "little")
        return out


HOST_BYTES = 16
INVALID_OPCODE = 6
# Where #UD is the answer and not a missing feature.
REFUSED = ("lock_refused", "traps")


def describe(identity):
    (version,) = struct.unpack_from("<I", identity, 12)
    family, model = version >> 8 & 15, version >> 4 & 15
    if family in (6, 15):
        model |= version >> 12 & 0xF0
    if family == 15:
        family += version >> 20 & 0xFF
    return f"{identity[:12].decode()} family {family} model {model} stepping {version & 15}"


def file_bytes(forms, recorded, host=bytes(16)):
    """The corpus file, or before the recording what the runner reads: masks in place of rows."""
    groups = list(dict.fromkeys(form.group for form in forms))
    tables = Tables()
    body = bytearray()
    for form in forms:
        mask, masks = form.masks
        body += struct.pack("<HBB", groups.index(form.group), form.mode, len(form.code)) + form.code
        body += struct.pack("<IIHH", form.seed, form.first_row, form.rows, mask)
        body += struct.pack("<B", len(form.cells))
        for address, size in form.cells:
            body += struct.pack("<IB", address, size)
        body += struct.pack("<B", len(form.columns))
        for target, values, stride in form.columns:
            body += struct.pack("<BHH", target, tables.number(values), stride)
        if recorded:
            body += struct.pack("<I", len(form.record)) + form.record
        else:
            body += struct.pack(f"<{form.rows}H", *masks)
    out = MAGIC + host + struct.pack("<I", MEMORY_SEED) + tables.bytes()
    out += struct.pack("<I", len(groups))
    for name in groups:
        out += struct.pack("<B", len(name)) + name.encode()
    return bytes(out + struct.pack("<I", len(forms)) + body)


FORMS_AT_ONCE = 4096


def ask(forms):
    result = subprocess.run([runner_path()], input=file_bytes(forms, False), capture_output=True)
    if result.returncode:
        message = result.stderr.decode()
        found = re.match(r"form (\d+)", message)
        if found:
            message += forms[int(found[1])].code.hex()
        sys.exit(f"integer_runner failed ({result.returncode}): {message}")
    return result.stdout


def record_rows(forms, host):
    for first in range(0, len(forms), FORMS_AT_ONCE):
        some = forms[first:first + FORMS_AT_ONCE]
        out = ask(some)
        if out[:HOST_BYTES] != host or out[-HOST_BYTES:] != host:
            sys.exit("the host changed during the recording")
        at = HOST_BYTES
        for form in some:
            (length,) = struct.unpack_from("<I", out, at)
            form.record = out[at + 4:at + 4 + length]
            at += 4 + length


def run(forms):
    """Runs the forms this host has on it and stores their rows. Returns the host's identity and
    those forms: an instruction it lacks is #UD here, which says nothing about the instruction.
    What it has is found by trying, since a hypervisor may hide a feature that works."""
    host = ask([])[:HOST_BYTES]
    probes = {form.needs: form for form in forms if form.needs}
    record_rows(list(probes.values()), host)
    lacking = {name for name, form in probes.items() if INVALID_OPCODE in outcomes(form)}
    able = [form for form in forms if form.needs not in lacking]
    print(f"{describe(host)}; {len(forms) - len(able)} forms skipped"
          + (f", without {', '.join(sorted(lacking))}" if lacking else ""), flush=True)
    record_rows(able, host)
    for form in able:
        if form.group not in REFUSED and INVALID_OPCODE in outcomes(form):
            sys.exit(f"{form.group} {form.code.hex()} is #UD on this host")
    return host, able


class Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, layout):
        values = struct.unpack_from("<" + layout, self.data, self.at)
        self.at += struct.calcsize("<" + layout)
        return values if len(values) > 1 else values[0]

    def bytes(self, count):
        self.at += count
        return self.data[self.at - count:self.at]

    def leb(self):
        value = shift = 0
        while True:
            byte = self.take("B")
            value |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return value


Row = namedtuple("Row", "mask fault rip flags registers memory")


def rows_of(form):
    """The rows as recorded: what changed, against the starting state."""
    r = Reader(form.record)
    form_mask, _masks = form.masks
    for _ in range(form.rows):
        header = r.take("B")
        mask = r.take("H") if header & 0x80 else form_mask
        fault = None
        if header & 0x20:
            vector, error_code = r.take("B"), r.leb()
            fault = vector, error_code, r.leb() if vector == 14 else 0
        rip = r.leb() if header & 0x10 else 0
        flags = r.leb() if header & 0x08 else 0
        registers = {}
        for _ in range(r.take("B") if header & 7 == 7 else header & 7):
            number, changed = r.take("BB")
            registers[number] = changed, r.bytes(changed.bit_count())
        memory = []
        for _ in range(r.take("B") if header & 0x40 else 0):
            address, length = r.leb(), r.leb()
            memory.append((address, r.bytes(length)))
        yield Row(mask, fault, rip, flags, registers, memory)
    assert r.at == len(form.record)


def read_file(data):
    """The recording host's identity and the forms of a corpus file."""
    r = Reader(data)
    assert r.bytes(4) == MAGIC
    identity = r.bytes(16)
    assert r.take("I") == MEMORY_SEED
    tables = []
    for _ in range(r.take("I")):
        width, count = r.take("BH")
        packed = r.bytes(width * count)
        tables.append(tuple(int.from_bytes(packed[at:at + width], "little")
                            for at in range(0, len(packed), width)))
    groups = [r.bytes(r.take("B")).decode() for _ in range(r.take("I"))]
    forms = []
    for _ in range(r.take("I")):
        group, mode, length = r.take("HBB")
        form = Form(groups[group], mode, r.bytes(length), 0)
        form.seed, form.first_row, form.rows, mask = r.take("IIHH")
        form.leave_undefined(DEFINED & ~mask)
        form.cells = [r.take("IB") for _ in range(r.take("B"))]
        for _ in range(r.take("B")):
            target, table, stride = r.take("BHH")
            form.columns.append((target, tables[table], stride))
        form.record = r.bytes(r.take("I"))
        forms.append(form)
    assert r.at == len(data)
    return identity, forms


def compare():
    """Runs the committed forms on this host and says where it differs from the one they are
    from. Where the manuals define the result that would be an error or an erratum."""
    with open(DATA, "rb") as f:
        identity, forms = read_file(f.read())
    before = {id(form): form.record for form in forms}
    host, forms = run(forms)
    print(f"the committed file is from {describe(identity)}, this is {describe(host)}")
    defined, undefined, rows = Counter(), Counter(), 0
    for form in forms:
        now, form.record = form.record, before[id(form)]
        then = list(rows_of(form))
        rows += form.rows
        if now == before[id(form)]:
            continue
        form.record = now
        for row, (old, new) in enumerate(zip(then, rows_of(form)), form.first_row):
            # The masks this time are the form's: the file has the ones that count.
            new = new._replace(mask=old.mask)
            if old == new:
                continue
            free = ARITH & ~old.mask if old.fault is None else 0
            rest = old._replace(flags=old.flags & ~free) == new._replace(flags=new.flags & ~free)
            results = RESULTS | STRING_UPPER_HALVES
            if rest or old.mask & results != results and old.fault == new.fault:
                undefined[form.group, f"flags {(old.flags ^ new.flags):#x}"] += 1
            else:
                defined[form.group] += 1
                print(f"DEFINED {form.group} {form.code.hex()} row {row}: {old} now {new}")
    print(f"{rows} rows: {sum(defined.values())} differ where the manuals define the result, "
          f"{sum(undefined.values())} where they do not")
    for (group, what), count in sorted(undefined.items()):
        print(f"  {group}: {what}: {count} rows")


def outcomes(form):
    """The vectors its rows end with, None for the ones that do not fault."""
    return Counter(row.fault and row.fault[0] for row in rows_of(form))


def record(seed, scale, only=""):
    pattern = re.compile(only)
    forms = integer_forms.generate(seed, scale, pattern.match)
    return run(forms)


def group_list(forms):
    names = dict.fromkeys(form.group for form in forms)
    return "// Written by hack/hwcorpus/integer.py: the groups of data/integer.bin.\n\n" \
        "groups! {\n" + "".join(f"    {name}\n" for name in names) + "}\n"


def replay(path, options):
    command = [options.test] if options.test else \
        ["cargo", "test", "--release", "-p", "uemulator", "--lib", "--"]
    subprocess.run(command + ["--ignored", "--nocapture", "--exact",
                              "cpu::hwcorpus::integer::replay_file"], cwd=REPO, check=False,
                   env={**os.environ, "UEMULATOR_HWCORPUS_HUNT": path,
                        "UEMULATOR_HWCORPUS_THREADS": str(options.threads)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["record", "check", "compare", "hunt", "show"])
    parser.add_argument("--seed", type=int, default=COMMITTED_SEED)
    parser.add_argument("--scale", type=int, default=COMMITTED_SCALE)
    parser.add_argument("--only", default="", help="regular expression over group names")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--test", help="a test binary to run instead of cargo test")
    options = parser.parse_args()
    if options.command == "compare":
        compare()
        return
    host, forms = record(options.seed, options.scale, options.only)
    data = file_bytes(forms, True, host)
    rows = sum(form.rows for form in forms)
    print(f"{len(forms)} forms, {rows} rows, {len(data)} bytes", flush=True)
    if options.command == "record":
        provenance.claim([os.path.basename(DATA)])
        with open(DATA, "wb") as f:
            f.write(data)
        with open(GROUP_LIST, "w") as f:
            f.write(group_list(forms))
    elif options.command == "check":
        with open(DATA, "rb") as f:
            committed = f.read()
        if committed[4:20] != host:
            sys.exit(f"the committed file is from {describe(committed[4:20])}: see `compare`")
        same = committed == data
        print("the same bytes" if same else "NOT the committed bytes")
        sys.exit(not same)
    elif options.command == "hunt":
        directory = os.path.join(BUILD, "hunt")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"integer-{options.seed}.bin")
        with open(path, "wb") as f:
            f.write(data)
        replay(path, options)
    else:
        for name in dict.fromkeys(form.group for form in forms):
            some = [form for form in forms if form.group == name]
            found = sum((outcomes(form) for form in some), Counter())
            print(f"{name:18} {len(some):6} forms {sum(f.rows for f in some):7} rows "
                  f"{sum(len(f.record) for f in some):8} bytes  "
                  + " ".join(f"#{k}:{v}" for k, v in sorted(
                      (k, v) for k, v in found.items() if k is not None)))


if __name__ == "__main__":
    main()
