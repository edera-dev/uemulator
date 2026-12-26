#!/usr/bin/env python3
"""Who recorded: vendor, family, model, stepping, microcode and the CPUID leaves a result can depend
on, for each processor the corpus was recorded on, and which processor each data file is from. A
cloud machine can wake up on another processor, so nothing here is assumed to last.

    python3 hack/hwcorpus/provenance.py              # add this host to provenance.json
    python3 hack/hwcorpus/provenance.py --check      # whether this host is a known one, and which files are its
    python3 hack/hwcorpus/provenance.py claim FILE.. # say that this host recorded these data files
"""

import json
import os
import re
import subprocess
import sys

from hwcorpus import BUILD, HERE

OUTPUT = os.path.join(HERE, "provenance.json")
# (leaf, subleaf, what it says). Not leaf 1's EBX, 0xB or 0x1F: they hold the number of the CPU that
# ran the instruction.
LEAVES = (
    (0x0, 0, "vendor and highest leaf"), (0x1, 0, "family, model, stepping and features"),
    (0x7, 0, "structured features"), (0x7, 1, "structured features"), (0x7, 2, "structured features"),
    (0xD, 0, "XCR0 components and the size of the area"), (0xD, 1, "xsaveopt, xsavec, xgetbv1, xsaves"),
    *((0xD, component, "size and offset of a state component") for component in (2, 5, 6, 7, 9, 17, 18)),
    (0x14, 0, "processor trace"), (0x19, 0, "key locker"), (0x1D, 0, "tile palettes"),
    (0x1D, 1, "palette 1"), (0x1E, 0, "tmul"), (0x24, 0, "AVX10"),
    (0x40000000, 0, "hypervisor"),
    (0x80000000, 0, "highest extended leaf"), (0x80000001, 0, "extended features"),
    *((0x80000002 + n, 0, "brand string") for n in range(3)),
    (0x80000008, 0, "address sizes and extended features"),
)
ONE_CPU_REGISTER = {(0x1, 0): "ebx"}
FDP_ONLY_WITH_EXCEPTIONS, FCS_FDS_DEPRECATED = 1 << 6, 1 << 13
PROGRAM = r"""
#include <cpuid.h>
#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
int main(int argc, char **argv) {
    for (int i = 1; i + 1 < argc; i += 2) {
        unsigned a, b, c, d;
        __cpuid_count(strtoul(argv[i], 0, 0), strtoul(argv[i + 1], 0, 0), a, b, c, d);
        printf("%u %u %u %u\n", a, b, c, d);
    }
    unsigned char image[512] __attribute__((aligned(16)));
    _fxsave(image);
    printf("%u %llu 0 0\n", *(unsigned *)(image + 28), _xgetbv(0));
    return 0;
}
"""


def cpuid():
    """{(leaf, subleaf): (eax, ebx, ecx, edx)}, MXCSR_MASK and XCR0."""
    os.makedirs(BUILD, exist_ok=True)
    binary = os.path.join(BUILD, "provenance")
    subprocess.run(["gcc", "-O1", "-mxsave", "-mfxsr", "-x", "c", "-", "-o", binary], input=PROGRAM,
                   text=True, check=True)
    arguments = [str(n) for leaf, subleaf, _what in LEAVES for n in (leaf, subleaf)]
    rows = [tuple(map(int, line.split())) for line in subprocess.run(
        [binary, *arguments], capture_output=True, text=True, check=True).stdout.splitlines()]
    return {leaf[:2]: row for leaf, row in zip(LEAVES, rows)}, rows[-1][0], rows[-1][1]


def proc_cpuinfo(field):
    with open("/proc/cpuinfo") as f:
        found = re.search(rf"^{field}\s*:\s*(.*)$", f.read(), re.M)
    return found.group(1) if found else None


def describe():
    leaves, mxcsr_mask, xcr0 = cpuid()
    highest = {0: leaves[0, 0][0], 0x8: leaves[0x80000000, 0][0]}
    version = leaves[1, 0][0]
    family, model = version >> 8 & 15, version >> 4 & 15
    if family in (6, 15):
        model |= version >> 12 & 0xF0
    if family == 15:
        family += version >> 20 & 0xFF
    named = [("eax", 0), ("ebx", 1), ("ecx", 2), ("edx", 3)]
    recorded = {}
    for leaf, subleaf, what in LEAVES:
        if leaf < 0x40000000 and leaf > highest[0] or leaf >= 0x80000000 and leaf > highest[8]:
            continue
        values = {name: f"{leaves[leaf, subleaf][at]:#010x}" for name, at in named
                  if ONE_CPU_REGISTER.get((leaf, subleaf)) != name}
        recorded[f"{leaf:#x}.{subleaf}"] = {"what": what, **values}
    structured = leaves[7, 0][1]
    return {
        "vendor": b"".join(leaves[0, 0][at].to_bytes(4, "little") for at in (1, 3, 2)).decode(),
        "brand": b"".join(value.to_bytes(4, "little") for n in range(3)
                          for value in leaves[0x80000002 + n, 0]).rstrip(b"\0").decode().strip(),
        "family": family, "model": model, "stepping": version & 15,
        "microcode": proc_cpuinfo("microcode"),
        "microcode_note": "as the hypervisor reports it; 0x1 is no real revision" if
                          proc_cpuinfo("microcode") == "0x1" else "",
        "hypervisor": bool(leaves[1, 0][2] >> 31),
        "kernel": os.uname().release,
        "xcr0": f"{xcr0:#x}",
        "mxcsr_mask": f"{mxcsr_mask:#x}",
        "fdp_only_with_exceptions": bool(structured & FDP_ONLY_WITH_EXCEPTIONS),
        "fcs_fds_deprecated": bool(structured & FCS_FDS_DEPRECATED),
        "cpuid": recorded,
    }


IDENTITY = ("vendor", "brand", "family", "model", "stepping", "microcode")


def host_name(host):
    """What `files` calls a host: vendor, family, model and stepping."""
    vendor = {"GenuineIntel": "intel", "AuthenticAMD": "amd"}.get(host["vendor"], host["vendor"])
    return f"{vendor}-{host['family']}-{host['model']}-{host['stepping']}"


def load():
    with open(OUTPUT) as f:
        return json.load(f)


def save(known):
    known["files"] = dict(sorted(known["files"].items()))
    with open(OUTPUT, "w") as f:
        json.dump(known, f, indent=1)
        f.write("\n")


def identity():
    """The short form other files carry: the processor this runs on, not one written down."""
    here = describe()
    return {key: here[key] for key in IDENTITY}


def same_processor(recorded):
    """Whether this host is the kind of processor `recorded`, an `identity`, describes."""
    return identity() == recorded


def claim(files):
    """Notes that this host records `files` (names in the corpus's data directory), before they are
    written. A file another processor recorded is refused: the two may lack each other's
    instructions, which would be recorded as #UD, and differ where the manuals leave room."""
    known, here = load(), describe()
    name = host_name(here)
    taken = {file: known["files"][file] for file in files if known["files"].get(file, name) != name}
    if taken:
        sys.exit(f"this is {name}; recorded by another processor: {taken}. Record to a file of "
                 "another name, or delete its line in provenance.json to replace it")
    known["hosts"].setdefault(name, here)
    known["files"].update(dict.fromkeys(files, name))
    save(known)


def main():
    here, known = describe(), load()
    name = host_name(here)
    if "--check" in sys.argv[1:]:
        if name not in known["hosts"]:
            sys.exit(f"{name} is not in {OUTPUT}")
        recorded = known["hosts"][name]
        differences = [key for key in here if here[key] != recorded.get(key)]
        print(name, f"now differs in {', '.join(differences)}" if differences else "as described")
        print("recorded", *(file for file, host in known["files"].items() if host == name))
        sys.exit(bool(differences))
    if sys.argv[1:2] == ["claim"]:
        claim(sys.argv[2:])
        return
    known["hosts"].setdefault(name, {}).update(here)
    save(known)
    print(f"{OUTPUT}: {name}, {here['brand']}")


if __name__ == "__main__":
    main()
