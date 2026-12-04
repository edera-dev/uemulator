#!/usr/bin/env python3
"""Generates the hardware corpus: instruction snippets and compiled C programs, run on the host
CPU (x86_64 with AVX-512) to record what real hardware does, then written out as test data for
crates/uemulator/src/hwcorpus. The generators know only the architecture manuals, not the
emulator: the point is to find where the emulator disagrees with silicon.

    python3 hack/hwcorpus/gen.py [category...]
    python3 hack/hwcorpus/gen.py --tests-only [category...]

--tests-only rewrites the Rust test modules from the recorded data (after editing
known_failures.txt) without running anything on the host.
"""

import sys

from hwcorpus import (Case, assemble, run_on_host, write_corpus, write_tests, case_names,
                      unique_names, Reject,
                      CODE_BASE, SCRATCH, STACK_TOP, GPR_INDEX, ARITH, DF, CF, PF, AF, ZF,
                      SF, OF, SZP, OVERRIDE_MXCSR, OVERRIDE_FCW, OVERRIDE_RFLAGS)
import categories_int
import categories_vec
import categories_misc
import programs

CATEGORIES = {}
for module in (categories_int, categories_vec, categories_misc, programs):
    CATEGORIES.update(module.CATEGORIES)


def main():
    arguments = sys.argv[1:]
    tests_only = "--tests-only" in arguments
    wanted = [a for a in arguments if a != "--tests-only"] or list(CATEGORIES)
    for name in wanted:
        doc, generate = CATEGORIES[name]
        if tests_only:
            write_tests(name, case_names(name), doc)
            continue
        cases, blobs = generate()
        unique_names(cases)
        assemble(cases)
        run_on_host(cases, blobs)
        stops = {}
        for case in cases:
            kind = case.expected[0]
            stops[kind] = stops.get(kind, 0) + 1
            if kind == 2:
                sys.exit(f"{case.name} timed out on the host: {case.asm}")
        write_corpus(name, cases, blobs, doc)
        print(f"{name}: {len(cases)} cases (halted {stops.get(0, 0)}, faulted {stops.get(1, 0)})")


if __name__ == "__main__":
    main()
