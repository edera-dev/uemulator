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
import categories_approx_forms
import categories_int
import categories_vec
import categories_misc
import categories_undefined
import categories_undefined_state
import categories_user
import code16
import compiled
import float_sequences
import opcode_map
import programs
import sequences
import segment_state
import segments
import smc_categories
import sweep
import trace_cases

CATEGORIES = {}
for module in (
        categories_int,
        categories_vec,
        categories_misc,
        programs,
):
    CATEGORIES.update(module.CATEGORIES)
# Categories with a test per instruction form rather than per case.
GROUPED = {
    **categories_approx_forms.CATEGORIES,
    **categories_undefined.CATEGORIES,
    **categories_undefined_state.CATEGORIES,
    **categories_user.CATEGORIES,
    **compiled.CATEGORIES,
    **float_sequences.CATEGORIES,
    **sequences.CATEGORIES,
    **smc_categories.CATEGORIES,
    **sweep.CATEGORIES,
    **trace_cases.CATEGORIES,
    **segments.CATEGORIES,
    **code16.CATEGORIES,
}
CATEGORIES.update(GROUPED)
# Cases per test, where one per instruction form would make a thousand short ones.
CASES_PER_TEST = {name: 100 for name in (*segments.CATEGORIES, *code16.CATEGORIES)}


def grouping(name):
    return CASES_PER_TEST.get(name, name in GROUPED)


# Not a category: the map of which encodings exist (opcode_map.py).
OPCODE_MAP = "opcode_map"


def main():
    arguments = sys.argv[1:]
    tests_only = "--tests-only" in arguments
    wanted = [a for a in arguments if a != "--tests-only"] or [*CATEGORIES, OPCODE_MAP]
    for name in wanted:
        if name == OPCODE_MAP:
            if not tests_only:
                opcode_map.write()
            continue
        doc, generate = CATEGORIES[name]
        if tests_only:
            write_tests(name, case_names(name), doc, grouping(name))
            continue
        cases, blobs = generate()
        unique_names(cases, name in GROUPED)
        assemble(cases)
        run_on_host(cases, blobs)
        if name in sweep.CATEGORIES or name in code16.CATEGORIES:
            cases = [case for case in cases if not sweep.unwanted(case)]
        if name in segments.CATEGORIES:
            segment_state.mark_uncompared(cases)
        stops = {}
        for case in cases:
            kind = case.expected[0]
            stops[kind] = stops.get(kind, 0) + 1
            if kind == 2:
                sys.exit(f"{case.name} timed out on the host: {case.asm}")
        write_corpus(name, cases, blobs, doc, grouping(name))
        print(f"{name}: {len(cases)} cases (halted {stops.get(0, 0)}, faulted {stops.get(1, 0)})")


if __name__ == "__main__":
    main()
