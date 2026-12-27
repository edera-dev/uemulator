#!/usr/bin/env python3
"""Records freshly generated cases on this host and replays them on the emulator, without keeping
them: a bug hunt over more operands than the committed corpus has.

    python3 hack/hwcorpus/hunt.py sweep64 [--seed N] [--repeats N] [--only REGEX] [--shown N]
"""

import argparse
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

from hwcorpus import BUILD, REPO, assemble, corpus_bytes, run_on_host, runner_path
import categories_undefined
import categories_user
import code16
import float_sequences
import segment_state
import segments
import smc_categories
import sweep

HUNT = os.path.join(BUILD, "hunt")
RECORDERS = 4


def record(cases):
    assemble(cases)
    size = len(cases) // RECORDERS + 1
    runner_path()  # builds it: the recorders must not all try to
    with ThreadPoolExecutor(RECORDERS) as pool:
        list(pool.map(lambda at: run_on_host(cases[at:at + size], []),
                      range(0, len(cases), size)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("space", choices=[*sweep.SPACES, *categories_user.CATEGORIES, "undefined",
                                          "float_sequences", *smc_categories.CATEGORIES,
                                          *code16.CATEGORIES, *segments.CATEGORIES])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--only", default="", help="regular expression over mnemonics")
    parser.add_argument("--shown", type=int, default=1, help="failures printed per mnemonic")
    parser.add_argument("--test", help="a test binary to run instead of cargo test")
    options = parser.parse_args()
    only = re.compile(options.only)
    if options.space in sweep.SPACES:
        space, mode = sweep.SPACES[options.space]
        cases = sweep.sweep(space(), mode, options.seed, options.repeats,
                            lambda forms: [form for form in forms if only.match(form.name)])
        record(cases)
        cases = [case for case in cases if not sweep.unwanted(case)]
    elif options.space in code16.CATEGORIES:
        cases, _blobs = code16.code16_cases(
            options.seed, options.repeats, lambda forms: [form for form in forms if only.match(form.name)],
            most=None)
        record(cases)
        cases = [case for case in cases if not sweep.unwanted(case)]
    elif options.space in segments.CATEGORIES:
        cases, _blobs = segments.segment_cases(options.seed, most=None)
        cases = [case for case in cases if only.match(case.name)]
        record(cases)
        segment_state.mark_uncompared(cases)
    elif options.space == "undefined":
        cases, _blobs = categories_undefined.cases(options.seed, options.repeats)
        cases = [case for case in cases if only.match(case.name)]
        record(cases)
    elif options.space in smc_categories.CATEGORIES:
        cases, _blobs = smc_categories.smc_cases(options.seed, 100 * options.repeats)
        cases = [case for case in cases if only.match(case.name)]
        record(cases)
    elif options.space == "float_sequences":
        cases = float_sequences.sequences(options.seed, 1000 * options.repeats, 1000 * options.repeats)
        cases = [case for case in cases if only.match(case.name)]
        record(cases)
    else:
        cases, _blobs = categories_user.CATEGORIES[options.space][1]()
        cases = [case for case in cases if only.match(case.name)]
        record(cases)
    os.makedirs(HUNT, exist_ok=True)
    path = os.path.join(HUNT, f"{options.space}-{options.seed}.bin")
    with open(path, "wb") as f:
        f.write(corpus_bytes(cases, []))
    print(f"{len(cases)} cases recorded in {path}", flush=True)
    command = [options.test] if options.test else \
        ["cargo", "test", "--release", "-p", "uemulator", "--lib", "--"]
    subprocess.run(command + ["--ignored", "--nocapture", "--exact",
                              "cpu::hwcorpus::hunt::replay_file"], cwd=REPO, check=False,
                   env={**os.environ, "UEMULATOR_HWCORPUS_HUNT": path,
                        "UEMULATOR_HWCORPUS_SHOWN": str(options.shown)})


if __name__ == "__main__":
    main()
