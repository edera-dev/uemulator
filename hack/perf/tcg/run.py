#!/usr/bin/env python3
"""Boots the guest image.py built on QEMU TCG and on uemulator, ROUNDS times each, interleaved,
and prints a Markdown table of the medians: `Benchmark | QEMU TCG | uemulator | Speed Difference`.
Every time is the host's wall clock between two lines on the guest's serial console (process start
to `BENCH init` for boot, `BEGIN name` to `END name` for a workload), so neither guest's clock is
trusted. Speed Difference is QEMU's time over uemulator's: above 1x uemulator is faster.

    hack/perf/tcg/run.py [--rounds 3] [--only a,b] [--json FILE]

Both get the same kernel, initramfs and command line, one vCPU, 1024 MiB, a 16550 console and no
other devices. QEMU runs `-M q35 -cpu max`; uemulator its one CPU model. openssl is held to the
extensions both CPUs offer with OPENSSL_ia32cap (IA32CAP), since QEMU's TCG has no AVX-512.
Checksums the workloads print must agree between the two; a row whose results differ is
marked `(results differ)` and named on stderr.

env: QEMU (default qemu-system-x86_64), UEMU (default target/release/uemulator; a path ending in .wasm
     is a uemulator_web.wasm and runs under Node through hack/wasm/boot.mjs),
     IMAGE (default target/tcg-bench), OVMF (QEMU's edk2-x86_64-code.fd, or Ubuntu's
     /usr/share/OVMF/OVMF_CODE_4M.fd), OVMF_VARS (found beside OVMF when unset)."""
import argparse
import json
import os
import re
import select
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import hostcounters  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
IMAGE = os.environ.get("IMAGE", os.path.join(ROOT, "target", "tcg-bench"))
KERNEL = os.path.join(IMAGE, "vmlinuz-virt")
INITRAMFS = os.path.join(IMAGE, "initramfs.gz")
QEMU = os.environ.get("QEMU", "qemu-system-x86_64")
UEMU = os.environ.get("UEMU", os.path.join(ROOT, "target", "release", "uemulator"))
MEMORY_MIB = 1024
# Leaf 7 EBX: AVX512F (16), DQ (17), IFMA (21), CD (28), BW (30), VL (31); leaf 7 ECX, the upper
# word: VBMI (1), VBMI2 (6), VPCLMULQDQ (10), VNNI (11), BITALG (12), VPOPCNTDQ (14). What QEMU's
# `-cpu max` lacks and uemulator's model has; VAES both offer and stays.
IA32CAP = ":~0x5C42D0230000"
# The same addresses in every boot, for comparing builds (ab.py, ../jit/expansion.py). With them
# random, a boot now and then has the stack frame of a hot function across a page boundary, where the
# JIT stores the registers it saves one by one: 7 million times for gzip's `longest_match` on the corpus.
FIXED_LAYOUT = "nokaslr norandmaps"
RUN_TIMEOUT = 3600
BOOT_TIMEOUT = 300


def ovmf():
    path = os.environ.get("OVMF")
    if path:
        return path
    try:
        prefix = subprocess.run(["brew", "--prefix", "qemu"], capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        prefix = ""
    for base in (prefix, "/opt/homebrew/opt/qemu", "/usr/local/opt/qemu", "/usr"):
        candidate = os.path.join(base, "share", "qemu", "edk2-x86_64-code.fd")
        if os.path.exists(candidate):
            return candidate
    # Debian and Ubuntu's ovmf package.
    if os.path.exists("/usr/share/OVMF/OVMF_CODE_4M.fd"):
        return "/usr/share/OVMF/OVMF_CODE_4M.fd"
    sys.exit("run: no edk2-x86_64-code.fd; set OVMF")


def ovmf_vars(code):
    """The variable store template that goes with `code`: Homebrew's edk2 build ships
    edk2-i386-vars.fd beside the code, Debian and Ubuntu's ovmf package OVMF_VARS_4M.fd."""
    path = os.environ.get("OVMF_VARS")
    if path:
        return path
    for name in ("edk2-i386-vars.fd", "OVMF_VARS_4M.fd"):
        candidate = os.path.join(os.path.dirname(code), name)
        if os.path.exists(candidate):
            return candidate
    sys.exit("run: no variable store beside the OVMF code; set OVMF_VARS")


def qemu_command(cmdline, uefi, scratch):
    command = [QEMU, "-accel", "tcg", "-M", "q35", "-cpu", "max", "-smp", "1", "-m", str(MEMORY_MIB),
               "-nodefaults", "-no-user-config", "-display", "none", "-serial", "stdio", "-no-reboot",
               "-kernel", KERNEL, "-initrd", INITRAMFS, "-append", cmdline]
    if uefi:
        code = ovmf()
        variables = os.path.join(scratch, "vars.fd")
        shutil.copyfile(ovmf_vars(code), variables)
        command += ["-drive", f"if=pflash,format=raw,readonly=on,file={code}",
                    "-drive", f"if=pflash,format=raw,file={variables}"]
    return command


def uemu_command(cmdline, uefi, scratch):
    if UEMU.endswith(".wasm"):
        # The browser build under Node. `UEMU` is a uemulator_web.wasm (hack/web.sh); its firmware
        # image is looked for beside it.
        return ["node", os.path.join(ROOT, "hack", "wasm", "boot.mjs"), "--wasm", UEMU, "--serial",
                "--firmware", "uefi" if uefi else "none", "--kernel", KERNEL, "--initrd", INITRAMFS,
                "--memory", str(MEMORY_MIB), "--seconds", str(RUN_TIMEOUT), "--cmdline", cmdline]
    return [UEMU, "advanced", "boot", "--firmware", "uefi" if uefi else "none", "--kernel", KERNEL,
            "--initramfs", INITRAMFS, "--memory", str(MEMORY_MIB), "--cpus", "1", "--console", "serial",
            "--disable-rng", "--cmdline", cmdline]


EMULATORS = {"QEMU TCG": qemu_command, "uemulator": uemu_command}


def run(command, timeout, counters=None):
    """[(host seconds since start, line)] of the console until `BENCH done` or exit. `counters`, a
    dictionary, gets the emulator's (instructions, cycles) so far at each `BEGIN` and `END` line."""
    started = time.monotonic()
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, bufsize=0)
    lines, pending = [], b""
    try:
        while True:
            if time.monotonic() - started > timeout:
                sys.exit(f"run: timed out: {' '.join(command)}; last lines {lines[-5:]}")
            ready, _, _ = select.select([process.stdout], [], [], 1.0)
            if not ready:
                continue
            data = os.read(process.stdout.fileno(), 65536)
            at = time.monotonic() - started
            if not data:
                break
            pending += data
            while b"\n" in pending:
                line, pending = pending.split(b"\n", 1)
                # Firmware writes escape sequences before the kernel's first line.
                text = re.sub(r"\x1b\[[0-9;=?]*[A-Za-z]", "", line.decode(errors="replace")).strip()
                lines.append((at, text))
                if counters is not None and text.startswith(("BEGIN ", "END ", "BENCH init")):
                    counters[text] = hostcounters.read(process.pid)
            if any(text.endswith("BENCH done") for _, text in lines[-3:]):
                break
    finally:
        process.kill()
        process.wait()
    return lines


def parse(lines):
    times, outputs, info = {}, {}, []
    begun = {}
    for at, text in lines:
        if text.endswith("BENCH init"):
            times["boot"] = at
        elif text.startswith("BENCH ") and text != "BENCH done":
            info.append(text[6:])
        elif text.startswith("BEGIN "):
            begun[text[6:]] = at
        elif text.startswith("END "):
            name, status = text[4:].rsplit(" ", 1)
            if status == "0":
                times[name] = at - begun[name]
        elif text.startswith("OUT "):
            _, name, rest = text.split(" ", 2)
            # The guest-clock seconds tcgbench appends are allowed to differ.
            outputs.setdefault(name, []).append(re.sub(r" guest [0-9.]+ s$", "", rest))
    return times, outputs, info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--only", default="")
    parser.add_argument("--json")
    args = parser.parse_args()
    for path in (KERNEL, INITRAMFS):
        if not os.path.exists(path):
            sys.exit(f"run: no {path}; run hack/perf/tcg/image.py first")

    base = "console=ttyS0 quiet"
    suite = f"{base} bench.mode=all bench.ia32cap={IA32CAP}" + (f" bench.only={args.only}" if args.only else "")
    samples = {name: {} for name in EMULATORS}
    outputs, info, order = {}, {}, ["boot (direct kernel)", "boot (UEFI firmware)"]
    with tempfile.TemporaryDirectory() as scratch:
        for round_index in range(args.rounds):
            for name, command in EMULATORS.items():
                for label, uefi in (("boot (direct kernel)", False), ("boot (UEFI firmware)", True)):
                    times, _, _ = parse(run(command(f"{base} bench.mode=boot", uefi, scratch), BOOT_TIMEOUT))
                    samples[name].setdefault(label, []).append(times["boot"])
                times, out, guest_info = parse(run(command(suite, False, scratch), RUN_TIMEOUT))
                info[name] = guest_info
                for workload, seconds in times.items():
                    if workload == "boot":
                        continue
                    if workload not in order:
                        order.append(workload)
                    samples[name].setdefault(workload, []).append(seconds)
                # Every round's, so a result that changes between rounds is caught too.
                for workload, text in out.items():
                    outputs.setdefault(workload, {}).setdefault(name, set()).add(tuple(text))
                print(f"round {round_index + 1} {name}: " +
                      ", ".join(f"{w} {s:.2f}" for w, s in times.items()), file=sys.stderr, flush=True)

    differ = set()
    for workload, by_emulator in outputs.items():
        ran_on_both = all(samples[n].get(workload) for n in EMULATORS)
        if ran_on_both and len(set().union(*by_emulator.values())) > 1:
            differ.add(workload)
            print(f"run: {workload} printed different results: {by_emulator}", file=sys.stderr)

    print("| Benchmark | QEMU TCG | uemulator | Speed Difference |")
    print("|---|---:|---:|---:|")
    for workload in order:
        values = [statistics.median(samples[n][workload]) if samples[n].get(workload) else None for n in EMULATORS]
        cells = [f"{v:.2f} s" if v is not None else "n/a" for v in values]
        if None in values:
            speed = "n/a"
        elif workload == "clock":
            speed = "(host-timed `sleep 5`)"
        else:
            speed = f"{values[0] / values[1]:.2f}x" + (" (results differ)" if workload in differ else "")
        print(f"| {workload} | {cells[0]} | {cells[1]} | {speed} |")
    for name in EMULATORS:
        print(f"\n{name} guest:\n" + "\n".join(f"    {line}" for line in info.get(name, [])))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"samples": samples, "info": info,
                       "outputs": {w: {n: sorted(v) for n, v in b.items()} for w, b in outputs.items()}}, f, indent=1)


if __name__ == "__main__":
    main()
