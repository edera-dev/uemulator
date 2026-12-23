#!/usr/bin/env python3
"""Interleaved A/B of the guest's disk path on every controller and image format: `ubench blockdev`
on a scratch disk without a file system, in a guest whose /init runs it and powers off.

    hack/perf/guest/disk.py --kernel VMLINUZ --modloop MODLOOP --initramfs BASE [--rounds 5]
                            [--bus virtio,nvme,sata] [--format raw,udisk] NAME=BINARY... [-- boot options]

VMLINUZ and MODLOOP are one Alpine release's `vmlinuz-virt` and `modloop-virt` (netboot; the modloop
has the NVMe and SCSI disk drivers), BASE is any initramfs with busybox, such as the one
hack/perf/tcg/image.py builds. `--idle SECONDS` runs no benchmark and measures what the emulator's
process costs the host while the guest sleeps that long; `--serial KIB` the same while the guest
writes that much to its serial console; `--shared BYTES` has two CPUs read blocks of that size while
two others compute (give it `-- --cpus 4`). SAMPLE=FILE profiles each boot into it
(SAMPLE_DELAY and SAMPLE_SECS seconds)."""
import argparse
import collections
import gzip
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import hostcounters  # noqa: E402

# In load order.
MODULES = ["virtio_blk", "nvme-core", "nvme", "sd_mod"]
DISK_MIB = 2048
INIT = r"""#!/bin/sh
mount -t proc proc /proc
mount -t sysfs sys /sys
mount -t devtmpfs dev /dev
exec </dev/console >/dev/console 2>&1
for module in %s; do insmod /bench/$module.ko; done
i=0; while [ -z "$disk" ] && [ $i -lt 100 ]; do
    for name in vda nvme0n1 sda; do [ -b /dev/$name ] && disk=/dev/$name; done
    i=$((i+1)); [ -n "$disk" ] || sleep 0.05
done
echo "BENCH start"
%s
echo "BENCH done"
poweroff -f
sleep 30
"""
ROW = re.compile(r"^(\S.*?)\s{2,}([\d.]+) (\S+)$")


def initramfs(args, out):
    extra = os.path.join(out, "tree", "bench")
    os.makedirs(extra)
    unpacked = os.path.join(out, "modloop")
    # Only the drivers: netfilter has names that a case-insensitive file system cannot hold.
    subprocess.run(["unsquashfs", "-q", "-n", "-d", unpacked, args.modloop, "modules/*/kernel/drivers"],
                   check=True)
    for directory, _, files in os.walk(unpacked):
        for name in files:
            if name.removesuffix(".ko") in MODULES and name.endswith(".ko"):
                os.rename(os.path.join(directory, name), os.path.join(extra, name))
    subprocess.run([os.environ.get("CC", "x86_64-linux-musl-gcc"), "-O2", "-static", "-o",
                    os.path.join(extra, "ubench"), os.path.join(HERE, "ubench.c")], check=True)
    work = "/bench/ubench blockdev $disk"
    if args.idle:
        work = "sleep %d" % args.idle
    elif args.serial:
        work = "yes 0123456789abcdefghijklmnopqrstuvwxyz | head -c %d; echo" % (args.serial << 10)
    elif args.shared:
        work = "/bench/ubench shared $disk %d 10" % args.shared
    with open(os.path.join(out, "tree", "init"), "w") as f:
        f.write(INIT % (" ".join(MODULES), work))
    os.chmod(os.path.join(out, "tree", "init"), 0o755)
    names = "\n".join(["init", "bench"] + ["bench/" + name for name in os.listdir(extra)])
    overlay = subprocess.run(["cpio", "-o", "-H", "newc", "-R", "0:0"], cwd=os.path.join(out, "tree"),
                             input=names.encode(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             check=True).stdout
    path = os.path.join(out, "initramfs.gz")
    # The kernel unpacks concatenated archives in order, so this /init replaces the base's.
    with open(path, "wb") as f, open(args.initramfs, "rb") as base:
        f.write(base.read())
        f.write(gzip.compress(overlay, 1))
    return path


def boot(binary, args, initrd, bus, image_format, out):
    """The guest's rows, and the host's CPU milliseconds, Minstructions, wake-ups and wall milliseconds
    from its start to its end mark."""
    disk = os.path.join(out, "disk." + ("udisk" if image_format == "udisk" else "raw"))
    if os.path.exists(disk):
        os.remove(disk)
    if image_format == "udisk":
        subprocess.run([binary, "disk", "create", disk, "--size", str(DISK_MIB)], check=True,
                       stdout=subprocess.DEVNULL)
    else:
        with open(disk, "wb") as f:
            f.truncate(DISK_MIB << 20)
    command = [binary, "advanced", "boot", "--kernel", args.kernel, "--initramfs", initrd, "--memory", "1024",
               "--console", "serial", "--firmware", "none", "--cmdline", "console=ttyS0 quiet",
               "--disk", disk, "--disk-bus", bus, "--timeout", "240"] + args.boot
    emulator = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
    text, rows, start = "", {}, None
    for line in emulator.stdout:
        line = line.decode(errors="replace").strip()
        text += line + "\n"
        if line == "BENCH start":
            start = usage(emulator.pid)
            if "SAMPLE" in os.environ:
                time.sleep(float(os.environ.get("SAMPLE_DELAY", "0")))
                subprocess.Popen(["sample", str(emulator.pid), os.environ.get("SAMPLE_SECS", "3"), "-file",
                                  os.environ["SAMPLE"]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif line == "BENCH done" and start:
            for name, before, after in zip(("host CPU, ms", "host Minstructions", "wake-ups", "wall, ms"), start,
                                           usage(emulator.pid)):
                rows[name] = after - before
        elif match := ROW.match(line):
            if match[1] != "guest elapsed":
                rows[match[1] + ", " + match[3]] = float(match[2])
    emulator.wait()
    if "BENCH done" not in text:
        print("a boot of %s did not finish:\n%s" % (binary, text[-2000:]), file=sys.stderr)
    return rows


def usage(pid):
    info = hostcounters.usage(pid)
    if info is None:
        return 0, 0, 0, 0
    wake_ups = info.interrupt_wkups + info.pkg_idle_wkups
    return info.cpu_seconds * 1000, info.instructions / 1e6, wake_ups, time.monotonic() * 1000


def main():
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--modloop", required=True)
    parser.add_argument("--initramfs", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--bus", default="virtio,nvme,sata")
    parser.add_argument("--format", default="raw,udisk")
    parser.add_argument("--idle", type=int, default=0)
    parser.add_argument("--serial", type=int, default=0)
    parser.add_argument("--shared", type=int, default=0)
    parser.add_argument("binaries", nargs="+", metavar="NAME=BINARY")
    args = parser.parse_args(argv[:split])
    args.boot = argv[split + 1:]
    binaries = [entry.split("=", 1) for entry in args.binaries]
    with tempfile.TemporaryDirectory() as out:
        initrd = initramfs(args, out)
        for bus in args.bus.split(","):
            for image_format in args.format.split(","):
                results = collections.defaultdict(lambda: collections.defaultdict(list))
                for _ in range(args.rounds):
                    for name, binary in binaries:
                        for row, value in boot(binary, args, initrd, bus, image_format, out).items():
                            results[row][name].append(value)
                for row, by_name in results.items():
                    cells = ["%s %.0f [%.0f-%.0f]" % (name, statistics.median(v), min(v), max(v))
                             for name, v in by_name.items()]
                    if len(binaries) == 2 and len(by_name) == 2:
                        base, new = (statistics.median(by_name[name]) for name, _ in binaries)
                        cells.append("%.2fx" % (new / base) if base else "")
                    print("%-6s %-5s %-32s %s" % (bus, image_format, row, "  ".join(cells)), flush=True)


main()
