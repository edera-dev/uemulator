#!/usr/bin/env python3
"""Interleaved A/B of the guest's network path on a diskless guest: `ubench net` in an initramfs
whose /init brings up eth0 as 10.0.2.15 by hand and powers off, so nothing needs a login, a disk
or an installed machine. Starts netsrv.py itself (127.0.0.1 only).

    hack/perf/guest/net.py --image DIR --modules INITRAMFS [--rounds 5] [--repeat 3] NAME=BINARY...
                           [-- extra `advanced boot` options, such as --cpus 4]

DIR holds what hack/perf/tcg/image.py builds (vmlinuz-virt, initramfs.gz); INITRAMFS is the same
Alpine release's initramfs-virt, for virtio_net.ko and e1000e.ko (hack/web/demo.py's cache has it).
`--network e1000e` measures that NIC, `--loss` prints the guest's TCP loss counters, and
`--ubench MODE` runs another ubench mode. SAMPLE=FILE profiles each boot's emulator into it.
Prints each benchmark's median and range per binary, and the emulator's CPU time for a whole boot,
which on a busy host says more than the rates when the work is fixed (`--ubench netrr`)."""
import argparse
import collections
import gzip
import os
import re
import resource
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODULES = ["failover", "net_failover", "virtio_net", "e1000e"]
INIT = r"""#!/bin/sh
mount -t proc proc /proc
mount -t sysfs sys /sys
mount -t devtmpfs dev /dev
mount -t tmpfs tmpfs /tmp
exec </dev/console >/dev/console 2>&1
for module in %s; do insmod /netmod/$module.ko; done
ip link set lo up
ip link set eth0 up
ip addr add 10.0.2.15/24 dev eth0
ip route add default via 10.0.2.2
i=0; while [ "$(cat /sys/class/net/eth0/carrier 2>/dev/null)" != 1 ] && [ $i -lt 50 ]; do sleep 0.1; i=$((i+1)); done
i=0; while [ $i -lt %d ]; do /netmod/ubench %s; i=$((i+1)); done
echo "TCPEXT $(grep ^TcpExt: /proc/net/netstat | tail -n 1)"
echo "TCPEXTNAMES $(grep ^TcpExt: /proc/net/netstat | head -n 1)"
echo "SNMP $(grep ^Tcp: /proc/net/snmp | tail -n 1)"
echo "BENCH done"
poweroff -f
sleep 30
"""
LOSS = re.compile("Drop|Prune|Retrans|Timeouts|Lost|OFOQueue|ZeroWindow|AbortOn")


def initramfs(image, modules, repeat, mode, out):
    tree = os.path.join(out, "tree")
    source = os.path.join(out, "modules")
    extra = os.path.join(tree, "netmod")
    os.makedirs(extra)
    os.makedirs(source)
    with gzip.open(modules) as f:
        subprocess.run(["cpio", "-idm"], cwd=source, input=f.read(), stderr=subprocess.DEVNULL)
    for directory, _, files in os.walk(source):
        for name in files:
            if name.removesuffix(".ko") in MODULES and name.endswith(".ko"):
                os.rename(os.path.join(directory, name), os.path.join(extra, name))
    subprocess.run([os.environ.get("CC", "x86_64-linux-musl-gcc"), "-O2", "-static", "-o",
                    os.path.join(extra, "ubench"), os.path.join(HERE, "ubench.c")], check=True)
    with open(os.path.join(tree, "init"), "w") as f:
        f.write(INIT % (" ".join(MODULES), repeat, mode))
    os.chmod(os.path.join(tree, "init"), 0o755)
    names = "\n".join(["init", "netmod"] + ["netmod/" + name for name in os.listdir(extra)])
    overlay = subprocess.run(["cpio", "-o", "-H", "newc", "-R", "0:0"], cwd=tree, input=names.encode(),
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout
    path = os.path.join(out, "initramfs.gz")
    # The kernel unpacks concatenated archives in order, so this /init replaces the image's.
    with open(path, "wb") as f, open(os.path.join(image, "initramfs.gz"), "rb") as base:
        f.write(base.read())
        f.write(gzip.compress(overlay, 1))
    return path


def boot(binary, args, initrd):
    command = [binary, "advanced", "boot", "--kernel", os.path.join(args.image, "vmlinuz-virt"),
               "--initramfs", initrd, "--memory", "1024", "--console", "serial", "--firmware", "none",
               "--cmdline", "console=ttyS0 quiet", "--network", args.network, "--network-link-user",
               "--timeout", "240"] + args.boot
    emulator = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
    if "SAMPLE" in os.environ:
        time.sleep(float(os.environ.get("SAMPLE_DELAY", "2")))
        subprocess.run(["sample", str(emulator.pid), os.environ.get("SAMPLE_SECS", "3"), "-file",
                        os.environ["SAMPLE"]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = emulator.communicate()[0].decode(errors="replace").replace("\r", "")
    if "BENCH done" not in out:
        print("a boot of %s did not finish:\n%s" % (binary, out[-2000:]), file=sys.stderr)
    return out


def main():
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--image", required=True)
    parser.add_argument("--modules", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--network", default="virtio")
    parser.add_argument("--ubench", default="net")
    parser.add_argument("--loss", action="store_true")
    parser.add_argument("binaries", nargs="+", metavar="NAME=BINARY")
    args = parser.parse_args(argv[:split])
    args.boot = argv[split + 1:]
    binaries = [entry.split("=", 1) for entry in args.binaries]
    results = collections.defaultdict(lambda: collections.defaultdict(list))
    server = subprocess.Popen([sys.executable, os.path.join(HERE, "netsrv.py"), HERE],
                              stderr=subprocess.DEVNULL)
    try:
        with tempfile.TemporaryDirectory() as out:
            initrd = initramfs(args.image, args.modules, args.repeat, args.ubench, out)
            for _ in range(args.rounds):
                for name, binary in binaries:
                    before = resource.getrusage(resource.RUSAGE_CHILDREN)
                    text = boot(binary, args, initrd)
                    after = resource.getrusage(resource.RUSAGE_CHILDREN)
                    results["host user time per boot, ms"][name].append(1000 * (after.ru_utime - before.ru_utime))
                    results["host system time per boot, ms"][name].append(1000 * (after.ru_stime - before.ru_stime))
                    for line in text.splitlines():
                        match = re.match(r"^(\S.*?)\s{2,}([\d.]+) (\S+)$", line)
                        if match and match.group(1) != "guest elapsed":
                            results[match.group(1) + ", " + match.group(3)][name].append(float(match.group(2)))
                        elif re.match("short stream|no answer|connect:", line):
                            print(name, line)
                    # /proc/net/snmp's InSegs and OutSegs: what a boot's work took, whatever the host's load.
                    segments = re.search(r"SNMP Tcp: (.*)", text)
                    if segments:
                        fields = segments[1].split()
                        results["guest TCP segments in per boot"][name].append(float(fields[9]))
                        results["guest TCP segments out per boot"][name].append(float(fields[10]))
                    if args.loss:
                        counts = dict(zip(re.findall(r"\w+", re.search("TCPEXTNAMES (.*)", text)[1]),
                                          re.findall(r"\w+", re.search("TCPEXT (.*)", text)[1])))
                        print(name, {k: v for k, v in counts.items() if LOSS.search(k) and v != "0"})
    finally:
        server.terminate()
    for benchmark, by_name in results.items():
        cells = ["%s %.0f [%.0f-%.0f]" % (name, statistics.median(v), min(v), max(v)) for name, v in by_name.items()]
        if len(binaries) == 2 and len(by_name) == 2:
            base, new = (statistics.median(by_name[name]) for name, _ in binaries)
            cells.append("%.2fx" % (new / base))
        print("%-34s %s" % (benchmark, "  ".join(cells)))


main()
