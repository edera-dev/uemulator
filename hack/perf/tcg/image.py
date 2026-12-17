#!/usr/bin/env python3
"""Builds the guest the QEMU TCG comparison boots on both emulators (docs/plans/45-qemu-tcg-bench.md)
into OUT (target/tcg-bench):

- vmlinuz-virt: Alpine's virt kernel, demo.py's pinned release;
- initramfs.gz: Alpine's minirootfs with GNU gzip and the openssl CLI from the same release, the
  static tcgbench (tcgbench.c beside this file) and an /init that runs every workload between
  BEGIN and END markers on the console, then powers off. Nothing is read from a disk or the
  network, so both emulators see the same bytes and only the CPU, memory and timer devices matter.

    hack/perf/tcg/image.py [OUT] [--cache DIR]

The kernel command line picks what /init does: `bench.mode=boot` (power off at once, the boot
row), `bench.mode=info` (CPU flags and kernel version) or `bench.mode=all` (the default);
`bench.only=a,b` runs only those workloads; `bench.ia32cap=MASK` sets OPENSSL_ia32cap, so openssl
takes the same code path on two CPU models that offer different extensions.

Needs x86_64-linux-musl-gcc (CC overrides). Packages are fetched over HTTPS from the release
branch without checking APKINDEX's signature: a local measurement, not something published."""
import argparse
import gzip
import io
import os
import re
import stat
import subprocess
import sys
import tarfile
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "web"))
import demo  # noqa: E402

MIRROR = f"https://dl-cdn.alpinelinux.org/alpine/{demo.ALPINE_BRANCH}/main/x86_64"
PACKAGES = ["gzip", "openssl"]
# Size of the generated text gzip and openssl chew through; a few seconds of work under either.
CORPUS_MIB = 24

INIT = r"""#!/bin/sh
mount -t proc proc /proc
mount -t sysfs sys /sys
mount -t devtmpfs dev /dev
mount -t tmpfs -o size=512m tmpfs /tmp
exec </dev/console >/dev/console 2>&1
# The first line userspace prints: the boot row ends here.
echo "BENCH init"
mode=all
only=
for argument in $(cat /proc/cmdline); do
    case "$argument" in
        bench.mode=*) mode=${argument#bench.mode=} ;;
        bench.only=*) only=",${argument#bench.only=}," ;;
        bench.ia32cap=*) export OPENSSL_ia32cap=${argument#bench.ia32cap=} ;;
    esac
done
finish() { echo "BENCH done"; sync; poweroff -f; sleep 30; }
if [ "$mode" = boot ]; then finish; fi
echo "BENCH kernel $(uname -r)"
echo "BENCH model $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
echo "BENCH flags $(grep -m1 '^flags' /proc/cpuinfo | cut -d: -f2-)"
echo "BENCH $(tcgbench cpu)"
echo "BENCH openssl $(openssl version) ia32cap=${OPENSSL_ia32cap:-default}"
if [ "$mode" = info ]; then finish; fi

# A workload's own output goes to a file, so console speed is not part of what is timed; its last
# lines (the checksums) are printed after END.
run() {
    name=$1; shift
    case "$only" in ""|*",$name,"*) ;; *) return ;; esac
    echo "BEGIN $name"
    "$@" >/tmp/out 2>&1
    status=$?
    echo "END $name $status"
    tail -n 2 /tmp/out | sed "s/^/OUT $name /"
}

# Inputs are made before any timer starts.
tcgbench gen /tmp/corpus @CORPUS_MIB@
gzip -6 -n -c /tmp/corpus >/tmp/corpus.gz
head -c 2000000 /tmp/corpus | tr ' ' '\n' >/tmp/words
echo "BENCH corpus $(wc -c </tmp/corpus) bytes, gzip $(wc -c </tmp/corpus.gz) bytes"

# The host times this against its own clock: a guest whose clock ran slow or fast would show here.
run clock sleep 5

# -n keeps the file's name and mtime, which differ between boots, out of the output.
run gzip-compress sh -c 'gzip -6 -n -c /tmp/corpus | md5sum'
run gzip-decompress sh -c 'for i in 1 2 3; do gzip -dc /tmp/corpus.gz; done | md5sum'

run openssl-sha256 sh -c 'for i in $(seq 16); do openssl dgst -sha256 /tmp/corpus; done'
run openssl-sha512 sh -c 'for i in 1 2 3 4; do openssl dgst -sha512 /tmp/corpus; done'
run openssl-aes-256-cbc sh -c 'for i in $(seq 6); do openssl enc -aes-256-cbc -K 000102030405060708090a0b0c0d0e0f000102030405060708090a0b0c0d0e0f -iv 000102030405060708090a0b0c0d0e0f -in /tmp/corpus; done | md5sum'
run openssl-aes-128-ctr sh -c 'for i in $(seq 8); do openssl enc -aes-128-ctr -K 000102030405060708090a0b0c0d0e0f -iv 000102030405060708090a0b0c0d0e0f -in /tmp/corpus; done | md5sum'
run openssl-chacha20 sh -c 'for i in $(seq 4); do openssl enc -chacha20 -K 000102030405060708090a0b0c0d0e0f000102030405060708090a0b0c0d0e0f -iv 000102030405060708090a0b0c0d0e0f -in /tmp/corpus; done | md5sum'
run openssl-rsa2048-sign sh -c 'head -c 32 /tmp/corpus >/tmp/digest; i=0; while [ $i -lt 100 ]; do openssl pkeyutl -sign -inkey /etc/tcg-bench-rsa.pem -in /tmp/digest -out /tmp/sig || exit 1; i=$((i+1)); done; md5sum /tmp/sig'

run shell-fork-exec sh -c 'i=0; while [ $i -lt 1500 ]; do /bin/true; i=$((i+1)); done'
run shell-builtins sh -c 'i=0; s=0; while [ $i -lt 300000 ]; do s=$(( (s + i * 7) % 1000003 )); i=$((i+1)); done; echo $s'
run shell-text sh -c 'for i in 1 2; do sort /tmp/words | uniq -c | sort -rn | head -n 3; grep -c emulator /tmp/words; sed s/guest/GUEST/g /tmp/words | awk "{ n += length(\$0) } END { print n }"; done'

run cpu-int tcgbench int
run cpu-fp tcgbench fp
run mem-memcpy tcgbench memcpy
run mem-memset tcgbench memset
run mem-read tcgbench memread
run mem-latency tcgbench latency
run vec-sse2 tcgbench vec sse2
run vec-avx2 tcgbench vec avx2
run vec-avx512 tcgbench vec avx512
finish
"""


def apk_index():
    url = f"{MIRROR}/APKINDEX.tar.gz"
    print(f"tcg-bench: downloading {url}", file=sys.stderr)
    with urllib.request.urlopen(url) as response:
        data = response.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        text = tar.extractfile("APKINDEX").read().decode()
    packages, provides = {}, {}
    for block in text.split("\n\n"):
        fields = {}
        for line in block.splitlines():
            if len(line) > 2 and line[1] == ":":
                fields.setdefault(line[0], line[2:])
        if "P" in fields:
            packages.setdefault(fields["P"], fields)
            for provided in fields.get("p", "").split():
                provides.setdefault(re.split(r"[=<>~]", provided)[0], fields["P"])
    return packages, provides


def closure(names, packages, provides):
    seen, todo = set(), list(names)
    while todo:
        dependency = re.split(r"[=<>~]", todo.pop())[0]
        if dependency.startswith("!"):
            continue
        name = dependency if dependency in packages else provides.get(dependency)
        if name is None:
            sys.exit(f"tcg-bench: nothing in {demo.ALPINE_BRANCH} provides {dependency}")
        if name not in seen:
            seen.add(name)
            todo.extend(packages[name].get("D", "").split())
    return sorted(seen)


def fetch(url, cache):
    path = os.path.join(cache, os.path.basename(url))
    if not os.path.exists(path):
        print(f"tcg-bench: downloading {url}", file=sys.stderr)
        with urllib.request.urlopen(url) as response:
            data = response.read()
        with open(path + ".part", "wb") as out:
            out.write(data)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        return f.read()


def safe_name(name):
    name = name.removeprefix("./").rstrip("/")
    if name.startswith("/") or ".." in name.split("/"):
        sys.exit(f"tcg-bench: refusing the path {name}")
    return name


def tar_entries(tar, entries):
    """Adds every member of `tar` to `entries` ({name: (mode, bytes)}), a later file replacing an
    earlier one as apk would. Hard links become copies of their target."""
    for member in tar:
        if member.name.startswith(".") and not member.name.startswith("./") and member.name != ".":
            continue  # an apk's .PKGINFO and signature
        name = safe_name(member.name)
        if not name or name == "init":
            continue
        permissions = member.mode & 0o7777
        if member.isdir():
            entries.setdefault(name, (stat.S_IFDIR | permissions, b""))
        elif member.isfile():
            entries[name] = (stat.S_IFREG | permissions, tar.extractfile(member).read())
        elif member.issym():
            entries[name] = (stat.S_IFLNK | 0o777, member.linkname.encode())
        elif member.islnk():
            target = entries.get(safe_name(member.linkname))
            if not target:
                sys.exit(f"tcg-bench: {name} links to missing {member.linkname}")
            entries[name] = target


def build_tcgbench(cache):
    out = os.path.join(cache, "tcgbench")
    compiler = os.environ.get("CC", "x86_64-linux-musl-gcc")
    subprocess.run([compiler, "-O2", "-Wall", "-static", "-o", out, os.path.join(HERE, "tcgbench.c")], check=True)
    with open(out, "rb") as f:
        return f.read()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", nargs="?", default=os.path.join("target", "tcg-bench"))
    parser.add_argument("--cache", default=os.path.join("target", "tcg-bench-cache"))
    args = parser.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)

    kernel = demo.fetch(*demo.KERNEL, args.cache)
    minirootfs = demo.fetch(*demo.ROOTFS, args.cache)
    packages, provides = apk_index()
    names = closure(PACKAGES, packages, provides)
    print(f"tcg-bench: packages {' '.join(names)}", file=sys.stderr)

    entries = {}
    with tarfile.open(fileobj=io.BytesIO(minirootfs), mode="r:gz") as tar:
        tar_entries(tar, entries)
    for name in names:
        data = fetch(f"{MIRROR}/{name}-{packages[name]['V']}.apk", args.cache)
        # An apk is gzip streams back to back, each a tar with its own end marker.
        with tarfile.open(fileobj=gzip.GzipFile(fileobj=io.BytesIO(data)), mode="r|", ignore_zeros=True) as tar:
            tar_entries(tar, entries)
    # Made once and kept in the cache, so both guests sign with the same key and get the same signature.
    key = os.path.join(args.cache, "rsa2048.pem")
    if not os.path.exists(key):
        subprocess.run(["openssl", "genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", key], check=True)
    with open(key, "rb") as f:
        entries["etc/tcg-bench-rsa.pem"] = (stat.S_IFREG | 0o600, f.read())
    entries["usr/bin/tcgbench"] = (stat.S_IFREG | 0o755, build_tcgbench(args.cache))

    archive = demo.Newc()
    # Parents before children: the kernel creates no missing directories while it unpacks.
    for name in sorted(entries, key=lambda n: (n.count("/"), n)):
        mode, data = entries[name]
        archive.add(name, mode, data)
    archive.add("dev/console", stat.S_IFCHR | 0o600, rdev=(demo.CONSOLE_MAJOR, demo.CONSOLE_MINOR))
    archive.add("init", stat.S_IFREG | 0o755, INIT.replace("@CORPUS_MIB@", str(CORPUS_MIB)).encode())

    with open(os.path.join(args.out, "vmlinuz-virt"), "wb") as out:
        out.write(kernel)
    with open(os.path.join(args.out, "initramfs.gz"), "wb") as out:
        out.write(gzip.compress(archive.finish(), compresslevel=6, mtime=0))
    print(f"tcg-bench: wrote {args.out}/vmlinuz-virt and initramfs.gz", file=sys.stderr)


if __name__ == "__main__":
    main()
