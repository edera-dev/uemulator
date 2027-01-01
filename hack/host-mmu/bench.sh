#!/usr/bin/env bash
# What the host MMU (`--host-mmu`, docs/plans/53-host-mmu-vm.md) gives on this machine: one build
# run with `off`, `auto` and `on`, interleaved, and a table of each row's median. Needs a real
# hypervisor to say anything (KVM with a writable /dev/kvm, macOS or the Windows Hypervisor
# Platform); without one `auto` and `on` run as `off`, so any difference is the noise of the host.
#
#   hack/perf/lock.py quiet -- hack/host-mmu/bench.sh [tcg/ab.py options: --rounds N, --only a,b, --json FILE]
#   ... bench.sh --kernel K --initramfs I [the same options]
#   ... bench.sh --machine NAME [--commands FILE] [--rounds N] [-- uemulator quick boot options]
#
# The first two run plan 45's rows (docs/plans/45-qemu-tcg-bench.md) through hack/perf/tcg/ab.py.
# K and I must be a guest hack/perf/tcg/image.py built, since the rows are timed by the markers its
# /init prints; without them it is target/tcg-bench, built on first use (needs
# x86_64-linux-musl-gcc and the network). `boot` and the shell rows (`shell-fork-exec` above all) are the ones that
# must not get slower under `auto`, the gzip and mem rows the ones that should get faster.
#
# --machine runs hack/perf/guest/ab.py on a `quick` machine that logs in to a root shell by itself,
# with one shell command line per line of FILE (default hack/perf/guest/all.txt). Whether the
# hypervisor was used is not printed then: `quick boot NAME --host-mmu on --debug` says at its end.
#
# env: UEMU (default target/release/uemulator).
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
UEMU=${UEMU:-$root/target/release/uemulator}
kernel= initramfs= machine= commands=$root/hack/perf/guest/all.txt rounds=5
options=() boot_options=()
while [ $# -gt 0 ]; do
    case "$1" in
    -h | --help) sed -n '2,/^set /{/^#/s/^# \{0,1\}//p;}' "$0"; exit ;;
    --kernel) kernel=$2; shift 2 ;;
    --initramfs) initramfs=$2; shift 2 ;;
    --machine) machine=$2; shift 2 ;;
    --commands) commands=$2; shift 2 ;;
    --rounds) rounds=$2; shift 2 ;;
    --) shift; boot_options=("$@"); break ;;
    *) options+=("$1"); shift ;;
    esac
done
UEMU=$(realpath "$UEMU" 2>/dev/null || echo "$UEMU")
[ -x "$UEMU" ] || { echo "no $UEMU; run cargo build --release -p uemulator-cli first" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# The harnesses compare binaries, so each mode is one: a script that adds the option. `exec` keeps
# the process they time, count instructions of and kill the emulator itself. The path is written
# out because guest/drive.py gets the script itself in UEMU.
builds=()
for mode in off auto on; do
    printf '#!/bin/bash\nexec %q "$@" --host-mmu %s\n' "$UEMU" "$mode" >"$work/$mode"
    chmod +x "$work/$mode"
    builds+=("$mode=$work/$mode")
done

if [ -n "$machine" ]; then
    [ ${#options[@]} = 0 ] || { echo "not with --machine: ${options[*]}" >&2; exit 2; }
    # Without the persistent JIT cache, or each run would start with the code of the one before.
    MACHINE=$machine python3 "$root/hack/perf/guest/ab.py" "$commands" "$rounds" "${builds[@]}" -- \
        --disable-jit-persist ${boot_options[@]+"${boot_options[@]}"}
    exit
fi

[ ${#boot_options[@]} = 0 ] || { echo "options after -- are for --machine" >&2; exit 2; }
if [ -n "$kernel$initramfs" ]; then
    [ -n "$kernel" ] && [ -n "$initramfs" ] || { echo "--kernel and --initramfs go together" >&2; exit 2; }
    mkdir "$work/image"
    ln -s "$(realpath "$kernel")" "$work/image/vmlinuz-virt"
    ln -s "$(realpath "$initramfs")" "$work/image/initramfs.gz"
    export IMAGE=$work/image
else
    export IMAGE=${IMAGE:-$root/target/tcg-bench}
    [ -f "$IMAGE/initramfs.gz" ] || python3 "$root/hack/perf/tcg/image.py" "$IMAGE"
fi
# Whether the table below compares anything: the library's word on the hypervisor, after one boot.
"$UEMU" advanced boot --firmware none --kernel "$IMAGE/vmlinuz-virt" --initramfs "$IMAGE/initramfs.gz" \
    --console serial --cmdline "console=ttyS0 quiet bench.mode=boot" --timeout 120 --debug --host-mmu on \
    </dev/null 2>&1 | tr -d '\r' | grep -a '^host MMU:' | tail -1 || echo "host MMU: the build did not say"
echo
python3 "$root/hack/perf/tcg/ab.py" --rounds "$rounds" ${options[@]+"${options[@]}"} "${builds[@]}"
