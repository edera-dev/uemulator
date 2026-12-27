#!/bin/sh
# Runs a static Linux program where /dev/kvm exists, on a machine that has none: in a small Linux
# guest under QEMU's own emulation, whose emulated CPU has SVM (x86_64) or EL2 (aarch64). It is how
# the KVM backends of the host MMU (docs/plans/53-host-mmu-vm.md) are tested without the hardware.
# Everything in it is emulated, KVM's guest twice: check results with it, never speed.
#
#   hack/host-mmu/kvm-rig.sh x86_64|aarch64 PROGRAM [ARGUMENT]...
#
# The program's output and exit status are this script's. RIG_FILES names more files to put in the
# guest's root directory, RIG_ENV="A=1 B=2" sets variables, RIG_CPUS (2), RIG_MEMORY (2048, MiB)
# and RIG_TIMEOUT (600, seconds) size the guest, and RIG_CPU names another CPU model for QEMU.
# RIG_CACHE keeps the Alpine kernel and modules it downloads. Needs qemu-system-*, unsquashfs, cpio
# and curl. The library's tests take UEMULATOR_TEST_FEWER_ROUNDS=30, as every exit is slow here.
# QEMU 8.2's emulation of SVM can abort with several CPUs (qemu_mutex_lock_iothread_impl).
# It also mixes up the two kernels now and then: KVM reports an exit at an address in the rig's own
# __svm_vcpu_run, injects the page fault it finds there into its guest, and that ends with KVM exit 8
# (shutdown) and rip 0xfff0. Neither is the program's doing: run it again, with RIG_CPUS=1.
# `a_remapped_page_is_gone_from_other_vcpus_after_the_flush` has no result from here: it meets these
# or, with few rounds, has workers that check nothing, which is then only a line in its output.
#
# Build test binaries for it with, for example:
#   cargo test --release -p uemulator --lib --no-run --target x86_64-unknown-linux-musl
set -eu

arch=$1
program=$2
shift 2
cache=${RIG_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/uemulator-kvm-rig}/$arch
base=https://dl-cdn.alpinelinux.org/alpine/latest-stable/releases/$arch/netboot
busybox=https://dl-cdn.alpinelinux.org/alpine/latest-stable/main/$arch
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT INT TERM

mkdir -p "$cache"
for file in vmlinuz-virt modloop-virt; do
    if [ ! -f "$cache/$file" ]; then
        curl -fsSL -o "$cache/$file.part" "$base/$file"
        mv "$cache/$file.part" "$cache/$file"
    fi
done
if [ ! -f "$cache/busybox" ]; then
    package=$(curl -fsSL "$busybox/" | sed -n 's/.*href="\(busybox-static-[^"]*\.apk\)".*/\1/p' | head -1)
    mkdir "$work/apk"
    curl -fsSL "$busybox/$package" | tar -xz -C "$work/apk" bin/busybox.static 2>/dev/null
    mv "$work/apk/bin/busybox.static" "$cache/busybox"
fi
if [ ! -d "$cache/modules" ]; then
    rm -rf "$work/modules"
    unsquashfs -q -n -d "$work/modules" "$cache/modloop-virt" >/dev/null
    mkdir "$cache/modules.part"
    find "$work/modules" \( -name 'kvm*.ko*' -o -name 'irqbypass.ko*' -o -name 'ccp.ko*' \) \
        -exec cp {} "$cache/modules.part/" \;
    mv "$cache/modules.part" "$cache/modules"
fi

root=$work/root
mkdir -p "$root/bin" "$root/proc" "$root/sys" "$root/dev" "$root/tmp" "$root/modules"
cp "$cache/busybox" "$root/bin/busybox"
cp "$cache/modules/"* "$root/modules/" 2>/dev/null || true
cp "$program" "$root/program"
for file in ${RIG_FILES:-}; do
    cp "$file" "$root/"
done
quoted=
for argument in "$@"; do
    quoted="$quoted '$(printf %s "$argument" | sed "s/'/'\\\\''/g")'"
done
cat >"$root/init" <<INIT
#!/bin/busybox sh
/bin/busybox --install -s /bin
export PATH=/bin HOME=/tmp ${RIG_ENV:-}
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs dev /dev
mount -t tmpfs tmpfs /tmp
ulimit -c 0
for module in irqbypass ccp kvm kvm-amd kvm-intel; do
    for file in /modules/\$module.ko*; do
        [ -f "\$file" ] && insmod "\$file" 2>/dev/null
    done
done
[ -c /dev/kvm ] || echo "RIG: no /dev/kvm in the guest" >&2
cd /
/program$quoted
echo "RIG-STATUS \$?"
poweroff -f
INIT
chmod +x "$root/init" "$root/program"
(cd "$root" && find . | cpio -o -H newc --quiet) >"$work/initramfs"

case $arch in
x86_64)
    set -- qemu-system-x86_64 -machine q35 -cpu "${RIG_CPU:-max,svm=on,la57=off}" -append \
        "console=ttyS0 quiet panic=-1 mitigations=off rdinit=/init"
    ;;
aarch64)
    # `max` without pointer authentication's slow emulation; EL2 is what `virtualization` adds.
    set -- qemu-system-aarch64 -machine virt,virtualization=on,gic-version=3 \
        -cpu "${RIG_CPU:-max,pauth-impdef=on}" -append "console=ttyAMA0 quiet panic=-1 rdinit=/init"
    ;;
*)
    echo "unknown architecture $arch" >&2
    exit 2
    ;;
esac
timeout "${RIG_TIMEOUT:-600}" "$@" -accel tcg,thread=multi -smp "${RIG_CPUS:-2}" \
    -m "${RIG_MEMORY:-2048}" -kernel "$cache/vmlinuz-virt" -initrd "$work/initramfs" \
    -nographic -no-reboot -nic none -monitor none -serial stdio </dev/null |
    stdbuf -o0 tr -d '\r' | tee "$work/log" | grep --line-buffered -v '^RIG-STATUS ' || true
status=$(sed -n 's/^RIG-STATUS \([0-9]*\)$/\1/p' "$work/log" | tail -1)
[ -n "$status" ] || { echo "the guest died or ran out of time" >&2; exit 124; }
exit "$status"
