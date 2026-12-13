#!/bin/sh
# Boots Alpine's netboot kernel into a userland that leans on AVX2 and AVX-512 (avxtest.c, built
# for -march=haswell and for x86-64-v4 plus VAES, VPCLMULQDQ, GFNI, VBMI and friends) with the JIT
# in lockstep against the interpreter (`--verify`): the first block whose result differs stops
# the run and is printed. Not a unit test (a few minutes, needs a kernel): run it after changing
# the vector lowerings (`jit/vector.rs`, the `emit*.rs` vector code). On an aarch64 host it checks
# the aarch64 backend; on x86-64 the x86-64 one.
#
# Needs an `x86_64-linux-musl-gcc` (CC overrides), `bsdtar` or `cpio`, and the Alpine artifacts of
# a machine made with `cargo run --release -p uemulator-cli -- quick create alpine --install
# alpine` (UEMULATOR_MACHINE names another; AVX_KERNEL and AVX_INITRAMFS name the files directly).
#   hack/avx/run.sh                 # expects two "AVXTEST done ... failures=0" lines, no divergence
#   AVX_VERIFY= hack/avx/run.sh     # the same guest on the JIT alone
set -e

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
artifacts=${UEMULATOR_HOME:-$HOME/.uemulator}/machines/${UEMULATOR_MACHINE:-alpine}/artifacts
kernel=${AVX_KERNEL:-$artifacts/vmlinuz-virt}
initramfs=${AVX_INITRAMFS:-$artifacts/initramfs-virt}
work=${AVX_TEST_DIR:-/tmp/uemulator-avx-test}
verify=${AVX_VERIFY---verify}
seconds=${AVX_TEST_SECONDS:-1800}

[ -f "$kernel" ] && [ -f "$initramfs" ] || {
    echo "no $kernel or $initramfs: run 'uemulator quick create alpine --install alpine' once" >&2
    exit 1
}
rm -rf "$work/extra"
mkdir -p "$work/extra"
cd "$work"

cc=${CC:-x86_64-linux-musl-gcc}
"$cc" -static -O3 -march=haswell -maes -mpclmul -o extra/avx2 "$here/avxtest.c"
"$cc" -static -O3 -march=x86-64-v4 -maes -mpclmul -mprefer-vector-width=512 -mvaes -mvpclmulqdq \
    -mgfni -mavx512vbmi -mavx512vbmi2 -mavx512bitalg -mavx512vpopcntdq -o extra/avx512 "$here/avxtest.c"
cat >extra/init2 <<'INIT'
#!/bin/busybox sh
B=/bin/busybox
$B mount -t proc proc /proc
$B grep -m1 '^flags' /proc/cpuinfo | $B tr ' ' '\n' | $B grep -E '^(avx2|avx512f|avx512bw|avx512vl|vaes|vpclmulqdq|gfni)$' | $B tr '\n' ' '
echo
/avx2
/avx512
$B poweroff -f
INIT
chmod +x extra/init2 extra/avx2 extra/avx512
if command -v bsdtar >/dev/null; then
    (cd extra && bsdtar --format newc -cf - . | gzip -9) >extra.cpio.gz
else
    (cd extra && find . | cpio -o -H newc | gzip -9) >extra.cpio.gz
fi
# The kernel unpacks concatenated initramfs archives in order.
cat "$initramfs" extra.cpio.gz >initramfs-avx

(cd "$root" && cargo build --release -p uemulator-cli)
# stdin is /dev/null so the run ends when the guest powers off.
# shellcheck disable=SC2086 # $verify is a flag or nothing
timeout "$seconds" "$root/target/release/uemulator" advanced boot --firmware none --kernel "$kernel" \
    --initramfs initramfs-avx --console serial -m 512 --cmdline "console=ttyS0 rdinit=/init2 quiet" \
    $verify </dev/null 2>&1 | tee console.log | grep -a -E "AVXTEST|avx|verify|panic" || true
# The pipeline's status is grep's, so judge the run by its log: a divergence, a guest failure, a
# panic or a timeout (fewer than two finished binaries) all fail the script.
done_ok=$(grep -a -c -E "AVXTEST done.* failures=0([^0-9]|$)" console.log || true)
if grep -a -q -E "verify: divergence|panic" console.log || [ "$done_ok" -ne 2 ]; then
    echo "FAIL: expected two 'AVXTEST done ... failures=0' lines and no divergence; see $work/console.log" >&2
    exit 1
fi
