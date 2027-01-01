#!/bin/sh
# Builds the Lean package in lean/ (which checks its proofs), compares its reading of the corpus
# with the Python one, and runs its model on every case, on a sample of every operation table and of
# the floating-point operations (or with --full on all of them), on every single-step trace, vector
# and integer form, footprint, fault priority, x87 stack and x87 transcendental, and its decoder on
# the opcode maps. Other arguments go to `hwcorpus check`:
#
#     hack/hwcorpus/lean.sh [--full] [--fuel N] [--show N] [CATEGORY...]
#
# Lean is taken from $LEAN_HOME/bin, PATH or elan's directory.
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
full=
if [ "${1:-}" = --full ]; then
    full=--full
    shift
fi
data=$repo/crates/uemulator/src/cpu/hwcorpus/data

for directory in "${LEAN_HOME:+$LEAN_HOME/bin}" "" "${ELAN_HOME:-$HOME/.elan}/bin"; do
    if [ -n "$directory" ] && [ -x "$directory/lake" ]; then
        # After the rest: a toolchain also has a clang, which must not hide the system's.
        PATH=$PATH:$directory
        lake=$directory/lake
        break
    elif [ -z "$directory" ] && command -v lake >/dev/null; then
        lake=lake
        break
    fi
done
if [ -z "${lake:-}" ]; then
    echo "no Lean: install elan (https://github.com/leanprover/elan) or set LEAN_HOME to an unpacked toolchain ($(cat "$repo/lean/lean-toolchain"))" >&2
    exit 1
fi

cd "$repo/lean"
"$lake" build
hwcorpus=$repo/lean/.lake/build/bin/hwcorpus

counts=$(mktemp -d)
trap 'rm -rf "$counts"' EXIT
"$hwcorpus" counts "$data" >"$counts/lean"
python3 "$repo/hack/hwcorpus/coverage.py" --counts >"$counts/python"
diff "$counts/lean" "$counts/python"
tail -n 1 "$counts/lean"

status=0
"$hwcorpus" check "$data" "$@" || status=1
echo
"$hwcorpus" tables "$data" $full || status=1
echo
"$hwcorpus" traces "$data" || status=1
echo
"$hwcorpus" vectors "$data" || status=1
echo
"$hwcorpus" integers "$data" || status=1
echo
"$hwcorpus" footprints "$data/footprint.bin" $full || status=1
echo
"$hwcorpus" footprints "$data/priority.bin" --full || status=1
echo
"$hwcorpus" stacks "$data" || status=1
echo
"$hwcorpus" operations "$data" $full || status=1
echo
"$hwcorpus" transcendentals "$data" || status=1
echo
"$hwcorpus" opcodes "$data" || status=1
exit $status
