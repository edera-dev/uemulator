#!/bin/sh
# Builds the Lean package in lean/ (which checks its proofs), compares its reading of the corpus
# with the Python one, and runs its model on every case. Extra arguments go to `hwcorpus check`:
#
#     hack/hwcorpus/lean.sh [--fuel N] [--show N] [CATEGORY...]
#
# Lean is taken from $LEAN_HOME/bin, PATH or elan's directory.
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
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

"$hwcorpus" check "$data" "$@"
