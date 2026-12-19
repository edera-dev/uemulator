#!/bin/sh
# Writes the JIT parity census (`jit/parity_tests.rs`) of this host's native backend and of the
# WebAssembly backend into DIR/<backend>/, then prints the table hack/jit/parity.py makes of every
# census in DIR. Run it on an x86-64 and on an aarch64 host into the same DIR to compare all three
# (docs/plans/48-jit-lowering-layer.md says how to get the aarch64 one from qemu-user).
#
#     hack/jit/parity.sh DIR [--no-wasm]
#
# The WebAssembly census needs Node 24 or later: Node 22 keeps every compiled block alive and runs
# out of memory. Each category runs in a Node process of its own for the same reason.
set -e
directory=$(cd "${1:?usage: parity.sh DIR [--no-wasm]}" && pwd)
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
UEMULATOR_JIT_PARITY="$directory" cargo test --release -p uemulator --lib -- \
    --ignored jit::parity_tests::
if [ "$2" != "--no-wasm" ]; then
    # Node's WASI cannot reach outside the test's working directory (the crate), so the
    # WebAssembly census goes there first.
    scratch=crates/uemulator/jit-parity
    for data in crates/uemulator/src/cpu/hwcorpus/data/*.bin; do
        category=$(basename "$data" .bin)
        UEMULATOR_JIT_PARITY=jit-parity cargo test --release --target wasm32-wasip1 \
            -p uemulator --lib -- --ignored --exact "jit::parity_tests::$category"
    done
    rm -rf "$directory/wasm32"
    mv "$scratch/wasm32" "$directory/"
    rmdir "$scratch"
fi
python3 hack/jit/parity.py "$directory"
