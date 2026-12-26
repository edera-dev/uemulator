#!/bin/sh
# Signs a built uemulator so that macOS lets it use Hypervisor.framework (the host MMU VM,
# docs/plans/53-host-mmu-vm.md). The signature is ad hoc: it needs no certificate, is good on this
# Mac, and cargo's next build replaces it. Without it uemulator runs all the same, without the VM.
#
#   hack/apple/sign-hypervisor.sh [BINARY]    (default: target/release/uemulator)
set -e
here="$(cd "$(dirname "$0")" && pwd)"
binary="${1:-$here/../../target/release/uemulator}"
if [ "$(uname -s)" != Darwin ]; then
    echo "error: codesign is only on macOS" >&2
    exit 1
fi
if [ ! -f "$binary" ]; then
    echo "error: $binary is missing; run cargo build --release -p uemulator-cli first" >&2
    exit 1
fi
codesign --force --sign - --entitlements "$here/hypervisor.entitlements" "$binary"
if ! codesign --display --entitlements - "$binary" 2>&1 | grep -q com.apple.security.hypervisor; then
    echo "error: $binary still lacks the com.apple.security.hypervisor entitlement" >&2
    exit 1
fi
echo "signed $binary"
