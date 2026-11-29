#!/bin/sh
# Regenerates crates/uemulator-firmware/testdata: what a guest's own key enrollment (sbctl,
# efitools' sign-efi-sig-list) writes through SetVariable from setup mode, made with openssl
# and python3. Three self-signed owner keys (PK, KEK, db) as sbctl makes them, the
# EFI_VARIABLE_AUTHENTICATION_2 writes of each in sbctl's order (db signed by the KEK, KEK by the
# PK, PK by itself), a db append signed by the KEK and the same append signed by a stranger, and
# a signed empty PK that deletes it. Private keys are thrown away; every run makes new keys, so
# all fixtures change together.
set -eu

cd "$(dirname "$0")/../.."
out=${ENROLLMENT_FIXTURE_OUT:-crates/uemulator-firmware/testdata}
mkdir -p "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

for key in pk kek db stranger; do
    openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 36500 \
        -subj "/O=uemulator tests/CN=uemulator test $key" \
        -keyout "$work/$key.key" -out "$work/$key.pem" 2>/dev/null
    openssl x509 -in "$work/$key.pem" -outform der -out "$work/$key.der"
done
cp "$work/pk.der" "$out/enroll-pk.der"

# write NAME VENDOR ATTRIBUTES TIMESTAMP PAYLOAD SIGNER OUTPUT ("-" as PAYLOAD is empty data)
write() {
    python3 -I - "$1" "$2" "$3" "$4" "$5" "$work/message" <<'PY'
import struct, sys, uuid
name, vendor, attributes, timestamp, payload, message = sys.argv[1:]
year, month, day, hour, minute, second = (int(part) for part in timestamp.split("-"))
efi_time = struct.pack("<HBBBBBBIhBB", year, month, day, hour, minute, second, 0, 0, 0, 0, 0)
data = open(payload, "rb").read() if payload != "-" else b""
with open(message, "wb") as out:
    out.write(name.encode("utf-16-le") + uuid.UUID(vendor).bytes_le
              + struct.pack("<I", int(attributes, 0)) + efi_time + data)
open(message + ".time", "wb").write(efi_time)
PY
    openssl cms -sign -binary -noattr -outform der -md sha256 -signer "$work/$6.pem" \
        -inkey "$work/$6.key" -in "$work/message" -out "$work/signature.p7"
    python3 -I - "$work/message.time" "$work/signature.p7" "$5" "$7" <<'PY'
import struct, sys, uuid
time, signature, payload, output = sys.argv[1:]
signature = open(signature, "rb").read()
pkcs7 = uuid.UUID("4aafd29d-68df-49ee-8aa9-347d375665a7").bytes_le
header = struct.pack("<IHH", 24 + len(signature), 0x0200, 0x0EF1) + pkcs7
data = open(payload, "rb").read() if payload != "-" else b""
open(output, "wb").write(open(time, "rb").read() + header + signature + data)
PY
}

# esl KIND OWNER DATA OUTPUT: one signature list holding DATA.
esl() {
    python3 -I - "$1" "$2" "$3" "$4" <<'PY'
import struct, sys, uuid
kind, owner, data, output = sys.argv[1:]
data = open(data, "rb").read()
size = 16 + len(data)
open(output, "wb").write(uuid.UUID(kind).bytes_le + struct.pack("<III", 28 + size, 0, size)
                         + uuid.UUID(owner).bytes_le + data)
PY
}

x509=a5c059a1-94e4-4aa7-87b5-ab155c2bf072
sha256=c1c41626-504c-4092-aca9-41f936934328
owner=6c7f0b65-1d0e-4c2c-9a4e-4b9d3c5ad1e7
global=8be4df61-93ca-11d2-aa0d-00e098032b8c
database=d719b2cb-3d3a-4596-a3bc-dad00e67656f
# NV | BS | RT | TIME_BASED_AUTHENTICATED_WRITE_ACCESS, and that with APPEND_WRITE.
replace=0x27
append=0x67

for key in pk kek db; do
    esl $x509 $owner "$work/$key.der" "$work/$key.esl"
done
printf 'an image hash, 32 bytes long....' > "$work/hash"
esl $sha256 $owner "$work/hash" "$work/hash.esl"
cp "$work/kek.esl" "$out/enroll-kek.esl"

write db $database $replace 2026-01-01-00-00-00 "$work/db.esl" kek "$out/enroll-db.auth"
write KEK $global $replace 2026-01-01-00-00-00 "$work/kek.esl" pk "$out/enroll-kek.auth"
write PK $global $replace 2026-01-01-00-00-00 "$work/pk.esl" pk "$out/enroll-pk.auth"
write db $database $append 2026-02-01-00-00-00 "$work/hash.esl" kek "$out/enroll-db-append.auth"
write db $database $append 2026-02-01-00-00-00 "$work/hash.esl" stranger \
    "$out/enroll-db-append-stranger.auth"
write PK $global $replace 2026-03-01-00-00-00 - pk "$out/enroll-pk-delete.auth"
