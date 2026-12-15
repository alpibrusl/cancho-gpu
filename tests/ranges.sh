#!/bin/sh
# tests/ranges.sh -- `fileio.read_ranges` (docs/qwen4.md section 30): several ranges of a file read under one open. On a file of 16 KiB of its own: ranges out of order and
# one inside another, each the bytes `fileio.read_at` gives for it alone; a list that begins further in, the ranges before it not read; ranges to the file's last byte; a
# range past the end, where the count stops and the next is not read; an empty list; a path the file verbs do not take and one that does not open, -1.
#
#     CANCHO=<pinned cancho> tests/ranges.sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
CANCHO=${CANCHO:-cancho}
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$T"' EXIT
"$CANCHO" build src/mem.cho src/text.cho src/fileio.cho tests/ranges_main.cho --std -o "$T/ranges" > "$T/build" 2>&1 || { echo "FAIL ranges: build"; cat "$T/build"; exit 1; }
head -c 16384 /dev/urandom > "$T/data"
"$T/ranges" "$T/data" > "$T/out" 2> "$T/err" || { echo "FAIL ranges: exit $?: $(cat "$T/err")"; exit 1; }
cat > "$T/want" <<EOT
any-order 5
any-order-same 1
from-third 3
from-third-same 1
from-third-skips 1
at-end 2
at-end-same 1
past-end 1
past-end-third 0
all-past 0
empty 0
not-covered -1
no-file -1
EOT
if ! diff "$T/want" "$T/out" > "$T/diff"; then
  echo "FAIL ranges:"
  cat "$T/diff"
  exit 1
fi
echo "ok   ranges: 13 cases"
