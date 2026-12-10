#!/bin/sh
# tests/advise.sh -- the Metal shim's `cgpu_advise` (docs/qwen4.md section 21): ranges of a file told to the kernel before they are read. On a file of 16 KiB of its own:
# two ranges answer 2; ranges that are not whole pairs, a buffer with no zero byte, a range past the end, an empty range and a path that does not open answer -1 and do not
# crash; a path alone answers 0; and `fileio.read_at` gives the same bytes after the advice as before. The real shim, so macOS only: elsewhere it is skipped, as the other
# Metal builds are.
#
#     CANCHO=<pinned cancho> tests/advise.sh
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
if [ "$(uname)" != Darwin ]; then
  echo "skip advise: the Metal shim builds on macOS only"
  exit 0
fi
CANCHO=${CANCHO:-cancho}
CC=${CC:-clang}
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$T"' EXIT
mkdir -p build
"$CC" -fobjc-arc -fno-exceptions -fno-objc-exceptions -Wall -Wextra -Werror -c shim/canchogpu-metal.mm -o "$T/canchogpu-metal.o"
"$CANCHO" build src/mem.cho src/text.cho src/fileio.cho device/metal.cho tests/advise_main.cho --std --emit obj -l metalgpu -l dl -L build -o "$T/advise.o" 2>&1 | grep -v "^ld: warning" || true
"$CC" "$T/advise.o" "$T/canchogpu-metal.o" -o "$T/advise" -framework Metal -framework Foundation -ldl 2>&1 | grep -v "^ld: warning" || true
[ -x "$T/advise" ] || { echo "FAIL advise: build"; exit 1; }
head -c 16384 /dev/urandom > "$T/data"
"$T/advise" "$T/data" > "$T/out" 2> "$T/err" || { echo "FAIL advise: exit $?: $(cat "$T/err")"; exit 1; }
cat > "$T/want" <<EOF
two-ranges 2
odd-bytes -1
path-only 0
no-zero -1
past-end -1
empty-range -1
no-file -1
same-bytes 1
EOF
if ! diff "$T/want" "$T/out" > "$T/diff"; then
  echo "FAIL advise:"
  cat "$T/diff"
  exit 1
fi
echo "ok   advise: 8 cases"
