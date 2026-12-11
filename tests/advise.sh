#!/bin/sh
# tests/advise.sh -- the Metal shim: its `cgpu_advise` (docs/qwen4.md section 21): ranges of a file told to the kernel before they are read. On a file of 16 KiB of its own:
# two ranges answer 2; ranges that are not whole pairs, a buffer with no zero byte, a range past the end, an empty range and a path that does not open answer -1 and do not
# crash; a path alone answers 0; and `fileio.read_at` gives the same bytes after the advice as before. The real shim, so macOS only: elsewhere it is skipped, as the other
# Metal builds are. Then the shim's residency set (section 24): see tests/resident_main.cho.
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

# The residency set (docs/qwen4.md section 24): two sessions, one after the other, each runs a kernel through both launch paths and reads back what the CPU computes, with
# the set and with CANCHOGPU_NO_RESIDENCY, the same lines; `cgpu_close` then `cgpu_open` works; CANCHOGPU_PROFILE=1's line says how long the buffer was scheduled.
"$CANCHO" build src/mem.cho src/text.cho device/metal.cho tests/resident_main.cho --std --emit obj -l metalgpu -l dl -L build -o "$T/resident.o" 2>&1 | grep -v "^ld: warning" || true
"$CC" "$T/resident.o" "$T/canchogpu-metal.o" -o "$T/resident" -framework Metal -framework Foundation -ldl 2>&1 | grep -v "^ld: warning" || true
[ -x "$T/resident" ] || { echo "FAIL resident: build"; exit 1; }
printf 'round 1 failed 0 right 1\nround 2 failed 0 right 1\n' > "$T/rwant"
"$T/resident" > "$T/rset" 2> "$T/rerr" || { echo "FAIL resident: with the set, exit $?: $(cat "$T/rset" "$T/rerr")"; exit 1; }
CANCHOGPU_NO_RESIDENCY=1 "$T/resident" > "$T/rnone" 2> "$T/rerr" || { echo "FAIL resident: without the set, exit $?: $(cat "$T/rnone" "$T/rerr")"; exit 1; }
diff "$T/rwant" "$T/rset" > /dev/null || { echo "FAIL resident: with the set:"; cat "$T/rset"; exit 1; }
diff "$T/rset" "$T/rnone" > /dev/null || { echo "FAIL resident: with and without the set differ:"; cat "$T/rnone"; exit 1; }
CANCHOGPU_PROFILE=1 "$T/resident" > /dev/null 2> "$T/rprof" || { echo "FAIL resident: profiled, exit $?"; exit 1; }
[ "$(grep -cE '^sync: .*, sched [0-9]+\.[0-9]+ ms$' "$T/rprof")" -eq 2 ] || { echo "FAIL resident: the profile line has no sched:"; cat "$T/rprof"; exit 1; }
echo "ok   resident: 2 sessions, with the set and without, and the profile's sched"
