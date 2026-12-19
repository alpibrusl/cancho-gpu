#!/bin/sh
# Gate of docs/run.md section 8: `cancho-gpu run --out` prints an output larger
# than the integer memory and the byte pool could hold when each element's text
# was never given back. 4,194,304 values, about 40 MB; before the fix the run
# trapped (exit 132) after 2,605,109 of them, half-way through a number.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${CANCHO_GPU:-$ROOT/build/cancho-gpu}
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
K=$ROOT/tests/chx/bwd_dx.chx
fail=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; fail=1; }

# dx = dy w with n = 1: dx[i][j] = dy[i] * w[j], dy[i] = i % 97 + 0.25 and
# w[j] = j + 0.5 (i, j from 1), so every product is exact in f32 (at most
# 20 significant bits) and has several digits to print.
awk 'BEGIN { for (i = 1; i <= 4096; i++) printf "%d.25\n", i % 97 }' > "$W/dy"
awk 'BEGIN { for (j = 1; j <= 1024; j++) printf "%d.5 ", j; print "" }' > "$W/w"

status=0
"$BIN" run "$K" r=4096 n=1 k=1024 --target nvidia-ada --in dy "$W/dy" --in w "$W/w" --out dx >"$W/out" 2>"$W/err" || status=$?
if [ "$status" -eq 0 ]; then ok "exit status 0"; else bad "exit status $status"; fi
if [ -s "$W/err" ]; then bad "standard error: $(head -c 200 "$W/err")"; else ok "nothing on standard error"; fi
lines=$(wc -l < "$W/out" | tr -d ' ')
if [ "$lines" = 1 ]; then ok "one line, ending in a newline"; else bad "$lines lines"; fi
tr ' ' '\n' < "$W/out" > "$W/vals"
count=$(wc -l < "$W/vals" | tr -d ' ')
if [ "$count" = 4194304 ]; then ok "4194304 values"; else bad "$count values, expected 4194304"; fi
# value <1-based index> <expected> <label>
value() {
  got=$(sed -n "$1p" "$W/vals")
  if [ "$got" = "$2" ]; then ok "$3: $got"; else bad "$3: $got, expected $2"; fi
}
value 1 1.875 "the first (1.25 * 1.5)"
value 2097665 6290.375 "row 2049, column 513 (12.25 * 513.5)"
value 4194304 22795.125 "the last (22.25 * 1024.5)"
exit $fail
