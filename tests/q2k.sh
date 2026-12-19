#!/bin/sh
# tests/q2k.sh -- `dequant_q2k` (docs/nemochonk.md N2, section 10) on bytes that do not repeat. A weight is (d * sc) * q - dmin * m: here the code bytes are (37 i + 11) mod 256 and the
# scale bytes (53 i + 7) mod 256, every nibble of both, and d and dmin powers of two and their sums, so that every value and every sum of the product is exact in f32 and the answer is
# awk's arithmetic: every value of dq_q2k.chx's output in two tilings, and matvec_q2k_rows.chx's product with a row of small whole numbers, in the interpreter (`run` is the
# interpreter whatever the target; the GPU and the emitted CUDA and HIP are held to it: docs/nemochonk.md section 10). Then the mutant that reads every tile's codes from the first.
set -eu
cd "$(dirname "$0")/.."
G="${CANCHO_GPU:-build/cancho-gpu}"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail=0
n=8; k=512
awk -v n=$n -v k=$k -v T="$T" 'BEGIN {
  split("0.5 0.25 1.5 3 0.125 2 0.75 1", dl, " "); split("0.0625 0.5 0.25 1 0.375 2 0.125 1.5", ml, " ")
  for (i = 0; i < n * k / 4; i++) { b = (37 * i + 11) % 256; qb[i] = b; printf "%d ", (b > 127 ? b - 256 : b) > (T "/wq.txt") }
  for (i = 0; i < n * k / 16; i++) { b = (53 * i + 7) % 256; sb[i] = b; printf "%d ", (b > 127 ? b - 256 : b) > (T "/ws.txt") }
  for (i = 0; i < n * k / 256; i++) { d[i] = dl[(i * 3) % 8 + 1]; dm[i] = ml[(i * 5) % 8 + 1]; printf "%s %s ", d[i], dm[i] > (T "/wd.txt") }
  for (c = 0; c < k; c++) { x[c] = (c * 7) % 5 - 2; printf "%d ", x[c] > (T "/x.txt") }
  for (r = 0; r < n; r++) { y = 0
    for (c = 0; c < k; c++) { q = int(qb[r * k / 4 + int(c / 4)] / 4 ^ (c % 4)) % 4; s = sb[r * k / 16 + int(c / 16)]; blk = r * k / 256 + int(c / 256)
      v = d[blk] * (s % 16) * q - dm[blk] * int(s / 16); printf "%.9g\n", v > (T "/w.want"); y += v * x[c] }
    printf "%.9g\n", y > (T "/y.want") }
}'
same() { # name, got file (numbers in any layout), wanted file (a number a line)
  if tr -s ' \n' '\n\n' < "$2" | grep -v '^$' | awk '{printf "%.9g\n", $1}' | cmp -s - "$3"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi
}
ins="--in wq $T/wq.txt --in ws $T/ws.txt --in wd $T/wd.txt"
# shellcheck disable=SC2086
"$G" run tests/chx/dq_q2k.chx n=$n k=$k bn=2 bk=256 --target apple-m-series $ins --out w > "$T/w.got"
same "dq_q2k: 4,096 values of bytes that do not repeat, exactly" "$T/w.got" "$T/w.want"
# shellcheck disable=SC2086
"$G" run tests/chx/dq_q2k.chx n=$n k=$k bn=4 bk=512 --target nvidia-ada $ins --out w > "$T/w2.got"
same "dq_q2k, other tiles and the other target: the same values" "$T/w2.got" "$T/w.want"
# shellcheck disable=SC2086
"$G" run tests/chx/matvec_q2k_rows.chx n=$n k=$k --target apple-m-series --in x "$T/x.txt" $ins --out y > "$T/y.got"
same "matvec_q2k_rows: the product, exactly" "$T/y.got" "$T/y.want"
sed 's|let q = load wq\[i \* bn, j \* (bk / 4) ; bn, bk / 4\]|let q = load wq[i * bn, 0 ; bn, bk / 4]|' tests/chx/dq_q2k.chx > "$T/mut.chx"
if cmp -s tests/chx/dq_q2k.chx "$T/mut.chx"; then echo "FAIL the mutant's text was not found in dq_q2k.chx"; fail=1; fi
# shellcheck disable=SC2086
"$G" run "$T/mut.chx" n=$n k=$k bn=2 bk=256 --target apple-m-series $ins --out w > "$T/wm.got"
if tr -s ' \n' '\n\n' < "$T/wm.got" | grep -v '^$' | awk '{printf "%.9g\n", $1}' | cmp -s - "$T/w.want"; then echo "FAIL the mutant (every tile's codes from the first) survives"; fail=1; else echo "ok   the mutant (every tile's codes from the first) is killed"; fi
[ "$fail" -eq 0 ] && echo "q2k: ok"
exit $fail
