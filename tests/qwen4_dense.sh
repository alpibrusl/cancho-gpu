#!/bin/sh
# tests/qwen4_dense.sh [a `run` binary] -- a pass's MXFP8 products on the matrix unit (tests/chx/matmul_mx8_mma.chx, docs/qwen4.md section 26.4) against the scalar ones they stand for
# (matmul_mx8_pass.chx), with the same inputs: on the interpreter (the gate) or, given build/cancho-gpu-metal-device, on the Metal device (by hand). The weights hold every E4M3 code
# that is a number; every block has a scale of its own and every row another. The scalar answer is always the interpreter's; tests/given_emu.sh holds that one to awk's own decode.
# Two sizes: one threadgroup, and two of rows by three of outputs. Then mutants, on the interpreter.
set -u
cd "$(dirname "$0")/.."
I=build/cancho-gpu
B="${1:-$I}"
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'st=$?; rm -rf "$T"; exit $st' EXIT
fail=0
inputs() { # m, n, k
  awk -v m="$1" -v k="$3" 'BEGIN { for (r = 0; r < m; r++) for (c = 0; c < k; c++) printf "%s ", ((c * 11 + r * 5 + int(r * c / 7) + 3) % 17 - 8) / 8; print "" }' > "$T/x.txt"
  awk -v n="$2" -v k="$3" 'BEGIN { for (i = 0; i < n * k; i++) { b = (i * 97 + 11 + int(i / 256) * 5) % 256; if (b % 128 == 127) b--; printf "%d ", (b < 128 ? b : b - 256) } print "" }' > "$T/q.txt"
  awk -v n="$2" -v g="$(($3 / 32))" 'BEGIN { for (r = 0; r < n; r++) for (c = 0; c < g; c++) printf "%.17g ", 2 ^ -(5 + (r * 3 + c * 5) % 13); print "" }' > "$T/s.txt"
  awk -v n="$2" 'BEGIN { for (r = 0; r < n; r++) printf "%s ", 1 + (r * 7 % 19) / 16; print "" }' > "$T/g.txt"
}
go() { # the binary, the kernel's file, what to write, then the sizes
  b=$1; f=$2; o=$3; shift 3
  TG=""; if [ "$b" = "$I" ]; then TG="--target apple-m-series"; fi
  # shellcheck disable=SC2086
  "$b" run "$f" "$@" $TG --in x "$T/x.txt" --in wq "$T/q.txt" --in ws "$T/s.txt" --in wg "$T/g.txt" --out y 2> "$T/err.txt" | tail -1 > "$o"
}
near() { # the two answers within 1e-5 of the largest value, and as many as wanted: ok, or what differs
  awk -v n="$1" 'NR == FNR { w = NF; for (i = 1; i <= NF; i++) { a[i] = $i; v = $i < 0 ? -$i : $i; if (v > p) p = v } next }
    { if (NF != w || w < n || p == 0) { print NF " fields, wanted " w; exit } for (i = 1; i <= NF; i++) { x = $i - a[i]; if (x < 0) x = -x; if (x > d) d = x } if (d <= 0.00001 * p) print "ok"; else print "differs by " d " of " p }' "$T/scalar.txt" "$T/unit.txt"
}
mutant() { # name, the text, what replaces it
  sed "s|$2|$3|" tests/chx/matmul_mx8_mma.chx > "$T/matmul_mx8_mma.chx"
  if cmp -s tests/chx/matmul_mx8_mma.chx "$T/matmul_mx8_mma.chx"; then echo "FAIL the mutant's text was not found: $1"; fail=1; return; fi
  go "$I" "$T/matmul_mx8_mma.chx" "$T/unit.txt" m=$M n=$N k=$K bm=64
  r=$(near $((M * N)))
  case "$r" in "differs by "*) echo "ok   the mutant is killed: $1 ($r)" ;; *) echo "FAIL the mutant survives or did not run: $1: $r $(head -c 200 "$T/err.txt")"; fail=1 ;; esac
}
for size in "64 32 64" "128 96 128"; do
  # shellcheck disable=SC2086
  set -- $size; M=$1; N=$2; K=$3
  inputs "$M" "$N" "$K"
  go "$I" tests/chx/matmul_mx8_pass.chx "$T/scalar.txt" m=$M n=$N k=$K bm=4
  go "$B" tests/chx/matmul_mx8_mma.chx "$T/unit.txt" m=$M n=$N k=$K bm=64
  r=$(near $((M * N)))
  if [ "$r" = ok ]; then echo "ok   matmul_mx8_mma answers what matmul_mx8_pass does, $M rows by $N by $K"; else echo "FAIL matmul_mx8_mma, $M by $N by $K: $r $(head -c 300 "$T/err.txt")"; fail=1; fi
done
mutant "the first 64 rows of x for every row" 'load x\[j \* bm, p' 'load x[0, p'
mutant "the first 32 rows of weights for every output" 'load wq\[i \* bn, p' 'load wq[0, p'
mutant "the weights' first tile of columns for every tile" 'load wq\[i \* bn, p \* bk' 'load wq[i * bn, 0'
mutant "a row's first block scale for every block" 'load ws\[i \* bn, p \* bs' 'load ws[i * bn, 0'
mutant "the first rows' scales for every row" 'load wg\[i \* bn ;' 'load wg[0 ;'
[ $fail = 0 ] && echo "qwen4_dense: ok"
exit $fail
