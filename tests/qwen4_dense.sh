#!/bin/sh
# tests/qwen4_dense.sh [a `run` binary] -- a pass's MXFP8 products on the matrix unit (tests/chx/matmul_mx8_mma.chx, docs/qwen4.md section 26.4) against the scalar ones they stand for
# (matmul_mx8_pass.chx), with the same inputs: on the interpreter (the gate) or, given build/cancho-gpu-metal-device, on the Metal device (by hand). The weights hold every E4M3 code
# that is a number; every block has a scale of its own and every row another. The scalar answer is always the interpreter's; tests/given_emu.sh holds that one to awk's own decode.
# Two sizes: one threadgroup, and two of rows by three of outputs. Then mutants, on the interpreter. Then the product down in parts (section 31), the same way.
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
# The product down in parts (docs/qwen4.md section 31): matmul_mx8_parts and then silu_parts against matmul_mx8_pass and then silu_scaled, the same inputs and the same activation,
# at three sizes, sp 2, 4 and 8; then mutants of either, on the interpreter.
act() { # the binary, the activation's file, its input, what to write, then its sizes
  b=$1; f=$2; x=$3; o=$4; shift 4
  TG=""; if [ "$b" = "$I" ]; then TG="--target apple-m-series"; fi
  # shellcheck disable=SC2086
  "$b" run "$f" "$@" $TG --in x "$x" --out y 2> "$T/err.txt" | tail -1 > "$o"
}
parts() { # the binary, the product's file, the activation's file: the parts and their sum into $T/unit.txt
  go "$1" "$2" "$T/sum.txt" m=$M n=$N k=$K bm=64 sp=$SP
  act "$1" "$3" "$T/sum.txt" "$T/unit.txt" n=$((M * N)) c=0.25 sp=$SP
}
pmutant() { # name, the kernel's file, the text, what replaces it
  base=$(basename "$2")
  sed "s|$3|$4|" "$2" > "$T/$base"
  if cmp -s "$2" "$T/$base"; then echo "FAIL the mutant's text was not found: $1"; fail=1; return; fi
  p=tests/chx/matmul_mx8_parts.chx; a=tests/chx/silu_parts.chx
  if [ "$base" = matmul_mx8_parts.chx ]; then p=$T/$base; else a=$T/$base; fi
  parts "$I" "$p" "$a"
  r=$(near $((M * N)))
  case "$r" in "differs by "*) echo "ok   the mutant is killed: $1 ($r)" ;; *) echo "FAIL the mutant survives or did not run: $1: $r $(head -c 200 "$T/err.txt")"; fail=1 ;; esac
}
for size in "64 32 64 2" "128 96 128 4" "64 64 512 8"; do
  # shellcheck disable=SC2086
  set -- $size; M=$1; N=$2; K=$3; SP=$4
  inputs "$M" "$N" "$K"
  go "$I" tests/chx/matmul_mx8_pass.chx "$T/prod.txt" m=$M n=$N k=$K bm=4
  act "$I" tests/chx/silu_scaled.chx "$T/prod.txt" "$T/scalar.txt" n=$((M * N)) c=0.25
  parts "$B" tests/chx/matmul_mx8_parts.chx tests/chx/silu_parts.chx
  r=$(near $((M * N)))
  if [ "$r" = ok ]; then echo "ok   matmul_mx8_parts and silu_parts answer what matmul_mx8_pass and silu_scaled do, $M rows by $N by $K in $SP parts"; else echo "FAIL matmul_mx8_parts, $M by $N by $K in $SP parts: $r $(head -c 300 "$T/err.txt")"; fail=1; fi
done
pmutant "a part's columns read from part 0" tests/chx/matmul_mx8_parts.chx 'h \* (k / sp) + p \* bk' 'p * bk'
pmutant "a part's scales read from part 0" tests/chx/matmul_mx8_parts.chx 'h \* (k / sp / 32) + p \* bs' 'p * bs'
pmutant "every part written over part 0" tests/chx/matmul_mx8_parts.chx 'y\[h \* m + j \* bm' 'y[j * bm'
pmutant "the last part left out of the sum" tests/chx/silu_parts.chx 'for q in 1 \.\. sp with' 'for q in 1 .. sp - 1 with'
pmutant "part 0 added twice" tests/chx/silu_parts.chx 'for q in 1 \.\. sp with' 'for q in 0 .. sp with'

[ $fail = 0 ] && echo "qwen4_dense: ok"
exit $fail
