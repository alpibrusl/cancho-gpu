#!/bin/sh
# tests/nemochonk_host.sh -- the host side of NemoChonk (tests/nemochonk_gpu.cho, docs/nemochonk.md section 9, N1) without the model: it builds, and on a toy GGUF written here byte by byte
# (four layers 32 wide, one of each kind: GDP with a dense MLP, attention with experts, GDP with experts, GDP alone; a GDP state of 128 with one head, 2 experts of 128 in a latent of 256)
# every value each written form gives is the value ggml's decoder gives the file's bytes, as awk computes them from ggml's C (dequantize_row_q8_0, _mxfp4, _q2_K), exactly: the MXFP4
# scales planted in range, below 2^-9 (a row's power of two), above 2^8, all zeros, and more than 2^17 below their row's largest (written as zeros, the one exception, and only there);
# F32 and BF16 to the byte. `weights` writes every file of section 9's table and no other; `sizes` says the toy's sizes and kinds; `scales` counts its MXFP4 scales; and the refusals,
# each with its rule and status 1 (2 for usage). NEMOCHONK_GPU=<binary> tests another build and builds nothing: the mutants, by hand.
set -eu
cd "$(dirname "$0")/.."
C="${CANCHO:-cancho}"
if [ -z "${NEMOCHONK_GPU:-}" ]; then CANCHO="$C" scripts/build-nemochonk.sh; fi
B=${NEMOCHONK_GPU:-build/nemochonk_gpu}
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$T"' EXIT
fail=0

. tests/nemochonk_toy.sh

# the f32s of a file, exactly, as numbers awk prints with %.17g; the bytes of a file one a line
f32s() { od -A n -v -t x4 "$1" | tr -s ' \n' '\n\n' | grep -v '^$' | awk 'function hex(h,   v, i) { v = 0; for (i = 1; i <= length(h); i++) v = v * 16 + index("0123456789abcdef", substr(h, i, 1)) - 1; return v }
  { b = hex($1); s = b >= 2147483648 ? -1 : 1; b = b % 2147483648; e = int(b / 8388608); f = b % 8388608; printf "%.17g\n", s * (e == 0 ? f * 2^-149 : (1 + f / 8388608) * 2^(e - 127)) }'; }
u8s() { od -A n -v -t u1 "$1" | tr -s ' \n' '\n\n' | grep -v '^$'; }

# check <name> <base>: every value the files base.* give is ggml's value of the tensor `name`'s bytes (F32 and BF16: base.f32 is the f32 bytes); prints ok or what differs
check() {
  set -- "$1" "$2" $(grep "^$1 " "$T/index" | cut -d' ' -f2-)
  name=$1; base=$2; ty=$3; d0=$4; off=$7
  n=$(awk -v a="$4" -v b="$5" -v c="$6" 'BEGIN { print a * (b ? b : 1) * (c ? c : 1) }')
  case $ty in 0) nb=$((4 * n));; 30) nb=$((2 * n));; 8) nb=$((n / 32 * 34));; 39) nb=$((n / 32 * 17));; *) nb=$((n / 256 * 84));; esac
  tail -c +$((off + 1)) "$T/toy.gguf" | head -c "$nb" > "$T/src.bin"; u8s "$T/src.bin" > "$T/src.txt"
  case $ty in
    0) u8s "$base.f32" > "$T/got.txt"; cp "$T/src.txt" "$T/want.txt" ;;
    30) u8s "$base.f32" > "$T/got.txt"; awk 'NR % 2 { lo = $1; next } { printf "0\n0\n%d\n%d\n", lo, $1 }' "$T/src.txt" > "$T/want.txt" ;;
    8) awk 'function half(lo, hi,   s, e, fr) { s = hi >= 128 ? -1 : 1; e = int((hi % 128) / 4); fr = (hi % 4) * 256 + lo; return e == 0 ? s * fr / 1024 * 2^-14 : s * (1 + fr / 1024) * 2^(e - 15) }
         { b[NR - 1] = $1 } END { for (k = 0; k < NR / 34; k++) { d = half(b[34 * k], b[34 * k + 1]); for (j = 0; j < 32; j++) { q = b[34 * k + 2 + j]; if (q > 127) q -= 256; printf "%.17g\n", q * d } } }' "$T/src.txt" > "$T/want.txt"
       u8s "$base.q" > "$T/q.txt"; f32s "$base.s" > "$T/s.txt"
       awk 'NR == FNR { s[NR - 1] = $1; next } { q = $1; if (q > 127) q -= 256; printf "%.17g\n", q * s[int((FNR - 1) / 32)] }' "$T/s.txt" "$T/q.txt" > "$T/got.txt" ;;
    39) # ggml: value j of a block is kvalues[low nibble of byte j] (j < 16) or of the high nibble of byte j - 16, times 2^(e - 127) / 2, kvalues being twice E2M1
       awk -v D0="$d0" 'BEGIN { split("0 1 2 3 4 6 8 12 0 -1 -2 -3 -4 -6 -8 -12", KV, " ") } { b[NR - 1] = $1 } END { per = D0 / 32
         for (k = 0; k < NR / 17; k++) { sc = 2^(b[17 * k] - 127) / 2; for (j = 0; j < 32; j++) { c = j < 16 ? b[17 * k + 1 + j] % 16 : int(b[17 * k + 1 + j - 16] / 16); printf "%.17g %d %d\n", KV[c + 1] * sc, int(k / per), b[17 * k] } } }' "$T/src.txt" > "$T/want3.txt"
       u8s "$base.q4" > "$T/q.txt"; u8s "$base.s" > "$T/s.txt"; f32s "$base.g" > "$T/g.txt"
       awk -v D0="$d0" 'function e2m1(c,   m) { m = c % 8; return (c >= 8 ? -1 : 1) * (m < 2 ? m / 2 : (m < 4 ? m / 2 : (m == 4 ? 2 : (m == 5 ? 3 : (m == 6 ? 4 : 6))))) }
         function e4m3(x,   e, f) { e = int((x % 128) / 8); f = x % 8; return (x >= 128 ? -1 : 1) * (e == 0 ? f * 2^-9 : (1 + f / 8) * 2^(e - 7)) }
         FILENAME == ARGV[1] { s[FNR - 1] = $1; next } FILENAME == ARGV[2] { g[FNR - 1] = $1; next }
         { v = 2 * (FNR - 1); printf "%.17g\n%.17g\n", e2m1($1 % 16) * e4m3(s[int(v / 32)]) * g[int(v / D0)], e2m1(int($1 / 16)) * e4m3(s[int((v + 1) / 32)]) * g[int((v + 1) / D0)] }' "$T/s.txt" "$T/g.txt" "$T/q.txt" > "$T/got.txt"
       # the want: ggml's values, but a block more than 2^17 below its row's largest non-zero block written as zeros
       awk -v D0="$d0" '{ v[NR] = $1; row[NR] = $2; e[NR] = $3; if ($1 != 0 && (!(($2) in hi) || $3 > hi[$2])) hi[$2] = $3 } END { for (i = 1; i <= NR; i++) printf "%.17g\n", (e[i] < hi[row[i]] - 17) ? 0 : v[i] }' "$T/want3.txt" > "$T/want.txt" ;;
    10) # ggml: y = d sc q - dmin m with sc, m the low and high nibbles of the block's byte (value index / 16), q bits 2 j of byte 32 h + l for value 128 h + 32 j + l
       awk 'function half(lo, hi,   s, e, fr) { s = hi >= 128 ? -1 : 1; e = int((hi % 128) / 4); fr = (hi % 4) * 256 + lo; return e == 0 ? s * fr / 1024 * 2^-14 : s * (1 + fr / 1024) * 2^(e - 15) }
         { b[NR - 1] = $1 } END { for (k = 0; k < NR / 84; k++) { o = 84 * k; d = half(b[o + 80], b[o + 81]); dm = half(b[o + 82], b[o + 83])
           for (v = 0; v < 256; v++) { h = int(v / 128); r = v % 128; j = int(r / 32); l = r % 32; q = int(b[o + 16 + 32 * h + l] / 4^j) % 4; sb = b[o + int(v / 16)]
             printf "%.17g\n", d * (sb % 16) * q - dm * int(sb / 16) } } }' "$T/src.txt" > "$T/want.txt"
       u8s "$base.q2" > "$T/q.txt"; u8s "$base.sm" > "$T/s.txt"; f32s "$base.dd" > "$T/g.txt"
       awk 'FILENAME == ARGV[1] { s[FNR - 1] = $1; next } FILENAME == ARGV[2] { g[FNR - 1] = $1; next }
         { for (i = 0; i < 4; i++) { v = 4 * (FNR - 1) + i; q = int($1 / 4^i) % 4; sb = s[int(v / 16)]; blk = int(v / 256); printf "%.17g\n", g[2 * blk] * (sb % 16) * q - g[2 * blk + 1] * int(sb / 16) } }' "$T/s.txt" "$T/g.txt" "$T/q.txt" > "$T/got.txt" ;;
  esac
  paste "$T/got.txt" "$T/want.txt" | awk -v n="$(wc -l < "$T/want.txt")" 'NF != 2 { bad = "a line of " NF " fields"; exit } $1 != $2 { bad = "value " NR ": " $1 ", wanted " $2; exit } END { if (bad != "") print bad; else if (NR != n || n == 0) print NR " values, wanted " n; else print "ok" }'
}

toy "$T/toy.gguf" none
cp "$T/bytes.txt" "$T/toy.bytes"

# sizes
got=$("$B" sizes "$T/toy.gguf" | tr '\n' '|')
want="NL=4 D=32 NH=2 HD=32 NKV=1 GH=1 GK=128 GV=64 IH=2 IK=32 ITOP=4 NE=2 NK=1 LAT=256 FE=128 FF=64 NS=3 V=8 EPS=1e-5 SC=3.16|kinds faeg|ends 2 1|"
if [ "$got" = "$want" ]; then echo "ok   sizes: the toy's sizes and kinds"; else echo "FAIL sizes: $got"; fail=1; fi

# tensor: one of each type, every value
for one in "blk.0.attn_k.weight Q8_0" "blk.1.ffn_down_exps.weight MXFP4" "blk.2.ffn_up_exps.weight Q2_K" "blk.0.ssm_conv1d.weight F32" "blk.1.indexer.proj.weight BF16"; do
  set -- $one
  "$B" tensor "$T/toy.gguf" "$1" "$T/one" || { echo "FAIL tensor $1 did not run"; fail=1; continue; }
  r=$(check "$1" "$T/one")
  if [ "$r" = ok ]; then echo "ok   tensor ($2): every value is ggml's ($1)"; else echo "FAIL tensor $1 ($2): $r"; fail=1; fi
  rm -f "$T"/one.*
done

# the MXFP4 tensor's planted rows: the scales the host wrote say what the design says
"$B" tensor "$T/toy.gguf" blk.2.ffn_down_exps.weight "$T/x"
gs=$(f32s "$T/x.g" | sed -n '1,6p' | tr '\n' ' ')
if [ "$gs" = "1 0.25 1 1 2 32 " ]; then echo "ok   MXFP4 rows: unshifted, 2^-2 for a scale of 2^-11, unshifted with a block of zeros at 2^-37, 2^1 for 2^9, 2^5 for 2^13"
else echo "FAIL the MXFP4 rows' scales are $gs"; fail=1; fi
z=$(u8s "$T/x.q4" | sed -n "$((2 * 64 + 2 * 16 + 1)),$((2 * 64 + 3 * 16))p" | sort -u | tr '\n' ' ')
if [ "$z" = "0 " ]; then echo "ok   MXFP4: the block of 2^-37 in a row of 2^-8 .. 2^-6 is written as zeros"; else echo "FAIL the flushed block's codes are $z"; fail=1; fi

# scales: the toy's two MXFP4 tensors, 1024 blocks each
got=$("$B" scales "$T/toy.gguf" | tr '\n' '|')
want="2^-37 4|2^-11 2|2^-8 2042|2^-7 1022|2^-6 1020|2^-5 2|2^9 2|2^13 2|rows 6 shifted, 4 with a block flushed (8 blocks) of 1024|"
if [ "$got" = "$want" ]; then echo "ok   scales: every MXFP4 scale counted, the rows shifted and flushed"; else echo "FAIL scales: $got"; fail=1; fi

# weights: every file of the table, each value ggml's, and no other file
mkdir "$T/w"
if "$B" weights "$T/toy.gguf" "$T/w"; then
  bad=0
  while read -r name base ty rows; do
    r=$(check "$name" "$T/w/$base")
    if [ "$r" != ok ]; then echo "FAIL weights: $name as $base: $r"; fail=1; bad=1; fi
  done < "$T/roles"
  { awk '{ if ($3 == 0 || $3 == 30) print $2 ".f32"; else if ($3 == 8) { print $2 ".q"; print $2 ".s"; print "ones_" $4 ".f32" } else if ($3 == 39) { print $2 ".q4"; print $2 ".s"; print $2 ".g" } else { print $2 ".q2"; print $2 ".sm"; print $2 ".dd" } }' "$T/roles" | sort -u; } > "$T/want_files"
  ls "$T/w" | sort > "$T/got_files"
  if ! cmp -s "$T/want_files" "$T/got_files"; then echo "FAIL weights wrote other files: $(diff "$T/want_files" "$T/got_files" | grep '^[<>]' | head -5 | tr '\n' ' ')"; fail=1; bad=1; fi
  if [ "$(f32s "$T/w/ones_64.f32" | sort -u)" != 1 ] || [ "$(f32s "$T/w/ones_64.f32" | wc -l | tr -d ' ')" != 64 ]; then echo "FAIL ones_64.f32 is not 64 ones"; fail=1; bad=1; fi
  if [ "$bad" = 0 ]; then echo "ok   weights: $(wc -l < "$T/roles" | tr -d ' ') tensors in $(wc -l < "$T/got_files" | tr -d ' ') files, every value ggml's, and no other file"; fi
else echo "FAIL weights did not run"; fail=1; fi

# refusals
refuse() { # name, rule, status, the command
  name=$1; rule=$2; want=$3; shift 3
  status=0; "$@" > "$T/out.txt" 2> "$T/err.txt" || status=$?
  if [ "$status" -eq "$want" ] && grep -q "^error\[$rule\]" "$T/err.txt"; then echo "ok   refused ($rule): $name"; else echo "FAIL $name: status $status, wanted $want and error[$rule]: $(head -c 300 "$T/err.txt")"; fail=1; fi
}
mkdir "$T/r"
refuse "no command" nc-usage 2 "$B"
refuse "an argument too many" nc-usage 2 "$B" weights "$T/toy.gguf" "$T/r" more
refuse "a file that is not there" nc-read 1 "$B" weights "$T/none.gguf" "$T/r"
printf 'not a GGUF file at all, but long enough to have a header' > "$T/bad.gguf"
refuse "a file that is not a GGUF" gguf-magic 1 "$B" weights "$T/bad.gguf" "$T/r"
head -c $(($(wc -c < "$T/toy.gguf") - 600)) "$T/toy.gguf" > "$T/cut.gguf"
refuse "the data cut short" nc-read 1 "$B" weights "$T/cut.gguf" "$T/r"
refuse "a tensor not in the file" nc-tensor 1 "$B" tensor "$T/toy.gguf" blk.0.nothing.weight "$T/r/x"
refuse "a directory that is not there" nc-write 1 "$B" weights "$T/toy.gguf" "$T/nowhere"
toy "$T/v.gguf" state
refuse "a GDP state that is not 128" nc-meta 1 "$B" weights "$T/v.gguf" "$T/r"
toy "$T/v.gguf" bias
refuse "the router's bias on its logits" nc-meta 1 "$B" sizes "$T/v.gguf"
toy "$T/v.gguf" nonorm
refuse "the experts' weights not normalised" nc-meta 1 "$B" sizes "$T/v.gguf"
toy "$T/v.gguf" notensor
refuse "a layer's tensor missing" nc-tensor 1 "$B" weights "$T/v.gguf" "$T/r"
toy "$T/v.gguf" q8up
refuse "the experts' up as Q8_0, not Q2_K" nc-kind 1 "$B" weights "$T/v.gguf" "$T/r"

if [ "$fail" -ne 0 ]; then echo "nemochonk_host: FAILED"; exit 1; fi
echo "nemochonk_host: ok"
