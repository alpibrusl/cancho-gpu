#!/bin/sh
# The rotary of a Llama GGUF (docs/eurollm.md section 5, E3), on the interpreter, no model: a layer's q/k/v rows as the file stores them, rotated two ways.
#
#   * llama.cpp's way, written here in awk: each q and k head's adjacent pairs (x[2i], x[2i+1]) turned by p * base^(-2i/hd), the rows in the file's order;
#   * ours: the rows put back in the halves' order (row 2i of a head is row i, row 2i + 1 is row hd/2 + i), then tests/chx/dec_post_h.chx's rotate_half with the
#     cos and sin of the same angles.
#
# They must be the same numbers, ours in the halves' order, to 1e-5; the values copied as they are. Then what must not pass: the rows left in the file's order, the
# halves' order the other way round (row 2i + 1 first), and a kernel whose rotation turns the other way. The host's own reordering is E5's, held to Ollama's logits.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${CANCHO_GPU:-$ROOT/build/cancho-gpu}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail=0
NQ=4 NKV=2 HD=16 R=2 BASE=10000
# r rows of (nq + 2 nkv) heads of hd, in the file's order; the positions of the rows 5 and 1000
awk -v n=$(( R * (NQ + 2 * NKV) * HD )) 'BEGIN { for (i = 0; i < n; i++) printf "%.6f ", ((i * 37 + 11) % 101 - 50) / 64; print "" }' > "$T/file.txt"
tables() { # cos or sin
  awk -v f="$1" -v hd=$HD -v base=$BASE 'BEGIN { split("5 1000", P, " "); for (r = 1; r <= 2; r++) for (i = 0; i < hd / 2; i++) { a = P[r] * exp(-2 * i / hd * log(base)); printf "%.9f ", (f == "cos" ? cos(a) : sin(a)) } print "" }'
}
tables cos > "$T/cs.txt"; tables sin > "$T/sn.txt"
# llama.cpp's rotary of adjacent pairs on the file's rows, then those rows in the halves' order: the answer, q, kn, vn a line each
awk -v nq=$NQ -v nkv=$NKV -v hd=$HD -v base=$BASE '
{ for (i = 1; i <= NF; i++) Y[i - 1] = $i }
END {
  split("5 1000", P, " "); w = nq + 2 * nkv
  for (r = 0; r < 2; r++) for (h = 0; h < w; h++) {
    o = (r * w + h) * hd
    for (i = 0; i < hd / 2; i++) {
      a = Y[o + 2 * i]; b = Y[o + 2 * i + 1]
      if (h < nq + nkv) { t = P[r + 1] * exp(-2 * i / hd * log(base)); a2 = a * cos(t) - b * sin(t); b2 = a * sin(t) + b * cos(t) } else { a2 = a; b2 = b }
      # a value head is copied as the file has it: its rows are not reordered
      if (h < nq + nkv) { Z[o + i] = a2; Z[o + hd / 2 + i] = b2 } else { Z[o + 2 * i] = a2; Z[o + 2 * i + 1] = b2 }
    }
  }
  for (part = 0; part < 3; part++) {
    for (r = 0; r < 2; r++) {
      lo = part == 0 ? 0 : (part == 1 ? nq : nq + nkv); n = part == 0 ? nq : nkv
      for (h = lo; h < lo + n; h++) for (j = 0; j < hd; j++) printf "%.6f ", Z[(r * w + h) * hd + j]
    }
    print ""
  }
}' "$T/file.txt" > "$T/want.txt"
# the file's rows in the halves' order (mode 0), left as they are (1), or the other way round (2); value heads as they are
reorder() {
  awk -v nq=$NQ -v nkv=$NKV -v hd=$HD -v mode="$1" '{
    w = nq + 2 * nkv
    for (i = 1; i <= NF; i++) Y[i - 1] = $i
    for (r = 0; r < 2; r++) for (h = 0; h < w; h++) { o = (r * w + h) * hd
      for (i = 0; i < hd / 2; i++) {
        if (h >= nq + nkv || mode == 1) { Z[o + 2 * i] = Y[o + 2 * i]; Z[o + 2 * i + 1] = Y[o + 2 * i + 1] }
        else if (mode == 0) { Z[o + i] = Y[o + 2 * i]; Z[o + hd / 2 + i] = Y[o + 2 * i + 1] }
        else { Z[o + i] = Y[o + 2 * i + 1]; Z[o + hd / 2 + i] = Y[o + 2 * i] } } }
    for (i = 0; i < NF; i++) printf "%s ", Z[i]; print "" }' "$T/file.txt"
}
# ours: the kernel on the reordered rows; the largest difference from the answer
ours() { # chx file, reorder mode
  reorder "$2" > "$T/y.txt"
  "$BIN" run "$1" r=$R nq=$NQ nkv=$NKV hd=$HD --target apple-m-series --in y "$T/y.txt" --in cs "$T/cs.txt" --in sn "$T/sn.txt" --out q --out kn --out vn > "$T/got.txt" 2> "$T/err" || { echo "refused: $(head -1 "$T/err")"; return; }
  paste -d '\n' "$T/got.txt" "$T/want.txt" | awk 'NR % 2 == 1 { n = split($0, G, " ") } NR % 2 == 0 { m = split($0, W, " "); if (m != n) bad = 1; for (i = 1; i <= m; i++) { d = G[i] - W[i]; if (d < 0) d = -d; if (d > mx) mx = d } } END { if (bad) print "shapes"; else printf "%.2e\n", mx }'
}
KER=$ROOT/tests/chx/dec_post_h.chx
d=$(ours "$KER" 0)
if awk -v d="$d" 'BEGIN { exit !(d + 0 == d && d <= 1e-5) }'; then echo "ok   rotate_half on the rows in the halves' order is llama.cpp's rotary of adjacent pairs on the file's rows (largest difference $d)"; else echo "FAIL dec_post_h against llama.cpp's rotary: $d"; fail=1; fi
# what must not pass
sed 's/let lo = t1 - t2/let lo = t1 + t2/' "$KER" > "$T/mut.chx"
for m in "1:the rows left in the file's order:$KER" "2:the halves' order the other way round:$KER" "0:a rotation the other way:$T/mut.chx"; do
  mode=${m%%:*} rest=${m#*:} what=${rest%%:*} file=${rest#*:}
  d=$(ours "$file" "$mode")
  if awk -v d="$d" 'BEGIN { exit !(d + 0 == d && d > 1e-2) }'; then echo "ok   and $what differs (by $d)"; else echo "FAIL $what passes: $d"; fail=1; fi
done
[ $fail -eq 0 ] && echo "llama_rope: ok"
exit $fail
