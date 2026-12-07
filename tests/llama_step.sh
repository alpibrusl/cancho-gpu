#!/bin/sh
# tests/llama_step.sh [session binary] -- models/llama_step.model (docs/eurollm.md section 6, E4) as a small Llama, on the CPU session (the gate) or, given its binary, the Metal one (by hand):
# two layers 64 wide, 4 query heads over 2 key/value heads of 32 (not the 1.7B's 128: a size written in where it should be read fails here), an MLP of 96, a vocabulary of 128, every
# file text. Every matrix is codes, a scale and an offset a 16 (OFF=1, the form the host writes for a Q4_K file). Held to awk's double arithmetic of a Llama decoder (an RMS norm before
# each half, rotate_half on q and k with the positions' cos and sin, grouped-query attention over every position so far, SwiGLU, the final norm and the head):
#
#   * greedy from a prompt of 6 ids, 4 steps more: the id each step chose, and the logits of the last step;
#   * the phase `pass`: 16 prompt ids a request, then the 17th a step, then 3 more steps: the same ids as awk's steps one at a time;
#   * what must not pass: the offsets left out (OFF=0), and the attention's scale of another head size (SC of 128 for heads of 32);
#   * Q4=1 (section 12): the matrices llama.cpp's Q4_K_M rule leaves Q4_K as two codes a byte with an f32 scale and offset a 32 (for two layers: layer 0's q, k and v and `down`, and
#     `o`, `gate`, `up` of both; the rest, and the head, the form above), greedy and the pass against awk again; and the 4-bit weights read as Q4=0 must not pass.
#
# LSTEP_MODEL=<file> runs another model file (a mutant, by hand). LSTEP_KEEP=<directory> keeps the run's files.
set -eu
cd "$(dirname "$0")/.."
B="${1:-build/cancho-gpu-session}"
T=$(cd "$(mktemp -d)" && pwd -P)
trap '[ -n "${LSTEP_KEEP:-}" ] && cp -R "$T" "$LSTEP_KEEP"; rm -rf "$T"' EXIT
fail=0
CHX=$(pwd)/tests/chx
NL=2 D=64 NQ=4 NKV=2 HD=32 F=96 V=128 TT=64 PB=16 NS=80
EPS=0.00001 SC=0.1767766952966369
mkdir "$T/w" "$T/x" "$T/w4" "$T/x4"
gen() { # the weights' directory, the tables' and answers' directory, Q4
awk -v W="$1" -v X="$2" -v Q4="$3" -v NL=$NL -v D=$D -v NQ=$NQ -v NKV=$NKV -v HD=$HD -v F=$F -v V=$V -v TT=$TT -v NS=$NS -v PB=$PB -v EPS=$EPS -v SC=$SC '
# a matrix (number m) of n rows of k: code, scale and offset of its group of 16, and the weight they make
function cd(m, r, c) { return (r * 7 + c * 11 + m * 13) % 15 - 7 }
function sc(m, r, g) { return (1 + (r + g + m) % 3) / 64 }
function of(m, r, g) { return ((r * 3 + g * 5 + m) % 7 - 3) / 128 }
function wt(m, r, c) { return cd(m, r, c) * sc(m, r, int(c / 16)) + of(m, r, int(c / 16)) }
function emit(name, m, n, k,   r, c, f) {
  f = W "/" name ".q"; for (r = 0; r < n; r++) for (c = 0; c < k; c++) printf "%d ", cd(m, r, c) > f; printf "\n" > f; close(f)
  f = W "/" name ".s"; for (r = 0; r < n; r++) for (c = 0; c < k / 16; c++) printf "%.17g ", sc(m, r, c) > f; printf "\n" > f; close(f)
  f = W "/" name ".c"; for (r = 0; r < n; r++) for (c = 0; c < k / 16; c++) printf "%.17g ", of(m, r, c) > f; printf "\n" > f; close(f)
  for (r = 0; r < n; r++) for (c = 0; c < k; c++) MW[m, r, c] = wt(m, r, c)
}
# the 4-bit form: codes 0 .. 15 two a byte (the low nibble first, as a signed byte), a scale and an offset a 32; the weight (code - 8) scale + offset
function cd4(m, r, c) { return (r * 7 + c * 11 + m * 13) % 16 }
function sc4(m, r, g) { return (1 + (r + 2 * g + m) % 3) / 64 }
function of4(m, r, g) { return ((r * 5 + g * 3 + m) % 7 - 3) / 128 }
function emit4(name, m, n, k,   r, c, f, b) {
  f = W "/" name ".q4"; for (r = 0; r < n; r++) for (c = 0; c < k; c += 2) { b = cd4(m, r, c) + 16 * cd4(m, r, c + 1); printf "%d ", (b > 127 ? b - 256 : b) > f } printf "\n" > f; close(f)
  f = W "/" name ".s"; for (r = 0; r < n; r++) for (c = 0; c < k / 32; c++) printf "%.17g ", sc4(m, r, c) > f; printf "\n" > f; close(f)
  f = W "/" name ".c"; for (r = 0; r < n; r++) for (c = 0; c < k / 32; c++) printf "%.17g ", of4(m, r, c) > f; printf "\n" > f; close(f)
  for (r = 0; r < n; r++) for (c = 0; c < k; c++) MW[m, r, c] = (cd4(m, r, c) - 8) * sc4(m, r, int(c / 32)) + of4(m, r, int(c / 32))
}
# use_more_bits of llama.cpp, as the model file computes it
function mb(l) { return l < int(NL / 8) || l >= int(7 * NL / 8) || (l - int(NL / 8)) % 3 == 2 }
function any(name, m, n, k, four) { if (four) emit4(name, m, n, k); else emit(name, m, n, k) }
function nw(m, c) { return 1 + ((c * 5 + m * 3) % 9 - 4) / 16 }
function vec(name, m, n,   c, f) { f = W "/" name; for (c = 0; c < n; c++) { printf "%.17g ", nw(m, c) > f; NW[m, c] = nw(m, c) } printf "\n" > f; close(f) }
function fill(name, n, v,   c, f) { f = W "/" name; for (c = 0; c < n; c++) printf "%s ", v > f; printf "\n" > f; close(f) }
function rms(x, m, n, y,   c, s) { s = 0; for (c = 0; c < n; c++) s += x[c] * x[c]; s = 1 / sqrt(s / n + EPS); for (c = 0; c < n; c++) y[c] = x[c] * s * NW[m, c] }
function mv(m, n, k, x, y,   r, c, z) { for (r = 0; r < n; r++) { z = 0; for (c = 0; c < k; c++) z += MW[m, r, c] * x[c]; y[r] = z } }
# the step at position s on the id `id`: LG[] its logits, answers the arg max (the first of equal maxima)
function step(s, id,   c, l, h, i, j, t, g, hh, kv, q2, mx, z, best, bv, x, a, qkv, sco, o, op, h2, gg, uu, aa, dd, fv) {
  for (c = 0; c < D; c++) x[c] = EM[id, c]
  for (l = 0; l < NL; l++) {
    rms(x, 100 + l, D, a); mv(10 * l + 1, (NQ + 2 * NKV) * HD, D, a, qkv)
    # rotate_half on each q and k head; k and v into the caches
    for (h = 0; h < NQ + NKV; h++) for (i = 0; i < HD / 2; i++) { j = h * HD + i; t = qkv[j]; qkv[j] = t * CS[s, i] - qkv[j + HD / 2] * SN[s, i]; qkv[j + HD / 2] = qkv[j + HD / 2] * CS[s, i] + t * SN[s, i] }
    for (c = 0; c < NKV * HD; c++) { KC[l, s, c] = qkv[NQ * HD + c]; VC[l, s, c] = qkv[(NQ + NKV) * HD + c] }
    g = NQ / NKV
    for (h = 0; h < NQ; h++) { kv = int(h / g); mx = -1e300
      for (t = 0; t <= s; t++) { z = 0; for (c = 0; c < HD; c++) z += qkv[h * HD + c] * KC[l, t, kv * HD + c]; sco[t] = z * SC; if (sco[t] > mx) mx = sco[t] }
      z = 0; for (t = 0; t <= s; t++) { sco[t] = exp(sco[t] - mx); z += sco[t] }
      for (c = 0; c < HD; c++) { o[h * HD + c] = 0; for (t = 0; t <= s; t++) o[h * HD + c] += sco[t] / z * VC[l, t, kv * HD + c] } }
    mv(10 * l + 2, D, NQ * HD, o, op); for (c = 0; c < D; c++) x[c] += op[c]
    rms(x, 200 + l, D, h2); mv(10 * l + 3, F, D, h2, gg); mv(10 * l + 4, F, D, h2, uu)
    for (c = 0; c < F; c++) aa[c] = gg[c] / (1 + exp(-gg[c])) * uu[c]
    mv(10 * l + 5, D, F, aa, dd); for (c = 0; c < D; c++) x[c] += dd[c]
  }
  rms(x, 999, D, fv); mv(9, V, D, fv, LG)
  best = 0; bv = LG[0]; for (c = 1; c < V; c++) if (LG[c] > bv) { bv = LG[c]; best = c }
  return best
}
BEGIN {
  for (l = 0; l < NL; l++) {
    vec("a" l ".norm.f32", 100 + l, D); vec("m" l ".norm.f32", 200 + l, D)
    any("a" l ".qkv", 10 * l + 1, (NQ + 2 * NKV) * HD, D, Q4 && !mb(l)); any("a" l ".o", 10 * l + 2, D, NQ * HD, Q4)
    any("m" l ".gate", 10 * l + 3, F, D, Q4); any("m" l ".up", 10 * l + 4, F, D, Q4); any("m" l ".down", 10 * l + 5, D, F, Q4 && !mb(l))
  }
  vec("fnorm.f32", 999, D); emit("head", 9, V, D)
  fill("ones_" (NQ + 2 * NKV) * HD ".f32", (NQ + 2 * NKV) * HD, 1); fill("ones_" D ".f32", D, 1); fill("ones_" F ".f32", F, 1); fill("ones_" V ".f32", V, 1)
  fill("zd.f32", D, 0); fill("zmk.f32", V, 0); f = W "/rank.f32"; for (r = 0; r < V; r++) printf "%d ", V - r > f; close(f)
  f = W "/emb.f32"; for (r = 0; r < V; r++) for (c = 0; c < D; c++) { EM[r, c] = ((r * 13 + c * 7) % 17 - 8) / 8; printf "%.17g ", EM[r, c] > f } close(f)
  # the tables: the angles of position s (base 10,000), the mask (0 on 0 .. s), id0, the pass zeros
  for (s = 0; s < NS; s++) {
    for (i = 0; i < HD / 2; i++) { a = s / (10000 ^ (2 * i / HD)); CS[s, i] = cos(a); SN[s, i] = sin(a); printf "%.17g ", CS[s, i] > (X "/cos.f32"); printf "%.17g ", SN[s, i] > (X "/sin.f32") }
    for (c = 0; c < TT; c++) printf "%s ", (c <= s ? 0 : -1e9) > (X "/mask.f32")
  }
  printf "0 " > (X "/id0.f32"); for (c = 0; c < PB; c++) printf "0 " > (X "/zpb.f32")
  # greedy: a prompt of 6 ids, then 4 steps on what the step before chose
  split("5 77 3 120 64 9", P, " ")
  for (s = 0; s < 10; s++) { id = (s < 6 ? P[s + 1] : nxt); nxt = step(s, id); printf "%d\n", nxt > (X "/want_ids.txt"); printf "1 %d %d\n", (s < 6 ? id : 0), (s < 6) > (X "/req.txt") }
  for (c = 0; c < V; c++) printf "%.9g\n", LG[c] > (X "/want_logits.txt")
  # the pass: 17 prompt ids, 16 of them a pass, then steps
  printf "pass 1" > (X "/req_pass.txt")
  for (s = 0; s < 20; s++) { id = (s < 17 ? (s * 37 + 11) % V : nxt); nxt = step(s, id); if (s >= 16) printf "%d\n", nxt > (X "/want_pass.txt"); if (s == 19) for (c = 0; c < V; c++) printf "%.9g\n", LG[c] > (X "/want_pass_logits.txt")
    if (s < 16) printf " %d", id > (X "/req_pass.txt"); else if (s == 16) printf "\n1 %d 1\n", id > (X "/req_pass.txt"); else printf "1 0 0\n" > (X "/req_pass.txt") }
}'
}
gen "$T/w" "$T/x" 0
gen "$T/w4" "$T/x4" 1
run() { # the requests' file, then the model file's other arguments: the answers in $T/out.txt
  req=$1; shift
  "$B" "${MUT:-$MODEL}" CHX="$CHX" W="$T/$WD" X="$T/$XD" T=$TT NS=$NS NL=$NL D=$D NQ=$NQ NKV=$NKV HD=$HD F=$F V=$V EPS=$EPS SC=$SC OFF=1 \
    GEN=1 SAMP=0 PB=$PB PBM=4 BN=32 F32= I8= "$@" < "$req" > "$T/out.txt" 2> "$T/err.txt" || true
}
ids() { tr -s ' \n' '\n\n' < "$1" | grep -v '^$' | awk '{ printf "%d\n", $1 }' > "$2" || true; }
close() { # what, the file got, the file wanted, the tolerance: ok when as many numbers, each within it
  if awk -v tol="$4" 'NR == FNR { g[FNR] = $1; n = FNR; next } { m = FNR; d = g[FNR] - $1; if (d < 0) d = -d; if (!(d <= tol)) bad++; if (d > mx) mx = d } END { if (n != m) { print "  " n " numbers, not " m; exit 1 } printf "  largest difference %.3g\n", mx; exit bad > 0 }' "$2" "$3" > "$T/why.txt"; then
    echo "ok   $1:$(cat "$T/why.txt")"; else echo "FAIL $1:$(cat "$T/why.txt") $(head -c 300 "$T/err.txt")"; fail=1; fi
}
WD=w XD=x MODEL=${LSTEP_MODEL:-models/llama_step.model} MUT=
# greedy, with the logits saved at the end
{ cat "$T/x/req.txt"; echo checkpoint; } > "$T/req_ck.txt"
: > "$T/x/logits.f32"
run "$T/req_ck.txt" SAVE=1 PASS=0
head -n 10 "$T/out.txt" > "$T/a.txt"; ids "$T/a.txt" "$T/got.txt"
if cmp -s "$T/got.txt" "$T/x/want_ids.txt"; then echo "ok   greedy from 6 ids, 4 steps more: each step's id is awk's ($(tr '\n' ' ' < "$T/got.txt"))"; else echo "FAIL greedy ids: got $(tr '\n' ' ' < "$T/got.txt"), want $(tr '\n' ' ' < "$T/x/want_ids.txt") $(head -c 300 "$T/err.txt")"; fail=1; fi
if [ -s "$T/x/logits.f32" ]; then od -A n -v -t fF "$T/x/logits.f32" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/lg.txt" || true; else : > "$T/lg.txt"; fi
close "the last step's logits" "$T/lg.txt" "$T/x/want_logits.txt" 0.002
# the pass: its answer is its ids; then the steps'
{ cat "$T/x/req_pass.txt"; echo checkpoint; } > "$T/req_pck.txt"
: > "$T/x/logits.f32"
run "$T/req_pck.txt" PASS=1 SAVE=1
sed -n '2,5p' "$T/out.txt" > "$T/a.txt"; ids "$T/a.txt" "$T/got.txt"
if cmp -s "$T/got.txt" "$T/x/want_pass.txt"; then echo "ok   a pass of 16 prompt ids, then the 17th a step and 3 more: the ids of awk's steps one at a time ($(tr '\n' ' ' < "$T/got.txt"))"; else echo "FAIL the pass: got $(tr '\n' ' ' < "$T/got.txt"), want $(tr '\n' ' ' < "$T/x/want_pass.txt") $(head -c 300 "$T/err.txt")"; fail=1; fi
if [ -s "$T/x/logits.f32" ]; then od -A n -v -t fF "$T/x/logits.f32" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/lg.txt" || true; else : > "$T/lg.txt"; fi
close "and the logits of its last step" "$T/lg.txt" "$T/x/want_pass_logits.txt" 0.002
# what must not pass
for m in "OFF=0:the offsets left out" "SC=0.08838834764831845:the attention's scale of heads of 128"; do
  def=${m%%:*} what=${m#*:}
  : > "$T/x/logits.f32"
  run "$T/req_ck.txt" SAVE=1 PASS=0 "$def"
  if [ -s "$T/x/logits.f32" ]; then od -A n -v -t fF "$T/x/logits.f32" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/lg.txt" || true; else : > "$T/lg.txt"; fi
  if awk 'NR == FNR { g[FNR] = $1; n = FNR; next } { m = FNR; d = g[FNR] - $1; if (d < 0) d = -d; if (!(d <= 0.002)) bad++ } END { exit !(n == m && bad == 0) }' "$T/lg.txt" "$T/x/want_logits.txt"; then echo "FAIL $what passes"; fail=1; else echo "ok   and $what moves the logits ($(awk 'NR == FNR { g[FNR] = $1; next } { d = g[FNR] - $1; if (d < 0) d = -d; if (d > mx) mx = d } END { printf "%.3g", mx }' "$T/lg.txt" "$T/x/want_logits.txt") at most)"; fi
done
# the pass's own: its rows each read their own position's row of a table (`span`); without it, every row the pass's first
for m in "mask.f32 \$NS \$F32 span:the pass's mask a row for all 16" "cos.f32 \$NS \$F32 span:the pass's angles a row for all 16"; do
  pat=${m%%:*} what=${m#*:}
  sed "s|$pat\$|${pat% span}|" models/llama_step.model > "$T/mut.model"
  if cmp -s "$T/mut.model" models/llama_step.model; then echo "FAIL the mutant of $what changed nothing"; fail=1; continue; fi
  : > "$T/x/logits.f32"
  MUT="$T/mut.model"
  run "$T/req_pck.txt" PASS=1 SAVE=1
  MUT=
  if [ -s "$T/x/logits.f32" ]; then od -A n -v -t fF "$T/x/logits.f32" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/lg.txt" || true; else : > "$T/lg.txt"; fi
  if awk 'NR == FNR { g[FNR] = $1; n = FNR; next } { m = FNR; d = g[FNR] - $1; if (d < 0) d = -d; if (!(d <= 0.002)) bad++ } END { exit !(n == m && bad == 0) }' "$T/lg.txt" "$T/x/want_pass_logits.txt"; then echo "FAIL $what passes"; fail=1; else echo "ok   and $what moves the logits after the pass"; fi
done
# Q4=1: the same requests on the weights with 4-bit matrices, against awk's arithmetic of those
WD=w4 XD=x4
{ cat "$T/x4/req.txt"; echo checkpoint; } > "$T/req4_ck.txt"
: > "$T/x4/logits.f32"
run "$T/req4_ck.txt" SAVE=1 PASS=0 Q4=1
head -n 10 "$T/out.txt" > "$T/a.txt"; ids "$T/a.txt" "$T/got.txt"
if cmp -s "$T/got.txt" "$T/x4/want_ids.txt"; then echo "ok   Q4=1, greedy: each step's id is awk's ($(tr '\n' ' ' < "$T/got.txt"))"; else echo "FAIL Q4=1 greedy ids: got $(tr '\n' ' ' < "$T/got.txt"), want $(tr '\n' ' ' < "$T/x4/want_ids.txt") $(head -c 300 "$T/err.txt")"; fail=1; fi
if [ -s "$T/x4/logits.f32" ]; then od -A n -v -t fF "$T/x4/logits.f32" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/lg.txt" || true; else : > "$T/lg.txt"; fi
close "Q4=1, the last step's logits" "$T/lg.txt" "$T/x4/want_logits.txt" 0.002
{ cat "$T/x4/req_pass.txt"; echo checkpoint; } > "$T/req4_pck.txt"
: > "$T/x4/logits.f32"
run "$T/req4_pck.txt" PASS=1 SAVE=1 Q4=1
sed -n '2,5p' "$T/out.txt" > "$T/a.txt"; ids "$T/a.txt" "$T/got.txt"
if cmp -s "$T/got.txt" "$T/x4/want_pass.txt"; then echo "ok   Q4=1, a pass of 16 and steps: awk's ids ($(tr '\n' ' ' < "$T/got.txt"))"; else echo "FAIL Q4=1 the pass: got $(tr '\n' ' ' < "$T/got.txt"), want $(tr '\n' ' ' < "$T/x4/want_pass.txt") $(head -c 300 "$T/err.txt")"; fail=1; fi
if [ -s "$T/x4/logits.f32" ]; then od -A n -v -t fF "$T/x4/logits.f32" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/lg.txt" || true; else : > "$T/lg.txt"; fi
close "Q4=1, the pass's last logits" "$T/lg.txt" "$T/x4/want_pass_logits.txt" 0.002
: > "$T/x4/logits.f32"
run "$T/req4_ck.txt" SAVE=1 PASS=0 Q4=0
if [ -s "$T/x4/logits.f32" ] && [ -s "$T/out.txt" ]; then echo "FAIL the 4-bit weights read as Q4=0 gave an answer"; fail=1; else echo "ok   the 4-bit weights read as Q4=0: refused ($(grep -o 'error\[[a-z-]*\]' "$T/err.txt" | head -1))"; fi
[ $fail -eq 0 ] && echo "llama_step: ok"
exit $fail
