#!/bin/sh
# tests/qwen4_pxs.sh [session binary] -- a pass's attention that reads each row's keys and values from the cache through its list (docs/qwen4.md section 23:
# attention_scores_pxs, attention_pvl_pxg) answers what the gathered form answers (gather_kv, attention_scores_pgs, attention_pvl_pg), to the bit on the CPU session (the gate):
# the same sums in the same order. One session holds both forms over the same cache, queries and lists, the tile of keys 16 in both. The lists have tails of -1, repeated
# positions and the cache's last row. Mutants of the new kernels must each turn the check into a failure.
set -u
cd "$(dirname "$0")/.."
B="${1:-build/cancho-gpu-session}"
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'st=$?; rm -rf "$T"; exit $st' EXIT
fail=0
CHX=$(pwd)/tests/chx
# r rows, nkv heads of g queries, d wide; a cache of t positions; lists of n entries
R=3; NKV=2; G=2; D=64; TT=32; N=32
# rows of numbers that are not round: n rows of c, seed s
rows() { awk -v n="$1" -v c="$2" -v s="$3" 'BEGIN { x = s; for (r = 0; r < n; r++) { for (j = 0; j < c; j++) { x = (x * 1103515245 + 12345) % 2147483648; printf "%s%.6f", (j ? " " : ""), -1 + 2 * x / 2147483648 } printf "\n" } }'; }
rows $((R * NKV * G)) $D 7 > "$T/q.txt"; rows $TT $((NKV * D)) 11 > "$T/k.txt"; rows $TT $((NKV * D)) 13 > "$T/v.txt"
# row 0: positions 0 .. 19 then -1; row 1: the last position, repeats and a tail of -1; row 2: every entry a position, in no order
awk -v n=$N -v t=$TT 'BEGIN {
  for (j = 0; j < n; j++) printf "%s%d", (j ? " " : ""), (j < 20 ? j : -1); printf "\n"
  for (j = 0; j < n; j++) printf "%s%d", (j ? " " : ""), (j < 4 ? t - 1 : (j < 12 ? 5 : (j < 28 ? j : -1))); printf "\n"
  x = 23; for (j = 0; j < n; j++) { x = (x * 1103515245 + 12345) % 2147483648; printf "%s%d", (j ? " " : ""), x % t } printf "\n" }' > "$T/ix.txt"
tr '\n' ' ' < "$T/ix.txt" > "$T/ix1.txt"; echo >> "$T/ix1.txt"
check() { # the kernels' directory; prints one line, ok or FAIL
  printf '%s\n' \
    "program gv $1/gather_kv.chx t=$TT n=$((R * N)) c=$((NKV * D)) bn=8" "resident gv.k $T/k.txt" "resident gv.v $T/v.txt" "resident gv.ix $T/ix1.txt" \
    "program as $1/attention_scores_pgs.chx r=$R nkv=$NKV g=$G t=$N ts=16 d=$D scale=0.125" "resident as.q $T/q.txt" "link gv.ko -> as.k" "link gv.mk -> as.mask" \
    "program st $1/attention_stats.chx nkv=$((R * NKV)) g=$G t=$N cs=16" "link as.sc -> st.sc" \
    "program ap $1/attention_pvl_pg.chx r=$R nkv=$NKV g=$G t=$N cs=16 dw=16 d=$D" "link as.sc -> ap.sc" "link st.m -> ap.m" "link st.z -> ap.z" "link gv.vo -> ap.v" \
    "program xs $1/attention_scores_pxs.chx r=$R nkv=$NKV g=$G t=$TT n=$N ts=16 d=$D scale=0.125" "resident xs.q $T/q.txt" "resident xs.k $T/k.txt" "resident xs.ix $T/ix.txt" \
    "program xt $1/attention_stats.chx nkv=$((R * NKV)) g=$G t=$N cs=16" "link xs.sc -> xt.sc" \
    "program xp $1/attention_pvl_pxg.chx r=$R nkv=$NKV g=$G t=$TT n=$N cs=16 dw=16 d=$D" "link xs.sc -> xp.sc" "link xt.m -> xp.m" "link xt.z -> xp.z" "resident xp.v $T/v.txt" "link xs.lo -> xp.ix" \
    "steps" "answer as.sc" "answer ap.o" "answer xs.sc" "answer xp.o" > "$T/pxs.session"
  out=$(echo 1 | "$B" "$T/pxs.session" 2> "$T/err.txt")
  [ -n "$out" ] && [ ! -s "$T/err.txt" ] || { echo "FAIL the session did not run: $(head -c 300 "$T/err.txt")"; return; }
  # one line: the four answers one after another, each its numbers
  n=$((R * NKV * G * N)); m=$((R * NKV * G * D))
  printf '%s\n' "$out" | awk -v n=$n -v m=$m '{ for (i = 1; i <= NF; i++) w[++k] = $i }
    END { if (k != 2 * (n + m)) { printf "FAIL the session answered %d numbers, not %d\n", k, 2 * (n + m); exit }
      for (i = 1; i <= n; i++) if (w[i] != w[n + m + i]) { printf "FAIL the scores differ at %d: %s and %s\n", i, w[i], w[n + m + i]; exit }
      for (i = 1; i <= m; i++) if (w[n + i] != w[2 * n + m + i]) { printf "FAIL the products differ at %d: %s and %s\n", i, w[n + i], w[2 * n + m + i]; exit }
      printf "ok   read in place: the scores (%d) and the products (%d) are the gathered form'"'"'s to the bit\n", n, m }'
}
out=$(check "$CHX"); echo "$out"; case "$out" in ok*) ;; *) fail=1 ;; esac
# mutants of the new kernels: each must turn the check into a failure
mutant() { # name, file, text, what replaces it
  mkdir -p "$T/chx"; cp tests/chx/*.chx "$T/chx/"; sed "s|$3|$4|" "tests/chx/$2" > "$T/chx/$2"
  if cmp -s "tests/chx/$2" "$T/chx/$2"; then echo "FAIL the mutant's text was not found in $2: $1"; fail=1; return; fi
  case "$(check "$T/chx")" in ok*) echo "FAIL the mutant survives: $1"; fail=1 ;; *) echo "ok   the mutant is killed: $1" ;; esac
}
mutant "every row's keys by row 0's list" attention_scores_pxs.chx 'let it = load ix\[b, sp' 'let it = load ix[0 * b, sp'
mutant "the mask of an entry under 0 dropped" attention_scores_pxs.chx 'let mk = u \* 1000000000.0' 'let mk = u * 0.0'
mutant "the keys' head offset dropped" attention_scores_pxs.chx 'let kc = load k\[0, h \* d' 'let kc = load k[0, 0 * d'
mutant "the values' head offset dropped" attention_pvl_pxg.chx 'let vc = load v\[0, i \* d' 'let vc = load v[0, 0 * d'
mutant "every row's values by row 0's list" attention_pvl_pxg.chx 'let it = load ix\[b, c' 'let it = load ix[0 * b, c'
if [ $fail -ne 0 ]; then echo "FAIL qwen4_pxs"; exit 1; fi
echo "qwen4_pxs: ok"
