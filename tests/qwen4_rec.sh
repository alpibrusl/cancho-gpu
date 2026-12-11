#!/bin/sh
# tests/qwen4_rec.sh [session binary] -- Qwen4's recurrences over a pass's tokens (docs/qwen4.md section 17.2b) leave what the step's kernels leave, token by token: on the CPU
# session (the gate) to the bit, as each token's arithmetic is the step kernel's in its order; given its binary, on the Metal session (by hand) to the GPU's rounding. A session of the
# step's kernel (conv_step, conv_step_d3, delta_step1) carrying its state, and a phase `pass` of stride 4 of the form that loops over its tokens (conv_step_r, ...; section 22.2) whose state is the step's, by
# `share` (docs/resident.md section 35.1). The tokens' rows are tables; 8 tokens through steps alone, through passes alone, and the two mixed, each answer of each.
set -u
cd "$(dirname "$0")/.."
B="${1:-build/cancho-gpu-session}"
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'st=$?; rm -rf "$T"; exit $st' EXIT
fail=0
CHX=$(pwd)/tests/chx
# rows of numbers that are not round: n rows of c, seed s
rows() { awk -v n="$1" -v c="$2" -v s="$3" -v lo="${4:--1}" 'BEGIN { x = s; for (r = 0; r < n; r++) { for (j = 0; j < c; j++) { x = (x * 1103515245 + 12345) % 2147483648; printf "%s%.6f", (j ? " " : ""), lo + (1 - lo) * x / 2147483648 } printf "\n" } }'; }
zeros() { awk -v n="$1" 'BEGIN { for (j = 0; j < n; j++) printf "0 "; printf "\n" }'; }
# the step's answers of 8 requests of one step, against: two passes; a pass then four steps; four steps then a pass. Each request's answer, in order, as text.
check() { # name, the session file
  steps=$(i=0; while [ $i -lt 8 ]; do echo 1; i=$((i + 1)); done | "$B" "$2" 2> "$T/err.txt" | tr '\n' ';')
  [ -n "$steps" ] && [ ! -s "$T/err.txt" ] || { echo "FAIL $1: the steps did not run: $(head -c 300 "$T/err.txt")"; fail=1; return; }
  passes=$(printf 'pass 1\npass 1\n' | "$B" "$2" 2> "$T/err.txt" | tr '\n' ';')
  mixed=$( (echo "pass 1"; i=0; while [ $i -lt 4 ]; do echo 1; i=$((i + 1)); done) | "$B" "$2" 2> "$T/err.txt" | tr '\n' ';')
  mixed2=$( (i=0; while [ $i -lt 4 ]; do echo 1; i=$((i + 1)); done; echo "pass 1") | "$B" "$2" 2> "$T/err.txt" | tr '\n' ';')
  # a pass answers its 4 tokens' rows of y, one line; the steps' 8 lines regrouped by 4 are the same text when the numbers are
  s4=$(printf '%s' "$steps" | awk -v RS=';' 'NF { printf "%s%s", (n % 4 ? " " : ""), $0; n++; if (n % 4 == 0) printf ";" }')
  s14=$(printf '%s' "$steps" | awk -v RS=';' 'NF { n++; if (n <= 4) { printf "%s%s", (n > 1 ? " " : ""), $0; if (n == 4) printf ";" } else printf "%s;", $0 }')
  s41=$(printf '%s' "$steps" | awk -v RS=';' 'NF { n++; if (n <= 4) printf "%s;", $0; else { printf "%s%s", (n > 5 ? " " : ""), $0; if (n == 8) printf ";" } }')
  if [ "$passes" = "$s4" ]; then echo "ok   $1: two passes of 4 answer the 8 steps' rows"; else echo "FAIL $1: two passes \`$(printf '%s' "$passes" | cut -c1-200)\`, the steps \`$(printf '%s' "$s4" | cut -c1-200)\` $(head -c 200 "$T/err.txt")"; fail=1; fi
  if [ "$mixed" = "$s14" ]; then echo "ok   $1: a pass, then four steps from the state it left"; else echo "FAIL $1: a pass then steps \`$(printf '%s' "$mixed" | cut -c1-200)\`"; fail=1; fi
  if [ "$mixed2" = "$s41" ]; then echo "ok   $1: four steps, then a pass from the state they left"; else echo "FAIL $1: steps then a pass \`$(printf '%s' "$mixed2" | cut -c1-200)\`"; fail=1; fi
}
all() {
# the convolutions: 8 tokens of c = 256 channels (the schedule's bc)
rows 8 256 7 > "$T/x.txt"; rows 4 256 11 > "$T/cw.txt"; zeros 768 > "$T/z3.txt"; zeros 2304 > "$T/z9.txt"
for k in conv_step:3 conv_step_d3:9; do
  name=${k%:*}; w=${k#*:}
  printf '%s\n' "program a $CHX/$name.chx c=256" "table a.x $T/x.txt 8" "resident a.cs $T/z$w.txt" "resident a.cw $T/cw.txt" "carry a.ns -> a.cs" \
    "phase pass 4" "program p $CHX/${name}_r.chx r=4 c=256" "table p.x $T/x.txt 8 span" "share a.cs p.cs" "resident p.cw $T/cw.txt" "carry p.ns -> p.cs" \
    "steps" "answer a.y" "answer p.y" > "$T/$name.session"
  check "$name" "$T/$name.session"
done
# the delta rule: nk = 2 heads; a token's q and k rows of qkv_split2, its v and beta, its gate as a row of 128 copies a head (gates.chx's shape), as 8 tokens' tables
rows 16 128 3 > "$T/q.txt"; rows 16 128 5 > "$T/k.txt"; rows 8 256 13 > "$T/v.txt"; rows 8 256 17 0 > "$T/bt.txt"; zeros 32768 > "$T/s0.txt"
awk 'BEGIN { x = 19; for (t = 0; t < 8; t++) { for (h = 0; h < 2; h++) { x = (x * 1103515245 + 12345) % 2147483648; g = 0.5 + 0.5 * x / 2147483648; for (j = 0; j < 128; j++) printf "%s%.6f", (h || j ? " " : ""), g } printf "\n" } }' > "$T/g.txt"
awk '{ printf "%s%s", (NR % 2 ? "" : " "), $0; if (NR % 2 == 0) printf "\n" }' "$T/q.txt" > "$T/q2.txt"; awk '{ printf "%s%s", (NR % 2 ? "" : " "), $0; if (NR % 2 == 0) printf "\n" }' "$T/k.txt" > "$T/k2.txt"
printf '%s\n' "program a $CHX/delta_step1.chx nk=2" "resident a.s $T/s0.txt" "table a.q $T/q2.txt 8" "table a.k $T/k2.txt 8" "table a.v $T/v.txt 8" "table a.g $T/g.txt 8" "table a.bt $T/bt.txt 8" "carry a.so -> a.s" \
  "phase pass 4" "program p $CHX/delta_step1_r.chx r=4 nk=2" "share a.s p.s" "table p.q $T/q2.txt 8 span" "table p.k $T/k2.txt 8 span" "table p.v $T/v.txt 8 span" "table p.g $T/g.txt 8 span" "table p.bt $T/bt.txt 8 span" "carry p.so -> p.s" \
  "steps" "answer a.y" "answer p.y" > "$T/delta.session"
check delta_step1 "$T/delta.session"
}
all
# mutants of the pass kernels: each must turn one of the checks above into a failure
mutant() { # name, file, text, what replaces it
  mkdir -p "$T/chx"; cp tests/chx/*.chx "$T/chx/"; sed "s|$3|$4|" "tests/chx/$2" > "$T/chx/$2"
  if cmp -s "tests/chx/$2" "$T/chx/$2"; then echo "FAIL the mutant's text was not found in $2: $1"; fail=1; return; fi
  keep=$fail; out=$(CHX=$T/chx; fail=0; all); fail=$keep
  case "$out" in *FAIL*) echo "ok   the mutant is killed: $1" ;; *) echo "FAIL the mutant survives: $1"; fail=1 ;; esac
}
mutant "every token of a pass reads the first's key" delta_step1_r.chx 'let kb = load k\[t \* nk' 'let kb = load k[0 * nk'
mutant "a pass's state not moved by its tokens' values" delta_step1_r.chx 'let sx = sg + u' 'let sx = sg + (u * 0.0)'
mutant "a pass's window carried in the wrong order" conv_step_r.chx 'yield c1, c2, xt' 'yield c2, c1, xt'
mutant "the PLE's pass's third tap a row late" conv_step_d3_r.chx 'let d  = &c6 \* wc' 'let d  = \&c7 * wc'
if [ $fail -ne 0 ]; then echo "FAIL qwen4_rec"; exit 1; fi
echo "qwen4_rec: ok"
