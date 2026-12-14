#!/bin/sh
# tests/qwen4_step.sh [session binary] -- Qwen4's layers as one cached step (models/qwen4_step.model, docs/qwen4.md section 12, stage Q4) without the model, on the CPU session
# (the gate) or, given its binary, the Metal one (by hand). A toy model is written here byte by byte as a store: 4 layers of 4 streams of 64 (layers 0 to 2 gated delta, layer 3
# full attention), a PLE before layer 1 over five shards of n-gram rows, 64 experts of which 8 are taken, a vocabulary of 64. `qwen4_gpu layers` writes the step's files from it
# and `qwen4_gpu run` a run's tables from five ids, one of them the end token; the session runs the model file a step a request, and the four streams after the last layer and
# the 64 logits of every step are held to awk's double arithmetic of the same definition, read from the same bytes. The PLE's hash is awk's own, in 16-bit limbs: the multipliers
# are near 2^63 and one is negative, so a product wraps and a remainder must be made non-negative (the real model's products do not wrap: its ids are too small).
# Then mutants of the kernels and of the model file; the step that generates (GEN=1, section 13) driven by `qwen4_gpu drive` through a pipe, held to awk on the ids that came
# out, with its mutants; and the refusals of `layers`, `run` and `drive`, each with its rule.
# QWEN4_GPU=<binary> tests another build of the host program and QWEN4_MODEL=<file> another model file: the mutants by hand.
set -eu
cd "$(dirname "$0")/.."
B="${1:-build/cancho-gpu-session}"
C="${CANCHO:-cancho}"
if [ -z "${QWEN4_GPU:-}" ]; then CANCHO="$C" scripts/build-qwen4.sh; fi
H=${QWEN4_GPU:-build/qwen4_gpu}
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$T"' EXIT
fail=0
CHX=$(pwd)/tests/chx
. tests/qwen4_toy.sh
IDS="9 5 17 42 23 31 7 50 12 60 3 28 44"; NS=13
mkdir "$T/blobs" "$T/w" "$T/x" "$T/txt"
toy "$IDS" "$T"
for f in "$T"/txt/*; do bin "$f" "$T/blobs/sha256-$(basename "$f")"; done
config '"num_hidden_layers":4,' $V 3 > "$T/blobs/sha256-c0"; config '' $V 3 > "$T/blobs/sha256-c1"; config '"num_hidden_layers":4,' 60 3 > "$T/blobs/sha256-c2"; config '"num_hidden_layers":4,' $V 2 > "$T/blobs/sha256-c3"
manifest c0 "" "" "" > "$T/m"
run() { # the kernels' directory, the model file: the session's answers over the NS steps, a value a line, into $T/got.txt
  i=0; while [ $i -lt $NS ]; do echo 1; i=$((i + 1)); done | "$B" "$2" CHX="$1" W="$T/w" X="$T/x" D=$D MD=$MD NE=$NE EH=$EH K=$K NK=$NK NQ=$NQ NKV=$NKV QD=$QD SC=0.125 IXH=$IXH IXD=$IXD ITOP=$ITOP ITS=16 ISC=0.17677669529663687 NL=$NL PE=$PE PR=0.125 V=$V NS=$NS T=64 BN=16 ANS=1 2>&1 \
    | head -c 400000 | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/got.txt" || true
}
near() { # every value within 1e-4 of the larger of 1 and the value: ok, or what differs
  paste "$T/got.txt" "$T/want.txt" | awk -v n="$(wc -l < "$T/want.txt")" -v W=$((4 * D + V)) 'NF != 2 { bad = "a line of " NF " fields: " $0; exit } { d = $1 - $2; if (d < 0) d = -d; s = ($2 < 0 ? -$2 : $2); if (s < 1) s = 1; if (d > 1e-4 * s) { bad = "value " NR " (step " int((NR - 1) / W) "): " $1 ", wanted " $2; exit } } END { if (bad != "") print bad; else if (NR != n) print NR " values, wanted " n; else print "ok" }'
}
MODEL=${QWEN4_MODEL:-models/qwen4_step.model}
if out=$("$H" layers "$T" "$T/m" "$T/w" 2> "$T/err.txt") && [ "$(printf '%s\n' "$out" | tail -1)" = "$NL layers, the PLE before layer 1, a head of $V rows; 0 values of the PLE, the mixer, the head and the embedding rounded to f16" ] \
  && [ "$(ls "$T/w" | wc -l | tr -d ' ')" = $((3 * 25 + 16 + 4 + 4 * 28 + 11 + 7 + 3 + 3)) ] && [ "$(wc -c < "$T/w/ple.zero.f32" | tr -d ' ')" = $((9 * 4 * D * 4)) ] && [ "$(wc -c < "$T/w/head.q8" | tr -d ' ')" = $((V * D)) ] && [ "$(wc -c < "$T/w/head.s" | tr -d ' ')" = $((V * D / 8)) ] \
  && [ "$(wc -c < "$T/w/emb.f16" | tr -d ' ')" = $((V * D * 2)) ] && [ "$(wc -c < "$T/w/rank.f32" | tr -d ' ')" = $((V * 4)) ] && [ "$(wc -c < "$T/w/zmk.f32" | tr -d ' ')" = $((V * 4)) ]; then
  echo "ok   layers: the step's 231 files from the toy store, and no other"
else echo "FAIL layers: \`$(printf '%s\n' "${out:-}" | tail -1)\` $(head -c 300 "$T/err.txt") $(ls "$T/w" | wc -l) files"; fail=1; fi
# shellcheck disable=SC2086
if out=$("$H" run "$T" "$T/m" 64 "$T/x" $IDS 2> "$T/err.txt") && [ "$out" = "$NS steps: the embedding rows, the PLE's rows (before layer 1), $((QD / 8)) angles a step and the angles of the groups of 64 positions" ] \
  && [ "$(ls "$T/x" | tr '\n' ' ')" = "cos.f32 gcos.f32 gsin.f32 mask.f32 ple.f32 sin.f32 x0.f32 " ] && [ "$(wc -c < "$T/x/x0.f32" | tr -d ' ')" = $((NS * 16 * D)) ] && [ "$(wc -c < "$T/x/ple.f32" | tr -d ' ')" = $((NS * 4 * PE)) ]; then
  echo "ok   run: the tables of a run of $NS ids"
else echo "FAIL run: \`${out:-}\` $(head -c 300 "$T/err.txt") $(ls -l "$T/x" | tr '\n' ' ')"; fail=1; fi
if [ "$(cat "$T/chose.txt")" -ge 2 ]; then echo "ok   the reference's indexer chooses at $(cat "$T/chose.txt") steps (more complete groups than its budget of $ITOP)"; else echo "FAIL the reference's indexer never chooses: the choice is not tested"; fail=1; fi
if [ "$(cat "$T/neg.txt")" -gt 0 ]; then echo "ok   the reference's hash is negative $(cat "$T/neg.txt") times in the run: a remainder is made non-negative"; else echo "FAIL no hash of the run is negative: the remainder's sign is not tested"; fail=1; fi
run "$CHX" "$MODEL"; r=$(near)
if [ "$r" = ok ]; then echo "ok   the $NL layers over $NS steps from the host's files: the streams after the last layer and the $V logits of each step as awk has them"; else echo "FAIL the step: $r"; fail=1; fi
# a pass (section 17, P4): PASS=1 with PB=4, the 5 tokens as a pass of 4 then a step, and as a step then a pass; the pass answers its 4 tokens' streams after the last layer, a
# step its streams and logits. Each against the steps' own answers (above), within 1e-4: what a pass leaves the step after it (caches, states) is what steps leave.
cp "$T/got.txt" "$T/steps.txt"
prun() { # the kernels' directory, the model file, then the requests: the answers, a value a line, into $T/got.txt
  k=$1; mf=$2; shift 2
  # shellcheck disable=SC2086
  printf '%s\n' "$@" | "$B" "$mf" CHX="$k" W="$T/w" X="$T/x" D=$D MD=$MD NE=$NE EH=$EH K=$K NK=$NK NQ=$NQ NKV=$NKV QD=$QD SC=0.125 IXH=$IXH IXD=$IXD ITOP=$ITOP ITS=16 ISC=0.17677669529663687 NL=$NL PE=$PE PR=0.125 V=$V NS=$NS T=64 BN=16 ANS=1 PASS=1 ${PSIZE:-PB=4 PBM=2} GROUP=${GROUP:-0} 2> "$T/perr.txt" \
    | head -c 400000 | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/got.txt" || true
}
W1=$((4 * D + V))
# the steps' values a pass answers for tokens a..b (their streams) and a step's for token s (all of it), in the order of the requests
pwant() { awk -v W=$W1 -v D4=$((4 * D)) -v a="$1" -v b="$2" -v s="$3" -v first="$4" '{ t = int((NR - 1) / W); c = (NR - 1) % W
    if (t >= a && t <= b && c < D4) p[t, c] = $1; if (t == s) q[c] = $1 }
  END { if (first == "step") for (c = 0; c < W; c++) print q[c]; for (t = a; t <= b; t++) for (c = 0; c < D4; c++) print p[t, c]; if (first == "pass") for (c = 0; c < W; c++) print q[c] }' "$T/steps.txt"; }
pnear() { if [ -s "$T/perr.txt" ]; then echo "the session: $(head -c 300 "$T/perr.txt")"; else near; fi; }
cp "$T/want.txt" "$T/want.keep"
pwant 0 3 4 pass > "$T/want.txt"; prun "$CHX" "$MODEL" "pass 1" 1; r=$(pnear)
if [ "$r" = ok ]; then echo "ok   a pass of 4 tokens then a step: the pass's streams and the step's streams and logits are the steps'"; else echo "FAIL a pass then a step: $r"; fail=1; fi
pwant 1 4 0 step > "$T/want.txt"; prun "$CHX" "$MODEL" 1 "pass 1"; r=$(pnear)
if [ "$r" = ok ]; then echo "ok   a step then a pass of 4 tokens: the pass from the caches and states the step left"; else echo "FAIL a step then a pass: $r"; fail=1; fi
pwant 8 11 7 step > "$T/want.txt"; prun "$CHX" "$MODEL" 8 "pass 1"; r=$(pnear)
if [ "$r" = ok ]; then echo "ok   8 steps then a pass of tokens 8 to 11, every row of which the indexer chooses for: the steps' streams"; else echo "FAIL a pass whose indexer chooses: $r"; fail=1; fi
mkdir -p "$T/chx"
pmutant() { # name, a kernel's file or `model`, the text, what replaces it: the pass-then-step run must differ from the steps'
  mkdir -p "$T/chx"; cp tests/chx/*.chx "$T/chx/"; cp "$MODEL" "$T/m.model"
  if [ "$2" = model ]; then sed "s|$3|$4|" "$MODEL" > "$T/m.model"; if cmp -s "$MODEL" "$T/m.model"; then echo "FAIL the mutant's text was not found in the model file: $1"; fail=1; return; fi
  else sed "s|$3|$4|" "tests/chx/$2" > "$T/chx/$2"; if cmp -s "tests/chx/$2" "$T/chx/$2"; then echo "FAIL the mutant's text was not found in $2: $1"; fail=1; return; fi; fi
  if [ -n "${CHOOSING:-}" ]; then pwant 8 11 7 step > "$T/want.txt"; prun "$T/chx" "$T/m.model" 8 "pass 1"; else pwant 0 3 4 pass > "$T/want.txt"; prun "$T/chx" "$T/m.model" "pass 1" 1; fi; r=$(pnear)
  if [ -s "$T/perr.txt" ]; then echo "FAIL the mutant did not run: $1: $r"; fail=1; return; fi
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: $1"; fail=1; else echo "ok   the mutant is killed: $1 ($(printf '%s' "$r" | head -c 100))"; fi
}
pmutant "the pass's delta state not shared with the step's" model 'share A${i}ds.s Q${PB}A${i}ds.s' 'resident Q${PB}A${i}ds.s $W/a$i.zero_s.f32 $F32'
pmutant "the pass's convolution window not shared" model 'share A${i}cv.cs Q${PB}A${i}cv.cs' 'resident Q${PB}A${i}cv.cs $W/a$i.zero_cs.f32 $F32'
pmutant "the pass's PLE window not shared" model 'share Pc.cs Q${PB}Pc.cs' 'resident Q${PB}Pc.cs $W/ple.zero.f32 $F32'
pmutant "every token of a pass takes token 0's experts" expert8_gu_fp4_b.chx 'from sel\[b \* 8 + 3\]' 'from sel[3]'
pmutant "a pass's attention reads the keys for its values" model 'window Q${PB}A${i}ap.v V$i' 'window Q${PB}A${i}ap.v K$i'
# the indexer's, on a pass whose rows choose (the scale is not among them: every score scaled alike chooses the same groups)
CHOOSING=1
pmutant "a pass's indexer queries not rotated" model 'link Q${PB}A${i}ir.y -> Q${PB}A${i}is.q' 'link Q${PB}A${i}in.y -> Q${PB}A${i}is.q'
CHOOSING=
# the same passes with their experts grouped (GROUP=1, section 26.6); tests/qwen4_group.sh holds the kernels where more than 8 tokens take one expert, which a pass of 4 never does
GROUP=1
pwant 0 3 4 pass > "$T/want.txt"; prun "$CHX" "$MODEL" "pass 1" 1; r=$(pnear)
if [ "$r" = ok ]; then echo "ok   grouped experts: a pass of 4 tokens then a step answer what the steps do"; else echo "FAIL a grouped pass then a step: $r"; fail=1; fi
pwant 8 11 7 step > "$T/want.txt"; prun "$CHX" "$MODEL" 8 "pass 1"; r=$(pnear)
if [ "$r" = ok ]; then echo "ok   grouped experts: 8 steps then a pass of tokens 8 to 11"; else echo "FAIL 8 steps then a grouped pass: $r"; fail=1; fi
pmutant "a grouped pass's experts from layer 0's files" model 'resident Q${PB}M${i}eg.q $W/m$i.ex.gu.q4' 'resident Q${PB}M${i}eg.q $W/m0.ex.gu.q4'
pmutant "a grouped pass's chunks all expert 0's" model 'link Q${PB}M${i}gx.ex -> Q${PB}M${i}ed.ex' 'link Q${PB}M${i}gc.ch -> Q${PB}M${i}ed.ex'
GROUP=0
# two sizes in one session (section 27): passes of 8 and, in the phase `tail`, of 4; the 13 tokens as a pass, a tail and a step, and as a tail, a pass and a step (no server asks in
# that order: it holds what a pass starts from after a tail)
PSIZE="PB=8 PBM=2 TB=4"
for GROUP in 0 1; do
  pwant 0 11 12 pass > "$T/want.txt"; prun "$CHX" "$MODEL" "pass 1" "tail 1" 1; r=$(pnear)
  if [ "$r" = ok ]; then echo "ok   GROUP=$GROUP: a pass of 8 tokens, a tail of 4 and a step: the 12 tokens' streams, and the step's streams and logits, are the steps'"; else echo "FAIL GROUP=$GROUP: a pass, a tail and a step: $r"; fail=1; fi
  prun "$CHX" "$MODEL" "tail 1" "pass 1" 1; r=$(pnear)
  if [ "$r" = ok ]; then echo "ok   GROUP=$GROUP: a tail of 4 tokens, a pass of 8 and a step: the steps' too"; else echo "FAIL GROUP=$GROUP: a tail, a pass and a step: $r"; fail=1; fi
done
GROUP=0
tmutant() { # name, a line of the model file, what stands for it in the tail alone (PB 4): a pass, a tail and a step must differ from the steps', and first in the tail
  F="$2" R="$3" awk '{ s = $0; sub(/^ +/, "", s) } s == ENVIRON["F"] { print "if PB == 4"; print ENVIRON["R"]; print "else"; print; print "end"; next } { print }' "$MODEL" > "$T/m.model"
  if cmp -s "$MODEL" "$T/m.model"; then echo "FAIL the mutant's text was not found in the model file: $1"; fail=1; return; fi
  pwant 0 11 12 pass > "$T/want.txt"; prun "$CHX" "$T/m.model" "pass 1" "tail 1" 1; r=$(pnear)
  if [ -s "$T/perr.txt" ]; then echo "FAIL the mutant did not run: $1: $r"; fail=1; return; fi
  at=$(printf '%s' "$r" | sed -n 's/^value \([0-9]*\) .*/\1/p')
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: $1"; fail=1
  elif [ "${at:-0}" -le $((8 * 4 * D)) ] || [ "$at" -gt $((12 * 4 * D)) ]; then echo "FAIL the mutant of the tail does not differ first in the tail: $1: $r"; fail=1
  else echo "ok   the mutant is killed: $1 ($(printf '%s' "$r" | head -c 100))"; fi
}
tmutant "the tail's delta state not shared with the step's" 'share A${i}ds.s Q${PB}A${i}ds.s' 'resident Q${PB}A${i}ds.s $W/a$i.zero_s.f32 $F32'
tmutant "the tail's convolution window not shared" 'share A${i}cv.cs Q${PB}A${i}cv.cs' 'resident Q${PB}A${i}cv.cs $W/a$i.zero_cs.f32 $F32'
tmutant "the tail's PLE window not shared" 'share Pc.cs Q${PB}Pc.cs' 'resident Q${PB}Pc.cs $W/ple.zero.f32 $F32'
tmutant "the tail's keys rotated by the cosines for the sines" 'table Q${PB}A${i}rk.sn $X/sin.f32 $NS $F32 span' 'table Q${PB}A${i}rk.sn $X/cos.f32 $NS $F32 span'
PSIZE=""
cp "$T/want.keep" "$T/want.txt"
# mutants: a kernel or the model file changed by sed, run on the same files; each must be found in the text, must still answer numbers, and must not give the reference's answer
mkdir -p "$T/chx"
mutant() { # name, a kernel's file or `model`, the text, what replaces it
  mkdir -p "$T/chx"; cp tests/chx/*.chx "$T/chx/"; cp "$MODEL" "$T/m.model"
  if [ "$2" = model ]; then sed "s|$3|$4|" "$MODEL" > "$T/m.model"; if cmp -s "$MODEL" "$T/m.model"; then echo "FAIL the mutant's text was not found in the model file: $1"; fail=1; return; fi
  else sed "s|$3|$4|" "tests/chx/$2" > "$T/chx/$2"; if cmp -s "tests/chx/$2" "$T/chx/$2"; then echo "FAIL the mutant's text was not found in $2: $1"; fail=1; return; fi; fi
  run "$T/chx" "$T/m.model"; r=$(near)
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: $1"; fail=1
  elif [ "$(wc -l < "$T/got.txt" | tr -d ' ')" != "$(wc -l < "$T/want.txt" | tr -d ' ')" ] || grep -q '[^0-9e.+-]' "$T/got.txt"; then echo "FAIL the mutant did not run: $1: $(head -c 200 "$T/got.txt" | tr '\n' ' ')"; fail=1
  else echo "ok   the mutant is killed: $1 ($r)"; fi
}
mutant "the indexer's queries not rotated" model 'link A${i}ir.y -> A${i}is.q' 'link A${i}in.y -> A${i}is.q'
mutant "the indexer's group keys without their norm weights" model 'resident A${i}gk.nw $W/a$i.fa.ikn.f32' 'resident A${i}gk.nw $W/a$i.fa.iqn.f32'
mutant "the indexer's group keys of 3 rows" group_key4.chx 'let s3 = s2 + f' 'let s3 = s2 + (f * 0.0)'
mutant "the indexer takes the first group besides the best" model 'choose A${i}gv.ix by A${i}is.s $ITOP 0 0 index group 4' 'choose A${i}gv.ix by A${i}is.s $ITOP 1 0 index group 4'
mutant "layer 1 reads the streams before the PLE" model 'link Pl.y -> $dst' 'link M0out.ho -> $dst'
mutant "the PLE's gate without its sign" ple_gate.chx 'let sg = sq \* sn' 'let sg = sq + (sn * 0.0)'
mutant "the PLE's gate without its square root" ple_gate.chx 'let sq = mx \* rs' 'let sq = mx + (rs * 0.0)'
mutant "the PLE's gate not divided by the root of the width" model 'r=$PR' 'r=1.0'
mutant "the PLE's convolution on the three steps before" conv_step_d3.chx 'let b  = &r3 \* w1' 'let b  = \&r7 * w1'
mutant "the PLE's convolution not carried" model 'carry Pc.ns -> Pc.cs' '# not carried'
mutant "the PLE without its convolution" add3.chx 'store ab + ct' 'store ab + (ct * 0.0)'
mutant "the PLE's key norm weights for its query" model 'resident Pq.w $W/ple.nq.f32' 'resident Pq.w $W/ple.nk.f32'
mutant "layer 0's mixed row where the PLE's value is read" model 'link Pv.y -> Pg.v' 'link H0m.y -> Pg.v'
mutant "the head reads the streams before the last layer" model 'link M${NL - 1}out.ho -> H${2 \* NL}n.x' 'link M${NL - 2}out.ho -> H${2 * NL}n.x'
mutant "a layer's MLP returns to the streams before its attention's return" model 'link A${i}out.ho -> M${i}out.h' 'use streams("M${i}out.h", i)'
mutant "layer 0's files for every layer's router" model 'resident M${i}rt.w $W/m$i.route.f32' 'resident M${i}rt.w $W/m0.route.f32'
# the step that generates (section 13): `drive` between the tokens of a session with GEN=1, its requests the session's input and the session's answers (an id and, with ANS=1,
# the V logits) its own, through a pipe with a name; from the first NP ids for NN more. awk, teacher-forced on the ids that came out, must have every answered id as the first
# of its largest logits, by a margin, and the logits themselves.
NP=4; NN=4; PROMPT="60 2 $EOS 33"
GEXTRA=""; DRV=drive; DPB=""
mkdir "$T/gx" "$T/g" "$T/g/txt"
"$H" tables "$T" "$T/m" 64 64 "$T/gx" > /dev/null 2> "$T/err.txt" || { echo "FAIL tables for the step that generates: $(head -c 300 "$T/err.txt")"; fail=1; }
gen() { # the kernels' directory, the model file: the new ids into $T/new.txt, every answer into $T/ans.txt, a value a line into $T/got.txt
  rm -f "$T/pipe" "$T/new.txt" "$T/drc"; mkfifo "$T/pipe"
  # shellcheck disable=SC2086
  { "$H" $DRV "$T" "$T/m" $DPB $NN "$T/new.txt" $PROMPT < "$T/pipe" 2> "$T/derr.txt" || echo "$?" > "$T/drc"; } \
    | "$B" "$2" CHX="$1" W="$T/w" X="$T/gx" D=$D MD=$MD NE=$NE EH=$EH K=$K NK=$NK NQ=$NQ NKV=$NKV QD=$QD SC=0.125 IXH=$IXH IXD=$IXD ITOP=$ITOP ITS=16 ISC=0.17677669529663687 NL=$NL PE=$PE PR=0.125 V=$V NS=64 T=64 BN=16 GEN=1 AG=1 ANS=1 $GEXTRA 2> "$T/serr.txt" \
    | tee "$T/ans.txt" > "$T/pipe" || true
  head -c 400000 "$T/ans.txt" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/got.txt" || true
}
gnear() { # the answers against $T/gwant.txt, and the new ids against the answers: ok, or what differs
  if [ -s "$T/serr.txt" ]; then echo "the session: $(head -c 200 "$T/serr.txt")"; return; fi
  if [ -f "$T/drc" ]; then echo "drive: $(head -c 200 "$T/derr.txt")"; return; fi
  if [ "$(cat "$T/new.txt" 2> /dev/null)" != "$(awk -v np=$NP 'NR >= np { printf "%s%d", (NR > np ? " " : ""), $1 }' "$T/ans.txt")" ]; then echo "the new ids are \`$(cat "$T/new.txt" 2> /dev/null)\`, not the answers'"; return; fi
  paste "$T/got.txt" "$T/gwant.txt" | awk -v n="$(wc -l < "$T/gwant.txt")" -v W=$((1 + V)) 'NF != 2 { bad = "a line of " NF " fields: " $0; exit } { d = $1 - $2; if (d < 0) d = -d; s = ($2 < 0 ? -$2 : $2); if (s < 1) s = 1; if (d > 1e-4 * s) { bad = "value " NR " (step " int((NR - 1) / W) "): " $1 ", wanted " $2; exit } } END { if (bad != "") print bad; else if (NR != n) print NR " values, wanted " n; else print "ok" }'
}
gen "$CHX" "$MODEL"
NEW=$(cat "$T/new.txt" 2> /dev/null || true)
if [ -n "$NEW" ] && [ ! -f "$T/drc" ]; then
  toy "$PROMPT $NEW" "$T/g"
  # a step's answer as awk has it: the first of its largest logits, then the logits; margin.txt: the smallest distance of a largest logit to the next
  awk -v W=$((4 * D + V)) -v D4=$((4 * D)) -v last=$(($(echo "$PROMPT $NEW" | wc -w) - 1)) '{ c = (NR - 1) % W; s = int((NR - 1) / W) } s < last && c >= D4 { l[c - D4] = $1 }
    s < last && c == W - 1 { b = 0; for (j = 1; j < W - D4; j++) if (l[j] > l[b]) b = j; m = 1e9; for (j = 0; j < W - D4; j++) if (j != b && l[b] - l[j] < m) m = l[b] - l[j]; if (mm == "" || m < mm) mm = m
      print b; for (j = 0; j < W - D4; j++) print l[j] } END { printf "%.6g\n", mm > "'"$T"'/margin.txt" }' "$T/g/want.txt" > "$T/gwant.txt"
  r=$(gnear)
  if [ "$r" = ok ] && awk '{ exit !($1 > 1e-3) }' "$T/margin.txt"; then echo "ok   the step that generates: from $NP ids, one of them the end token, the new ids $NEW; every answered id awk's arg max (by $(cat "$T/margin.txt") at least) and the $V logits of each step as awk has them"
  else echo "FAIL the step that generates: $r (the margin $(cat "$T/margin.txt"))"; fail=1; fi
  if [ "$(echo "$NEW" | tr ' ' '\n' | sort -u | wc -l | tr -d ' ')" -ge 2 ]; then echo "ok   the new ids are not one id"; else echo "FAIL the new ids are one id ($NEW): the toy says little of the id fed back"; fail=1; fi
else echo "FAIL the step that generates: no new ids. drive: $(head -c 300 "$T/derr.txt") the session: $(head -c 300 "$T/serr.txt")"; fail=1; fi
# the sampler's candidates (section 15, CAND=1): the same run with the gather. The toy's vocabulary is one chunk of 64, so what is held here is the wiring: every step
# answers its id, the chunk's base (its first id less one: -1), the 64 candidates, which are the logits, bit for bit, and then the logits as before. Which chunks are
# gathered of many is the kernels' own tests' (docs/kolibri.md section 14) and, on the real model, by hand.
cp "$T/ans.txt" "$T/ans0.txt" 2> /dev/null || true
cnear() { # the answers of a run with candidates against the run without: ok, or what differs
  if [ -s "$T/serr.txt" ]; then echo "the session: $(head -c 200 "$T/serr.txt")"; return; fi
  if [ -f "$T/drc" ]; then echo "drive: $(head -c 200 "$T/derr.txt")"; return; fi
  r=$(awk -v V=$V 'NF != 2 + 2 * V { print "a line of " NF " numbers, wanted " 2 + 2 * V; exit } $2 != -1 { print "the base is " $2; exit } { for (j = 1; j <= V; j++) if ($(2 + j) != $(2 + V + j)) { print "candidate " j - 1 " of step " NR - 1 " is " $(2 + j) ", its logit " $(2 + V + j); exit } }' "$T/ans.txt")
  if [ -n "$r" ]; then echo "$r"; return; fi
  if [ "$(awk -v V=$V '{ printf "%s", $1; for (j = 3 + V; j <= NF; j++) printf " %s", $j; print "" }' "$T/ans.txt")" != "$(sed 's/ *$//' "$T/ans0.txt")" ]; then echo "the ids and the logits are not the run's without candidates"; return; fi
  if [ "$(wc -l < "$T/ans.txt")" -lt $NP ]; then echo "fewer answers than the prompt's ids"; return; fi
  echo ok
}
GEXTRA="CAND=1 KC=1 CB=1 GB=1"; gen "$CHX" "$MODEL"; r=$(cnear)
if [ "$r" = ok ]; then echo "ok   with CAND=1 every step also answers its chunk's base and the 64 candidates, which are its logits, and the ids are the same"; else echo "FAIL the candidates: $r"; fail=1; fi
cp tests/chx/*.chx "$T/chx/" 2> /dev/null; sed 's|link head.y -> cg.l|link cand.c -> cg.l|' "$MODEL" > "$T/m.model"
if cmp -s "$MODEL" "$T/m.model"; then echo "FAIL the mutant's text was not found in the model file: the candidates from the arg max's ranks"; fail=1; else
  gen "$CHX" "$T/m.model"; r=$(cnear)
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: the candidates from the arg max's ranks"; fail=1; else echo "ok   the mutant is killed: the candidates from the arg max's ranks ($(printf '%s' "$r" | head -c 100))"; fi
fi
GEXTRA=""
gmutant() { # name, a kernel's file or `model`, the text, what replaces it
  mkdir -p "$T/chx"; cp tests/chx/*.chx "$T/chx/"; cp "$MODEL" "$T/m.model"
  if [ "$2" = model ]; then sed "s|$3|$4|" "$MODEL" > "$T/m.model"; if cmp -s "$MODEL" "$T/m.model"; then echo "FAIL the mutant's text was not found in the model file: $1"; fail=1; return; fi
  else sed "s|$3|$4|" "tests/chx/$2" > "$T/chx/$2"; if cmp -s "tests/chx/$2" "$T/chx/$2"; then echo "FAIL the mutant's text was not found in $2: $1"; fail=1; return; fi; fi
  gen "$T/chx" "$T/m.model"; r=$(gnear)
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: $1"; fail=1
  elif [ -s "$T/serr.txt" ] || [ ! -s "$T/ans.txt" ]; then echo "FAIL the mutant did not run: $1: $(head -c 200 "$T/serr.txt")"; fail=1
  else echo "ok   the mutant is killed: $1 ($(printf '%s' "$r" | head -c 120))"; fi
}
# the experts picked in the kernels (section 16, P1): the files are the generator's, and four mutants of them
mkdir "$T/gen"; sh scripts/gen-qwen4-kernels.sh "$T/gen"; genbad=""
for f in "$T"/gen/*.chx; do cmp -s "$f" "tests/chx/$(basename "$f")" || genbad="$genbad $(basename "$f")"; done
if [ -z "$genbad" ] && [ "$(ls "$T/gen" | wc -l | tr -d ' ')" = 4 ]; then echo "ok   the 4 kernels of scripts/gen-qwen4-kernels.sh are the files in tests/chx"; else echo "FAIL tests/chx is not what scripts/gen-qwen4-kernels.sh writes:$genbad"; fail=1; fi
gmutant "every expert's gate and up from slot 0's choice" expert8_gu_fp4.chx 'from sel\[3\]' 'from sel[0]'
gmutant "an expert's up rows where its gate rows are" expert8_gu_fp4.chx 'let d2 = load q\[p2 \* 2 \* n + n + i' 'let d2 = load q[p2 * 2 * n + 0 + i'
gmutant "an expert's down product from slot 0's choice" expert8_down_fp4.chx 'pick p5 under ne from sel\[5\]' 'pick p5 under ne from sel[0]'
gmutant "slot 1's down product weighed by slot 0's weight" expert8_down_fp4.chx 'load wt\[1, 0' 'load wt[0, 0'
gmutant "MXFP8's codes read as signed bytes" matvec_mx8_rows.chx 'dequant_mx8 q s g 32' 'dequant_i8 q s g 32'
gmutant "the embedding in the first stream alone" emb_streams.chx 'store b -> y\[i, 0\]' 'store b -> y[0, 0]'
gmutant "the PLE's value from layer 0's mixed row and not the request's rows" model 'link pe.y -> Pv.x' 'link H0m.y -> Pv.x'
gmutant "the PLE's key from layer 0's mixed row and not the request's rows" model 'link pe.y -> Pk.x' 'link H0m.y -> Pk.x'
gmutant "the id from 1" model 'v1=$V' 'v1=${V + 1}'
gmutant "the id from the logits and not the ranks" model 'link cand.c -> smx2.l' 'link head.y -> smx2.l'
gmutant "the ranks growing with the column" model 'resident cand.rk $W/rank.f32' 'resident cand.rk $W/m0.ar.f32'
# a prompt through a pass (section 17, P4c): PASS=1 with PB=4 and a prompt of 6 ids, the end token inside the pass. `drive-pass 4` sends ids 0 to 3 as one request `pass 1`,
# their ids and n-gram rows, then steps; `drive` the same session all steps. The new ids must be the same, and every step's answer after the pass the steps' within 1e-4.
NP=6; PROMPT="60 2 $EOS 33 9 5"; GEXTRA="PASS=1 PB=4 PBM=2"; SIZES=4
pgen() { # the kernels' directory, the model file: ok, or what differs. SIZES are the tokens of the requests before the steps, DPB (from SIZES) what drive-pass is told
  DRV=drive; DPB=""; gen "$CHX" "$MODEL"; cp "$T/ans.txt" "$T/pans_s.txt"; cp "$T/new.txt" "$T/pnew_s.txt" 2> /dev/null || : > "$T/pnew_s.txt"
  if [ -s "$T/serr.txt" ] || [ -f "$T/drc" ]; then echo "the steps: $(head -c 200 "$T/serr.txt") $(head -c 200 "$T/derr.txt")"; return; fi
  DRV=drive-pass; DPB=$(echo "$SIZES" | tr " " ","); gen "$1" "$2"; DRV=drive; DPB=""
  if [ -s "$T/serr.txt" ] || [ -f "$T/drc" ]; then echo "the pass: $(head -c 200 "$T/serr.txt") $(head -c 200 "$T/derr.txt")"; return; fi
  lines=0; ran=0
  for s in $SIZES; do
    lines=$((lines + 1)); ran=$((ran + s)); nums=$(sed -n "${lines}p" "$T/ans.txt" | wc -w | tr -d ' ')
    if [ "$nums" != $((s * 4 * D)) ]; then echo "request $lines answered $nums numbers, not its $s tokens' streams"; return; fi
  done
  if [ "$(cat "$T/new.txt" 2> /dev/null)" != "$(cat "$T/pnew_s.txt")" ]; then echo "the new ids \`$(cat "$T/new.txt" 2> /dev/null)\`, the steps' \`$(cat "$T/pnew_s.txt")\`"; return; fi
  tail -n +$((lines + 1)) "$T/ans.txt" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/got.txt"; tail -n +$((ran + 1)) "$T/pans_s.txt" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/pw.txt"
  paste "$T/got.txt" "$T/pw.txt" | awk -v n="$(wc -l < "$T/pw.txt")" 'NF != 2 { bad = "a line of " NF " fields"; exit } { d = $1 - $2; if (d < 0) d = -d; s = ($2 < 0 ? -$2 : $2); if (s < 1) s = 1; if (d > 1e-4 * s) { bad = "value " NR ": " $1 ", wanted " $2; exit } } END { if (bad != "") print bad; else if (NR != n || n == 0) print NR " values, wanted " n; else print "ok" }'
}
r=$(pgen "$CHX" "$MODEL")
if [ "$r" = ok ]; then echo "ok   a prompt of $NP ids through a pass of 4 and two steps: the new ids $(cat "$T/new.txt") and every step's id and logits are the steps'"; else echo "FAIL a prompt through a pass: $r"; fail=1; fi
# the embedding's rows picked in one launch (section 22.2, P8a): a mutant of the kernel or of the model file, each `name|file or model|text|what replaces it`
for mu in "every token of a pass takes token 0's embedding row|emb_pick_rows.chx|from ids\[b\]|from ids[0]" "a token's four streams all stored in its first row|emb_pick_rows.chx|y\[s \* b + i, 0\]|y[s * b, 0]" \
  "the pass's PLE value from the embedding rows and not the request's rows|model|link Q\${PB}pe.y -> Q\${PB}Pv.x|link Q\${PB}cur.y -> Q\${PB}Pv.x"; do
  name=${mu%%|*}; rest=${mu#*|}; file=${rest%%|*}; rest=${rest#*|}; from=${rest%%|*}; to=${rest#*|}
  mkdir -p "$T/chx"; cp tests/chx/*.chx "$T/chx/"; cp "$MODEL" "$T/m.model"
  if [ "$file" = model ]; then sed "s|$from|$to|" "$MODEL" > "$T/m.model"; was=$MODEL; now=$T/m.model; else sed "s|$from|$to|" "tests/chx/$file" > "$T/chx/$file"; was=tests/chx/$file; now=$T/chx/$file; fi
  if cmp -s "$was" "$now"; then echo "FAIL the mutant's text was not found in $file: $name"; fail=1; continue; fi
  r=$(pgen "$T/chx" "$T/m.model")
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: $name"; fail=1; else echo "ok   the mutant is killed: $name ($(printf '%s' "$r" | head -c 100))"; fi
done
# and through both sizes (section 27): `drive-pass 8,4` on 14 ids, an end token inside the pass and one inside the tail, then two steps
NP=14; PROMPT="60 2 $EOS 33 9 5 17 42 23 $EOS 31 7 50 12"; SIZES="8 4"
for GROUP in 0 1; do
  GEXTRA="PASS=1 PB=8 PBM=2 TB=4 GROUP=$GROUP"; r=$(pgen "$CHX" "$MODEL")
  if [ "$r" = ok ]; then echo "ok   GROUP=$GROUP: a prompt of $NP ids through a pass of 8, a tail of 4 and two steps: the new ids $(cat "$T/new.txt") and every step's id and logits are the steps'"; else echo "FAIL GROUP=$GROUP: a prompt through a pass and a tail: $r"; fail=1; fi
done
GROUP=0; NP=4; PROMPT="60 2 $EOS 33"; GEXTRA=""
# the refusals of `layers`, `run` and `drive`
refuse() { # name, rule, status, the command
  name=$1; rule=$2; want=$3; shift 3
  status=0; "$@" > "$T/out.txt" 2> "$T/err.txt" || status=$?
  if [ "$status" -eq "$want" ] && grep -q "^error\[$rule\]" "$T/err.txt"; then echo "ok   refused ($rule): $name"; else echo "FAIL $name: status $status, wanted $want and error[$rule]: $(head -c 300 "$T/err.txt")"; fail=1; fi
}
mkdir "$T/r"
refuse "layers into a directory that is not there" qwen4-write 1 "$H" layers "$T" "$T/m" "$T/nowhere"
manifest c1 "" "" "" > "$T/mb"
refuse "a config.json with no num_hidden_layers" qwen4-config 1 "$H" layers "$T" "$T/mb" "$T/r"
manifest c2 "" "" "" > "$T/mb"
refuse "a vocabulary of 60" qwen4-config 1 "$H" layers "$T" "$T/mb" "$T/r"
manifest c0 "" lm_head "" > "$T/mb"
refuse "a head of half the rows" qwen4-tensor 1 "$H" layers "$T" "$T/mb" "$T/r"
manifest c0 "" "" "ple.key_proj" > "$T/mb"
refuse "two layers with a PLE" qwen4-config 1 "$H" layers "$T" "$T/mb" "$T/r"
manifest c0 "hyper_connection_mixer.hc_norm" "" "" > "$T/mb"
refuse "a store with no mixer" qwen4-store 1 "$H" layers "$T" "$T/mb" "$T/r"
refuse "an id that is not a number" qwen4-usage 2 "$H" run "$T" "$T/m" 64 "$T/r" 9 x
refuse "no id" qwen4-usage 2 "$H" run "$T" "$T/m" 64 "$T/r"
refuse "an id past the vocabulary" qwen4-table 1 "$H" run "$T" "$T/m" 64 "$T/r" 9 $V
refuse "a run of 100 positions" qwen4-table 1 "$H" run "$T" "$T/m" 100 "$T/r" 9
refuse "a run into a directory that is not there" qwen4-write 1 "$H" run "$T" "$T/m" 64 "$T/nowhere" 9
manifest c3 "" "" "" > "$T/mb"
refuse "n-grams of two tokens" qwen4-config 1 "$H" run "$T" "$T/mb" 64 "$T/r" 9
manifest c0 "" ngram_heads_vocab_sizes "" > "$T/mb"
refuse "an n-gram head of size 0" qwen4-tensor 1 "$H" run "$T" "$T/mb" 64 "$T/r" 9 5 17
manifest c0 "shard_" "" "" > "$T/mb"
refuse "a store with no shards" qwen4-store 1 "$H" run "$T" "$T/mb" 64 "$T/r" 9
manifest c0 "embed_tokens" "" "" > "$T/mb"
refuse "a store with no embedding" qwen4-store 1 "$H" run "$T" "$T/mb" 64 "$T/r" 9
refuse "drive with no id" qwen4-usage 2 "$H" drive "$T" "$T/m" 3 "$T/r/new.txt"
refuse "drive for a count that is not a number" qwen4-usage 2 "$H" drive "$T" "$T/m" x "$T/r/new.txt" 9
refuse "drive for no new id" qwen4-drive 1 "$H" drive "$T" "$T/m" 0 "$T/r/new.txt" 9
refuse "drive from an id past the vocabulary" qwen4-table 1 "$H" drive "$T" "$T/m" 3 "$T/r/new.txt" 9 $V
manifest c0 "layers.1.ple." "" "" > "$T/mb"
refuse "drive on a store with no PLE" qwen4-store 1 "$H" drive "$T" "$T/mb" 3 "$T/r/new.txt" 9
refuse "a pass of one token" qwen4-drive 1 "$H" drive-pass "$T" "$T/m" 1 3 "$T/r/new.txt" 9 5
refuse "a pass size that is not a number" qwen4-usage 2 "$H" drive-pass "$T" "$T/m" x 3 "$T/r/new.txt" 9 5
refuse "a tail size that is not a number" qwen4-usage 2 "$H" drive-pass "$T" "$T/m" 8,x 3 "$T/r/new.txt" 9 5
refuse "a comma and no tail size" qwen4-usage 2 "$H" drive-pass "$T" "$T/m" 8, 3 "$T/r/new.txt" 9 5
refuse "a tail of one token" qwen4-drive 1 "$H" drive-pass "$T" "$T/m" 8,1 3 "$T/r/new.txt" 9 5
refuse "a tail as long as the pass" qwen4-drive 1 "$H" drive-pass "$T" "$T/m" 8,8 3 "$T/r/new.txt" 9 5
refuse "a tail and no pass" qwen4-drive 1 "$H" drive-pass "$T" "$T/m" 0,4 3 "$T/r/new.txt" 9 5
answered() { printf '%s' "$1" | "$H" drive "$T" "$T/m" 3 "$T/r/new.txt" 9; }
refuse "a session that answers nothing" qwen4-session 1 answered ""
refuse "a session that answers a word" qwen4-session 1 answered "x
"
refuse "a session that answers a fraction" qwen4-session 1 answered "1.5e0
"
if grep -q "answer to step 0 does not start with an id" "$T/err.txt"; then echo "ok   and it is the fraction that is refused, not the step after it"; else echo "FAIL a fraction as an answer: $(head -c 200 "$T/err.txt")"; fail=1; fi
refuse "a session that answers the vocabulary's size" qwen4-session 1 answered "6.4e1
"
if grep -q "answer to step 0 does not start with an id" "$T/err.txt"; then echo "ok   and it is the answer that is refused, not the step after it"; else echo "FAIL the vocabulary's size as an answer: $(head -c 200 "$T/err.txt")"; fail=1; fi
refuse "a session whose answer has no end" qwen4-session 1 answered "7e0"
# drive's own count, with answers that no model gave: it stops at the end token, which it does not run, and at the count asked
if printf '7e0\n%se0\n9e0\n' "$EOS" | "$H" drive "$T" "$T/m" 3 "$T/r/ends.txt" 9 > "$T/req.txt" 2> "$T/err.txt" && [ "$(cat "$T/r/ends.txt")" = "7 $EOS" ] \
  && [ "$(awk '{ printf "%s %s %d;", $1, $2, NF }' "$T/req.txt")" = "1 9 $((2 + PE));1 7 $((2 + PE));" ]; then echo "ok   drive stops at the end token: two requests, of an id and $PE values each, and the two new ids"
else echo "FAIL drive at the end token: $(cat "$T/r/ends.txt" 2> /dev/null) $(awk '{ printf "%s %s %d;", $1, $2, NF }' "$T/req.txt") $(head -c 200 "$T/err.txt")"; fail=1; fi
if printf '7e0\n8e0\n9e0\n1e1\n' | "$H" drive "$T" "$T/m" 3 "$T/r/count.txt" 9 > "$T/req.txt" 2> "$T/err.txt" && [ "$(cat "$T/r/count.txt")" = "7 8 9" ] \
  && [ "$(awk '{ printf "%s %s %d;", $1, $2, NF }' "$T/req.txt")" = "1 9 $((2 + PE));1 7 $((2 + PE));1 8 $((2 + PE));" ]; then echo "ok   drive stops at the count asked: three requests and three new ids, the last not run"
else echo "FAIL drive at its count: $(cat "$T/r/count.txt" 2> /dev/null) $(awk '{ printf "%s %s %d;", $1, $2, NF }' "$T/req.txt") $(head -c 200 "$T/err.txt")"; fail=1; fi
if [ ! -e "$T/r/new.txt" ]; then echo "ok   a drive that was refused wrote no ids"; else echo "FAIL a refused drive wrote $T/r/new.txt"; fail=1; fi
[ "$fail" -eq 0 ] && echo "qwen4_step: ok"
exit $fail
