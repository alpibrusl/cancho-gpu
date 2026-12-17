#!/bin/sh
# tests/qwen4_group.sh [session binary] -- a pass's experts grouped (docs/qwen4.md section 26.6): on the CPU session (the gate) or, given its binary, on the Metal session (by hand), the
# eight kernels after a router's logits for 32 tokens and 64 experts. The places and the chunks' experts are awk's own arrangement of the choices, exactly; each token's row is what
# expert8_gu_fp4_b.chx and expert8_down_fp4_b.chx answer for that token, to 1e-5 of the largest value. Two sets of choices: spread over the experts; and one where experts are taken by
# 8, 9, 16, 24 and all 32 tokens, the edges of a chunk. The chunks past the end leave their rows untouched (docs/qwen4-experts.md section 34). Then mutants, each of which must run
# and answer something else.
set -u
cd "$(dirname "$0")/.."
B="${1:-build/cancho-gpu-session}"
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'st=$?; rm -rf "$T"; exit $st' EXIT
fail=0
CHX=$(pwd)/tests/chx
R=32; NE=64; D=64; EH=32; GC=96
ints() { awk -v n="$1" -v a="$2" -v b="$3" -v m="$4" -v lo="$5" 'BEGIN { for (i = 0; i < n; i++) printf "%d ", lo + (i * a + int(i / 7) * b + int(i / 64) * 11) % m; print "" }'; }
awk -v n=$NE 'BEGIN { for (i = 0; i < n; i++) printf "%d ", i; print "" }' > "$T/ar.txt"; echo "0 1 2 3 4 5 6 7" > "$T/sl.txt"
awk -v n=$D 'BEGIN { for (i = 0; i < n; i++) printf "0 "; print "" }' > "$T/zero.txt"
awk -v n=$((R * D)) 'BEGIN { for (i = 0; i < n; i++) printf "%s ", ((i * 37 + int(i / 64) * 13) % 41 - 20) / 16; print "" }' > "$T/x.txt"
ints $((NE * 2 * EH * D / 2)) 43 29 256 -128 > "$T/gq.txt"; ints $((NE * 2 * EH * D / 16)) 5 3 24 36 > "$T/gs.txt"; awk -v n=$((NE * 2 * EH)) 'BEGIN { for (i = 0; i < n; i++) printf "%s ", (8 + i * 7 % 23) / 16; print "" }' > "$T/gg.txt"
ints $((NE * D * EH / 2)) 59 31 256 -128 > "$T/dq.txt"; ints $((NE * D * EH / 16)) 7 5 24 36 > "$T/ds.txt"; awk -v n=$((NE * D)) 'BEGIN { for (i = 0; i < n; i++) printf "%s ", (8 + i * 5 % 19) / 16; print "" }' > "$T/dg.txt"
# the choices, a token a line, and logits whose 8 largest they are, in that order
awk -v r=$R -v n=$NE 'BEGIN { for (t = 0; t < r; t++) { s = ""; delete u; for (i = 0; i < 8; i++) { e = (t * 13 + i * i * 5 + i * 7) % n; while (e in u) e = (e + 1) % n; u[e] = 1; s = s e " " } print s } }' > "$T/spread.sel"
# expert 63 takes all 32 tokens, 0 takes 8, 1 takes 9, 2 takes 16, 5 takes 24; the rest of a token's slots go to experts of its own
awk -v r=$R 'BEGIN { for (t = 0; t < r; t++) { s = "63 "; c = 1; if (t < 8) { s = s "0 "; c++ } if (t >= 3 && t < 12) { s = s "1 "; c++ } if (t % 2) { s = s "2 "; c++ } if (t % 4) { s = "5 " s; c++ } for (i = 0; c < 8; i++) { s = s (8 + (t * 8 + i) % 55) " "; c++ } print s } }' > "$T/edges.sel"
session() { # the choices' name, the kernels' directory
  awk -v n=$NE '{ for (e = 0; e < n; e++) l[e] = -3 - (e * 7 % n) / 64; for (i = 1; i <= 8; i++) l[$i] = 2 - i / 8; for (e = 0; e < n; e++) printf "%s ", l[e] } END { print "" }' "$T/$1.sel" > "$T/lg.txt"
  { echo "program rk $2/moe_rank_b.chx r=$R nq=1"; echo "resident rk.yc $T/lg.txt"; echo "resident rk.yr $T/lg.txt"; echo "resident rk.ic $T/ar.txt"; echo "resident rk.ir $T/ar.txt"
    echo "program pk $2/moe_soft_b.chx r=$R n=$NE k=8"; echo "link rk.cnt -> pk.cnt"; echo "resident pk.lg $T/lg.txt"; echo "resident pk.ar $T/ar.txt"; echo "resident pk.sl $T/sl.txt"
    b=0; while [ $b -lt $R ]; do
      echo "program g$b $CHX/expert8_gu_fp4_b.chx r=$R b=$b n=$EH k=$D ne=$NE"; echo "resident g$b.x $T/x.txt"; echo "resident g$b.q $T/gq.txt"; echo "resident g$b.s $T/gs.txt"; echo "resident g$b.g $T/gg.txt"; echo "link pk.idx -> g$b.sel"
      echo "program d$b $CHX/expert8_down_fp4_b.chx r=$R b=$b n=$D k=$EH ne=$NE"; echo "link g$b.y -> d$b.a"; echo "resident d$b.q $T/dq.txt"; echo "resident d$b.s $T/ds.txt"; echo "resident d$b.g $T/dg.txt"; echo "link pk.wt -> d$b.wt"; echo "resident d$b.m $T/zero.txt"; echo "link pk.idx -> d$b.sel"
      b=$((b + 1)); done
    echo "program gc $2/moe_group_chunks.chx r=$R n=$NE"; echo "link rk.cnt -> gc.cnt"; echo "resident gc.ar $T/ar.txt"
    echo "program gf $2/moe_group_first.chx n=$NE"; echo "link gc.ch -> gf.ch"; echo "resident gf.ar $T/ar.txt"
    echo "program gx $2/moe_group_expert.chx c16=$((GC / 16)) n=$NE"; echo "link gf.end -> gx.end"; echo "resident gx.ar $T/ar.txt"; echo "resident gx.ac $T/ar.txt"
    echo "program gp $2/moe_group_place.chx r=$R n=$NE"; echo "link pk.idx -> gp.sel"; echo "link rk.cnt -> gp.cnt"; echo "link gf.fst -> gp.fst"; echo "resident gp.ar $T/ar.txt"
    echo "program gr $2/moe_group_rows.chx r=$R c=$GC n=$D"; echo "link gp.pl -> gr.pl"; echo "resident gr.x $T/x.txt"
    echo "program eg $2/expert_gu_grp.chx c=$GC n=$EH k=$D ne=$NE"; echo "link gr.y -> eg.x"; echo "resident eg.q $T/gq.txt"; echo "resident eg.s $T/gs.txt"; echo "resident eg.g $T/gg.txt"; echo "link gx.ex -> eg.ex"
    echo "program ed $2/expert_down_grp.chx c=$GC n=$D k=$EH ne=$NE"; echo "link eg.y -> ed.x"; echo "resident ed.q $T/dq.txt"; echo "resident ed.s $T/ds.txt"; echo "resident ed.g $T/dg.txt"; echo "link gx.ex -> ed.ex"
    echo "program ec $2/moe_ungroup.chx r=$R c=$GC n=$D bn=$EH"; echo "link gp.pl -> ec.pl"; echo "link pk.wt -> ec.wt"; echo "link ed.y -> ec.y"
    echo "steps"; echo "answer pk.idx"; echo "answer gp.pl"; echo "answer gx.ex"; echo "answer ec.o"; b=0; while [ $b -lt $R ]; do echo "answer d$b.mo"; b=$((b + 1)); done; } > "$T/s.session"
  echo 1 | "$B" "$T/s.session" 2> "$T/err.txt" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/got.txt"
}
verdict() { # the choices' name: ok, or the first thing that differs
  awk -v R=$R -v NE=$NE -v D=$D -v GC=$GC 'NR == FNR { for (i = 1; i <= 8; i++) { s[(FNR - 1) * 8 + i - 1] = $i; n[$i]++ } next } { a[m++] = $1 }
    END { if (m != 16 * R + GC + 2 * R * D) { print "no answer: " m " values"; exit }
      for (c = 0; c < 8 * R; c++) if (a[c] + 0 != s[c] + 0) { print "no answer: the router chose " a[c] " where the case has " s[c]; exit }
      f = 0; for (e = 0; e < NE; e++) { first[e] = f; h = int((n[e] + 7) / 8); for (j = 0; j < h; j++) ex[f + j] = e; f += h }
      for (c = 0; c < 8 * R; c++) { w = 8 * first[s[c]] + seen[s[c]]++; if (a[8 * R + c] + 0 != w) { print "the place of choice " c " is " a[8 * R + c] ", not " w; exit } }
      for (j = 0; j < f; j++) if (a[16 * R + j] + 0 != ex[j]) { print "chunk " j " is expert " a[16 * R + j] ", not " ex[j]; exit }
      o = 16 * R + GC; for (i = 0; i < R * D; i++) { v = a[o + R * D + i]; if (v < 0) v = -v; if (v > p) p = v; x = a[o + i] - a[o + R * D + i]; if (x < 0) x = -x; if (x > d) { d = x; at = i } }
      if (p > 0 && d <= 0.00001 * p) print "ok"; else print "token " int(at / D) " differs by " d " of " p }' "$T/$1.sel" "$T/got.txt"
}
for c in spread edges; do
  session $c "$CHX"; r=$(verdict $c)
  if [ "$r" = ok ]; then echo "ok   $c: the choices' places, the chunks' experts and each token's row"; else echo "FAIL $c: $r $(head -c 300 "$T/err.txt")"; fail=1; fi
done
# the chunks past the end (docs/qwen4-experts.md section 34, P10): moe_group_expert names them NE, and the grouped products, `else skip`, leave their rows as they were, zeros on
# this session. Their own rows given, every one not zero (in the pass above a chunk past the end has rows of zeros, whose products are zeros anyway), so a chunk that ran shows.
awk -v n=$((GC * 8 * D)) 'BEGIN { for (i = 0; i < n; i++) printf "%s ", 0.25 + (i * 7 % 13) / 16; print "" }' > "$T/xg.txt"
awk -v n=$((GC * 8 * EH)) 'BEGIN { for (i = 0; i < n; i++) printf "%s ", 0.25 + (i * 5 % 11) / 16; print "" }' > "$T/xd.txt"
skipped() { # the kernels' directory: ok, or the first thing that differs
  awk -v n=$NE '{ for (e = 0; e < n; e++) l[e] = -3 - (e * 7 % n) / 64; for (i = 1; i <= 8; i++) l[$i] = 2 - i / 8; for (e = 0; e < n; e++) printf "%s ", l[e] } END { print "" }' "$T/edges.sel" > "$T/lg.txt"
  { echo "program rk $1/moe_rank_b.chx r=$R nq=1"; echo "resident rk.yc $T/lg.txt"; echo "resident rk.yr $T/lg.txt"; echo "resident rk.ic $T/ar.txt"; echo "resident rk.ir $T/ar.txt"
    echo "program gc $1/moe_group_chunks.chx r=$R n=$NE"; echo "link rk.cnt -> gc.cnt"; echo "resident gc.ar $T/ar.txt"
    echo "program gf $1/moe_group_first.chx n=$NE"; echo "link gc.ch -> gf.ch"; echo "resident gf.ar $T/ar.txt"
    echo "program gx $1/moe_group_expert.chx c16=$((GC / 16)) n=$NE"; echo "link gf.end -> gx.end"; echo "resident gx.ar $T/ar.txt"; echo "resident gx.ac $T/ar.txt"
    echo "program eg $1/expert_gu_grp.chx c=$GC n=$EH k=$D ne=$NE"; echo "resident eg.x $T/xg.txt"; echo "resident eg.q $T/gq.txt"; echo "resident eg.s $T/gs.txt"; echo "resident eg.g $T/gg.txt"; echo "link gx.ex -> eg.ex"
    echo "program ed $1/expert_down_grp.chx c=$GC n=$D k=$EH ne=$NE"; echo "resident ed.x $T/xd.txt"; echo "resident ed.q $T/dq.txt"; echo "resident ed.s $T/ds.txt"; echo "resident ed.g $T/dg.txt"; echo "link gx.ex -> ed.ex"
    echo "steps"; echo "answer gx.ex"; echo "answer eg.y"; echo "answer ed.y"; } > "$T/k.session"
  echo 1 | "$B" "$T/k.session" 2> "$T/err.txt" | tr -s ' \n' '\n\n' | grep -v '^$' | awk -v NE=$NE -v D=$D -v EH=$EH -v GC=$GC '{ a[m++] = $1 }
    END { if (m != GC + GC * 8 * EH + GC * 8 * D) { print "no answer: " m " values"; exit }
      for (j = 0; j < GC; j++) { past = a[j] + 0 >= NE; if (past) np++
        for (w = 0; w < 2; w++) { if (w == 0) { o = GC + j * 8 * EH; n = 8 * EH; k = "gate-and-up" } else { o = GC + GC * 8 * EH + j * 8 * D; n = 8 * D; k = "down" }
          z = 0; for (i = 0; i < n; i++) if (a[o + i] + 0 != 0) z++
          if (past && z > 0) { print "chunk " j " is past the end and its " k " rows hold " z " numbers"; exit }
          if (!past && z == 0) { print "chunk " j " is expert " a[j] " and its " k " rows are zeros"; exit } } }
      if (np == 0 || np == GC) { print "no answer: " np " of " GC " chunks past the end"; exit }
      print "ok" }'
}
r=$(skipped "$CHX")
if [ "$r" = ok ]; then echo "ok   the chunks past the end leave their rows zeros, the others do not"; else echo "FAIL the chunks past the end: $r $(head -c 300 "$T/err.txt")"; fail=1; fi
for k in gu down; do
  rm -rf "$T/chx"; mkdir "$T/chx"; cp tests/chx/moe_*.chx tests/chx/expert_*_grp.chx "$T/chx/"; sed 's/ else skip$//' "tests/chx/expert_${k}_grp.chx" > "$T/chx/expert_${k}_grp.chx"
  r=$(skipped "$T/chx")
  case "$r" in *"past the end and its"*) echo "ok   the mutant is killed: expert_${k}_grp without \`else skip\` ($r)" ;; *) echo "FAIL the mutant survives or did not run: expert_${k}_grp without \`else skip\`: $r"; fail=1 ;; esac
done
mutant() { # name, the kernel, the text, what replaces it
  rm -rf "$T/chx"; mkdir "$T/chx"; cp tests/chx/moe_*.chx tests/chx/expert_*_grp.chx "$T/chx/"; sed "s|$3|$4|" "tests/chx/$2.chx" > "$T/chx/$2.chx"
  if cmp -s "tests/chx/$2.chx" "$T/chx/$2.chx"; then echo "FAIL the mutant's text was not found in $2.chx: $1"; fail=1; return; fi
  session edges "$T/chx"; r=$(verdict edges)
  case "$r" in ok) echo "FAIL the mutant survives: $1"; fail=1 ;; "no answer"*|"") echo "FAIL the mutant did not run: $1: $r $(head -c 200 "$T/err.txt")"; fail=1 ;; *) echo "ok   the mutant is killed: $1 ($r)" ;; esac
}
mutant "a chunk too many for 8 rows" moe_group_chunks 'let l  = cb - j8' 'let l  = cb - (j8 - 0.5)'
mutant "an expert's first chunk after its own" moe_group_first 'let lt = step d$' 'let lt = step (d + 1.5)'
mutant "the first 16 chunks' experts for every 16" moe_group_expert 'load ar\[0, b ;' 'load ar[0, 0 ;'
mutant "a choice ranked by the tokens after it" moe_group_place 'let b  = vb - a' 'let b  = a - vb'
mutant "every choice's row token 0's" moe_group_rows 'load x\[t, 0' 'load x[0, 0'
mutant "the up product with the gate's rows" expert_gu_grp 'let d = load q\[e \* 2 \* n + n + i' 'let d = load q[e * 2 * n + 0 + i'
mutant "the first 8 rows for every chunk's down product" expert_down_grp 'load x\[j \* 8, 0' 'load x[0, 0'
mutant "slot 3's row from slot 2's place" moe_ungroup 'pick p3 under c \* 8 from pl\[t \* 8 + 3\]' 'pick p3 under c * 8 from pl[t * 8 + 2]'
mutant "slot 5's row by slot 4's weight" moe_ungroup 'load wt\[t \* 8 + 5' 'load wt[t * 8 + 4'
[ $fail = 0 ] && echo "qwen4_group: ok"
exit $fail
