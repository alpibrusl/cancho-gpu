#!/bin/sh
# tests/nemochonk_mlp.sh [session binary] -- the MLP half of a NemoChonk layer (models/nemochonk_mlp.model, docs/nemochonk.md section 11, stage N3) on the CPU session (the gate) or,
# given its binary, the Metal one (by hand). tests/nemochonk_toy.sh writes a toy GGUF (variant mlp: 64 wide, a latent of 256, 64 experts of 64 of which 10 are taken, a dense MLP of 96),
# `nemochonk_gpu weights` writes N1's files from it, and the session runs the model file on them for the dense layer 0 and the experts' layer 2. Awk's double arithmetic of the same
# definition, from the GGUF's bytes decoded as ggml decodes them, holds the answer: the 10 experts exactly, their weights and the three streams after the layer within 2e-5 of the
# larger of 1 and the value's scale (the sum of the sizes of its terms: a stream is a difference of terms of about 90 here, and f32 rounds those). So N1's files and the model are held together. The router's bias plants nine experts far above the rest and experts 20 and 37 equal and next, so the
# tenth is 20 only if a tie goes to the smaller index. Then moe_wnorm.chx on its floor, and mutants of the kernels and of the model file, each of which must change the answer.
# NEMOCHONK_MODEL=<file> tests another model file: the mutants by hand.
set -eu
cd "$(dirname "$0")/.."
S="${1:-build/cancho-gpu-session}"
C="${CANCHO:-cancho}"
G="${CANCHO_GPU:-build/cancho-gpu}"
if [ -z "${NEMOCHONK_GPU:-}" ]; then CANCHO="$C" scripts/build-nemochonk.sh; fi
B=${NEMOCHONK_GPU:-build/nemochonk_gpu}
T=$(cd "$(mktemp -d)" && pwd -P)
trap '[ -n "${KEEP:-}" ] || rm -rf "$T"' EXIT
fail=0
CHX=$(pwd)/tests/chx
D=64; LAT=256; FE=64; FF=96; NE=64; K=10

. tests/nemochonk_toy.sh

toy "$T/toy.gguf" mlp
cp "$T/bytes.txt" "$T/toy.bytes"
mkdir "$T/w"
if out=$("$B" weights "$T/toy.gguf" "$T/w" 2> "$T/err.txt"); then echo "ok   weights: the toy's files"; else echo "FAIL weights: ${out:-} $(head -c 300 "$T/err.txt")"; fail=1; fi

# the token's inputs: the streams before the mixer and after its write (dyadic, so exact in f32), and the tables 0 .. NE - 1, 0 .. K - 1 and LAT zeros, as f32 bytes
mkdir "$T/in"
bin() { awk '{ printf "\\%03o", $1; if (NR % 512 == 0) printf "\n" } END { printf "\n" }' "$1" | while IFS= read -r line; do printf "$line"; done > "$2"; }
f32w() { # the numbers of $1, a line each, as f32 bytes into $2
  awk 'function bits(v,   s, a, e) { if (v == 0) return 0; s = v < 0 ? 2147483648 : 0; a = v < 0 ? -v : v; e = int(log(a) / log(2)); while (2^e > a) e--; while (2^(e + 1) <= a) e++
    return s + (e + 127) * 8388608 + (a / 2^e - 1) * 8388608 }
    { b = bits($1 + 0); for (i = 0; i < 4; i++) { printf "%d\n", b % 256; b = int(b / 256) } }' "$1" > "$T/b.txt"
  bin "$T/b.txt" "$2"
}
awk -v D=$D -v T="$T" 'BEGIN { for (s = 0; s < 3; s++) for (i = 0; i < D; i++) { printf "%.17g\n", ((i * 11 + s * 23 + 5) % 37 - 18) / 16 > (T "/hb.txt"); printf "%.17g\n", ((i * 7 + s * 19 + 3) % 41 - 20) / 16 > (T "/hm.txt") } }'
awk -v n=$NE 'BEGIN { for (i = 0; i < n; i++) print i }' > "$T/ar.txt"
awk -v n=$K 'BEGIN { for (i = 0; i < n; i++) print i }' > "$T/sl.txt"
awk -v n=$LAT 'BEGIN { for (i = 0; i < n; i++) print 0 }' > "$T/zl.txt"
f32w "$T/hb.txt" "$T/in/hb.f32"; f32w "$T/hm.txt" "$T/in/hm.f32"; f32w "$T/ar.txt" "$T/in/ar.f32"; f32w "$T/sl.txt" "$T/in/sl.f32"; f32w "$T/zl.txt" "$T/in/zero_lat.f32"

# want <layer> <moe> -> $T/want.txt: for an experts' layer the K indices and the K weights, then the three streams after the layer, from the GGUF's bytes as ggml decodes them; each
# with its scale, the sum of the sizes of the terms that make it (of a stream, those of the mix and of the MLP's last products), which f32's rounding is measured against
want() {
  awk -v L="$1" -v MOE="$2" -v D=$D -v LAT=$LAT -v FE=$FE -v FF=$FF -v NE=$NE -v K=$K -v T="$T" '
  function half(lo, hi,   s, e, fr) { s = hi >= 128 ? -1 : 1; e = int((hi % 128) / 4); fr = (hi % 4) * 256 + lo; return e == 0 ? s * fr / 1024 * 2^-14 : s * (1 + fr / 1024) * 2^(e - 15) }
  function f32(o,   b, s, e, f) { b = B[o] + 256 * (B[o + 1] + 256 * (B[o + 2] + 256 * B[o + 3])); s = b >= 2147483648 ? -1 : 1; b = b % 2147483648; e = int(b / 8388608); f = b % 8388608
    return s * (e == 0 ? f * 2^-149 : (1 + f / 8388608) * 2^(e - 127)) }
  function dec(name, V,   ty, n, o, k, j, d, q, dm, v, h, r, l, sb, sc, c) { # the tensor name decoded into V[0 .. n - 1], the row length first as ggml has it
    if (!(name in TY)) { print "no tensor " name > "/dev/stderr"; exit 1 }
    ty = TY[name]; n = N[name]; o = OF[name]
    if (ty == 0) for (k = 0; k < n; k++) V[k] = f32(o + 4 * k)
    if (ty == 30) for (k = 0; k < n; k++) V[k] = f32bf(B[o + 2 * k], B[o + 2 * k + 1])
    if (ty == 8) for (k = 0; k < n / 32; k++) { d = half(B[o + 34 * k], B[o + 34 * k + 1]); for (j = 0; j < 32; j++) { q = B[o + 34 * k + 2 + j]; if (q > 127) q -= 256; V[32 * k + j] = q * d } }
    if (ty == 10) for (k = 0; k < n / 256; k++) { b0 = o + 84 * k; d = half(B[b0 + 80], B[b0 + 81]); dm = half(B[b0 + 82], B[b0 + 83])
      for (v = 0; v < 256; v++) { h = int(v / 128); r = v % 128; j = int(r / 32); l = r % 32; q = int(B[b0 + 16 + 32 * h + l] / 4^j) % 4; sb = B[b0 + int(v / 16)]
        V[256 * k + v] = d * (sb % 16) * q - dm * int(sb / 16) } }
    if (ty == 39) for (k = 0; k < n / 32; k++) { b0 = o + 17 * k; sc = 2^(B[b0] - 127) / 2
      for (j = 0; j < 32; j++) { c = j < 16 ? B[b0 + 1 + j] % 16 : int(B[b0 + 1 + j - 16] / 16); V[32 * k + j] = KV[c + 1] * sc } }
  }
  function f32bf(lo, hi,   b, s, e, f) { b = (lo + 256 * hi) * 65536; s = b >= 2147483648 ? -1 : 1; b = b % 2147483648; e = int(b / 8388608); f = b % 8388608; return s * (e == 0 ? f * 2^-149 : (1 + f / 8388608) * 2^(e - 127)) }
  function mv(W, base, rows, k, X, Y,   r, c, s, a) { for (r = 0; r < rows; r++) { s = 0; a = 0; for (c = 0; c < k; c++) { s += W[base + r * k + c] * X[c]; a += abs(W[base + r * k + c] * X[c]) } Y[r] = s; ABS[r] = a } }
  function abs(v) { return v < 0 ? -v : v }
  function relu2(X, n,   i, t) { for (i = 0; i < n; i++) { t = 16 * th(X[i] / 16); X[i] = t > 0 ? t * t : 0 } }
  function th(x,   e) { if (x > 20) return 1; if (x < -20) return -1; e = exp(2 * x); return (e - 1) / (e + 1) }
  function rms(X, n, Wn, Y,   i, s) { s = 0; for (i = 0; i < n; i++) s += X[i] * X[i]; s = 1 / sqrt(s / n + 1e-5); for (i = 0; i < n; i++) Y[i] = X[i] * s * Wn[i] }
  function rd(H, rn, nn, Y,   i) { # through globals, cleared: gawk took the local arrays of a second call, handed on to dec, for scalars
    delete RDR; delete RDW; delete RDS; dec(rn, RDR); dec(nn, RDW); for (i = 0; i < D; i++) RDS[i] = RDR[0] * H[i] + RDR[1] * H[D + i] + RDR[2] * H[2 * D + i]; rms(RDS, D, RDW, Y) }
  BEGIN {
    split("0 1 2 3 4 6 8 12 0 -1 -2 -3 -4 -6 -8 -12", KV, " ")
    while ((getline line < (T "/toy.bytes")) > 0) B[NB++] = line + 0
    while ((getline line < (T "/index")) > 0) { split(line, f, " "); TY[f[1]] = f[2]; N[f[1]] = f[3] * (f[4] ? f[4] : 1) * (f[5] ? f[5] : 1); OF[f[1]] = f[6] }
    i = 0; while ((getline line < (T "/hb.txt")) > 0) HB[i++] = line + 0
    i = 0; while ((getline line < (T "/hm.txt")) > 0) HM[i++] = line + 0
    p = "blk." L "."
    rd(HM, p "hc_ffn_read.weight", p "ffn_norm.weight", X)
    if (MOE) {
      rd(HB, p "hc_moe_read.weight", p "ffn_pre_exp_norm.weight", Z)
      dec(p "ffn_gate_inp.weight", RT); mv(RT, 0, NE, D, Z, LG); dec(p "exp_probs_b.bias", BI)
      for (e = 0; e < NE; e++) { P[e] = 1 / (1 + exp(-LG[e])); SC[e] = P[e] + BI[e] }
      sum = 0
      for (j = 0; j < K; j++) { best = -1; for (e = 0; e < NE; e++) if (!(e in TAKEN) && (best < 0 || SC[e] > SC[best])) best = e; TAKEN[best] = 1; IDX[j] = best; WT[j] = P[best]; sum += P[best] }
      if (sum < 6.103515625e-5) sum = 6.103515625e-5
      for (j = 0; j < K; j++) WT[j] = WT[j] / sum * 3.16
      dec(p "ffn_latent_down.weight", LD); mv(LD, 0, LAT, D, Z, LA)
      dec(p "ffn_up_exps.weight", UP); dec(p "ffn_down_exps.weight", DN)
      for (i = 0; i < LAT; i++) M[i] = 0
      for (j = 0; j < K; j++) { mv(UP, IDX[j] * FE * LAT, FE, LAT, LA, U); relu2(U, FE); mv(DN, IDX[j] * LAT * FE, LAT, FE, U, Y1); for (i = 0; i < LAT; i++) M[i] += WT[j] * Y1[i] }
      dec(p "ffn_routed_norm.weight", RN); rms(M, LAT, RN, RR)
      dec(p "ffn_latent_up.weight", LU); mv(LU, 0, D, LAT, RR, YL); for (i = 0; i < D; i++) YA[i] = ABS[i]
      dec(p "ffn_up_shexp.weight", SU); mv(SU, 0, FE, D, X, SH); relu2(SH, FE)
      dec(p "ffn_down_shexp.weight", SD); mv(SD, 0, D, FE, SH, YS); for (i = 0; i < D; i++) YA[i] += ABS[i]
      for (i = 0; i < D; i++) YY[i] = YS[i] + YL[i]
      for (j = 0; j < K; j++) printf "%d 0\n", IDX[j] > (T "/want.txt")
      for (j = 0; j < K; j++) printf "%.17g %.17g\n", WT[j], WT[j] > (T "/want.txt")
      for (e = 0; e < NE; e++) if (!(e in TAKEN) && SC[e] == SC[IDX[K - 1]]) printf "%d %d\n", IDX[K - 1], e > (T "/twin.txt")
    } else {
      dec(p "ffn_up.weight", DU); mv(DU, 0, FF, D, X, U); relu2(U, FF)
      dec(p "ffn_down.weight", DD); mv(DD, 0, D, FF, U, YY); for (i = 0; i < D; i++) YA[i] = ABS[i]
    }
    for (i = 0; i < D; i++) printf "%.17g\n", YY[i] > (T "/y_want.txt")
    dec(p "hc_ffn_mix.weight", MX); dec(p "hc_ffn_write.weight", UW)
    for (s = 0; s < 3; s++) for (i = 0; i < D; i++) printf "%.17g %.17g\n", MX[3 * s] * HM[i] + MX[3 * s + 1] * HM[D + i] + MX[3 * s + 2] * HM[2 * D + i] + UW[s] * YY[i], abs(MX[3 * s] * HM[i]) + abs(MX[3 * s + 1] * HM[D + i]) + abs(MX[3 * s + 2] * HM[2 * D + i]) + abs(UW[s]) * YA[i] > (T "/want.txt")
  }'
}
MODEL=${NEMOCHONK_MODEL:-models/nemochonk_mlp.model}
run() { # the session's answer for layer $3 (MOE $4) over $T/w and $T/in, a value a line, into $T/got.txt; the kernels of $1 and the model file $2
  printf '\n' | "$S" "$2" CHX="$1" W="$T/w" IN="$T/in" L="$3" MOE="$4" D=$D LAT=$LAT FE=$FE FF=$FF NE=$NE K=$K BN=16 SAVE=0 ANS=1 2>&1 | head -c 40000 | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/got.txt" || true
}
near() { # the first $1 values exactly (the indices), the rest within 2e-5 of the larger of 1 and the value's scale: ok, or what differs
  paste "$T/got.txt" "$T/want.txt" | awk -v K="$1" -v n="$(wc -l < "$T/want.txt")" 'NF != 3 { bad = "a line of " NF " fields: " $0; exit } { d = $1 - $2; if (d < 0) d = -d; s = $3; if (s < 1) s = 1; if (NR <= K ? d != 0 : d > 2e-5 * s) { bad = "value " NR ": " $1 ", wanted " $2; exit } } END { if (bad != "") print bad; else if (NR != n) print NR " values, wanted " n; else print "ok" }'
}

# the dense layer 0
rm -f "$T/want.txt"; want 0 0; run "$CHX" "$MODEL" 0 0; r=$(near 0)
if [ "$r" = ok ]; then echo "ok   the dense MLP of layer 0 from N1's files: the three streams as awk has them"; else echo "FAIL the dense MLP of layer 0: $r"; fail=1; fi
cp "$T/want.txt" "$T/want0.txt"

# the experts' layer 2
rm -f "$T/want.txt" "$T/twin.txt"; want 2 1
if [ -s "$T/twin.txt" ]; then read -r tenth twin < "$T/twin.txt"; else tenth=x; twin=x; fi
ten=$(head -$K "$T/want.txt" | cut -d' ' -f1 | tr '\n' ' ')
if [ "$tenth" = 20 ] && [ "$twin" = 37 ]; then echo "ok   the reference's ten: $ten(the tenth has an equal, $twin, that is not taken)"; else echo "FAIL the reference's ten: $ten, the tenth $tenth and its equal $twin"; fail=1; fi
run "$CHX" "$MODEL" 2 1; r=$(near $K)
if [ "$r" = ok ]; then echo "ok   the MLP half of an experts' layer from N1's files: the ten experts, their weights and the three streams as awk has them"; else echo "FAIL the MLP half of layer 2: $r"; fail=1; fi
cp "$T/want.txt" "$T/want2.txt"

# moe_wnorm.chx on its floor: weights of 2^-20 sum to less than 6.103515625e-5 and are divided by it, not by their sum
awk 'BEGIN { for (i = 0; i < 10; i++) printf "%.17g\n", (i + 1) * 2^-20 }' > "$T/w.txt"
awk 'BEGIN { for (i = 0; i < 10; i++) printf "%.9g\n", (i + 1) * 2^-20 / 6.103515625e-5 * 3.16 }' > "$T/wn.want"
floor() { "$G" run "$1" k=10 sc=3.16 --target apple-m-series --in w "$T/w.txt" --out wo 2>&1 | tr -s ' \n' '\n\n' | grep -v '^$' | awk '{ printf "%.9g\n", $1 }' > "$T/wn.got"
  paste "$T/wn.got" "$T/wn.want" | awk 'NF != 2 { bad = 1 } { d = $1 - $2; if (d < 0) d = -d; if (d > 2e-5 * ($2 < 1 ? 1 : $2)) bad = 1 } END { print (bad || NR != 10) ? "differs" : "ok" }'; }
if [ "$(floor tests/chx/moe_wnorm.chx)" = ok ]; then echo "ok   moe_wnorm: ten weights summing below 6.103515625e-5 divided by it"; else echo "FAIL moe_wnorm on its floor: $(tr '\n' ' ' < "$T/wn.got")"; fail=1; fi
sed 's|let m  = s + lf|let m  = s + (lf * 0.0)|' tests/chx/moe_wnorm.chx > "$T/wn.chx"
if [ "$(floor "$T/wn.chx")" = differs ] && [ "$(wc -l < "$T/wn.got" | tr -d ' ')" = 10 ]; then echo "ok   the mutant is killed: the weights' floor left out"; else echo "FAIL the mutant survives or did not run: the weights' floor left out"; fail=1; fi

# mutants: a kernel or the model file changed by sed, run on the same files (layer 2, or 0 for the dense one); each must be found in the text, must still answer numbers, and must not
# give the reference's answer
mkdir "$T/chx"
mutant() { # name, a kernel's file or `model`, the text, what replaces it, [the layer, 2 by default]
  l=${5:-2}; if [ "$l" = 0 ]; then cp "$T/want0.txt" "$T/want.txt"; k=0; moe=0; else cp "$T/want2.txt" "$T/want.txt"; k=$K; moe=1; fi
  cp tests/chx/*.chx "$T/chx/"; cp "$MODEL" "$T/m.model"
  if [ "$2" = model ]; then sed "s|$3|$4|" "$MODEL" > "$T/m.model"; if cmp -s "$MODEL" "$T/m.model"; then echo "FAIL the mutant's text was not found in the model file: $1"; fail=1; return; fi
  else sed "s|$3|$4|" "tests/chx/$2" > "$T/chx/$2"; if cmp -s "tests/chx/$2" "$T/chx/$2"; then echo "FAIL the mutant's text was not found in $2: $1"; fail=1; return; fi; fi
  run "$T/chx" "$T/m.model" "$l" $moe; r=$(near $k)
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: $1"; fail=1
  elif [ "$(wc -l < "$T/got.txt" | tr -d ' ')" != "$(wc -l < "$T/want.txt" | tr -d ' ')" ] || grep -q '[^0-9e.+-]' "$T/got.txt"; then echo "FAIL the mutant did not run: $1: $(head -c 200 "$T/got.txt" | tr '\n' ' ')"; fail=1
  else echo "ok   the mutant is killed: $1"; fi
}
mutant "the bias in the weights" model 'link rt.y -> pk.lg' 'link sc.y -> pk.lg'
mutant "the bias left out of the choice" sig_add.chx 'store s + b -> y' 'store s + (b * 0.0) -> y'
mutant "the weights not divided by their sum" moe_wnorm.chx 'let q  = w / m' 'let q  = w + (m * 0.0)'
mutant "the weights' scale left out" model 'sc=$SC' 'sc=1.0'
mutant "a tie taken by both" moe_rank.chx 'yield a2 + ti' 'yield a2 + (ti * 0.0)'
mutant "the clamp left out" relu2c.chx 'let t = tanh a' 'let t = a * 1.0'
mutant "the clamp left out of the dense MLP" relu2c.chx 'let t = tanh a' 'let t = a * 1.0' 0
mutant "the shared expert on the streams before the mixer" model 'use q8("su", "xr.y"' 'use q8("su", "zr.y"'
mutant "the routed half on the streams after the mixer" model 'resident zr.h $IN/hb.f32' 'resident zr.h $IN/hm.f32'
mutant "the routed norm's weights left out" model 'resident rn.w $W/n$L.routed.f32' 'resident rn.w $W/ones_256.f32'
mutant "the tenth expert left out of the sum" model 'link m${K - 1}.mo -> rn.x' 'link m${K - 2}.mo -> rn.x'
mutant "the mixer's mix for the MLP's" model 'resident out.m $W/h$L.fm.f32' 'resident out.m $W/h$L.am.f32'
mutant "the read's epsilon" nc_read.chx 'let t  = ms + eps' 'let t  = ms + 1.0'
mutant "the second stream not read" nc_read.chx 'let b  = h1 \* r1' 'let b  = h1 * (r1 * 0.0)'
[ -n "${KEEP:-}" ] && echo "kept $T"
[ "$fail" -eq 0 ] && echo "nemochonk_mlp: ok"
exit $fail
