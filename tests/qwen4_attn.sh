#!/bin/sh
# tests/qwen4_attn.sh [session binary] -- the attention half of a Qwen4 layer of each kind as a cached step (models/qwen4_attn.model, docs/qwen4.md section 11, stage Q3) without the
# model, on the CPU session (the gate) or, given its binary, the Metal one (by hand). A toy store is written here byte by byte (a manifest, a config.json and a safetensors blob a
# tensor): layer 2 a gated-delta layer (4 key heads and 8 value heads of 128) and layer 3 a full-attention layer (4 query heads of 64 over 2 key heads), 4 streams of 64.
# `qwen4_gpu attn` writes each layer's files from it and `qwen4_gpu tables` the run's angles and mask; the session runs the model file over six steps, a request a step, and the four
# streams after each step are held to awk's double arithmetic of the same definition, read from the same bytes. What a step leaves for the next is so held too: the convolution's
# last three inputs and the delta rule's states, or the keys and values of the positions before. Then mutants of the kernels and of the model file, each of which must change the
# answer, and the refusals of `attn` and `tables`, each with its rule.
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
D=64; MD=32; NK=4; NQ=4; NKV=2; QD=64; NS=6; THETA=10000
mkdir "$T/blobs" "$T/w2" "$T/w3" "$T/x" "$T/txt"
bin() { awk '{ printf "\\%03o", $1; if (NR % 512 == 0) printf "\n" } END { printf "\n" }' "$1" | while IFS= read -r line; do printf "$line"; done > "$2"; }
# every blob's bytes as numbers a line ($T/txt/<digest>), x.f32 (the streams before the layer, a row a step) the same way, and want2.txt and want3.txt: the 4 D values after
# each layer's attention, step after step
awk -v D=$D -v MD=$MD -v NK=$NK -v NQ=$NQ -v NKV=$NKV -v QD=$QD -v NS=$NS -v THETA=$THETA -v T="$T" '
function byte(m, i,   b) { b = (37 * i + 101 * int(i / 61) + 11 + 53 * m) % 256; return b % 128 == 127 ? b - 1 : b }
function e4m3(b,   e, f, v) { e = int(b / 8) % 16; f = b % 8; v = e == 0 ? f / 8 * 2^-6 : (1 + f / 8) * 2^(e - 7); return b >= 128 ? -v : v }
function out(b) { printf "%d\n", b > F }
function u64(v,   i) { for (i = 0; i < 8; i++) { out(v % 256); v = int(v / 256) } }
function head(s,   i) { u64(length(s)); for (i = 1; i <= length(s); i++) out(ORD[substr(s, i, 1)]) }
function ent(name, dtype, shape, a, b) { return Q name Q ":{" Q "dtype" Q ":" Q dtype Q "," Q "shape" Q ":[" shape "]," Q "data_offsets" Q ":[" a "," b "]}" }
function meta(q) { return Q "__metadata__" Q ":{" Q "quant_type" Q ":" Q q Q "}," }
function f32b(v,   neg, ex, mnt) { # the four bytes of the f32 v (a value of few bits, so exact), into B0 .. B3
  neg = v < 0; if (neg) v = -v
  if (v == 0) { B0 = 0; B1 = 0; B2 = 0; B3 = 0; return }
  ex = 0; while (v >= 2^(ex + 1)) ex++; while (v < 2^ex) ex--
  mnt = (v / 2^ex - 1) * 8388608
  B0 = mnt % 256; B1 = int(mnt / 256) % 256; B2 = int(mnt / 65536) + ((ex + 127) % 2) * 128; B3 = int((ex + 127) / 2) + (neg ? 128 : 0)
}
# an MXFP8 tensor m of rows by cols: its value at (r, c), and its blob (the codes as U32 words, a scale byte to 32 values of a row, 2^-12 to 2^-8)
function sb8(m, g) { return 115 + (g * 3 + int(g / 5) + m) % 5 }
function v8(m, rows, cols, r, c) { return e4m3(byte(m, r * cols + c)) * 2^(sb8(m, r * cols / 32 + int(c / 32)) - 127) }
function blob8(digest, name, m, rows, cols,   i) { F = T "/txt/" digest
  head("{" meta("mxfp8") ent(name, "U32", rows "," cols / 4, 0, rows * cols) "," ent(name ".scale", "U8", rows "," cols / 32, rows * cols, rows * cols + rows * cols / 32) "}")
  for (i = 0; i < rows * cols; i++) out(byte(m, i)); for (i = 0; i < rows * cols / 32; i++) out(sb8(m, i)); close(F) }
# a BF16 tensor m of n values: value i (of 5 bits, so exact), and its blob (the upper two bytes of each f32)
function bv(m, i) { return ((i * 13 + 7 * int(i / 11) + m * 5) % 31 - 15) / 32 }
function blobb(digest, name, shape, n, m,   i) { F = T "/txt/" digest; head("{" ent(name, "BF16", shape, 0, 2 * n) "}"); for (i = 0; i < n; i++) { f32b(bv(m, i)); out(B2); out(B3) } close(F) }
function silu(v) { return v / (1 + exp(-v)) }
function sig(v) { return 1 / (1 + exp(-v)) }
function hs(t, c) { return ((c * 37 + t * 53 + 11) % 29 - 14) / 8 + ((c + t) % 3) / 16 }
# the hyper-connection in of layer l at step t: n the normed streams, x the row the block reads, ret the four weights of the return
function hyper(l, t,   s, c, r, ss, rs, v) {
  for (s = 0; s < 4; s++) { ss = 0; for (c = 0; c < D; c++) ss += hs(t, s * D + c) ^ 2; rs = 1 / sqrt(ss / D + 0.000001); for (c = 0; c < D; c++) n[s * D + c] = hs(t, s * D + c) * rs * (1 + bv(10 * l + 1, s * D + c)) }
  for (r = 0; r < MD; r++) { v = 0; for (c = 0; c < 4 * D; c++) v += DN[l, r, c] * n[c]; a[r] = silu(v / 4) }
  for (c = 0; c < D; c++) x[c] = 0
  for (r = 0; r < 4 * D; r++) { v = 0; for (c = 0; c < MD; c++) v += UP[l, r, c] * a[c]; x[r % D] += sig(v) * n[r] / 4 }
  for (s = 0; s < 4; s++) { v = 0; for (c = 0; c < 4 * D; c++) v += IJ[l, s, c] * n[c]; ret[s] = 2 * sig(v / 4) }
}
function emit(t, file,   s, c) { for (s = 0; s < 4; s++) for (c = 0; c < D; c++) printf "%.9g\n", hs(t, s * D + c) + ret[s] * y[c] > file }
# a gated-delta layer at step t, from x to y; p0, p1, p2 (the convolution'"'"'s last three inputs) and S (the states) are what it keeps
function linear(t,   ch, c, v, j, i, hv, r, ss, qs, ks, bt, g, pa, pb, kv, d, o, z) {
  for (ch = 0; ch < CH; ch++) { v = 0; for (c = 0; c < D; c++) v += QKV[ch, c] * x[c]; cur[ch] = v }
  for (ch = 0; ch < CH; ch++) { cy[ch] = silu(p0[ch] * bv(26, ch * 4) + p1[ch] * bv(26, ch * 4 + 1) + p2[ch] * bv(26, ch * 4 + 2) + cur[ch] * bv(26, ch * 4 + 3)); p0[ch] = p1[ch]; p1[ch] = p2[ch]; p2[ch] = cur[ch] }
  for (i = 0; i < NK; i++) { qs = 0; ks = 0; for (j = 0; j < 128; j++) { qs += cy[i * 128 + j] ^ 2; ks += cy[(NK + i) * 128 + j] ^ 2 }
    for (j = 0; j < 128; j++) { qn[i, j] = cy[i * 128 + j] / sqrt(qs + 0.000001) / sqrt(128); kn[i, j] = cy[(NK + i) * 128 + j] / sqrt(ks + 0.000001) } }
  for (hv = 0; hv < 2 * NK; hv++) { i = int(hv / 2); pa = 0; pb = 0; for (c = 0; c < D; c++) { pa += bv(27, hv * D + c) * x[c]; pb += bv(28, hv * D + c) * x[c] }
    bt = sig(pb); g = exp(-exp(bv(29, hv)) * log(1 + exp(pa + bv(30, hv)))); ss = 0
    for (r = 0; r < 128; r++) { kv = 0; for (j = 0; j < 128; j++) { S[hv, j, r] *= g; kv += S[hv, j, r] * kn[i, j] }
      d = (cy[(2 * NK + hv) * 128 + r] - kv) * bt; o = 0; for (j = 0; j < 128; j++) { S[hv, j, r] += kn[i, j] * d; o += S[hv, j, r] * qn[i, j] }
      ov[r] = o; ss += o * o }
    for (r = 0; r < 128; r++) { z = 0; for (c = 0; c < D; c++) z += ZM[hv * 128 + r, c] * x[c]; of[hv * 128 + r] = ov[r] / sqrt(ss / 128 + 0.000001) * bv(31, r) * sig(z) } }
  for (r = 0; r < D; r++) { v = 0; for (c = 0; c < CH / 2; c++) v += OL[r, c] * of[c]; y[r] = v }
}
# the first QD / 4 of a head turned by position t
function rot(t,   c, an, lo, hi) { for (c = 0; c < QD / 8; c++) { an = t * THETA ^ (-c / (QD / 8)); lo = hd[c] * cos(an) - hd[c + QD / 8] * sin(an); hi = hd[c + QD / 8] * cos(an) + hd[c] * sin(an); hd[c] = lo; hd[c + QD / 8] = hi } }
# a full-attention layer at step t, from x to y; KC and VC (the keys and values of every step so far) are what it keeps
function full(t,   hq, hk, j, c, v, w, ss, p, mx, tot) {
  for (hq = 0; hq < NQ; hq++) { ss = 0
    for (j = 0; j < 2 * QD; j++) { v = 0; for (c = 0; c < D; c++) v += bv(35, (hq * 2 * QD + j) * D + c) * x[c]; qg[hq, j] = v; if (j < QD) ss += v * v }
    for (j = 0; j < QD; j++) hd[j] = qg[hq, j] / sqrt(ss / QD + 0.000001) * (1 + bv(38, j))
    rot(t); for (j = 0; j < QD; j++) q[hq, j] = hd[j] }
  for (hk = 0; hk < NKV; hk++) { ss = 0
    for (j = 0; j < QD; j++) { v = 0; w = 0; for (c = 0; c < D; c++) { v += bv(36, (hk * QD + j) * D + c) * x[c]; w += bv(37, (hk * QD + j) * D + c) * x[c] } kk[j] = v; ss += v * v; VC[t, hk, j] = w }
    for (j = 0; j < QD; j++) hd[j] = kk[j] / sqrt(ss / QD + 0.000001) * (1 + bv(39, j))
    rot(t); for (j = 0; j < QD; j++) KC[t, hk, j] = hd[j] }
  for (hq = 0; hq < NQ; hq++) { hk = int(hq / (NQ / NKV)); mx = -1e30
    for (p = 0; p <= t; p++) { v = 0; for (j = 0; j < QD; j++) v += KC[p, hk, j] * q[hq, j]; sc[p] = v / sqrt(QD); if (sc[p] > mx) mx = sc[p] }
    tot = 0; for (p = 0; p <= t; p++) { sc[p] = exp(sc[p] - mx); tot += sc[p] }
    for (j = 0; j < QD; j++) { v = 0; for (p = 0; p <= t; p++) v += sc[p] / tot * VC[p, hk, j]; of[hq * QD + j] = v * sig(qg[hq, QD + j]) } }
  for (r = 0; r < D; r++) { v = 0; for (c = 0; c < NQ * QD; c++) v += OF[r, c] * of[c]; y[r] = v }
}
BEGIN {
  Q = sprintf("%c", 34); for (i = 32; i < 127; i++) ORD[sprintf("%c", i)] = i
  CH = 4 * NK * 128
  F = T "/txt/x"; for (t = 0; t < NS; t++) for (c = 0; c < 4 * D; c++) { f32b(hs(t, c)); out(B0); out(B1); out(B2); out(B3) } close(F)
  # each layer'"'"'s hyper-connection: tensors 10 l + 1 .. 10 l + 4, digests l1 .. l4
  for (l = 2; l <= 3; l++) { P = "model.language_model.layers." l ".attn_hyper_connection."
    blobb(l "1", P "hc_norm.weight", 4 * D, 4 * D, 10 * l + 1); blob8(l "2", P "input_mix_weight_down.weight", 10 * l + 2, MD, 4 * D)
    blob8(l "3", P "input_mix_weight_up.weight", 10 * l + 3, 4 * D, MD); blob8(l "4", P "block_inject_weight.weight", 10 * l + 4, 4, 4 * D)
    for (r = 0; r < MD; r++) for (c = 0; c < 4 * D; c++) DN[l, r, c] = v8(10 * l + 2, MD, 4 * D, r, c)
    for (r = 0; r < 4 * D; r++) for (c = 0; c < MD; c++) UP[l, r, c] = v8(10 * l + 3, 4 * D, MD, r, c)
    for (r = 0; r < 4; r++) for (c = 0; c < 4 * D; c++) IJ[l, r, c] = v8(10 * l + 4, 4, 4 * D, r, c) }
  # layer 2, a gated-delta layer
  P = "model.language_model.layers.2.linear_attn."
  blob8("25", P "in_proj_qkv.weight", 25, CH, D); blob8("26", P "in_proj_z.weight", 24, CH / 2, D); blob8("27", P "out_proj.weight", 23, D, CH / 2)
  blobb("28", P "in_proj_a.weight", 2 * NK "," D, 2 * NK * D, 27); blobb("29", P "in_proj_b.weight", 2 * NK "," D, 2 * NK * D, 28); blobb("2a", P "conv1d.weight", CH ",1,4", 4 * CH, 26)
  blobb("2b", P "A_log", 2 * NK, 2 * NK, 29); blobb("2c", P "dt_bias", 2 * NK, 2 * NK, 30); blobb("2d", P "norm.weight", 128, 128, 31)
  for (r = 0; r < CH; r++) for (c = 0; c < D; c++) QKV[r, c] = v8(25, CH, D, r, c)
  for (r = 0; r < CH / 2; r++) for (c = 0; c < D; c++) ZM[r, c] = v8(24, CH / 2, D, r, c)
  for (r = 0; r < D; r++) for (c = 0; c < CH / 2; c++) OL[r, c] = v8(23, D, CH / 2, r, c)
  for (t = 0; t < NS; t++) { hyper(2, t); linear(t); emit(t, T "/want2.txt") }
  # layer 3, a full-attention layer
  P = "model.language_model.layers.3.self_attn."
  blobb("35", P "q_proj.weight", 2 * NQ * QD "," D, 2 * NQ * QD * D, 35); blobb("36", P "k_proj.weight", NKV * QD "," D, NKV * QD * D, 36); blobb("37", P "v_proj.weight", NKV * QD "," D, NKV * QD * D, 37)
  blobb("38", P "q_norm.weight", QD, QD, 38); blobb("39", P "k_norm.weight", QD, QD, 39); blob8("3a", P "o_proj.weight", 34, D, NQ * QD)
  for (r = 0; r < D; r++) for (c = 0; c < NQ * QD; c++) OF[r, c] = v8(34, D, NQ * QD, r, c)
  for (t = 0; t < NS; t++) { hyper(3, t); full(t); emit(t, T "/want3.txt") }
  # faults, for the refusals: a convolution of half the channels, queries of half the rows
  P = "model.language_model.layers."; blobb("ea", P "2.linear_attn.conv1d.weight", CH / 2 ",1,4", 2 * CH, 26); blobb("e5", P "3.self_attn.q_proj.weight", NQ * QD "," D, NQ * QD * D, 35)
}'
for f in "$T"/txt/*; do bin "$f" "$T/blobs/sha256-$(basename "$f")"; done
mv "$T/blobs/sha256-x" "$T/x/x.f32"
config() { # the value heads of a gated-delta layer, the width of an attention head, the rope object
  printf '{"text_config":{"hidden_size":%s,"hc_count":4,"hc_lowrank":%s,"linear_num_key_heads":%s,"linear_num_value_heads":%s,"linear_key_head_dim":128,"linear_value_head_dim":128,' "$D" "$MD" "$NK" "$1"
  printf '"linear_conv_kernel_dim":4,"num_attention_heads":%s,"num_key_value_heads":%s,"head_dim":%s%s}}' "$NQ" "$NKV" "$2" "$3"; }
config 8 $QD ',"rope_parameters":{"rope_theta":10000}' > "$T/blobs/sha256-c0"; config 4 $QD ',"rope_parameters":{"rope_theta":10000}' > "$T/blobs/sha256-c1"
config 8 100 ',"rope_parameters":{"rope_theta":10000}' > "$T/blobs/sha256-c2"; config 8 $QD '' > "$T/blobs/sha256-c3"; config 8 $QD ',"rope_parameters":{"rope_theta":1}' > "$T/blobs/sha256-c4"
manifest() { # the config's digest, the convolution's, the queries'
  { printf '{"layers":[{"mediaType":"application/vnd.ollama.image.json","digest":"sha256:%s","size":1,"name":"config.json"}' "$1"
    for t in "21 2.attn_hyper_connection.hc_norm.weight" "22 2.attn_hyper_connection.input_mix_weight_down.weight" "23 2.attn_hyper_connection.input_mix_weight_up.weight" "24 2.attn_hyper_connection.block_inject_weight.weight" \
      "25 2.linear_attn.in_proj_qkv.weight" "26 2.linear_attn.in_proj_z.weight" "27 2.linear_attn.out_proj.weight" "28 2.linear_attn.in_proj_a.weight" "29 2.linear_attn.in_proj_b.weight" "$2 2.linear_attn.conv1d.weight" \
      "2b 2.linear_attn.A_log" "2c 2.linear_attn.dt_bias" "2d 2.linear_attn.norm.weight" \
      "31 3.attn_hyper_connection.hc_norm.weight" "32 3.attn_hyper_connection.input_mix_weight_down.weight" "33 3.attn_hyper_connection.input_mix_weight_up.weight" "34 3.attn_hyper_connection.block_inject_weight.weight" \
      "$3 3.self_attn.q_proj.weight" "36 3.self_attn.k_proj.weight" "37 3.self_attn.v_proj.weight" "38 3.self_attn.q_norm.weight" "39 3.self_attn.k_norm.weight" "3a 3.self_attn.o_proj.weight"; do
      printf ',{"mediaType":"application/vnd.ollama.image.tensor","digest":"sha256:%s","size":1,"name":"model.language_model.layers.%s"}' "${t%% *}" "${t#* }"
    done
    printf ']}'; }
}
manifest c0 2a 35 > "$T/m"
run() { # the layer (2 or 3), the kernels' directory, the model file: the session's answers over the NS steps, a value a line, into $T/got.txt
  i=0; while [ $i -lt $NS ]; do echo 1; i=$((i + 1)); done | "$B" "$3" CHX="$2" W="$T/w$1" X="$T/x" KIND=$(($1 - 2)) D=$D MD=$MD NK=$NK NQ=$NQ NKV=$NKV QD=$QD SC=0.125 NS=$NS T=64 BN=16 2>&1 \
    | head -c 200000 | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/got.txt" || true
}
near() { # every value within 2e-5 of the larger of 1 and the value: ok, or what differs
  paste "$T/got.txt" "$T/want$1.txt" | awk -v n="$(wc -l < "$T/want$1.txt")" -v D=$D 'NF != 2 { bad = "a line of " NF " fields: " $0; exit } { d = $1 - $2; if (d < 0) d = -d; s = ($2 < 0 ? -$2 : $2); if (s < 1) s = 1; if (d > 2e-5 * s) { bad = "value " NR " (step " int((NR - 1) / (4 * D)) "): " $1 ", wanted " $2; exit } } END { if (bad != "") print bad; else if (NR != n) print NR " values, wanted " n; else print "ok" }'
}
MODEL=${QWEN4_MODEL:-models/qwen4_attn.model}
if out=$("$H" attn "$T" "$T/m" 2 "$T/w2" 2> "$T/err.txt") && [ "$out" = "layer 2, gated delta: $NK key heads and $((2 * NK)) value heads of 128; 0 values rounded to f16" ] \
  && [ "$(ls "$T/w2" | tr '\n' ' ')" = "hc.down.g hc.down.q8 hc.down.s hc.inject.f16 hc.norm.f32 hc.up.g hc.up.q8 hc.up.s la.a.f32 la.aexp.f32 la.b.f32 la.conv.f32 la.dtb.f32 la.norm.f32 la.out.g la.out.q8 la.out.s la.qkv.g la.qkv.q8 la.qkv.s la.z.g la.z.q8 la.z.s zero_cs.f32 zero_s.f32 " ]; then
  echo "ok   attn: a gated-delta layer's 25 files from the toy store, and no other"
else echo "FAIL attn, layer 2: \`${out:-}\` $(head -c 300 "$T/err.txt") $(ls "$T/w2" | tr '\n' ' ')"; fail=1; fi
if out=$("$H" attn "$T" "$T/m" 3 "$T/w3" 2> "$T/err.txt") && [ "$out" = "layer 3, attention: $NQ query heads of $QD over $NKV key heads; 0 values rounded to f16" ] \
  && [ "$(ls "$T/w3" | tr '\n' ' ')" = "fa.k.f32 fa.kn.f32 fa.o.g fa.o.q8 fa.o.s fa.q.f32 fa.qn.f32 fa.v.f32 hc.down.g hc.down.q8 hc.down.s hc.inject.f16 hc.norm.f32 hc.up.g hc.up.q8 hc.up.s " ]; then
  echo "ok   attn: a full-attention layer's 16 files from the toy store, and no other"
else echo "FAIL attn, layer 3: \`${out:-}\` $(head -c 300 "$T/err.txt") $(ls "$T/w3" | tr '\n' ' ')"; fail=1; fi
if out=$("$H" tables "$T" "$T/m" $NS 64 "$T/x" 2> "$T/err.txt") && [ "$out" = "$NS steps of $((QD / 8)) angles, the angles of the groups of 64 positions" ] && [ "$(ls "$T/x" | tr '\n' ' ')" = "cos.f32 gcos.f32 gsin.f32 mask.f32 sin.f32 x.f32 " ] \
  && [ "$(wc -c < "$T/x/cos.f32" | tr -d ' ')" = $((NS * QD / 2)) ] && [ "$(wc -c < "$T/x/mask.f32" | tr -d ' ')" = 16384 ]; then
  echo "ok   tables: the run's angles and its mask"
else echo "FAIL tables: \`${out:-}\` $(head -c 300 "$T/err.txt") $(ls -l "$T/x" | tr '\n' ' ')"; fail=1; fi
# the indexer's group angles (docs/qwen4.md section 18.2): row g is position 4g's, the bytes of the step's row 4g; past 4,096 positions no mask is written
rb() { od -An -v -tx1 -j $(($2 * QD / 2)) -N $((QD / 2)) "$1" | tr -d ' \n'; }
if [ "$(rb "$T/x/gcos.f32" 1)" = "$(rb "$T/x/cos.f32" 4)" ] && [ "$(rb "$T/x/gsin.f32" 1)" = "$(rb "$T/x/sin.f32" 4)" ] && [ "$(rb "$T/x/gcos.f32" 0)" = "$(rb "$T/x/cos.f32" 0)" ] && [ "$(wc -c < "$T/x/gcos.f32" | tr -d ' ')" = $((16 * QD / 2)) ]; then
  echo "ok   tables: the groups' angles are the rows of positions 0 and 4 of the steps'"
else echo "FAIL tables: the groups' angles"; fail=1; fi
mkdir -p "$T/xl"
if out=$("$H" tables "$T" "$T/m" 1 32768 "$T/xl" 2> "$T/err.txt") && [ "$(ls "$T/xl" | tr '\n' ' ')" = "cos.f32 gcos.f32 gsin.f32 sin.f32 " ] && [ "$(wc -c < "$T/xl/gsin.f32" | tr -d ' ')" = $((8192 * QD / 2)) ]; then
  echo "ok   tables of 32,768 positions: the angles of 8,192 groups and no mask"
else echo "FAIL tables of 32,768 positions: \`${out:-}\` $(head -c 200 "$T/err.txt") $(ls "$T/xl" | tr '\n' ' ')"; fail=1; fi
rm -rf "$T/xl"
run 2 "$CHX" "$MODEL"; r=$(near 2)
if [ "$r" = ok ]; then echo "ok   a gated-delta layer over $NS steps from the host's files: the four streams after each as awk has them"; else echo "FAIL a gated-delta layer: $r"; fail=1; fi
run 3 "$CHX" "$MODEL"; r=$(near 3)
if [ "$r" = ok ]; then echo "ok   a full-attention layer over $NS steps from the host's files: the four streams after each as awk has them"; else echo "FAIL a full-attention layer: $r"; fail=1; fi
# mutants: a kernel or the model file changed by sed, run on the same files; each must be found in the text, must still answer numbers, and must not give the reference's answer
mkdir "$T/chx"
mutant() { # the layer, name, a kernel's file or `model`, the text, what replaces it
  cp tests/chx/*.chx "$T/chx/"; cp "$MODEL" "$T/m.model"
  if [ "$3" = model ]; then sed "s|$4|$5|" "$MODEL" > "$T/m.model"; if cmp -s "$MODEL" "$T/m.model"; then echo "FAIL the mutant's text was not found in the model file: $2"; fail=1; return; fi
  else sed "s|$4|$5|" "tests/chx/$3" > "$T/chx/$3"; if cmp -s "tests/chx/$3" "$T/chx/$3"; then echo "FAIL the mutant's text was not found in $3: $2"; fail=1; return; fi; fi
  run "$1" "$T/chx" "$T/m.model"; r=$(near "$1")
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: $2"; fail=1
  elif [ "$(wc -l < "$T/got.txt" | tr -d ' ')" != "$(wc -l < "$T/want$1.txt" | tr -d ' ')" ] || grep -q '[^0-9e.+-]' "$T/got.txt"; then echo "FAIL the mutant did not run: $2: $(head -c 200 "$T/got.txt" | tr '\n' ' ')"; fail=1
  else echo "ok   the mutant is killed: $2 ($r)"; fi
}
mutant 2 "the delta rule's states not carried" model 'carry ds.so -> ds.s' '# not carried'
mutant 2 "the convolution's inputs not carried" model 'carry cv.ns -> cv.cs' '# not carried'
mutant 2 "every value head reads the first key head" qkv_split2.chx 'load c\[nk + i, 0' 'load c[nk, 0'
mutant 2 "a value head reads the key head of its own number" qkv_split2.chx 'load c\[2 \* nk + 2 \* i + j, 0' 'load c[2 * nk + i + j * nk, 0'
mutant 2 "the queries not scaled" qkv_split2.chx 'qx \* 0.08838834764831845' 'qx * 1.0'
mutant 2 "the keys not normalised" qkv_split2.chx 'store k \* kr' 'store k + (kr * 0.0)'
mutant 2 "the state not decayed" delta_step1.chx 'let sg0 = s0 \* g0' 'let sg0 = s0 + (g0 * 0.0)'
mutant 2 "the norm without its gate" gated_norm_sig.chx 'let sg = sigmoid zt' 'let sg = zt * 0.0 + 1.0'
mutant 2 "the norm's gate a silu" gated_norm_sig.chx 'let sg = sigmoid zt' 'let s1 = sigmoid \&zt\n  let sg = zt * s1'
mutant 2 "dt_bias where exp(A_log) is read" model 'resident gt.aa $W/la.aexp.f32' 'resident gt.aa $W/la.dtb.f32'
mutant 2 "the a projection for the b" model 'resident pb.w $W/la.b.f32' 'resident pb.w $W/la.a.f32'
mutant 3 "the scores not scaled" model 'scale=$SC' 'scale=1.0'
mutant 3 "the scores without their mask" attention_scores_ps.chx 'store sd + mk' 'store sd + (mk * 0.0)'
mutant 3 "the keys turned by the cosine alone" model 'table rk.sn $X/sin.f32' 'table rk.sn $X/cos.f32'
mutant 3 "the queries not turned" model 'link rq.y -> as.q' 'link qn.y -> as.q'
mutant 3 "the output's gate read from the query" attn_gate_q.chx 'load qg\[i \* br, n ;' 'load qg[i * br, 0 ;'
mutant 3 "the keys where the values are read" model 'window ap.v V' 'window ap.v K'
mutant 3 "the queries' norm weights for the keys" model 'resident kn.w $W/fa.kn.f32' 'resident kn.w $W/fa.qn.f32'
mutant 3 "the first key head for every query head" attention_scores_ps.chx 'load k\[sp \* ts, h \* d ;' 'load k[sp * ts, 0 ;'
# the refusals of `attn` and `tables`
refuse() { # name, rule, status, the command
  name=$1; rule=$2; want=$3; shift 3
  status=0; "$@" > "$T/out.txt" 2> "$T/err.txt" || status=$?
  if [ "$status" -eq "$want" ] && grep -q "^error\[$rule\]" "$T/err.txt"; then echo "ok   refused ($rule): $name"; else echo "FAIL $name: status $status, wanted $want and error[$rule]: $(head -c 300 "$T/err.txt")"; fail=1; fi
}
mkdir "$T/r"
refuse "a layer that is not a number" qwen4-usage 2 "$H" attn "$T" "$T/m" x "$T/r"
refuse "a layer the store has not" qwen4-store 1 "$H" attn "$T" "$T/m" 4 "$T/r"
refuse "a directory that is not there" qwen4-write 1 "$H" attn "$T" "$T/m" 2 "$T/nowhere"
manifest c1 2a 35 > "$T/mb"
refuse "as many value heads as key heads" qwen4-config 1 "$H" attn "$T" "$T/mb" 2 "$T/r"
manifest c2 2a 35 > "$T/mb"
refuse "an attention head 100 wide" qwen4-config 1 "$H" attn "$T" "$T/mb" 3 "$T/r"
manifest c0 ea 35 > "$T/mb"
refuse "a convolution of half the channels" qwen4-tensor 1 "$H" attn "$T" "$T/mb" 2 "$T/r"
manifest c0 2a e5 > "$T/mb"
refuse "queries of half the rows" qwen4-tensor 1 "$H" attn "$T" "$T/mb" 3 "$T/r"
manifest c0 2a 36 > "$T/mb"
refuse "a blob that holds the keys where the queries are" qwen4-store 1 "$H" attn "$T" "$T/mb" 3 "$T/r"
refuse "steps that are not a number" qwen4-usage 2 "$H" tables "$T" "$T/m" x 64 "$T/r"
refuse "no steps" qwen4-table 1 "$H" tables "$T" "$T/m" 0 64 "$T/r"
refuse "100 positions" qwen4-table 1 "$H" tables "$T" "$T/m" $NS 100 "$T/r"
refuse "131072 positions" qwen4-table 1 "$H" tables "$T" "$T/m" $NS 131072 "$T/r"
refuse "tables into a directory that is not there" qwen4-write 1 "$H" tables "$T" "$T/m" $NS 64 "$T/nowhere"
manifest c3 2a 35 > "$T/mb"
refuse "a config.json with no rope_parameters" qwen4-config 1 "$H" tables "$T" "$T/mb" $NS 64 "$T/r"
manifest c4 2a 35 > "$T/mb"
refuse "a rope_theta of 1" qwen4-config 1 "$H" tables "$T" "$T/mb" $NS 64 "$T/r"
[ "$fail" -eq 0 ] && echo "qwen4_attn: ok"
exit $fail
