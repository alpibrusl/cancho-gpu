#!/bin/sh
# tests/qwen4_mlp.sh [session binary] -- the MLP half of a Qwen4 layer (models/qwen4_mlp.model, docs/qwen4.md section 10, stage Q2) without the model, on the CPU session (the gate)
# or, given its binary, the Metal one (by hand). A toy layer is written here byte by byte as a store (a manifest, a config.json and a safetensors blob a tensor, in the model's three
# formats: 4 streams of 64, a mix 32 wide, 128 experts of 32 of which 8 are taken); `qwen4_gpu mlp` writes the layer's files from it, the session runs the model file on them, and the
# eight experts, their weights and the four streams after the layer are held to awk's double arithmetic of the same definition, read from the same bytes. So the host's files and the
# model are held together: a file written wrong is a wrong stream. The eighth and ninth logits of the router are equal, so the eight are right only if a tie goes to the smaller index.
# Then mutants of the kernels and of the model file, each of which must change the answer, and the refusals of `mlp`, each with its rule.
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
D=64; MD=32; NE=128; EH=32; K=8; L=3
P=model.language_model.layers.$L
mkdir "$T/blobs" "$T/w" "$T/txt"
bin() { awk '{ printf "\\%03o", $1; if (NR % 512 == 0) printf "\n" } END { printf "\n" }' "$1" | while IFS= read -r line; do printf "$line"; done > "$2"; }
# every blob's bytes as numbers a line ($T/txt/<digest>), h.f32 the same way, and want.txt: the K indices, the K weights, then the 4 D values after the layer
awk -v D=$D -v MD=$MD -v NE=$NE -v EH=$EH -v K=$K -v T="$T" -v P="$P" '
function byte(m, i,   b) { b = (37 * i + 101 * int(i / 61) + 11 + 53 * m) % 256; return b % 128 == 127 ? b - 1 : b }
function e2m1(c,   k, v) { k = c % 8; v = k == 0 ? 0 : k == 1 ? 0.5 : k == 2 ? 1 : k == 3 ? 1.5 : k == 4 ? 2 : k == 5 ? 3 : k == 6 ? 4 : 6; return c >= 8 ? -v : v }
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
# an NVFP4 tensor m of NE experts of rows by cols: its value, and its blob (two codes a byte, the low one first; an E4M3 scale byte to 16 values, 1/8 to 3; an f32 scale an expert)
function sb4(m, g) { return SB[(g * 5 + 3 * int(g / 7) + m) % 8 + 1] }
function gs(m, e) { return (1 + (e * 3 + m) % 5) / 64 }
function v4(m, rows, cols, e, r, c,   b, i) { i = (e * rows + r) * cols / 2 + int(c / 2); b = byte(m, i); return e2m1(c % 2 == 0 ? b % 16 : int(b / 16)) * e4m3(sb4(m, (e * rows + r) * cols / 16 + int(c / 16))) * gs(m, e) }
function blob4(digest, name, m, rows, cols, ne,   i, a, b) { F = T "/txt/" digest; a = ne * rows * cols / 2; b = a + ne * rows * cols / 16
  head("{" meta("nvfp4") ent(name, "U32", ne "," rows "," cols / 8, 0, a) "," ent(name ".scale", "U8", ne "," rows "," cols / 16, a, b) "," ent(name ".global_scale", "F32", ne, b, b + 4 * ne) "}")
  for (i = 0; i < a; i++) out(byte(m, i)); for (i = 0; i < b - a; i++) out(sb4(m, i)); for (i = 0; i < ne; i++) { f32b(gs(m, i)); out(B0); out(B1); out(B2); out(B3) } close(F) }
# a BF16 tensor of n values V[0 .. n - 1] (each of 8 bits or fewer, so exact): the upper two bytes of its f32
function blobb(digest, name, shape, n,   i) { F = T "/txt/" digest; head("{" ent(name, "BF16", shape, 0, 2 * n) "}"); for (i = 0; i < n; i++) { f32b(V[i]); out(B2); out(B3) } close(F) }
function silu(v) { return v / (1 + exp(-v)) }
function sig(v) { return 1 / (1 + exp(-v)) }
BEGIN {
  Q = sprintf("%c", 34); for (i = 32; i < 127; i++) ORD[sprintf("%c", i)] = i
  split("52 56 60 64 68 59 49 66", SB, " ")
  # the streams, and the norm of each with its own weights (the file keeps a weight as what it differs from 1 by)
  F = T "/txt/h"; for (c = 0; c < 4 * D; c++) { h[c] = ((c * 37 + 11) % 29 - 14) / 8 + (c % 3) / 16; f32b(h[c]); out(B0); out(B1); out(B2); out(B3); V[c] = (c % 7) / 8 - 0.5 } close(F)
  blobb("01", P ".mlp_hyper_connection.hc_norm.weight", 4 * D, 4 * D)
  for (s = 0; s < 4; s++) { ss = 0; for (c = 0; c < D; c++) ss += h[s * D + c] ^ 2; rs = 1 / sqrt(ss / D + 0.000001); for (c = 0; c < D; c++) n[s * D + c] = h[s * D + c] * rs * (1 + V[s * D + c]) }
  # the mix: x is the row the block reads, ret the four weights of the return
  blob8("02", P ".mlp_hyper_connection.input_mix_weight_down.weight", 1, MD, 4 * D); blob8("03", P ".mlp_hyper_connection.input_mix_weight_up.weight", 2, 4 * D, MD); blob8("04", P ".mlp_hyper_connection.block_inject_weight.weight", 3, 4, 4 * D)
  for (r = 0; r < MD; r++) { v = 0; for (c = 0; c < 4 * D; c++) v += v8(1, MD, 4 * D, r, c) * n[c]; a[r] = silu(v / 4) }
  for (c = 0; c < D; c++) x[c] = 0
  for (r = 0; r < 4 * D; r++) { v = 0; for (c = 0; c < MD; c++) v += v8(2, 4 * D, MD, r, c) * a[c]; x[r % D] += sig(v) * n[r] / 4 }
  for (s = 0; s < 4; s++) { v = 0; for (c = 0; c < 4 * D; c++) v += v8(3, 4, 4 * D, s, c) * n[c]; ret[s] = 2 * sig(v / 4) }
  # the router: row 70 is row 5 again, and the last row that is not among the eight is made the eighth again, so that the eighth and the ninth logits are equal
  for (e = 0; e < NE; e++) { src = (e == 70) ? 5 : e; lg[e] = 0; for (c = 0; c < D; c++) { R[e, c] = ((src * src * 7 + src * 31 + c * 17 + 3 * int(c / 5) + (src % 7) * (c % 11)) % 23 - 11) / 16; lg[e] += R[e, c] * x[c] } }
  for (j = 0; j < K; j++) { best = -1; for (e = 0; e < NE; e++) if (!(e in seen) && (best < 0 || lg[e] > lg[best])) best = e; seen[best] = 1 }
  twin = NE - 1; while (twin in seen) twin--; for (c = 0; c < D; c++) R[twin, c] = R[best, c]; lg[twin] = lg[best]; printf "%d %d\n", best, twin > (T "/twin.txt")
  for (e = 0; e < NE; e++) for (c = 0; c < D; c++) V[e * D + c] = R[e, c]
  blobb("05", P ".mlp.gate.weight", NE "," D, NE * D)
  mx = lg[0]; for (e = 1; e < NE; e++) if (lg[e] > mx) mx = lg[e]
  tot = 0; for (j = 0; j < K; j++) { best = -1; for (e = 0; e < NE; e++) if (!(e in used) && (best < 0 || lg[e] > lg[best])) best = e; used[best] = 1; sel[j] = best; p[j] = exp(lg[best] - mx); tot += p[j] }
  # the experts taken, each with its weight, then the shared one under its gate
  blob4("0a", P ".mlp.experts.gate_up_proj.weight", 8, 2 * EH, D, NE); blob4("0b", P ".mlp.experts.down_proj.weight", 9, D, EH, NE)
  for (r = 0; r < D; r++) y[r] = 0
  for (j = 0; j < K; j++) { e = sel[j]
    for (r = 0; r < 2 * EH; r++) { gu[r] = 0; for (c = 0; c < D; c++) gu[r] += v4(8, 2 * EH, D, e, r, c) * x[c] }
    for (r = 0; r < EH; r++) act[r] = silu(gu[r]) * gu[EH + r]
    for (r = 0; r < D; r++) { v = 0; for (c = 0; c < EH; c++) v += v4(9, D, EH, e, r, c) * act[c]; y[r] += p[j] / tot * v } }
  blob8("06", P ".mlp.shared_expert.gate_proj.weight", 4, EH, D); blob8("07", P ".mlp.shared_expert.up_proj.weight", 5, EH, D); blob8("08", P ".mlp.shared_expert.down_proj.weight", 6, D, EH)
  for (c = 0; c < D; c++) V[c] = ((c * 5) % 9 - 4) / 32
  blobb("09", P ".mlp.shared_expert_gate.weight", "1," D, D)
  for (r = 0; r < EH; r++) { g = 0; u = 0; for (c = 0; c < D; c++) { g += v8(4, EH, D, r, c) * x[c]; u += v8(5, EH, D, r, c) * x[c] } act[r] = silu(g) * u }
  v1 = 0; for (c = 0; c < D; c++) v1 += V[c] * x[c]
  for (r = 0; r < D; r++) { v = 0; for (c = 0; c < EH; c++) v += v8(6, D, EH, r, c) * act[c]; y[r] += sig(v1) * v }
  for (j = 0; j < K; j++) printf "%d\n", sel[j] > (T "/want.txt"); for (j = 0; j < K; j++) printf "%.9g\n", p[j] / tot > (T "/want.txt")
  for (s = 0; s < 4; s++) for (c = 0; c < D; c++) printf "%.9g\n", h[s * D + c] + ret[s] * y[c] > (T "/want.txt")
  # faults, for the refusals: a router of half the experts, and experts of half the count
  for (e = 0; e < NE / 2; e++) for (c = 0; c < D; c++) V[e * D + c] = R[e, c]
  blobb("e5", P ".mlp.gate.weight", NE / 2 "," D, NE / 2 * D); blob4("ea", P ".mlp.experts.gate_up_proj.weight", 8, 2 * EH, D, NE / 2)
}'
for f in "$T"/txt/*; do bin "$f" "$T/blobs/sha256-$(basename "$f")"; done
mv "$T/blobs/sha256-h" "$T/h.f32"
config() { printf '{"text_config":{"hidden_size":%s,"hc_count":%s,"num_experts":%s,"num_experts_per_tok":%s,"moe_intermediate_size":%s,%s"shared_expert_intermediate_size":%s}}' "$D" "$1" "$NE" "$K" "$EH" "$2" "$3"; }
config 4 '"hc_lowrank":32,' $EH > "$T/blobs/sha256-c0"; config 3 '"hc_lowrank":32,' $EH > "$T/blobs/sha256-c1"; config 4 '' $EH > "$T/blobs/sha256-c2"; config 4 '"hc_lowrank":32,' 64 > "$T/blobs/sha256-c3"; printf '{"text_config":[' > "$T/blobs/sha256-c4"
manifest() { # the config's digest, the router's, the experts' first matrix's (or `none` for no config)
  { printf '{"layers":['
    [ "$1" = none ] || printf '{"mediaType":"application/vnd.ollama.image.json","digest":"sha256:%s","size":1,"name":"config.json"},' "$1"
    for t in "01 mlp_hyper_connection.hc_norm.weight" "02 mlp_hyper_connection.input_mix_weight_down.weight" "03 mlp_hyper_connection.input_mix_weight_up.weight" "04 mlp_hyper_connection.block_inject_weight.weight" \
      "$2 mlp.gate.weight" "06 mlp.shared_expert.gate_proj.weight" "07 mlp.shared_expert.up_proj.weight" "08 mlp.shared_expert.down_proj.weight" "09 mlp.shared_expert_gate.weight" "$3 mlp.experts.gate_up_proj.weight"; do
      printf '{"mediaType":"application/vnd.ollama.image.tensor","digest":"sha256:%s","size":1,"name":"%s.%s"},' "${t%% *}" "$P" "${t#* }"
    done
    printf '{"mediaType":"application/vnd.ollama.image.tensor","digest":"sha256:0b","size":1,"name":"%s.mlp.experts.down_proj.weight"}]}' "$P"; }
}
manifest c0 05 0a > "$T/m"
run() { # the answer of the session over the files of $T/w, a value a line, into $T/got.txt; the kernels of $1 and the model file $2
  printf '\n' | "$B" "$2" CHX="$1" W="$T/w" D=$D MD=$MD NE=$NE EH=$EH K=$K BN=16 SAVE=0 ANS=1 2>&1 | head -c 40000 | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/got.txt" || true
}
near() { # the K indices exactly, the rest within 2e-5 of the larger of 1 and the value: ok, or what differs
  paste "$T/got.txt" "$T/want.txt" | awk -v K=$K -v n="$(wc -l < "$T/want.txt")" 'NF != 2 { bad = "a line of " NF " fields: " $0; exit } { d = $1 - $2; if (d < 0) d = -d; s = ($2 < 0 ? -$2 : $2); if (s < 1) s = 1; if (NR <= K ? d != 0 : d > 2e-5 * s) { bad = "value " NR ": " $1 ", wanted " $2; exit } } END { if (bad != "") print bad; else if (NR != n) print NR " values, wanted " n; else print "ok" }'
}
MODEL=${QWEN4_MODEL:-models/qwen4_mlp.model}
if out=$("$H" mlp "$T" "$T/m" $L "$T/w" 2> "$T/err.txt") && [ "$out" = "layer $L: 4 streams of $D, $NE experts of $EH of which $K are taken; 0 values rounded to f16" ] \
  && [ "$(ls "$T/w" | tr '\n' ' ')" = "ar.f32 ex.down.g ex.down.q4 ex.down.s ex.gu.g ex.gu.q4 ex.gu.s hc.down.g hc.down.q8 hc.down.s hc.inject.f16 hc.norm.f32 hc.up.g hc.up.q8 hc.up.s route.f32 sh.down.g sh.down.q8 sh.down.s sh.gate.g sh.gate.q8 sh.gate.s sh.gate1.f16 sh.up.g sh.up.q8 sh.up.s sl.f32 zero_d.f32 " ]; then
  echo "ok   mlp: the layer's 28 files from the toy store, and no other"
else echo "FAIL mlp: \`${out:-}\` $(head -c 300 "$T/err.txt") $(ls "$T/w" | tr '\n' ' ')"; fail=1; fi
cp "$T/h.f32" "$T/w/h.f32"
read -r eighth twin < "$T/twin.txt"
eight=$(head -$K "$T/want.txt" | tr '\n' ' ')
case " $eight" in *" $twin "*) echo "FAIL the reference takes $twin, the equal of the eighth"; fail=1 ;; esac
if [ "$(sed -n ${K}p "$T/want.txt")" = "$eighth" ] && [ "$twin" -gt "$eighth" ]; then echo "ok   the reference's eight: $eight(the last has an equal, $twin, that is not taken)"; else echo "FAIL the reference's eight: $eight, the eighth $eighth and its equal $twin"; fail=1; fi
run "$CHX" "$MODEL"; r=$(near)
if [ "$r" = ok ]; then echo "ok   the MLP half of a layer from the host's files: the eight experts, their weights and the four streams as awk has them"; else echo "FAIL the MLP half of a layer: $r"; fail=1; fi
# mutants: a kernel or the model file changed by sed, run on the same files; each must be found in the text, must still answer numbers, and must not give the reference's answer
mkdir "$T/chx"
mutant() { # name, a kernel's file or `model`, the text, what replaces it
  cp tests/chx/*.chx "$T/chx/"; cp "$MODEL" "$T/m.model"
  if [ "$2" = model ]; then sed "s|$3|$4|" "$MODEL" > "$T/m.model"; if cmp -s "$MODEL" "$T/m.model"; then echo "FAIL the mutant's text was not found in the model file: $1"; fail=1; return; fi
  else sed "s|$3|$4|" "tests/chx/$2" > "$T/chx/$2"; if cmp -s "tests/chx/$2" "$T/chx/$2"; then echo "FAIL the mutant's text was not found in $2: $1"; fail=1; return; fi; fi
  run "$T/chx" "$T/m.model"; r=$(near)
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: $1"; fail=1
  elif [ "$(wc -l < "$T/got.txt" | tr -d ' ')" != "$(wc -l < "$T/want.txt" | tr -d ' ')" ] || grep -q '[^0-9e.+-]' "$T/got.txt"; then echo "FAIL the mutant did not run: $1: $(head -c 200 "$T/got.txt" | tr '\n' ' ')"; fail=1
  else echo "ok   the mutant is killed: $1"; fi
}
mutant "a ninth expert in the weights' sum" moe_soft.chx '(k - 0.5)' '(k + 0.5)'
mutant "the weights not divided by their sum" moe_soft.chx 'let wn = ek / tt' 'let wn = ek + (tt * 0.0)'
mutant "the mean over three streams" hc_mix4.chx 'let m3 = sigmoid u3' 'let m3 = u3 * 0.0'
mutant "the return's weight not doubled" hc_ret4.chx 'let w2 = s2 \* 2' 'let w2 = s2 * 1'
mutant "the return's logit not divided by 4" hc_ret4.chx 'let a1 = v1 \* 0.25' 'let a1 = v1 * 1.0'
mutant "an expert's two halves swapped" swiglu_halves.chx 'let sg = sigmoid &gt' 'let sg = sigmoid \&ut'
mutant "the shared expert without its gate" axpy_gate.chx 'let w = sigmoid g' 'let w = g * 0.0 + 1.0'
mutant "the mix's input not divided by the streams" model 'c=0.25' 'c=1.0'
mutant "the first stream's norm weights for every stream" hc_norm.chx 'load w\[0, i \* n ; 1, n\]' 'load w[0, 0 ; 1, n]'
mutant "the first slot's expert scale for every slot" model 'table $n.wg $W/$pre.g $NE $F32 by pk.idx $pick' 'table $n.wg $W/$pre.g $NE $F32 by pk.idx 0'
mutant "the shared expert's up matrix for its gate" model 'resident sg.wq $W/sh.gate.q8' 'resident sg.wq $W/sh.up.q8'
# the refusals of `mlp`
refuse() { # name, rule, status, the command
  name=$1; rule=$2; want=$3; shift 3
  status=0; "$@" > "$T/out.txt" 2> "$T/err.txt" || status=$?
  if [ "$status" -eq "$want" ] && grep -q "^error\[$rule\]" "$T/err.txt"; then echo "ok   refused ($rule): $name"; else echo "FAIL $name: status $status, wanted $want and error[$rule]: $(head -c 300 "$T/err.txt")"; fail=1; fi
}
mkdir "$T/r"
refuse "a layer that is not a number" qwen4-usage 2 "$H" mlp "$T" "$T/m" x "$T/r"
refuse "a layer the store has not" qwen4-store 1 "$H" mlp "$T" "$T/m" 4 "$T/r"
refuse "a directory that is not there" qwen4-write 1 "$H" mlp "$T" "$T/m" $L "$T/nowhere"
manifest none 05 0a > "$T/mb"
refuse "a store with no config.json" qwen4-store 1 "$H" mlp "$T" "$T/mb" $L "$T/r"
manifest ff 05 0a > "$T/mb"
refuse "a config.json that is not there" qwen4-read 1 "$H" mlp "$T" "$T/mb" $L "$T/r"
manifest c4 05 0a > "$T/mb"
refuse "a config.json that is not JSON" qwen4-config 1 "$H" mlp "$T" "$T/mb" $L "$T/r"
manifest c2 05 0a > "$T/mb"
refuse "a config.json with no hc_lowrank" qwen4-config 1 "$H" mlp "$T" "$T/mb" $L "$T/r"
manifest c1 05 0a > "$T/mb"
refuse "three streams" qwen4-config 1 "$H" mlp "$T" "$T/mb" $L "$T/r"
manifest c3 05 0a > "$T/mb"
refuse "a shared expert wider than the others" qwen4-config 1 "$H" mlp "$T" "$T/mb" $L "$T/r"
manifest c0 e5 0a > "$T/mb"
refuse "a router of half the experts" qwen4-tensor 1 "$H" mlp "$T" "$T/mb" $L "$T/r"
manifest c0 05 ea > "$T/mb"
refuse "experts of half the count" qwen4-tensor 1 "$H" mlp "$T" "$T/mb" $L "$T/r"
manifest c0 01 0a > "$T/mb"
refuse "a blob that holds another tensor where the router is" qwen4-store 1 "$H" mlp "$T" "$T/mb" $L "$T/r"
# the down matrix of the hyper-connection with its last byte 0xFF: a code that is not a number or a block scale that is not, whichever the blob holds last; written as stored
cp "$T/blobs/sha256-02" "$T/blobs/sha256-e2"; printf '\377' | dd of="$T/blobs/sha256-e2" bs=1 seek=$(($(wc -c < "$T/blobs/sha256-02") - 1)) conv=notrunc 2> /dev/null
sed 's/sha256:02"/sha256:e2"/' "$T/m" > "$T/mb"
refuse "an MXFP8 byte that is not a number" qwen4-code 1 "$H" mlp "$T" "$T/mb" $L "$T/r"
[ "$fail" -eq 0 ] && echo "qwen4_mlp: ok"
exit $fail
