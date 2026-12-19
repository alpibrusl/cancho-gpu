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

# toy <out> <variant>: the GGUF, its bytes one a line in $T/bytes.txt, and $T/index (name type d0 d1 d2 offset-in-file) and $T/roles (tensor name, the base `weights` writes it to, a
# Q8_0's rows for its ones file) for variant none. Variants: none, state (ssm.state_size 64), notensor (blk.1.attn_v.weight missing), q8up (layer 2's experts' up as Q8_0), bias (the
# router's bias added to logits), big (an MXFP4 scale of 2^128 nowhere: none of these refuse on it; it is `none`'s twin with a row of 2^-9 .. 2^8 only).
toy() {
awk -v T="$T" -v VAR="$2" '
function rb(k, i) { return (i * 37 + 11 + 101 * int(i / 61) + 53 * k) % 256 }
function safe_half_hi(b) { return (int(b / 4) % 32 == 31) ? b - 4 : b }      # an f16 whose exponent is never all ones
function tb(k, i,   j, blk, row, e) {
  if (TY[k] == 8) { j = i % 34; return j == 1 ? safe_half_hi(rb(k, i)) : rb(k, i) }
  if (TY[k] == 10) { j = i % 84; return (j == 81 || j == 83) ? safe_half_hi(rb(k, i)) : rb(k, i) }
  if (TY[k] == 30) { j = i % 2; return (j == 1 && rb(k, i) % 128 == 127) ? rb(k, i) - 1 : rb(k, i) }
  if (TY[k] == 39) { blk = int(i / 17); j = i % 17; row = int(blk / (D0[k] / 32)); e = blk % (D0[k] / 32)
    if (j == 0) {
      if (row == 1 && e == 0) return 116            # 2^-11: the row takes 2^-2 into its scale
      if (row == 2 && e == 2) return 90             # 2^-37 among 2^-8 .. 2^-6: written as zeros
      if (row == 3 && e == 1) return 90             # 2^-37, but every code zero: no flush, the row unshifted
      if (row == 4 && e == 0) return 136            # 2^9: the row takes 2^1
      if (row == 5 && e == 3) return 140            # 2^13: the rest of the row is more than 2^17 below it and is written as zeros
      if (row == 5 && e == 2) return 122            # 2^-5, exactly 2^18 below it: the nearest block written as zeros
      return 119 + e % 3 }
    if (row == 3 && e == 1) return (i % 2) ? 136 : 0  # +0 and -0
    return rb(k, i) }
  return rb(k, i)
}
function out(b) { printf "%d\n", b > BYTES; NB++ }
function u32(v,   i) { for (i = 0; i < 4; i++) { out(v % 256); v = int(v / 256) } }
function u64(v) { u32(v); u32(0) }
function str(s,   i) { u64(length(s)); for (i = 1; i <= length(s); i++) out(ORD[substr(s, i, 1)]) }
function kvu(name, v) { if (VAR == "state" && name == "nemochonk.ssm.state_size") v = 64; str(name); u32(4); u32(v); NKV++ }
function kvs(name, v) { if (VAR == "bias" && name == "nemochonk.router_bias_space") v = "logit"; str(name); u32(8); str(v); NKV++ }
function bsize(ty, n) { return ty == 0 ? 4 * n : (ty == 30 ? 2 * n : (ty == 8 ? n / 32 * 34 : (ty == 39 ? n / 32 * 17 : n / 256 * 84))) }
function add(name, ty, d0, d1, d2, base, ones,   n) { # ggml type 0 F32, 30 BF16, 8 Q8_0, 39 MXFP4, 10 Q2_K; dims as ggml has them (the row length first)
  if (VAR == "notensor" && name == "blk.1.attn_v.weight") name = "blk.1.attn_vv.weight"
  if (VAR == "q8up" && name == "blk.2.ffn_up_exps.weight") ty = 8
  n = d0 * (d1 ? d1 : 1) * (d2 ? d2 : 1); NAME[NT] = name; TY[NT] = ty; D0[NT] = d0; D1[NT] = d1; D2[NT] = d2; EL[NT] = n; SZ[NT] = bsize(ty, n)
  OFF[NT] = DATA; DATA += SZ[NT]; DATA += (32 - DATA % 32) % 32; BASE[NT] = base; ONES[NT] = ones; NT++
}
function q8(l, part, pre, out, k, rows) { add("blk." l "." part, 8, k, rows, 0, pre l "." out, rows) }
function f32(l, part, pre, out, n, ty) { add("blk." l "." part, ty ? ty : 0, n, 0, 0, pre l "." out, 0) }
BEGIN {
  NT = 0; DATA = 0; NB = 0; NKV = 0; BYTES = T "/bytes.txt"; for (i = 1; i < 128; i++) ORD[sprintf("%c", i)] = i
  D = 32; NH = 2; HD = 32; GH = 1; GK = 128; GV = 64; R = 3; IH = 2; IK = 32; NE = 2; NK = 1; LAT = 256; FE = 128; FF = 64; V = 8; NL = 4
  split("f a e g", KIND, " ")
  for (l = 0; l < NL; l++) { kd = KIND[l + 1]
    f32(l, "hc_attn_read.weight", "h", "ar", 3); f32(l, "hc_attn_write.weight", "h", "aw", 3); add("blk." l ".hc_attn_mix.weight", 30, 3, 3, 0, "h" l ".am", 0); f32(l, "attn_norm.weight", "n", "attn", D)
    if (kd != "g") { f32(l, "hc_ffn_read.weight", "h", "fr", 3); f32(l, "hc_ffn_write.weight", "h", "fw", 3); add("blk." l ".hc_ffn_mix.weight", 30, 3, 3, 0, "h" l ".fm", 0); f32(l, "ffn_norm.weight", "n", "ffn", D) }
    if (kd == "a") {
      q8(l, "attn_q.weight", "a", "q", D, NH * HD); q8(l, "attn_k.weight", "a", "k", D, HD); q8(l, "attn_v.weight", "a", "v", D, HD); q8(l, "attn_output.weight", "a", "o", NH * HD, D)
      q8(l, "indexer.attn_k.weight", "a", "ik", D, IK); q8(l, "indexer.attn_q_b.weight", "a", "iq", D, IH * IK); add("blk." l ".indexer.proj.weight", 30, D, IH, 0, "a" l ".proj", 0)
      f32(l, "indexer.q_norm.weight", "a", "qn", D); f32(l, "indexer.q_norm.bias", "a", "qb", D); f32(l, "indexer.k_norm.weight", "a", "kn", IK); f32(l, "indexer.k_norm.bias", "a", "kb", IK)
    } else {
      q8(l, "attn_q.weight", "g", "q", D, GH * GK); q8(l, "attn_k.weight", "g", "k", D, R * GH * GK); q8(l, "attn_v.weight", "g", "v", D, R * GH * GV); q8(l, "attn_gate.weight", "g", "gate", D, GH * GV)
      q8(l, "attn_output.weight", "g", "out", GH * GV, D); q8(l, "ssm_alpha.weight", "g", "alpha", D, GH); q8(l, "ssm_beta.weight", "g", "beta", D, R * GH)
      add("blk." l ".ssm_conv1d.weight", 0, 4, GH * GK + R * (GH * GK + GH * GV), 0, "g" l ".conv", 0); f32(l, "ssm_a.weight", "g", "a", GH); f32(l, "ssm_dt.bias", "g", "dt", GH); f32(l, "ssm_norm.weight", "g", "norm", GH * GV)
    }
    if (kd == "f") { q8(l, "ffn_up.weight", "m", "up", D, FF); q8(l, "ffn_down.weight", "m", "down", FF, D) }
    if (kd == "a" || kd == "e") {
      f32(l, "hc_moe_read.weight", "h", "mr", 3); f32(l, "ffn_pre_exp_norm.weight", "n", "pre", D); f32(l, "ffn_routed_norm.weight", "n", "routed", LAT)
      add("blk." l ".ffn_gate_inp.weight", 0, D, NE, 0, "m" l ".router", 0); f32(l, "exp_probs_b.bias", "m", "bias", NE)
      q8(l, "ffn_latent_down.weight", "m", "lat_down", D, LAT); q8(l, "ffn_latent_up.weight", "m", "lat_up", LAT, D); q8(l, "ffn_up_shexp.weight", "m", "sh_up", D, FE); q8(l, "ffn_down_shexp.weight", "m", "sh_down", FE, D)
      add("blk." l ".ffn_up_exps.weight", 10, LAT, FE, NE, "x" l ".up", 0); add("blk." l ".ffn_down_exps.weight", 39, FE, LAT, NE, "x" l ".down", 0)
    }
  }
  add("token_embd.weight", 8, D, V, 0, "", 0); add("output.weight", 8, D, V, 0, "head", V); add("output_norm.weight", 0, D, 0, 0, "fnorm", 0); add("hc_head_read.weight", 0, 3, 0, 0, "hc_head", 0)
  # the header: the metadata first into its own list so that its count is known
  HB = T "/kv.txt"; BYTES = HB
  kvs("general.architecture", "nemochonk"); kvu("nemochonk.block_count", NL); kvu("nemochonk.embedding_length", D); kvu("nemochonk.attention.head_count", NH)
  kvu("nemochonk.attention.key_length", HD); kvu("nemochonk.attention.value_length", HD); kvu("nemochonk.ssm.group_count", GH); kvu("nemochonk.ssm.state_size", GK)
  kvu("nemochonk.ssm.inner_size", GH * GV); kvu("nemochonk.ssm.time_step_rank", GH); kvu("nemochonk.attention.indexer.head_count", IH); kvu("nemochonk.attention.indexer.key_length", IK)
  kvu("nemochonk.attention.indexer.top_k", 4); kvu("nemochonk.expert_count", NE); kvu("nemochonk.expert_used_count", NK); kvu("nemochonk.moe_latent_size", LAT)
  kvu("nemochonk.hyper_connection.count", 3); kvu("nemochonk.vocab_size", V); kvu("nemochonk.expert_gating_func", 2); kvs("nemochonk.router_bias_space", "score")
  kvu("tokenizer.ggml.eos_token_id", 2); kvu("tokenizer.ggml.bos_token_id", 1); kvu("general.alignment", 32)
  str("nemochonk.attention.layer_norm_rms_epsilon"); u32(6); out(172); out(197); out(39); out(55); NKV++       # 1e-5 as binary32
  close(HB); BYTES = T "/bytes.txt"; NB = 0
  out(71); out(71); out(85); out(70); u32(3); u64(NT); u64(NKV)
  while ((getline b < HB) > 0) out(b + 0)
  for (k = 0; k < NT; k++) { str(NAME[k]); nd = 1 + (D1[k] > 0) + (D2[k] > 0); u32(nd); u64(D0[k]); if (D1[k]) u64(D1[k]); if (D2[k]) u64(D2[k]); u32(TY[k]); u64(OFF[k]) }
  while (NB % 32) out(0)
  START = NB
  for (k = 0; k < NT; k++) { for (i = 0; i < SZ[k]; i++) out(tb(k, i)); while (NB % 32) out(0) }
  for (k = 0; k < NT; k++) { printf "%s %d %d %d %d %d\n", NAME[k], TY[k], D0[k], D1[k], D2[k], START + OFF[k] > (T "/index"); if (BASE[k] != "") printf "%s %s %d %d\n", NAME[k], BASE[k], TY[k], ONES[k] > (T "/roles") }
}'
awk '{ printf "\\%03o", $1; if (NR % 512 == 0) printf "\n" } END { printf "\n" }' "$T/bytes.txt" | while IFS= read -r line; do printf "$line"; done > "$1"
}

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
want="NL=4 D=32 NH=2 HD=32 NKV=1 GH=1 GK=128 GV=64 IH=2 IK=32 ITOP=4 NE=2 NK=1 LAT=256 FE=128 FF=64 NS=3 V=8 EPS=1e-5|kinds faeg|ends 2 1|"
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
toy "$T/v.gguf" notensor
refuse "a layer's tensor missing" nc-tensor 1 "$B" weights "$T/v.gguf" "$T/r"
toy "$T/v.gguf" q8up
refuse "the experts' up as Q8_0, not Q2_K" nc-kind 1 "$B" weights "$T/v.gguf" "$T/r"

if [ "$fail" -ne 0 ]; then echo "nemochonk_host: FAILED"; exit 1; fi
echo "nemochonk_host: ok"
