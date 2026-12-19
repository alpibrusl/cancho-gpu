# tests/nemochonk_toy.sh -- sourced by tests/nemochonk_host.sh and tests/nemochonk_mlp.sh: `toy`, which writes with awk, byte by byte, a NemoChonk GGUF of four layers of the four kinds
# (docs/nemochonk.md sections 9 and 11). It needs $T, a directory to work in.
# toy <out> <variant>: the GGUF, its bytes one a line in $T/bytes.txt, and $T/index (name type d0 d1 d2 offset-in-file) and $T/roles (tensor name, the base `weights` writes it to, a
# Q8_0's rows for its ones file) for variant none. Variants: none, state (ssm.state_size 64), notensor (blk.1.attn_v.weight missing), q8up (layer 2's experts' up as Q8_0), bias (the
# router's bias added to logits), nonorm (the experts' weights not normalised), and mlp (docs/nemochonk.md section 11: 64 wide, 64 experts of which 10 are taken, every value small
# and dyadic so that a layer's arithmetic is sane, the scales of MXFP4 in range, and the router's bias planted: nine experts far above, experts 20 and 37 equal and next, so that the tenth
# is 20 only if a tie goes to the smaller index).
toy() {
awk -v T="$T" -v VAR="$2" '
function rb(k, i) { return (i * 37 + 11 + 101 * int(i / 61) + 53 * k) % 256 }
function safe_half_hi(b) { return (int(b / 4) % 32 == 31) ? b - 4 : b }      # an f16 whose exponent is never all ones
function f32bits(v,   s, a, e) { if (v == 0) return 0; s = v < 0 ? 2147483648 : 0; a = v < 0 ? -v : v; e = int(log(a) / log(2)); while (2^e > a) e--; while (2^(e + 1) <= a) e++
  return s + (e + 127) * 8388608 + (a / 2^e - 1) * 8388608 }
function fval(k, n,   nm, ex, col) { # the value n, in the mlp toy, of the F32 or BF16 tensor k: dyadic, so exact in BF16 too
  nm = NAME[k]
  if (nm ~ /exp_probs_b/) return (n == 3 || n == 9 || n == 14 || n == 27 || n == 33 || n == 41 || n == 48 || n == 55 || n == 60) ? 10 : ((n == 20 || n == 37) ? 5 : 0)
  if (nm ~ /ffn_gate_inp/) { ex = int(n / D0[k]); col = n % D0[k]; if (ex == 37) ex = 20; return ((col * 13 + ex * 29 + 7) % 31 - 15) / 128 }
  if (nm ~ /hc_.*_mix/) return (int(n / 3) == n % 3 ? 0.75 : 0) + ((n * 5 + k) % 5 - 2) / 16
  if (nm ~ /hc_/) return 0.25 + ((n * 5 + k) % 4) / 8
  if (nm ~ /norm/) return 1 + ((n * 7 + k * 3) % 9 - 4) / 32
  return ((n * 13 + k * 7) % 33 - 16) / 64
}
function tb(k, i,   j, blk, row, e) {
  if (VAR == "mlp") {
    if (TY[k] == 0) return int(f32bits(fval(k, int(i / 4))) / 256 ^ (i % 4)) % 256
    if (TY[k] == 30) return int(f32bits(fval(k, int(i / 2))) / 65536 / 256 ^ (i % 2)) % 256
    if (TY[k] == 8) { j = i % 34; return j == 1 ? 32 + rb(k, i) % 4 : rb(k, i) }                                      # d of 2^-7 .. 2^-6
    if (TY[k] == 10) { j = i % 84; return j == 81 ? 32 + rb(k, i) % 4 : (j == 83 ? 28 + rb(k, i) % 4 : rb(k, i)) }    # d about 2^-7, dmin 2^-8
    if (TY[k] == 39) { j = i % 17; return j == 0 ? 119 + int(i / 17) % 3 : rb(k, i) }                                 # scales 2^-8 .. 2^-6
    return rb(k, i)
  }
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
function kvb(name, v) { if (VAR == "nonorm" && name == "nemochonk.expert_weights_norm") v = 0; str(name); u32(7); out(v); NKV++ }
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
  if (VAR == "mlp") { D = 64; NE = 64; NK = 10; FE = 64; FF = 96 }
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
  kvb("nemochonk.expert_weights_norm", 1); str("nemochonk.expert_weights_scale"); u32(6); out(113); out(61); out(74); out(64); NKV++   # 3.16 as binary32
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
