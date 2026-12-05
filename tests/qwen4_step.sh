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
D=64; MD=32; NE=64; EH=32; K=8; NK=4; NQ=4; NKV=2; QD=64; NL=4; V=64; PE=64; HPN=2; PER=8; EOS=5; THETA=10000
IDS="9 5 17 42 23"; NS=5
mkdir "$T/blobs" "$T/w" "$T/x" "$T/txt"
bin() { awk '{ printf "\\%03o", $1; if (NR % 512 == 0) printf "\n" } END { printf "\n" }' "$1" | while IFS= read -r line; do printf "$line"; done > "$2"; }
# every blob's bytes as numbers a line ($T/txt/<digest>), names.txt (a digest and its tensor's name a line, for the manifest), and want.txt: the 4 D values after the last
# layer and the V logits, step after step
toy() { # the ids, the directory (which has txt/)
awk -v D=$D -v MD=$MD -v NE=$NE -v EH=$EH -v K=$K -v NK=$NK -v NQ=$NQ -v NKV=$NKV -v QD=$QD -v NL=$NL -v V=$V -v PE=$PE -v HPN=$HPN -v PER=$PER -v EOS=$EOS -v THETA=$THETA -v IDS="$1" -v T="$2" '
function byte(m, i,   b) { b = (37 * i + 101 * int(i / 61) + 11 + 53 * m) % 256; return b % 128 == 127 ? b - 1 : b }
function e2m1(c,   k, v) { k = c % 8; v = k == 0 ? 0 : k == 1 ? 0.5 : k == 2 ? 1 : k == 3 ? 1.5 : k == 4 ? 2 : k == 5 ? 3 : k == 6 ? 4 : 6; return c >= 8 ? -v : v }
function e4m3(b,   e, f, v) { e = int(b / 8) % 16; f = b % 8; v = e == 0 ? f / 8 * 2^-6 : (1 + f / 8) * 2^(e - 7); return b >= 128 ? -v : v }
function out(b) { printf "%d\n", b > F }
function u64(v,   i) { for (i = 0; i < 8; i++) { out(v % 256); v = int(v / 256) } }
function head(s,   i) { u64(length(s)); for (i = 1; i <= length(s); i++) out(ORD[substr(s, i, 1)]) }
function ent(name, dtype, shape, a, b) { return Q name Q ":{" Q "dtype" Q ":" Q dtype Q "," Q "shape" Q ":[" shape "]," Q "data_offsets" Q ":[" a "," b "]}" }
function meta(q) { return Q "__metadata__" Q ":{" Q "quant_type" Q ":" Q q Q "}," }
function blob(name) { NB++; F = T "/txt/" sprintf("%04d", NB); printf "%04d %s\n", NB, name > (T "/names.txt") }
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
function blob8(name, m, rows, cols,   i) { blob(name)
  head("{" meta("mxfp8") ent(name, "U32", rows "," cols / 4, 0, rows * cols) "," ent(name ".scale", "U8", rows "," cols / 32, rows * cols, rows * cols + rows * cols / 32) "}")
  for (i = 0; i < rows * cols; i++) out(byte(m, i)); for (i = 0; i < rows * cols / 32; i++) out(sb8(m, i)); close(F) }
# an NVFP4 tensor m of ne experts of rows by cols: its value, and its blob (two codes a byte, the low one first; an E4M3 scale byte to 16 values, 1/8 to 3; an f32 scale an expert)
function sb4(m, g) { return SB[(g * 5 + 3 * int(g / 7) + m) % 8 + 1] }
function gs(m, e) { return (1 + (e * 3 + m) % 5) / 64 }
function v4(m, rows, cols, e, r, c,   b, i) { i = (e * rows + r) * cols / 2 + int(c / 2); b = byte(m, i); return e2m1(c % 2 == 0 ? b % 16 : int(b / 16)) * e4m3(sb4(m, (e * rows + r) * cols / 16 + int(c / 16))) * gs(m, e) }
function blob4(name, m, rows, cols, ne,   i, a, b) { blob(name); a = ne * rows * cols / 2; b = a + ne * rows * cols / 16
  head("{" meta("nvfp4") ent(name, "U32", ne "," rows "," cols / 8, 0, a) "," ent(name ".scale", "U8", ne "," rows "," cols / 16, a, b) "," ent(name ".global_scale", "F32", ne, b, b + 4 * ne) "}")
  for (i = 0; i < a; i++) out(byte(m, i)); for (i = 0; i < b - a; i++) out(sb4(m, i)); for (i = 0; i < ne; i++) { f32b(gs(m, i)); out(B0); out(B1); out(B2); out(B3) } close(F) }
# a shard m of the n-gram table, rows of 16 values: NVFP4 of two dimensions with one f32 scale
function blobsh(name, m, rows,   i) { blob(name)
  head("{" meta("nvfp4") ent(name, "U32", rows ",2", 0, 8 * rows) "," ent(name ".scale", "U8", rows ",1", 8 * rows, 9 * rows) "," ent(name ".global_scale", "F32", "", 9 * rows, 9 * rows + 4) "}")
  for (i = 0; i < 8 * rows; i++) out(byte(m, i)); for (i = 0; i < rows; i++) out(sb4(m, i)); f32b(gs(m, 0)); out(B0); out(B1); out(B2); out(B3); close(F) }
function vsh(m, at, i,   b) { b = byte(m, at * 8 + int(i / 2)); return e2m1(i % 2 == 0 ? b % 16 : int(b / 16)) * e4m3(sb4(m, at)) * gs(m, 0) }
# a BF16 tensor m of n values: value i (of 5 bits, so exact), and its blob (the upper two bytes of each f32)
function bv(m, i) { return ((i * 13 + 7 * int(i / 11) + m * 5) % 31 - 15) / 32 }
function blobb(name, shape, n, m,   i) { blob(name); head("{" ent(name, "BF16", shape, 0, 2 * n) "}"); for (i = 0; i < n; i++) { f32b(bv(m, i)); out(B2); out(B3) } close(F) }
# an I64 tensor of n values, value i the four 16-bit limbs L[i, 0 .. 3], the low one first
function blobi(name, n,   i, j) { blob(name); head("{" ent(name, "I64", n, 0, 8 * n) "}"); for (i = 0; i < n; i++) for (j = 0; j < 4; j++) { out(L[i, j] % 256); out(int(L[i, j] / 256)) } close(F) }
function silu(v) { return v / (1 + exp(-v)) }
function sig(v) { return 1 / (1 + exp(-v)) }
function xor16(a, b,   r, i, p) { r = 0; p = 1; for (i = 0; i < 16; i++) { if ((a % 2) != (b % 2)) r += p; a = int(a / 2); b = int(b / 2); p *= 2 } return r }
# the hyper-connection whose tensors are m + 1 .. m + 4, over the streams h: n the normed streams, x the row a block reads, ret the four weights of the return
function hyper(m, withret,   s, c, r, ss, rs, v) {
  for (s = 0; s < 4; s++) { ss = 0; for (c = 0; c < D; c++) ss += h[s * D + c] ^ 2; rs = 1 / sqrt(ss / D + 0.000001); for (c = 0; c < D; c++) n[s * D + c] = h[s * D + c] * rs * (1 + bv(m + 1, s * D + c)) }
  for (r = 0; r < MD; r++) { v = 0; for (c = 0; c < 4 * D; c++) v += v8(m + 2, MD, 4 * D, r, c) * n[c]; a[r] = silu(v / 4) }
  for (c = 0; c < D; c++) x[c] = 0
  for (r = 0; r < 4 * D; r++) { v = 0; for (c = 0; c < MD; c++) v += v8(m + 3, 4 * D, MD, r, c) * a[c]; x[r % D] += sig(v) * n[r] / 4 }
  if (withret) for (s = 0; s < 4; s++) { v = 0; for (c = 0; c < 4 * D; c++) v += v8(m + 4, 4, 4 * D, s, c) * n[c]; ret[s] = 2 * sig(v / 4) }
}
function back(  s, c) { for (s = 0; s < 4; s++) for (c = 0; c < D; c++) h[s * D + c] += ret[s] * y[c] }
# layer l, a gated-delta layer, at step t, from x to y; its tensors are m + 5 .. m + 13
function linear(l, m, t,   ch, c, v, j, i, hv, r, ss, qs, ks, bt, g, pa, pb, kv, d, o, z) {
  for (ch = 0; ch < CH; ch++) { v = 0; for (c = 0; c < D; c++) v += QKV[l, ch, c] * x[c]; cur[ch] = v }
  for (ch = 0; ch < CH; ch++) { cy[ch] = silu(p0[l, ch] * bv(m + 10, ch * 4) + p1[l, ch] * bv(m + 10, ch * 4 + 1) + p2[l, ch] * bv(m + 10, ch * 4 + 2) + cur[ch] * bv(m + 10, ch * 4 + 3)); p0[l, ch] = p1[l, ch]; p1[l, ch] = p2[l, ch]; p2[l, ch] = cur[ch] }
  for (i = 0; i < NK; i++) { qs = 0; ks = 0; for (j = 0; j < 128; j++) { qs += cy[i * 128 + j] ^ 2; ks += cy[(NK + i) * 128 + j] ^ 2 }
    for (j = 0; j < 128; j++) { qn[i, j] = cy[i * 128 + j] / sqrt(qs + 0.000001) / sqrt(128); kn[i, j] = cy[(NK + i) * 128 + j] / sqrt(ks + 0.000001) } }
  for (hv = 0; hv < 2 * NK; hv++) { i = int(hv / 2); pa = 0; pb = 0; for (c = 0; c < D; c++) { pa += bv(m + 8, hv * D + c) * x[c]; pb += bv(m + 9, hv * D + c) * x[c] }
    bt = sig(pb); g = exp(-exp(bv(m + 11, hv)) * log(1 + exp(pa + bv(m + 12, hv)))); ss = 0
    for (r = 0; r < 128; r++) { kv = 0; for (j = 0; j < 128; j++) { S[l, hv, j, r] *= g; kv += S[l, hv, j, r] * kn[i, j] }
      d = (cy[(2 * NK + hv) * 128 + r] - kv) * bt; o = 0; for (j = 0; j < 128; j++) { S[l, hv, j, r] += kn[i, j] * d; o += S[l, hv, j, r] * qn[i, j] }
      ov[r] = o; ss += o * o }
    for (r = 0; r < 128; r++) { z = 0; for (c = 0; c < D; c++) z += ZM[l, hv * 128 + r, c] * x[c]; of[hv * 128 + r] = ov[r] / sqrt(ss / 128 + 0.000001) * bv(m + 13, r) * sig(z) } }
  for (r = 0; r < D; r++) { v = 0; for (c = 0; c < CH / 2; c++) v += OL[l, r, c] * of[c]; y[r] = v }
}
# the first QD / 4 of a head turned by position t
function rot(t,   c, an, lo, hi) { for (c = 0; c < QD / 8; c++) { an = t * THETA ^ (-c / (QD / 8)); lo = hd[c] * cos(an) - hd[c + QD / 8] * sin(an); hi = hd[c + QD / 8] * cos(an) + hd[c] * sin(an); hd[c] = lo; hd[c + QD / 8] = hi } }
# layer l, a full-attention layer, at step t, from x to y; its tensors are m + 15 .. m + 20
function full(l, m, t,   hq, hk, j, c, v, w, ss, p, mx, tot, r) {
  for (hq = 0; hq < NQ; hq++) { ss = 0
    for (j = 0; j < 2 * QD; j++) { v = 0; for (c = 0; c < D; c++) v += bv(m + 15, (hq * 2 * QD + j) * D + c) * x[c]; qg[hq, j] = v; if (j < QD) ss += v * v }
    for (j = 0; j < QD; j++) hd[j] = qg[hq, j] / sqrt(ss / QD + 0.000001) * (1 + bv(m + 18, j))
    rot(t); for (j = 0; j < QD; j++) q[hq, j] = hd[j] }
  for (hk = 0; hk < NKV; hk++) { ss = 0
    for (j = 0; j < QD; j++) { v = 0; w = 0; for (c = 0; c < D; c++) { v += bv(m + 16, (hk * QD + j) * D + c) * x[c]; w += bv(m + 17, (hk * QD + j) * D + c) * x[c] } kk[j] = v; ss += v * v; VC[l, t, hk, j] = w }
    for (j = 0; j < QD; j++) hd[j] = kk[j] / sqrt(ss / QD + 0.000001) * (1 + bv(m + 19, j))
    rot(t); for (j = 0; j < QD; j++) KC[l, t, hk, j] = hd[j] }
  for (hq = 0; hq < NQ; hq++) { hk = int(hq / (NQ / NKV)); mx = -1e30
    for (p = 0; p <= t; p++) { v = 0; for (j = 0; j < QD; j++) v += KC[l, p, hk, j] * q[hq, j]; sc[p] = v / sqrt(QD); if (sc[p] > mx) mx = sc[p] }
    tot = 0; for (p = 0; p <= t; p++) { sc[p] = exp(sc[p] - mx); tot += sc[p] }
    for (j = 0; j < QD; j++) { v = 0; for (p = 0; p <= t; p++) v += sc[p] / tot * VC[l, p, hk, j]; of[hq * QD + j] = v * sig(qg[hq, QD + j]) } }
  for (r = 0; r < D; r++) { v = 0; for (c = 0; c < NQ * QD; c++) v += v8(m + 20, D, NQ * QD, r, c) * of[c]; y[r] = v }
}
# the router of layer l (its row e at column c), and the MLP half from x to y: its tensors are m + 25 .. m + 31
function rw(l, e, c) { return ((e * e * 7 + e * 31 + c * 17 + 3 * int(c / 5) + (e % 7) * (c % 11) + l * 13) % 23 - 11) / 16 }
function moe(l, m,   e, c, j, best, mx, tot, r, v, g, u, v1, used, lg, sel, p, gu, act) {
  for (e = 0; e < NE; e++) { lg[e] = 0; for (c = 0; c < D; c++) lg[e] += rw(l, e, c) * x[c] }
  mx = lg[0]; for (e = 1; e < NE; e++) if (lg[e] > mx) mx = lg[e]
  tot = 0; for (j = 0; j < K; j++) { best = -1; for (e = 0; e < NE; e++) if (!(e in used) && (best < 0 || lg[e] > lg[best])) best = e; used[best] = 1; sel[j] = best; p[j] = exp(lg[best] - mx); tot += p[j] }
  for (r = 0; r < D; r++) y[r] = 0
  for (j = 0; j < K; j++) { e = sel[j]
    for (r = 0; r < 2 * EH; r++) { gu[r] = 0; for (c = 0; c < D; c++) gu[r] += v4(m + 30, 2 * EH, D, e, r, c) * x[c] }
    for (r = 0; r < EH; r++) act[r] = silu(gu[r]) * gu[EH + r]
    for (r = 0; r < D; r++) { v = 0; for (c = 0; c < EH; c++) v += v4(m + 31, D, EH, e, r, c) * act[c]; y[r] += p[j] / tot * v } }
  for (r = 0; r < EH; r++) { g = 0; u = 0; for (c = 0; c < D; c++) { g += v8(m + 26, EH, D, r, c) * x[c]; u += v8(m + 27, EH, D, r, c) * x[c] } act[r] = silu(g) * u }
  v1 = 0; for (c = 0; c < D; c++) v1 += bv(m + 29, c) * x[c]
  for (r = 0; r < D; r++) { v = 0; for (c = 0; c < EH; c++) v += v8(m + 28, D, EH, r, c) * act[c]; y[r] += sig(v1) * v }
}
# the n-gram rows of step t: the 64-bit product of an id and a multiplier in 16-bit limbs, the xor of two or three of them, and its remainder by a head'"'"'s size, never negative
function mul(id, s,   i, c, v) { c = 0; for (i = 0; i < 4; i++) { v = L[s, i] * id + c; PR[s, i] = v % 65536; c = int(v / 65536) } }
function rows(t,   s, i, id, start, j, hdn, r, p, neg) {
  start = 0; for (j = 0; j < t; j++) if (ID[j] == EOS) start = j + 1
  for (s = 0; s < 3; s++) { id = (t - s >= start) ? ID[t - s] : EOS; mul(id, s) }
  for (i = 0; i < 4; i++) { M2[i] = xor16(PR[0, i], PR[1, i]); M3[i] = xor16(M2[i], PR[2, i]) }
  for (hdn = 0; hdn < 2 * HPN; hdn++) { r = 0; for (i = 3; i >= 0; i--) r = (r * 65536 + (hdn < HPN ? M2[i] : M3[i])) % SZ[hdn]
    neg = (hdn < HPN ? M2[3] : M3[3]) >= 32768
    if (neg) { p = 1; for (i = 0; i < 4; i++) p = (p * 65536) % SZ[hdn]; r = ((r - p) % SZ[hdn] + SZ[hdn]) % SZ[hdn]; NEG++ }
    ROW[hdn] = r + OF[hdn] }
}
# the PLE at step t, on the streams h; its tensors are 440 .. 445, its shards 450 on; PP is the convolution'"'"'s nine rows before
function ple(t,   hdn, i, e, s, c, r, v, ss, rs, key, val, qy, g, gv, gvn, w) {
  rows(t)
  for (hdn = 0; hdn < 2 * HPN; hdn++) for (i = 0; i < 16; i++) e[hdn * 16 + i] = vsh(450 + int(ROW[hdn] / PER), ROW[hdn] % PER, i)
  for (r = 0; r < 4 * D; r++) { v = 0; for (c = 0; c < PE; c++) v += v8(440, 4 * D, PE, r, c) * e[c]; key[r] = v }
  for (r = 0; r < D; r++) { v = 0; for (c = 0; c < PE; c++) v += v8(441, D, PE, r, c) * e[c]; val[r] = v }
  for (s = 0; s < 4; s++) { ss = 0; for (c = 0; c < D; c++) ss += key[s * D + c] ^ 2; rs = 1 / sqrt(ss / D + 0.000001); for (c = 0; c < D; c++) key[s * D + c] *= rs * (1 + bv(442, s * D + c))
    ss = 0; for (c = 0; c < D; c++) ss += h[s * D + c] ^ 2; rs = 1 / sqrt(ss / D + 0.000001); g = 0; for (c = 0; c < D; c++) g += key[s * D + c] * h[s * D + c] * rs * (1 + bv(443, s * D + c))
    g /= sqrt(D); v = sqrt((g < 0 ? -g : g) > 0.000001 ? (g < 0 ? -g : g) : 0.000001); g = g > 0 ? v : -v
    ss = 0; for (c = 0; c < D; c++) { gv[s * D + c] = sig(g) * val[c]; ss += gv[s * D + c] ^ 2 }
    rs = 1 / sqrt(ss / D + 0.000001); for (c = 0; c < D; c++) gvn[s * D + c] = gv[s * D + c] * rs * (1 + bv(444, s * D + c)) }
  for (c = 0; c < 4 * D; c++) { w = PP[0, c] * bv(445, c * 4) + PP[3, c] * bv(445, c * 4 + 1) + PP[6, c] * bv(445, c * 4 + 2) + gvn[c] * bv(445, c * 4 + 3)
    for (r = 0; r < 8; r++) PP[r, c] = PP[r + 1, c]
    PP[8, c] = gvn[c]; h[c] += gv[c] + silu(w) }
}
BEGIN {
  Q = sprintf("%c", 34); for (i = 32; i < 127; i++) ORD[sprintf("%c", i)] = i
  split("52 56 60 64 68 59 49 66", SB, " "); NS = split(IDS, tmp, " "); for (i = 1; i <= NS; i++) ID[i - 1] = tmp[i]
  CH = 4 * NK * 128; R = "model.language_model."
  for (l = 0; l < NL; l++) { m = 100 * l; P = R "layers." l "."
    blobb(P "attn_hyper_connection.hc_norm.weight", 4 * D, 4 * D, m + 1); blob8(P "attn_hyper_connection.input_mix_weight_down.weight", m + 2, MD, 4 * D)
    blob8(P "attn_hyper_connection.input_mix_weight_up.weight", m + 3, 4 * D, MD); blob8(P "attn_hyper_connection.block_inject_weight.weight", m + 4, 4, 4 * D)
    if (l % 4 != 3) { P = R "layers." l ".linear_attn."
      blob8(P "in_proj_qkv.weight", m + 5, CH, D); blob8(P "in_proj_z.weight", m + 6, CH / 2, D); blob8(P "out_proj.weight", m + 7, D, CH / 2)
      blobb(P "in_proj_a.weight", 2 * NK "," D, 2 * NK * D, m + 8); blobb(P "in_proj_b.weight", 2 * NK "," D, 2 * NK * D, m + 9); blobb(P "conv1d.weight", CH ",1,4", 4 * CH, m + 10)
      blobb(P "A_log", 2 * NK, 2 * NK, m + 11); blobb(P "dt_bias", 2 * NK, 2 * NK, m + 12); blobb(P "norm.weight", 128, 128, m + 13)
      for (r = 0; r < CH; r++) for (c = 0; c < D; c++) QKV[l, r, c] = v8(m + 5, CH, D, r, c)
      for (r = 0; r < CH / 2; r++) for (c = 0; c < D; c++) ZM[l, r, c] = v8(m + 6, CH / 2, D, r, c)
      for (r = 0; r < D; r++) for (c = 0; c < CH / 2; c++) OL[l, r, c] = v8(m + 7, D, CH / 2, r, c)
    } else { P = R "layers." l ".self_attn."
      blobb(P "q_proj.weight", 2 * NQ * QD "," D, 2 * NQ * QD * D, m + 15); blobb(P "k_proj.weight", NKV * QD "," D, NKV * QD * D, m + 16); blobb(P "v_proj.weight", NKV * QD "," D, NKV * QD * D, m + 17)
      blobb(P "q_norm.weight", QD, QD, m + 18); blobb(P "k_norm.weight", QD, QD, m + 19); blob8(P "o_proj.weight", m + 20, D, NQ * QD) }
    P = R "layers." l "."
    blobb(P "mlp_hyper_connection.hc_norm.weight", 4 * D, 4 * D, m + 21); blob8(P "mlp_hyper_connection.input_mix_weight_down.weight", m + 22, MD, 4 * D)
    blob8(P "mlp_hyper_connection.input_mix_weight_up.weight", m + 23, 4 * D, MD); blob8(P "mlp_hyper_connection.block_inject_weight.weight", m + 24, 4, 4 * D)
    blob(P "mlp.gate.weight"); head("{" ent(P "mlp.gate.weight", "BF16", NE "," D, 0, 2 * NE * D) "}"); for (e = 0; e < NE; e++) for (c = 0; c < D; c++) { f32b(rw(l, e, c)); out(B2); out(B3) } close(F)
    blob8(P "mlp.shared_expert.gate_proj.weight", m + 26, EH, D); blob8(P "mlp.shared_expert.up_proj.weight", m + 27, EH, D); blob8(P "mlp.shared_expert.down_proj.weight", m + 28, D, EH)
    blobb(P "mlp.shared_expert_gate.weight", "1," D, D, m + 29); blob4(P "mlp.experts.gate_up_proj.weight", m + 30, 2 * EH, D, NE); blob4(P "mlp.experts.down_proj.weight", m + 31, D, EH, NE) }
  # the PLE, of layer 1: multipliers near 2^63 (the second negative), four heads of sizes 7, 11, 13 and 5 over 36 rows in shards of PER
  P = R "layers.1.ple."
  blob8(P "key_proj.weight", 440, 4 * D, PE); blob8(P "value_proj.weight", 441, D, PE); blobb(P "norm_key.weight", 4 * D, 4 * D, 442); blobb(P "norm_query.weight", 4 * D, 4 * D, 443)
  blobb(P "norm_conv.weight", 4 * D, 4 * D, 444); blobb(P "conv1d.weight", 4 * D ",1,4", 16 * D, 445)
  split("4660 22136 39612 15855 48879 291 17767 35243 4369 8738 3855 28673", tmp, " "); for (i = 0; i < 12; i++) L[int(i / 4), i % 4] = tmp[i + 1]
  blobi(P "ple_embedding.layer_multipliers", 3)
  split("7 11 13 5", SZ0, " "); split("0 7 18 31", OF0, " "); for (i = 0; i < 4; i++) { SZ[i] = SZ0[i + 1]; OF[i] = OF0[i + 1] }
  for (i = 0; i < 4; i++) { SV[i, 0] = SZ[i]; SV[i, 1] = 0; SV[i, 2] = 0; SV[i, 3] = 0 }
  for (i = 0; i < 4; i++) for (j = 0; j < 4; j++) { KEEP[i, j] = L[i, j]; L[i, j] = SV[i, j] }
  blobi(P "ple_embedding.ngram_heads_vocab_sizes", 4)
  for (i = 0; i < 4; i++) { L[i, 0] = OF[i]; L[i, 1] = 0; L[i, 2] = 0; L[i, 3] = 0 }
  blobi(P "ple_embedding.ngram_heads_offsets", 4)
  L[1, 0] = 0; blobi(P "ple_embedding.ngram_heads_vocab_sizes", 4); L[1, 0] = OF[1]     # a fault, for a refusal: a head of size 0 (it is the last blob of that name: the manifest names it by number)
  for (i = 0; i < 4; i++) for (j = 0; j < 4; j++) L[i, j] = KEEP[i, j]
  for (s = 0; s < 5; s++) blobsh(P "ple_embedding.ngram_embedding.shard_" s ".weight", 450 + s, PER)
  # the embedding, the mixer and the head
  blobb(R "embed_tokens.weight", V "," D, V * D, 460); blobb(R "hyper_connection_mixer.hc_norm.weight", 4 * D, 4 * D, 471)
  blob8(R "hyper_connection_mixer.input_mix_weight_down.weight", 472, MD, 4 * D); blob8(R "hyper_connection_mixer.input_mix_weight_up.weight", 473, 4 * D, MD); blob8("lm_head.weight", 480, V, D)
  blob8("lm_head.weight", 480, V / 2, D)     # a fault, for a refusal: a head of half the rows
  for (t = 0; t < NS; t++) {
    for (c = 0; c < 4 * D; c++) h[c] = bv(460, ID[t] * D + c % D)
    for (l = 0; l < NL; l++) { m = 100 * l
      if (l == 1) ple(t)
      hyper(m, 1); if (l % 4 != 3) linear(l, m, t); else full(l, m, t)
      back(); hyper(m + 20, 1); moe(l, m); back() }
    for (c = 0; c < 4 * D; c++) printf "%.9g\n", h[c] > (T "/want.txt")
    hyper(470, 0); for (r = 0; r < V; r++) { v = 0; for (c = 0; c < D; c++) v += v8(480, V, D, r, c) * x[c]; printf "%.9g\n", v > (T "/want.txt") } }
  printf "%d\n", NEG > (T "/neg.txt")
}'
}
toy "$IDS" "$T"
for f in "$T"/txt/*; do bin "$f" "$T/blobs/sha256-$(basename "$f")"; done
config() { # the layers, the vocabulary, the n-gram's tokens
  printf '{"text_config":{"hidden_size":%s,"hc_count":4,"hc_lowrank":%s,"num_experts":%s,"num_experts_per_tok":%s,"moe_intermediate_size":%s,"shared_expert_intermediate_size":%s,' "$D" "$MD" "$NE" "$K" "$EH" "$EH"
  printf '"linear_num_key_heads":%s,"linear_num_value_heads":%s,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,' "$NK" "$((2 * NK))"
  printf '"num_attention_heads":%s,"num_key_value_heads":%s,"head_dim":%s,"rope_parameters":{"rope_theta":%s},' "$NQ" "$NKV" "$QD" "$THETA"
  printf '%s"vocab_size":%s,"ple_embed_dim":%s,"eos_token_id":%s,"heads_per_ngram":%s,"ngram_size":%s}}' "$1" "$2" "$PE" "$EOS" "$HPN" "$3"; }
config '"num_hidden_layers":4,' $V 3 > "$T/blobs/sha256-c0"; config '' $V 3 > "$T/blobs/sha256-c1"; config '"num_hidden_layers":4,' 60 3 > "$T/blobs/sha256-c2"; config '"num_hidden_layers":4,' $V 2 > "$T/blobs/sha256-c3"
# the manifest: the config $1, and every tensor's first blob but for the names of $2 (dropped), $3 (its last blob instead) and $4 (named a second time as a tensor of layer 2)
manifest() {
  { printf '{"layers":[{"mediaType":"application/vnd.ollama.image.json","digest":"sha256:%s","size":1,"name":"config.json"}' "$1"
    awk -v drop="$2" -v last="$3" -v twice="$4" '{ n[$2]++; d[$2, n[$2]] = $1; if (n[$2] == 1) order[++k] = $2 }
      END { for (i = 1; i <= k; i++) { name = order[i]; if (drop != "" && index(name, drop)) continue
          printf ",{\"mediaType\":\"application/vnd.ollama.image.tensor\",\"digest\":\"sha256:%s\",\"size\":1,\"name\":\"%s\"}", d[name, (last != "" && index(name, last)) ? n[name] : 1], name
          if (twice != "" && index(name, twice)) { other = name; sub("layers.1.", "layers.2.", other); printf ",{\"mediaType\":\"application/vnd.ollama.image.tensor\",\"digest\":\"sha256:%s\",\"size\":1,\"name\":\"%s\"}", d[name, 1], other } } }' "$T/names.txt"
    printf ']}'; }
}
manifest c0 "" "" "" > "$T/m"
run() { # the kernels' directory, the model file: the session's answers over the NS steps, a value a line, into $T/got.txt
  i=0; while [ $i -lt $NS ]; do echo 1; i=$((i + 1)); done | "$B" "$2" CHX="$1" W="$T/w" X="$T/x" D=$D MD=$MD NE=$NE EH=$EH K=$K NK=$NK NQ=$NQ NKV=$NKV QD=$QD SC=0.125 NL=$NL PE=$PE PR=0.125 V=$V NS=$NS T=64 BN=16 ANS=1 2>&1 \
    | head -c 400000 | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/got.txt" || true
}
near() { # every value within 1e-4 of the larger of 1 and the value: ok, or what differs
  paste "$T/got.txt" "$T/want.txt" | awk -v n="$(wc -l < "$T/want.txt")" -v W=$((4 * D + V)) 'NF != 2 { bad = "a line of " NF " fields: " $0; exit } { d = $1 - $2; if (d < 0) d = -d; s = ($2 < 0 ? -$2 : $2); if (s < 1) s = 1; if (d > 1e-4 * s) { bad = "value " NR " (step " int((NR - 1) / W) "): " $1 ", wanted " $2; exit } } END { if (bad != "") print bad; else if (NR != n) print NR " values, wanted " n; else print "ok" }'
}
MODEL=${QWEN4_MODEL:-models/qwen4_step.model}
if out=$("$H" layers "$T" "$T/m" "$T/w" 2> "$T/err.txt") && [ "$(printf '%s\n' "$out" | tail -1)" = "$NL layers, the PLE before layer 1, a head of $V rows; 0 values of the PLE, the mixer, the head and the embedding rounded to f16" ] \
  && [ "$(ls "$T/w" | wc -l | tr -d ' ')" = $((3 * 15 + 10 + 4 * 18 + 7 + 3 + 1 + 3)) ] && [ "$(wc -c < "$T/w/ple.zero.f32" | tr -d ' ')" = $((9 * 4 * D * 4)) ] && [ "$(wc -c < "$T/w/head.f16" | tr -d ' ')" = $((V * D * 2)) ] \
  && [ "$(wc -c < "$T/w/emb.f16" | tr -d ' ')" = $((V * D * 2)) ] && [ "$(wc -c < "$T/w/rank.f32" | tr -d ' ')" = $((V * 4)) ] && [ "$(wc -c < "$T/w/zmk.f32" | tr -d ' ')" = $((V * 4)) ]; then
  echo "ok   layers: the step's 141 files from the toy store, and no other"
else echo "FAIL layers: \`$(printf '%s\n' "${out:-}" | tail -1)\` $(head -c 300 "$T/err.txt") $(ls "$T/w" | wc -l) files"; fail=1; fi
# shellcheck disable=SC2086
if out=$("$H" run "$T" "$T/m" 64 "$T/x" $IDS 2> "$T/err.txt") && [ "$out" = "$NS steps: the embedding rows, the PLE's rows (before layer 1), $((QD / 8)) angles a step and a mask of 64 positions" ] \
  && [ "$(ls "$T/x" | tr '\n' ' ')" = "cos.f32 mask.f32 ple.f32 sin.f32 x0.f32 " ] && [ "$(wc -c < "$T/x/x0.f32" | tr -d ' ')" = $((NS * 16 * D)) ] && [ "$(wc -c < "$T/x/ple.f32" | tr -d ' ')" = $((NS * 4 * PE)) ]; then
  echo "ok   run: the tables of a run of $NS ids"
else echo "FAIL run: \`${out:-}\` $(head -c 300 "$T/err.txt") $(ls -l "$T/x" | tr '\n' ' ')"; fail=1; fi
if [ "$(cat "$T/neg.txt")" -gt 0 ]; then echo "ok   the reference's hash is negative $(cat "$T/neg.txt") times in the run: a remainder is made non-negative"; else echo "FAIL no hash of the run is negative: the remainder's sign is not tested"; fail=1; fi
run "$CHX" "$MODEL"; r=$(near)
if [ "$r" = ok ]; then echo "ok   the $NL layers over $NS steps from the host's files: the streams after the last layer and the $V logits of each step as awk has them"; else echo "FAIL the step: $r"; fail=1; fi
# mutants: a kernel or the model file changed by sed, run on the same files; each must be found in the text, must still answer numbers, and must not give the reference's answer
mkdir "$T/chx"
mutant() { # name, a kernel's file or `model`, the text, what replaces it
  cp tests/chx/*.chx "$T/chx/"; cp "$MODEL" "$T/m.model"
  if [ "$2" = model ]; then sed "s|$3|$4|" "$MODEL" > "$T/m.model"; if cmp -s "$MODEL" "$T/m.model"; then echo "FAIL the mutant's text was not found in the model file: $1"; fail=1; return; fi
  else sed "s|$3|$4|" "tests/chx/$2" > "$T/chx/$2"; if cmp -s "tests/chx/$2" "$T/chx/$2"; then echo "FAIL the mutant's text was not found in $2: $1"; fail=1; return; fi; fi
  run "$T/chx" "$T/m.model"; r=$(near)
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: $1"; fail=1
  elif [ "$(wc -l < "$T/got.txt" | tr -d ' ')" != "$(wc -l < "$T/want.txt" | tr -d ' ')" ] || grep -q '[^0-9e.+-]' "$T/got.txt"; then echo "FAIL the mutant did not run: $1: $(head -c 200 "$T/got.txt" | tr '\n' ' ')"; fail=1
  else echo "ok   the mutant is killed: $1 ($r)"; fi
}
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
mkdir "$T/gx" "$T/g" "$T/g/txt"
"$H" tables "$T" "$T/m" 64 64 "$T/gx" > /dev/null 2> "$T/err.txt" || { echo "FAIL tables for the step that generates: $(head -c 300 "$T/err.txt")"; fail=1; }
gen() { # the kernels' directory, the model file: the new ids into $T/new.txt, every answer into $T/ans.txt, a value a line into $T/got.txt
  rm -f "$T/pipe" "$T/new.txt" "$T/drc"; mkfifo "$T/pipe"
  # shellcheck disable=SC2086
  { "$H" drive "$T" "$T/m" $NN "$T/new.txt" $PROMPT < "$T/pipe" 2> "$T/derr.txt" || echo "$?" > "$T/drc"; } \
    | "$B" "$2" CHX="$1" W="$T/w" X="$T/gx" D=$D MD=$MD NE=$NE EH=$EH K=$K NK=$NK NQ=$NQ NKV=$NKV QD=$QD SC=0.125 NL=$NL PE=$PE PR=0.125 V=$V NS=64 T=64 BN=16 GEN=1 AG=1 ANS=1 2> "$T/serr.txt" \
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
gmutant() { # name, a kernel's file or `model`, the text, what replaces it
  cp tests/chx/*.chx "$T/chx/"; cp "$MODEL" "$T/m.model"
  if [ "$2" = model ]; then sed "s|$3|$4|" "$MODEL" > "$T/m.model"; if cmp -s "$MODEL" "$T/m.model"; then echo "FAIL the mutant's text was not found in the model file: $1"; fail=1; return; fi
  else sed "s|$3|$4|" "tests/chx/$2" > "$T/chx/$2"; if cmp -s "tests/chx/$2" "$T/chx/$2"; then echo "FAIL the mutant's text was not found in $2: $1"; fail=1; return; fi; fi
  gen "$T/chx" "$T/m.model"; r=$(gnear)
  if [ "$r" = ok ]; then echo "FAIL the mutant survives: $1"; fail=1
  elif [ -s "$T/serr.txt" ] || [ ! -s "$T/ans.txt" ]; then echo "FAIL the mutant did not run: $1: $(head -c 200 "$T/serr.txt")"; fail=1
  else echo "ok   the mutant is killed: $1 ($(printf '%s' "$r" | head -c 120))"; fi
}
gmutant "the head's rows where the embedding is read" model 'table emb.x $W/emb.f16' 'table emb.x $W/head.f16'
gmutant "the embedding in the first stream alone" emb_streams.chx 'store b -> y\[i, 0\]' 'store b -> y[0, 0]'
gmutant "the PLE's value from layer 0's mixed row and not the request's rows" model 'link pe.y -> Pv.x' 'link H0m.y -> Pv.x'
gmutant "the PLE's key from layer 0's mixed row and not the request's rows" model 'link pe.y -> Pk.x' 'link H0m.y -> Pk.x'
gmutant "the id from 1" model 'v1=$V' 'v1=${V + 1}'
gmutant "the id from the logits and not the ranks" model 'link cand.c -> smx2.l' 'link head.y -> smx2.l'
gmutant "the ranks growing with the column" model 'resident cand.rk $W/rank.f32' 'resident cand.rk $W/m0.ar.f32'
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
