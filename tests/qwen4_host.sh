#!/bin/sh
# tests/qwen4_host.sh -- the host side of Qwen4-35B-A3B (tests/qwen4_gpu.cho, docs/qwen4.md stage Q1) without the model: it builds, and on a toy store written here byte by byte
# (a manifest and a safetensors blob a tensor, as Ollama keeps them: an MXFP8 tensor of 8 rows of 32 with every code that is a number, among them values under f16's smallest
# step; a BF16 one; an NVFP4 one of 2 experts of 3 rows of 32; an NVFP4 one with no experts; an I64 one) every file `tensor` and `expert` write is what awk's arithmetic of the
# formats says, to the byte, and `scan` counts what awk counted. Then the refusals, each with its rule and status 1 (2 for usage), none a trap.
set -eu
cd "$(dirname "$0")/.."
C="${CANCHO:-cancho}"
# QWEN4_GPU=<binary> tests another build of the program and builds nothing: the mutants, by hand
if [ -z "${QWEN4_GPU:-}" ]; then CANCHO="$C" scripts/build-qwen4.sh; fi
B=${QWEN4_GPU:-build/qwen4_gpu}
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$T"' EXIT
fail=0
mkdir "$T/blobs" "$T/want" "$T/o"
bin() { awk '{ printf "\\%03o", $1; if (NR % 512 == 0) printf "\n" } END { printf "\n" }' | while IFS= read -r line; do printf "$line"; done > "$1"; }
# one blob's bytes, a number a line: WHICH names the tensor, VAR a fault (none for the good one); for `none` the files expected of it go under $T/want, a byte a line
toy() { # which, variant
awk -v T="$T" -v WHICH="$1" -v VAR="$2" '
function out(b) { printf "%d\n", b }
function u64(v,   i) { for (i = 0; i < 8; i++) { out(v % 256); v = int(v / 256) } }
function head(s,   i) { u64(length(s)); for (i = 1; i <= length(s); i++) out(ORD[substr(s, i, 1)]) }
function ent(name, dtype, shape, a, b) { return Q name Q ":{" Q "dtype" Q ":" Q dtype Q "," Q "shape" Q ":[" shape "]," Q "data_offsets" Q ":[" a "," b "]}" }
function meta(q) { return Q "__metadata__" Q ":{" Q "quant_type" Q ":" Q q Q "}," }
function rb(k, i,   b) { b = (i * 37 + 11 + 101 * int(i / 61) + 53 * k) % 256; return b % 128 == 127 ? b - 1 : b }
function e4m3(b,   e, f) { b = b % 128; e = int(b / 8); f = b % 8; return e == 0 ? f / 8 * 2^-6 : (1 + f / 8) * 2^(e - 7) }
function e2m1(c,   k) { k = c % 8; return k == 0 ? 0 : k == 1 ? 0.5 : k == 2 ? 1 : k == 3 ? 1.5 : k == 4 ? 2 : k == 5 ? 3 : k == 6 ? 4 : 6 }
function half(v, neg,   s, ex, k, q, rest) { # the bits of the nearest f16 to v >= 0, a tie to the even one; ROUNDED counts the values that are not it
  s = neg ? 32768 : 0; if (v == 0) return s
  ex = 0; while (v >= 2^(ex + 1)) ex++; while (v < 2^ex) ex--
  if (ex >= -14) return s + (ex + 15) * 1024 + (v / 2^ex - 1) * 1024
  k = v * 2^24; q = int(k); rest = k - q
  if (rest > 0.5 || (rest == 0.5 && q % 2 == 1)) q++
  if (rest != 0) ROUNDED++
  return s + q
}
function f32b(v, neg, W,   ex, mnt) { # the four bytes of the f32 v >= 0 (a value of few bits, so exact), to the file W
  if (v == 0) { printf "0\n0\n0\n%d\n", neg ? 128 : 0 > W; return }
  ex = 0; while (v >= 2^(ex + 1)) ex++; while (v < 2^ex) ex--
  mnt = (v / 2^ex - 1) * 8388608
  printf "%d\n%d\n%d\n%d\n", mnt % 256, int(mnt / 256) % 256, int(mnt / 65536) + ((ex + 127) % 2) * 128, int((ex + 127) / 2) + (neg ? 128 : 0) > W
}
BEGIN {
  Q = sprintf("%c", 34); for (i = 32; i < 127; i++) ORD[sprintf("%c", i)] = i
  if (WHICH == "fp8") { # 8 rows of 32: every code but the two that are not numbers; the scales low enough in rows 0 and 4 that values fall under 2^-24
    split("110 113 116 120 111 126 127 122", S, " "); for (i = 0; i < 256; i++) CODE[i] = i % 128 == 127 ? i - 1 : i
    if (VAR == "nan") CODE[37] = 255
    if (VAR == "big") S[8] = 135
    sshape = VAR == "scale" ? "8,2" : "8,1"; send = VAR == "scale" ? 272 : 264
    head("{" meta("mxfp8") ent("t.fp8", VAR == "u8" ? "U8" : "U32", VAR == "size" ? "8,9" : (VAR == "u8" ? "8,32" : "8,8"), 0, 256) "," ent("t.fp8.scale", "U8", sshape, 256, send) "}")
    for (i = 0; i < 256; i++) out(CODE[i]); for (i = 1; i <= send - 256; i++) out(S[(i - 1) % 8 + 1])
    if (VAR == "none") { W = T "/want/fp8.f16"; ROUNDED = 0
      for (i = 0; i < 256; i++) { h = half(e4m3(CODE[i]) * 2^(S[int(i / 32) + 1] - 127), CODE[i] >= 128); printf "%d\n%d\n", h % 256, int(h / 256) > W }
      printf "%d\n", ROUNDED > (T "/want/rounded") }
  }
  if (WHICH == "bf") { # BF16 [2, 3]: as f32, each value is two zero bytes and its own two
    head("{" ent("t.bf", "BF16", "2,3", 0, 12) "}"); W = T "/want/bf.f32"
    for (i = 0; i < 12; i++) out(rb(1, i)); if (VAR == "none") for (i = 0; i < 6; i++) printf "0\n0\n%d\n%d\n", rb(1, 2 * i), rb(1, 2 * i + 1) > W
  }
  if (WHICH == "ex") { # NVFP4, 2 experts of 3 rows of 32 values: 96 bytes of codes, 12 scales, the scales 0.375 and -2.5 of the experts
    g = VAR == "nog" ? "" : "," ent("t.ex.global_scale", "F32", VAR == "oneg" ? "1" : "2", 108, VAR == "oneg" ? 112 : 116)
    head("{" meta("nvfp4") ent("t.ex", "U32", "2,3,4", 0, 96) "," ent("t.ex.scale", "U8", "2,3,2", 96, 108) g "}")
    for (i = 0; i < 96; i++) out(rb(2, i)); for (i = 0; i < 12; i++) out(VAR == "nan" && i == 7 ? 255 : rb(3, i))
    if (VAR != "nog") { out(0); out(0); out(192); out(62); if (VAR != "oneg") { out(0); out(0); out(32); out(192) } }
    if (VAR == "none") { # expert 1, whose scale is -2.5
      for (i = 48; i < 96; i++) printf "%d\n", rb(2, i) > (T "/want/ex.q4"); for (i = 6; i < 12; i++) printf "%d\n", rb(3, i) > (T "/want/ex.s")
      for (i = 0; i < 3; i++) printf "0\n0\n32\n192\n" > (T "/want/ex.g")
      for (i = 48; i < 96; i++) { sb = rb(3, 6 + int((i - 48) / 8)); w = e4m3(sb) * 2.5; b = rb(2, i)
        f32b(e2m1(b % 16) * w, (b % 16 >= 8) != (sb < 128), T "/want/ex.f32"); f32b(e2m1(int(b / 16)) * w, (int(b / 16) >= 8) != (sb < 128), T "/want/ex.f32") }
    }
  }
  if (WHICH == "one") { # NVFP4 with no experts: 3 rows of 16 values and one scale for all
    head("{" meta("nvfp4") ent("t.one", "U32", "3,2", 0, 24) "," ent("t.one.scale", "U8", "3,1", 24, 27) "," ent("t.one.global_scale", "F32", "", 27, 31) "}")
    for (i = 0; i < 27; i++) out(rb(4, i)); out(0); out(0); out(128); out(63)
  }
  if (WHICH == "i64") { head("{" ent("t.i64", "I64", "3", 0, 24) "}"); for (i = 0; i < 24; i++) out(rb(5, i)) }
}' | bin "$3"
}
layer() { printf '{"mediaType":"application/vnd.ollama.image.%s","digest":"%s","size":1,"name":"%s"}' "$1" "$2" "$3"; }
toy fp8 none "$T/blobs/sha256-01"; toy bf none "$T/blobs/sha256-02"; toy ex none "$T/blobs/sha256-03"; toy one none "$T/blobs/sha256-04"; toy i64 none "$T/blobs/sha256-05"
toy fp8 nan "$T/blobs/sha256-a1"; toy fp8 big "$T/blobs/sha256-a2"; toy fp8 scale "$T/blobs/sha256-a3"; toy fp8 size "$T/blobs/sha256-a4"; toy fp8 u8 "$T/blobs/sha256-a5"
head -c 300 "$T/blobs/sha256-01" > "$T/blobs/sha256-a6"; { cat "$T/blobs/sha256-01"; printf x; } > "$T/blobs/sha256-a7"
toy ex nan "$T/blobs/sha256-b1"; toy ex nog "$T/blobs/sha256-b2"; toy ex oneg "$T/blobs/sha256-b3"; printf 'short' > "$T/blobs/sha256-c1"
printf '{"schemaVersion":2,"config":{"digest":"sha256:00"},"layers":[%s,%s,%s,%s,%s,%s,7]}' "$(layer tensor sha256:01 t.fp8)" "$(layer tensor sha256:02 t.bf)" "$(layer tensor sha256:03 t.ex)" "$(layer tensor sha256:04 t.one)" "$(layer tensor sha256:05 t.i64)" "$(layer json sha256:ff config.json)" > "$T/m"
bad() { printf '{"layers":[%s]}' "$(layer tensor "$1" "$2")" > "$T/mb"; }
same() { # what, file, wanted: the file's bytes are the wanted ones
  od -A n -v -t u1 "$2" | tr -s ' \n' '\n\n' | grep -v '^$' > "$T/got.txt" || true
  if cmp -s "$T/got.txt" "$3"; then return 0; fi
  echo "FAIL $1: $(wc -l < "$T/got.txt" | tr -d ' ') bytes, wanted $(wc -l < "$3" | tr -d ' '); the first that differs: $(paste "$T/got.txt" "$3" | awk '$1 != $2 { print NR ": " $1 ", wanted " $2; exit }')"; fail=1; return 1
}
rounded=$(cat "$T/want/rounded")
if out=$("$B" tensor "$T" "$T/m" t.fp8 "$T/o/fp8.f16" 2> "$T/err.txt") && [ "$out" = "mxfp8 8 by 32 as f16, $rounded rounded" ] && [ "$rounded" -gt 8 ] && same "the MXFP8 tensor as f16" "$T/o/fp8.f16" "$T/want/fp8.f16"; then
  echo "ok   tensor, MXFP8: 256 values as f16, each as awk has it; the $rounded under f16's smallest step are the nearest f16, a tie to the even one, and are counted"
else echo "FAIL tensor t.fp8: \`${out:-}\` $(head -c 300 "$T/err.txt")"; fail=1; fi
if out=$("$B" tensor "$T" "$T/m" t.bf "$T/o/bf.f32" 2> "$T/err.txt") && [ "$out" = "bf16 6 values as f32" ] && same "the BF16 tensor as f32" "$T/o/bf.f32" "$T/want/bf.f32"; then echo "ok   tensor, BF16: 6 values as f32"; else echo "FAIL tensor t.bf: \`${out:-}\` $(head -c 300 "$T/err.txt")"; fail=1; fi
if out=$("$B" expert "$T" "$T/m" t.ex 1 "$T/o/ex" 2> "$T/err.txt") && [ "$out" = "nvfp4 expert 1: 3 by 32" ] && same "the expert's codes" "$T/o/ex.q4" "$T/want/ex.q4" && same "the expert's scales" "$T/o/ex.s" "$T/want/ex.s" \
  && same "the expert's scale a row" "$T/o/ex.g" "$T/want/ex.g" && same "the expert's values" "$T/o/ex.f32" "$T/want/ex.f32" && [ "$(ls "$T/o" | tr '\n' ' ')" = "bf.f32 ex.f32 ex.g ex.q4 ex.s fp8.f16 " ]; then
  echo "ok   expert, NVFP4: the second expert's codes and scales as they lie, its scale a row, and its 96 values as awk has them, to the byte; no other file"
else echo "FAIL expert t.ex 1: \`${out:-}\` $(head -c 300 "$T/err.txt") $(ls "$T/o" | tr '\n' ' ')"; fail=1; fi
want="mxfp8 1 tensors, 256 values, $rounded of them rounded to f16
nvfp4 2 tensors, 240 values
bf16 1 tensors, 6 values
other 1 tensors, 3 values"
if out=$("$B" scan "$T" "$T/m" 2> "$T/err.txt") && [ "$out" = "$want" ]; then echo "ok   scan: the five tensor layers by format, and a layer that is not a tensor is not read"; else echo "FAIL scan: \`${out:-}\` $(head -c 300 "$T/err.txt")"; fail=1; fi
refuse() { # name, rule, status, the command
  name=$1; rule=$2; want=$3; shift 3
  status=0; "$@" > "$T/out.txt" 2> "$T/err.txt" || status=$?
  if [ "$status" -eq "$want" ] && grep -q "^error\[$rule\]" "$T/err.txt"; then echo "ok   refused ($rule): $name"; else echo "FAIL $name: status $status, wanted $want and error[$rule]: $(head -c 300 "$T/err.txt")"; fail=1; fi
}
refuse "no command" qwen4-usage 2 "$B"
refuse "an unknown command" qwen4-usage 2 "$B" weights "$T" "$T/m"
refuse "an argument too many" qwen4-usage 2 "$B" scan "$T" "$T/m" x
refuse "an expert that is not a number" qwen4-usage 2 "$B" expert "$T" "$T/m" t.ex x "$T/o/r"
refuse "a manifest that is not there" qwen4-store 1 "$B" scan "$T" "$T/nomanifest"
printf '{"layers":[' > "$T/mb"
refuse "a manifest that is not JSON" qwen4-store 1 "$B" scan "$T" "$T/mb"
printf '[1]' > "$T/mb"
refuse "a manifest that is not an object" qwen4-store 1 "$B" scan "$T" "$T/mb"
printf '{"layers":{"a":1}}' > "$T/mb"
refuse "a manifest whose layers are not a list" qwen4-store 1 "$B" scan "$T" "$T/mb"
refuse "a name the manifest has not" qwen4-store 1 "$B" tensor "$T" "$T/m" t.none "$T/o/r"
bad md5:01 t.fp8
refuse "a digest that is not a sha256" qwen4-store 1 "$B" tensor "$T" "$T/mb" t.fp8 "$T/o/r"
bad sha256:../m t.fp8
refuse "a digest that is a path" qwen4-store 1 "$B" scan "$T" "$T/mb"
bad sha256:01 t.other
refuse "a blob that holds another tensor" qwen4-store 1 "$B" scan "$T" "$T/mb"
bad sha256:ee t.fp8
refuse "a blob that is not there" qwen4-read 1 "$B" tensor "$T" "$T/mb" t.fp8 "$T/o/r"
bad sha256:c1 t.fp8
refuse "a blob of five bytes" st-truncated 1 "$B" scan "$T" "$T/mb"
bad sha256:a6 t.fp8
refuse "a blob shorter than its header says" st-data-short 1 "$B" tensor "$T" "$T/mb" t.fp8 "$T/o/r"
bad sha256:a7 t.fp8
refuse "a blob longer than its header says" st-data-long 1 "$B" scan "$T" "$T/mb"
bad sha256:a4 t.fp8
refuse "a byte range that is not the shape's" st-size 1 "$B" tensor "$T" "$T/mb" t.fp8 "$T/o/r"
bad sha256:a1 t.fp8
refuse "an MXFP8 code that is not a number" qwen4-code 1 "$B" tensor "$T" "$T/mb" t.fp8 "$T/o/r"
refuse "the same, scanned" qwen4-code 1 "$B" scan "$T" "$T/mb"
bad sha256:a2 t.fp8
refuse "an MXFP8 value past the largest f16" qwen4-f16 1 "$B" tensor "$T" "$T/mb" t.fp8 "$T/o/r"
bad sha256:a3 t.fp8
refuse "MXFP8 scales that are not one to 32 values" qwen4-tensor 1 "$B" scan "$T" "$T/mb"
bad sha256:a5 t.fp8
refuse "MXFP8 codes that are not U32 words" qwen4-tensor 1 "$B" tensor "$T" "$T/mb" t.fp8 "$T/o/r"
bad sha256:b1 t.ex
refuse "an NVFP4 scale that is not a number" qwen4-code 1 "$B" expert "$T" "$T/mb" t.ex 1 "$T/o/r"
bad sha256:b2 t.ex
refuse "an NVFP4 tensor with no scale of its experts" qwen4-tensor 1 "$B" scan "$T" "$T/mb"
bad sha256:b3 t.ex
refuse "an NVFP4 tensor of two experts with one scale" qwen4-tensor 1 "$B" expert "$T" "$T/mb" t.ex 0 "$T/o/r"
refuse "an expert past the last" qwen4-tensor 1 "$B" expert "$T" "$T/m" t.ex 2 "$T/o/r"
refuse "an expert of a tensor that has none" qwen4-tensor 1 "$B" expert "$T" "$T/m" t.one 0 "$T/o/r"
refuse "an expert of a BF16 tensor" qwen4-tensor 1 "$B" expert "$T" "$T/m" t.bf 0 "$T/o/r"
refuse "an NVFP4 tensor whole" qwen4-tensor 1 "$B" tensor "$T" "$T/m" t.ex "$T/o/r"
refuse "a tensor of whole numbers" qwen4-tensor 1 "$B" tensor "$T" "$T/m" t.i64 "$T/o/r"
refuse "a directory that is not there" qwen4-write 1 "$B" tensor "$T" "$T/m" t.bf "$T/nowhere/r"
refuse "a directory that is not there, for an expert" qwen4-write 1 "$B" expert "$T" "$T/m" t.ex 0 "$T/nowhere/r"
[ "$fail" -eq 0 ] && echo "qwen4_host: ok"
exit $fail
