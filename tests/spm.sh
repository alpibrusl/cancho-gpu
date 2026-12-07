#!/bin/sh
# The SentencePiece tokenizer of a GGUF (src/spm.cho; docs/eurollm.md section 3, E1), on a toy vocabulary written here
# with awk, byte by byte, so that each of llama.cpp's rules decides an answer:
#
#   * the highest score is joined first ("abc": `ab` before `bc`, then `▁ab`), not the lowest;
#   * of equal scores the leftmost first ("aaa": `aa` then `a`);
#   * a score compared as a number, a positive one above a negative one ("xyz": `yz` at +0.5 before `xy` at -1);
#   * a character that is no token becomes its bytes' `<0xXX>` tokens ("é"), a stray byte its own (a lone 0xFF); a four-byte
#     character is one symbol ("🙂" is a token);
#   * a `▁` before the text, before the text after a special token, and for each space ("a<|im_end|>b c");
#   * the special tokens taken out the longest first (`<|q|>!` is one token, not `<|q|>` and `!`);
#   * a text two ids have is the last id's ("c");
#   * `<s>` first; an empty record is `<s>` alone;
#
# the ids written by hand from those rules, not by running anything. Each rule was broken once in the source and the
# check failed (docs/eurollm.md section 3, "Measured (E1)"). The real tokenizer against Ollama is section 3's corpus,
# not in the gate (it needs the model's file and Ollama). Then: `detokenize` gives the text back; every `tok-spm-` rule
# of src/spm.cho, and `tok-gguf-pre` and `tok-gguf-model` for a SentencePiece file, has a variant of the toy it refuses.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${CANCHO_GPU:-$ROOT/build/cancho-gpu}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail=0

toy() { # out file, variant (none | noscores | nan | badtype | nobytes | scheme | pre | badbos | notllama)
LC_ALL=C awk -v VAR="$2" '
function out(b) { printf "%d\n", b > BYTES; NB++ }
function u32(v,   i) { for (i = 0; i < 4; i++) { out(v % 256); v = int(v / 256) } }
function u64(v) { u32(v); u32(0) }
function slen(s,   i, n) { n = 0; for (i = 1; i <= length(s); i++) n += substr(s, i, 1) == "~" ? 3 : (substr(s, i, 1) == "^" ? 4 : 1); return n }
function str(s,   i, c) { u64(slen(s)); for (i = 1; i <= length(s); i++) { c = substr(s, i, 1); if (c == "~") { out(226); out(150); out(129) } else if (c == "^") { out(240); out(159); out(153); out(130) } else out(ORD[c]) } }
function tok(s, ty, sc) { TXT[NV] = s; TY[NV] = ty; SC[NV] = sc; NV++ }
function kvs(name, v) { str(name); u32(8); str(v) }
function kvu(name, v) { str(name); u32(4); u32(v) }
function kvb(name, v) { str(name); u32(7); out(v) }
BEGIN {
  BYTES = "'"$T"'/bytes.txt"; NB = 0; NV = 0; for (i = 1; i < 128; i++) ORD[sprintf("%c", i)] = i
  # f32 bits of the scores: -1000, -4, -2, -1, -0.5, +0.5, and a NaN
  M1000 = 3296329728; M4 = 3229614080; M2 = 3221225472; M1 = 3212836864; MH = 3204448256; PH = 1056964608; NAN = 2143289344
  tok("<unk>", 2, 0); tok("<s>", 3, 0); tok("</s>", 3, 0); tok("<|im_start|>", 3, 0); tok("<|im_end|>", 3, 0); tok("<|q|>", 4, 0); tok("<|q|>!", 4, 0)
  if (VAR != "nobytes") for (b = 0; b < 256; b++) tok(sprintf("<0x%02X>", b), 6, 0)
  tok("~", 1, M1000); tok("a", 1, M1000); tok("b", 1, M1000); tok("c", 1, M1000); tok("x", 1, M1000); tok("y", 1, M1000); tok("z", 1, M1000)
  tok("ab", 1, M1); tok("bc", 1, M2); tok("~ab", 1, M4); tok("aa", 1, M1); tok("xy", 1, M1); tok("yz", VAR == "badtype" ? 7 : 1, VAR == "nan" ? NAN : PH)
  tok("c", 1, M1000); tok("!", 1, M1000); tok("d", 1, M1000); tok("~d", 1, MH); tok("^", 1, M1000)
  out(71); out(71); out(85); out(70); u32(3); u64(0); u64(11 - (VAR == "noscores") + (VAR == "scheme"))
  kvs("general.architecture", "llama"); kvs("tokenizer.ggml.model", VAR == "notllama" ? "bert" : "llama"); kvs("tokenizer.ggml.pre", VAR == "pre" ? "qwen2" : "default")
  str("tokenizer.ggml.tokens"); u32(9); u32(8); u64(NV); for (i = 0; i < NV; i++) str(TXT[i])
  if (VAR != "noscores") { str("tokenizer.ggml.scores"); u32(9); u32(6); u64(NV); for (i = 0; i < NV; i++) u32(SC[i]) }
  str("tokenizer.ggml.token_type"); u32(9); u32(5); u64(NV); for (i = 0; i < NV; i++) u32(TY[i])
  kvu("tokenizer.ggml.bos_token_id", VAR == "badbos" ? 9999 : 1); kvu("tokenizer.ggml.eos_token_id", 2)
  kvb("tokenizer.ggml.add_bos_token", 1); kvb("tokenizer.ggml.add_eos_token", 0); kvb("tokenizer.ggml.add_space_prefix", 1)
  if (VAR == "scheme") kvs("tokenizer.ggml.prepend_scheme", "first")
  while (NB % 32) out(0)
}'
awk '{ printf "\\%03o", $1; if (NR % 512 == 0) printf "\n" } END { printf "\n" }' "$T/bytes.txt" | while IFS= read -r line; do printf "$line"; done > "$1"
rm "$T/bytes.txt"
}

toy "$T/toy.gguf" none
# The records: abc, aaa, xyz, é, a<|im_end|>b c, <|q|>!, (empty), a lone 0xFF, c, d, 🙂 (a token of four bytes: one symbol, one id).
printf 'abc\n%%%%\naaa\n%%%%\nxyz\n%%%%\n\303\251\n%%%%\na<|im_end|>b c\n%%%%\n<|q|>!\n%%%%\n\n%%%%\n\377\n%%%%\nc\n%%%%\nd\n%%%%\n\360\237\231\202' > "$T/corpus.txt"
# The ids: <s> 1, ▁ 263, a 264, b 265, x 267, y 268, z 269, ab 270, bc 271, ▁ab 272, aa 273, xy 274, yz 275, the second c 276,
# ▁d 279, 🙂 280, <|im_end|> 4, <|q|>! 6, byte b at 7 + b (0xC3 202, 0xA9 176, 0xFF 262).
cat > "$T/want.txt" <<'EOF'
tokenizer ids=281
ids 3: 1 272 276
dec "abc"
ids 4: 1 263 273 264
dec "aaa"
ids 4: 1 263 267 275
dec "xyz"
ids 4: 1 263 202 176
dec "\xc3\xa9"
ids 8: 1 263 264 4 263 265 263 276
dec "a<|im_end|> b c"
ids 2: 1 6
dec "<|q|>!"
ids 1: 1
dec ""
ids 3: 1 263 262
dec "\xef\xbf\xbd"
ids 3: 1 263 276
dec "c"
ids 2: 1 279
dec "d"
ids 3: 1 263 280
dec "\xf0\x9f\x99\x82"
EOF
n=0
if ! "$BIN" tokenize "$T/toy.gguf" "$T/corpus.txt" > "$T/out" 2> "$T/err"; then
  echo "spm: the toy is refused: $(head -1 "$T/err")"; fail=1
elif ! cmp -s "$T/out" "$T/want.txt"; then
  echo "spm: the toy's ids differ from the ones written by hand:"; diff "$T/out" "$T/want.txt" | head -12; fail=1
else
  n=$(grep -c '^ids ' "$T/out")
fi

# detokenize: ids back to text; an id outside the vocabulary is refused.
printf '1 272 276\n263 202 176\n1 263 264 4 263 265\n' > "$T/ids.txt"
printf 'dec "abc"\ndec "\\xc3\\xa9"\ndec "a<|im_end|> b"\n' > "$T/want-dec.txt"
if ! "$BIN" detokenize "$T/toy.gguf" "$T/ids.txt" > "$T/out" 2> "$T/err" || ! cmp -s "$T/out" "$T/want-dec.txt"; then
  echo "spm: detokenize differs:"; cat "$T/out" "$T/err" | head -6; fail=1
fi
# --more: the same ids as an answer that continues a prompt keep their first space (the server's answers, kolibri/kserve.cho).
printf '263 265 263 276\n1 272 276\n' > "$T/ids.txt"
printf 'dec " b c"\ndec " abc"\n' > "$T/want-dec.txt"
if ! "$BIN" detokenize "$T/toy.gguf" "$T/ids.txt" --more > "$T/out" 2> "$T/err" || ! cmp -s "$T/out" "$T/want-dec.txt"; then
  echo "spm: detokenize --more differs:"; cat "$T/out" "$T/err" | head -6; fail=1
fi
printf '1 281\n' > "$T/ids.txt"
status=0; "$BIN" detokenize "$T/toy.gguf" "$T/ids.txt" > /dev/null 2> "$T/err" || status=$?
{ [ "$status" -eq 1 ] && grep -q '^error\[tok-id\]' "$T/err"; } || { echo "spm: an id outside the vocabulary: expected error[tok-id]"; fail=1; }

# The refusals: each variant of the toy, refused with its rule and no output.
refused=0
for v in noscores:tok-spm-scores nan:tok-spm-scores badtype:tok-spm-type nobytes:tok-spm-byte scheme:tok-spm-scheme pre:tok-gguf-pre badbos:tok-spm-special notllama:tok-gguf-model; do
  var=${v%%:*} rule=${v#*:}
  toy "$T/$var.gguf" "$var"
  status=0; "$BIN" tokenize "$T/$var.gguf" "$T/corpus.txt" > "$T/out" 2> "$T/err" || status=$?
  if [ "$status" -ne 1 ] || ! grep -q "^error\[$rule\]" "$T/err" || [ -s "$T/out" ]; then
    echo "spm: the $var toy: expected error[$rule] and no output, got exit $status: $(head -1 "$T/err")"; fail=1
  else
    refused=$((refused + 1))
  fi
done
# Every tok- rule of src/spm.cho has a variant above.
for r in $(grep -ho '"tok-[a-z-]*"' "$ROOT/src/spm.cho" | tr -d '"' | sort -u); do
  grep -q ":$r[ ;]" "$0" || { echo "spm: the rule $r has no variant of the toy"; fail=1; }
done
echo "spm: $n records of the toy as written by hand, detokenize and --more, $refused variants refused"
exit $fail
