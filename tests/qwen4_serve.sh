#!/bin/sh
# tests/qwen4_serve.sh -- the server of Qwen4-35B-A3B (qwen4/qserve.cho, docs/qwen4.md section 14) without the model and without a GPU: `cancho-gpu-qwen4-cpu`, the server on
# the CPU session's engine, with a session that is no model and a store written for the test (tests/qwen4_toy.sh's: its config, its PLE's n-gram table; and the toy tokenizer of
# tests/tokenizer/, whose ids below 256 are bytes, so the answers are letters). The session's request is the model's, an id and a PLE row; its answer is
# `next[id] + pos[position] + a count it carries`, where `pos[s]` is `s mod 2 - s - 1` and the count is of the steps since the session started: so the answer is
# `next[id] + s mod 2` when the carried count is the position's, and something else when a session was sought to 0 with its state left as it was. awk says what it must be.
# Requests go through tests/httpc.cho, and what the server asked of the session is read from its `--trace`.
#  1. the routes, the key, the refusals, each with its status and nothing asked of the session;
#  2. the template: the prompt of every request of tests/qwen4_chat/ is the text Ollama rendered for it (golden/qwen4_chat/, recorded by hand): the ids the session was
#     given are the tokenizer's ids of that text;
#  3. the lines: what the session is asked is, byte for byte, what `qwen4_gpu drive` asks for the same ids (tests/qwen4_step.sh holds drive's rows to awk), with an end token of
#     the config in the prompt, after which the n-grams start again;
#  4. an answer: the ids after the prompt are awk's, it stops at either end token or at the limit, the counts are right, the head comes chunked;
#  5. the prefix kept, and starting again: what the session is asked when a request goes on from the last, repeats it, or parts from it; after a restart the answer is the one
#     of a session that ran nothing before;
#  6. the reasoning: with a session that answers a table's ids by position, so that an answer is any text: what is before `</think>` and what is after, in both routes;
#  7. a session that answers what is no id stops the server, and the body says so; an id the tokenizer has no text for ends the answer;
#  8. what the server refuses to start on, each with its rule;
#  9. the sampler (section 15): the session also answers four chunks of 64 candidates a step, from a table, and awk draws beside the server, id by id: a seed, the
#     temperature, the k largest with the ties of the k-th, top-p, the file's own settings, both routes; the refusals; what a sampling server does not start on.
# What the model answers is not here: that is by hand, on the Metal GPU.
# QSERVE=<binary> tests another build of the server and builds nothing (build/qwen4_gpu and build/httpc are then there already): the mutants, by hand.
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)
C="${CANCHO:-cancho}"
if [ -z "${QSERVE:-}" ]; then
  CANCHO="$C" scripts/build-qwen4-serve.sh cpu > /dev/null || { echo "FAIL qwen4_serve: build"; exit 1; }
  CANCHO="$C" scripts/build-qwen4.sh || { echo "FAIL qwen4_serve: build qwen4_gpu"; exit 1; }
  "$C" build tests/httpc.cho src/fileio.cho src/mem.cho src/text.cho --std -o build/httpc 2>&1 | grep -v "^ld: warning" || true
fi
[ -x build/httpc ] || { echo "FAIL qwen4_serve: build httpc"; exit 1; }
[ -x build/cancho-gpu ] || { echo "FAIL qwen4_serve: build/cancho-gpu, whose tokenizer says a text's ids, is not built"; exit 1; }
B=${QSERVE:-build/cancho-gpu-qwen4-cpu}
H=build/httpc
Q=build/qwen4_gpu
TOK=tests/tokenizer/toy-ascii.json
T=$(cd "$(mktemp -d)" && pwd -P)
pid=""
stop() { [ -z "$pid" ] || { kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; }; pid=""; }
trap 'st=$?; stop; rm -rf "$T"; exit $st' EXIT
fail=0
CTX=256
# the store: the toy model's blobs, a config whose vocabulary holds the tokenizer's ids, the two end tokens of an answer, the tokenizer
. tests/qwen4_toy.sh
mkdir "$T/blobs" "$T/txt" "$T/x"
toy "9 5 17" "$T" || { echo "FAIL qwen4_serve: the toy store"; exit 1; }
for f in "$T"/txt/*; do bin "$f" "$T/blobs/sha256-$(basename "$f")"; done
VOC=864; END1=410; END2=411
config '"num_hidden_layers":4,' $VOC 3 > "$T/blobs/sha256-c0"
printf '{"eos_token_id":[%s,%s],"temperature":1}' $END1 $END2 > "$T/blobs/sha256-e0"
cp "$TOK" "$T/blobs/sha256-e1"
# a manifest with the config $1, the generation config $2 and the tokenizer $3 (a digest each; none: the layer is left out)
store() {
  manifest "$1" "" "" "" > "$T/m.tmp"
  extra=""
  [ -z "$2" ] || extra="$extra{\"mediaType\":\"application/vnd.ollama.image.json\",\"digest\":\"sha256:$2\",\"size\":1,\"name\":\"generation_config.json\"},"
  [ -z "$3" ] || extra="$extra{\"mediaType\":\"application/vnd.ollama.image.json\",\"digest\":\"sha256:$3\",\"size\":1,\"name\":\"tokenizer-compat/tokenizer.json\"},"
  awk -v e="$extra" '{ sub(/\{"layers":\[/, "{\"layers\":[" e); print }' "$T/m.tmp"
}
store c0 e0 e1 > "$T/m"
# the session that stands for the model
cat > "$T/toy.model" <<'EOM'
text CHX = tests/chx
text X = .
const V = 864
const NS = 256
const PE = 64
const SCRIPT = 0
const CAND = 0
const PASS = 0
const PB = 4
const TB = 0
const KC = 4
const KB = 4
text CBF = cbase.txt
program cur $CHX/copy_rows.chx n=1 d=1
input cur.x
program pe $CHX/copy_rows.chx n=1 d=$PE
input pe.x
program cn $CHX/step_add.chx n=1
resident cn.d $X/one.txt
resident cn.w $X/base.txt
carry cn.wo -> cn.w
program nx $CHX/step_add.chx n=1
if SCRIPT
    table nx.d $X/script.txt $NS
else
    table nx.d $X/next.txt $V by cur.y 0
end
table nx.w $X/pos.txt $NS
program an $CHX/step_add.chx n=1
link nx.wo -> an.d
link cn.wo -> an.w
if CAND
    # the sampler's candidates of the step, as models/qwen4_step.model gathers them: KC chunks' first ids less one, and their 64 logits each, here rows of two tables
    program cb $CHX/copy_rows.chx n=1 d=$KB
    table cb.x $X/$CBF $V by an.wo 0
    program cc $CHX/copy_rows.chx n=1 d=${KC * 64}
    table cc.x $X/cand.txt $V by an.wo 0
end
# PASS=1 (docs/qwen4.md section 17, P4c): a phase `pass` of PB tokens, whose request is PB ids and their PB rows, and which adds PB to the carried count the steps add 1 to;
# TB > 0 (section 27): the phase `tail` of TB tokens, the same
if PASS
    phase pass $PB
    program Qcur $CHX/copy_rows.chx n=$PB d=1
    input Qcur.x
    program Qpe $CHX/copy_rows.chx n=$PB d=$PE
    input Qpe.x
    program Qcn $CHX/step_add.chx n=1
    resident Qcn.d $X/n$PB.txt
    share cn.w Qcn.w
    carry Qcn.wo -> Qcn.w
end
if TB
    phase tail $TB
    program Rcur $CHX/copy_rows.chx n=$TB d=1
    input Rcur.x
    program Rpe $CHX/copy_rows.chx n=$TB d=$PE
    input Rpe.x
    program Rcn $CHX/step_add.chx n=1
    resident Rcn.d $X/n$TB.txt
    share cn.w Rcn.w
    carry Rcn.wo -> Rcn.w
end
steps
answer an.wo
if CAND
    answer cb.y
    answer cc.y
end
if PASS
    answer Qcn.wo
end
if TB
    answer Rcn.wo
end
EOM
# the carried sum starts at 3 and not at 0: a restart that puts back nothing, or zeros, then changes every answer
echo 0 > "$T/x/zero.txt"; echo 1 > "$T/x/one.txt"; echo 3 > "$T/x/base.txt"; for n in 1 3 4 8; do echo $n > "$T/x/n$n.txt"; done
# an end token after some letters only: the template ends in `>`, whose id would else end every chat answer at once
NEXT='function nx(i) { return (i % 7 == 3 && i >= 97) ? ((i % 2) ? 410 : 411) : 97 + 2 * ((i * 5 + 1) % 12) }'
awk "$NEXT"' BEGIN { for (i = 0; i < 864; i++) print nx(i) }' > "$T/x/next.txt"
awk -v n=$CTX 'BEGIN { for (s = 0; s < n; s++) print s % 2 - s - 1 - 3 }' > "$T/x/pos.txt"
port=$((20000 + $$ % 20000))
MODEL="$T/toy.model"; MAN="$T/m"
start() { # the server's flags and the session's definitions: it listens when this returns
  stop; : > "$T/err"
  tries=0
  while [ $tries -lt 20 ]; do
    "$B" "$T" "$MAN" "$MODEL" --port $port --ctx $CTX --trace "$@" CHX="$ROOT/tests/chx" X="$T/x" NS=$CTX PE=$PE 2> "$T/err" > /dev/null &
    pid=$!
    w=0
    while [ $w -lt 200 ] && ! grep -q "^listening\|^error\|^usage" "$T/err" 2>/dev/null; do sleep 0.05; w=$((w + 1)); done
    if grep -q "^listening" "$T/err"; then return 0; fi
    stop; port=$((port + 1)); tries=$((tries + 1))
  done
  echo "FAIL the server does not start: $(head -c 300 "$T/err")"; fail=1; return 1
}
# a request: method, path, a file with the body (or none), then extra header lines. The status in $code, the head in $T/head, the body in $T/body (a chunked body decoded: it
# must be one chunk of the length said, then the end)
ask() {
  method=$1; path=$2; bf=${3:-}; shift 2; [ $# -eq 0 ] || shift
  { printf '%s %s HTTP/1.1\r\nHost: localhost\r\n' "$method" "$path"; for h in "$@"; do printf '%s\r\n' "$h"; done
    if [ -n "$bf" ]; then printf 'Content-Type: application/json\r\nContent-Length: %s\r\n\r\n' "$(wc -c < "$bf" | tr -d ' ')"; cat "$bf"; else printf '\r\n'; fi; } > "$T/req"
  marks=$(wc -l < "$T/err" | tr -d ' ')
  "$H" $port "$T/req" > "$T/resp" 2> /dev/null || true
  tr -d '\r' < "$T/resp" | awk -v H="$T/head" -v B="$T/body" 'BEGIN { printf "" > H; printf "" > B } !inbody { if ($0 == "") inbody = 1; else print > H; next } { print > B }'
  code=$(head -1 "$T/head" | cut -d' ' -f2)
  chunked=0
  if grep -q "^Transfer-Encoding: chunked" "$T/head"; then
    chunked=1
    LC_ALL=C awk 'NR == 1 { n = $0 } NR == 2 { b = $0 } NR == 3 { z = $0 } END { if (NR == 4 && z == "0" && sprintf("%x", length(b)) == n) print b; else print "NOT ONE CHUNK: " NR " lines, said " n ", is " length(b) }' "$T/body" > "$T/body2"; mv "$T/body2" "$T/body"
  fi
}
# what the session was asked for the last request: the lines of the trace after it was sent; `steps` the ids of its steps, a line each
asked() { sed -n "$((marks + 1)),\$p" "$T/err" | sed -n 's/^ask //p'; }
PB=4; TB=0   # the tokens of the session's pass and of its tail
steps() { asked | awk '$1 == 1 { print $2 } $1 == "pass" { for (i = 3; i < 3 + PB; i++) print $i } $1 == "tail" { for (i = 3; i < 3 + TB; i++) print $i }' PB="$PB" TB="$TB"; }   # a pass's ids (section 10) and a tail's (section 11) too
field() { sed -n "s/.*\"$1\":\([0-9a-z._:\"-]*\)[,}].*/\1/p" "$T/body" | tr -d '"'; }   # a number or a word of the body's JSON
# a string of the body's JSON, as it is written there (its escapes kept), or nothing
text_of() { awk -v k="\"$1\":\"" '{ i = index($0, k); if (!i) exit; s = substr($0, i + length(k)); o = ""; while (length(s)) { c = substr(s, 1, 1); if (c == "\\") { o = o substr(s, 1, 2); s = substr(s, 3); continue } if (c == "\"") break; o = o c; s = substr(s, 2) } printf "%s", o }' "$T/body"; }
is() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: \`$(printf '%s' "$2" | head -c 300)\`, wanted \`$(printf '%s' "$3" | head -c 300)\`"; fail=1; fi; }
body() { printf '%s' "$1" > "$T/b.json"; }
ids_of() { "$ROOT/build/cancho-gpu" tokenize "$TOK" "$1" | awk '/^ids / { for (i = 3; i <= NF; i++) print $i }'; }   # the tokenizer's ids of a file's text, a line each
# awk's answer to a prompt's ids (a file, a line each) with at most $2 new ids: a line `letters count reason`
sim() { awk "$NEXT"' { p[n++] = $1 } END { id = p[n - 1]; s = n - 1; why = "length"; out = ""; k = 0; while (k < max) { a = nx(id) + s % 2; if (a == 410 || a == 411) { why = "stop"; break } out = out sprintf("%c", a); k++; id = a; s++ } print out, k, why }' max="$2" "$1"; }
G=/api/generate; O=/v1/chat/completions

# --- 1. the routes
start --max-new 7 || exit 1
ask GET /health; is "GET /health" "$code $(cat "$T/body")" '200 {"status":"ok"}'
if grep -q "^the arg max of every step: the session file gathers no candidates" "$T/err" && ! grep -q "^sampling" "$T/err"; then echo "ok   a session that answers an id alone: the server says it takes the arg max"; else echo "FAIL the greedy server's line: $(head -3 "$T/err")"; fail=1; fi
ask GET /v1/models; is "GET /v1/models" "$code $(field id)" "200 qwen4:35b-a3b"
ask GET /api/tags; is "GET /api/tags" "$code $(field name)" "200 qwen4:35b-a3b"
ask GET "/health?x=1"; is "a query after the path is not part of it" "$code" 200
ask GET /nothing; is "a route that is not one" "$code" 404
ask GET /api/generate; is "GET on a route that takes POST" "$code" 405
ask POST /v1/models "$T/x/zero.txt"; is "POST on a route that takes GET" "$code" 405
body '{"prompt":"hi","raw":true,"options":{"num_predict":2}}'
ask POST $G "$T/b.json"; is "POST /api/generate" "$code $chunked $(field done) $(field eval_count)" "200 1 true 2"
body '{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}'
ask POST $O "$T/b.json"; is "POST /v1/chat/completions" "$code $chunked $(field object | head -1)" "200 1 chat.completion"
oc=$(text_of content)
body '{"model":"m","stream":false,"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],"options":{"num_predict":2,"temperature":0.2}}'
ask POST /api/chat "$T/b.json"; ac="$code $(field done) $(field eval_count) $(field role) $(text_of content)"
body '{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],"max_tokens":2}'
ask POST $O "$T/b.json"; is "POST /api/chat (Ollama's, as the eval's harness sends it): the answer of /v1/chat/completions to the same messages" "$ac" "200 true 2 assistant $(text_of content)"
[ -n "$oc" ] || { echo "FAIL the chat's answer is empty: /api/chat is compared with nothing"; fail=1; }
# refusals, each a 400 with its message and nothing asked of the session
refuse() { # name, route, body, a text of the message
  body "$3"; ask POST "$2" "$T/b.json"
  if [ "$code" = 400 ] && [ "$chunked" = 0 ] && grep -q -- "$4" "$T/body" && grep -q '"type":"invalid_request_error"' "$T/body" && [ -z "$(asked)" ]; then echo "ok   refused: $1"; else echo "FAIL $1: status $code, $(head -c 300 "$T/body") $(asked | head -3 | cut -c1-80)"; fail=1; fi
}
U='{"role":"user","content":"hi"}'
refuse "a body that is not JSON" $G '{"prompt":' "not JSON"
refuse "a body that is an array" $G '[1]' "must be a JSON object"
refuse "no prompt" $G '{"model":"m"}' "prompt. is missing"
refuse "a prompt that is a number" $G '{"prompt":3}' "must be a string"
refuse "a system that is a number" $G '{"prompt":"a","system":3}' "must be a string"
refuse "num_predict that is a word" $G '{"prompt":"a","options":{"num_predict":"x"}}' "must be a whole number"
refuse "num_predict 0" $G '{"prompt":"a","options":{"num_predict":0}}' "1 or more"
refuse "an empty raw prompt" $G '{"prompt":"","raw":true}' "no tokens"
refuse "an effort that is no effort" $G '{"prompt":"a","think":"deeply"}' "the effort is"
refuse "no messages" $O '{"model":"m"}' "messages. must be an array"
refuse "messages that are empty" $O '{"messages":[]}' "messages. must be an array"
refuse "a message that is no object" $O '{"messages":["hi"]}' "must be an object"
refuse "a message with no role" $O '{"messages":[{"content":"hi"}]}' "needs a role"
refuse "a role that is none" $O '{"messages":[{"role":"robot","content":"hi"}]}' "system, user or assistant"
refuse "a tool's message" $O '{"messages":['"$U"',{"role":"tool","content":"4"}]}' "tools are not built"
refuse "tools" $O '{"messages":['"$U"'],"tools":[{"type":"function","function":{"name":"f"}}]}' "tools. are not built"
refuse "tools that are no array" $O '{"messages":['"$U"'],"tools":{"name":"f"}}' "tools. are not built"
refuse "an assistant's tool calls" $O '{"messages":['"$U"',{"role":"assistant","content":null,"tool_calls":[{"function":{"name":"f","arguments":"{}"}}]}]}' "tool_calls.: tools are not built"
refuse "an image" $O '{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]}' "must be a text"
refuse "a content that is a number" $O '{"messages":[{"role":"user","content":3}]}' "a string or an array"
refuse "a reasoning that is a number" $O '{"messages":['"$U"',{"role":"assistant","content":"b","reasoning":3},'"$U"']}' "must be a string"
refuse "a thinking that is a number" $O '{"messages":['"$U"',{"role":"assistant","content":"b","thinking":3},'"$U"']}' "must be a string"
refuse "a stream on /api/chat" /api/chat '{"messages":['"$U"'],"stream":true}' "a stream is not built"
refuse "num_predict 0 on /api/chat" /api/chat '{"messages":['"$U"'],"options":{"num_predict":0}}' "1 or more"
refuse "max_tokens 0" $O '{"messages":['"$U"'],"max_tokens":0}' "1 or more"
refuse "reasoning_effort that is none of them" $O '{"messages":['"$U"'],"reasoning_effort":"some"}' "the effort is"
refuse "a stream" $O '{"messages":['"$U"'],"stream":true}' "stream is not built"
refuse "n = 2" $O '{"messages":['"$U"'],"n":2}' "only n = 1"
# `a ` n times is n + 1 ids: the context's edge is held from both sides, one id over refused and exactly as many answered with the one id there is room for
long() { awk -v n="$1" 'BEGIN { printf "{\"raw\":true,\"options\":{\"num_predict\":5},\"prompt\":\""; for (i = 0; i < n; i++) printf "a "; printf "\"}" }' > "$T/b.json"; }
long $((CTX - 1)); ask POST $G "$T/b.json"; is "a prompt of exactly the positions is answered, with the one id it leaves room for" "$code $(field prompt_eval_count) $(field eval_count) $(field done_reason)" "200 $CTX 1 length"
long $CTX
ask POST $G "$T/b.json"; if [ "$code" = 400 ] && grep -q "is $((CTX + 1)) tokens, more than the $CTX positions" "$T/body" && [ -z "$(asked)" ]; then echo "ok   refused: a prompt of more tokens than the session's positions"; else echo "FAIL a prompt too long: $code $(head -c 200 "$T/body")"; fail=1; fi
body '{"messages":['"$U"'],"tools":[],"max_tokens":1}'; ask POST $O "$T/b.json"; is "an empty list of tools is none" "$code" 200
printf 'POST /api/generate HTTP/1.1\r\nContent-Length: x\r\n\r\n' > "$T/req"; "$H" $port "$T/req" > "$T/resp" 2>/dev/null || true
is "a Content-Length that is no number" "$(head -1 "$T/resp" | tr -d '\r' | cut -d' ' -f2)" 400
printf 'POST /api/generate HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n' > "$T/req"; "$H" $port "$T/req" > "$T/resp" 2>/dev/null || true
is "a body over the largest taken" "$(head -1 "$T/resp" | tr -d '\r' | cut -d' ' -f2)" 413
ask GET /health; is "the server still answers after them" "$code" 200
# the key
start --max-new 7 --api-key k-1 || exit 1
body '{"prompt":"hi","raw":true,"options":{"num_predict":1}}'
ask GET /health; is "with a key: /health is open" "$code" 200
ask POST $G "$T/b.json"; is "with a key: a request without it" "$code $(field type) $(asked | wc -l | tr -d ' ')" "401 invalid_api_key 0"
ask POST $G "$T/b.json" "Authorization: Bearer k-2"; is "with a key: a request with another" "$code" 401
ask GET /v1/models "" "Authorization: Bearer k-1"; is "with a key: /v1/models with it" "$code" 200
ask POST $G "$T/b.json" "authorization:   Bearer k-1  "; is "with a key: a request with it, the header's name in any case" "$code $(field eval_count)" "200 1"

# --- 2. the template: the ids the session is given are the tokenizer's ids of the text Ollama rendered
start --max-new 7 || exit 1
n=0; bad=0
for f in tests/qwen4_chat/*.json; do
  name=$(basename "$f" .json); n=$((n + 1))
  sed 's/}$/,"max_tokens":1}/' "$f" > "$T/b.json"
  ask POST $O "$T/b.json"
  steps > "$T/got_ids.txt"
  ids_of "golden/qwen4_chat/$name.txt" > "$T/want_ids.txt"
  if [ "$code" != 200 ] || [ ! -s "$T/want_ids.txt" ] || ! cmp -s "$T/got_ids.txt" "$T/want_ids.txt"; then echo "FAIL the prompt of $name is not Ollama's: status $code, $(wc -l < "$T/got_ids.txt" | tr -d ' ') ids, wanted $(wc -l < "$T/want_ids.txt" | tr -d ' ') $(head -c 200 "$T/body")"; bad=1; fail=1; fi
  [ "$(field prompt_tokens)" = "$(wc -l < "$T/want_ids.txt" | tr -d ' ')" ] || { echo "FAIL $name: the prompt's count is $(field prompt_tokens)"; bad=1; fail=1; }
done
[ $bad -ne 0 ] || echo "ok   the prompts of $n requests are Ollama's renderings, id for id (the efforts, turns, an assistant's reasoning kept and its blanks left out, later and doubled system messages, a message an assistant's text starts, marks inside a message, bytes that are not ASCII)"
# the names a request may give the same things by
same_prompt() { # name, a body, the recorded text it must be
  body "$2"; ask POST "${4:-$O}" "$T/b.json"; steps > "$T/got_ids.txt"; ids_of "golden/qwen4_chat/$3.txt" > "$T/want_ids.txt"
  if [ "$code" = 200 ] && cmp -s "$T/got_ids.txt" "$T/want_ids.txt"; then echo "ok   $1"; else echo "FAIL $1: status $code, $(wc -l < "$T/got_ids.txt" | tr -d ' ') ids, wanted $(wc -l < "$T/want_ids.txt" | tr -d ' ')"; fail=1; fi
}
HELLO='"messages":[{"role":"user","content":"Hello"}],"max_tokens":1'
same_prompt "no effort named: off" "{$HELLO}" hello_off
same_prompt "reasoning_effort high" "{$HELLO,\"reasoning_effort\":\"high\"}" hello_high
same_prompt "reasoning_effort over think" "{$HELLO,\"think\":true,\"reasoning_effort\":\"low\"}" hello_low
same_prompt "reasoning_effort none" "{$HELLO,\"think\":true,\"reasoning_effort\":\"none\"}" hello_off
same_prompt "enable_thinking" "{$HELLO,\"enable_thinking\":true}" hello_on
same_prompt "think over enable_thinking" "{$HELLO,\"enable_thinking\":true,\"think\":false}" hello_off
same_prompt "a developer's message is a system's" '{"messages":[{"role":"developer","content":"You are terse."},{"role":"user","content":"What is 2+2?"}],"max_tokens":1}' system_user
same_prompt "a content of text parts" '{"messages":[{"role":"user","content":[{"type":"text","text":"Hel"},{"type":"text","text":"lo"}]}],"max_tokens":1}' hello_off
same_prompt "an assistant's reasoning as reasoning_content" '{"messages":[{"role":"user","content":"What is 2+2?"},{"role":"assistant","content":"4","reasoning_content":"Two and two.\nFour."},{"role":"user","content":"And 3+3?"}],"think":true,"max_tokens":1}' turns_thought
same_prompt "an assistant's reasoning as reasoning" '{"messages":[{"role":"user","content":"What is 2+2?"},{"role":"assistant","content":"4","reasoning":"Two and two.\nFour."},{"role":"user","content":"And 3+3?"}],"think":true,"max_tokens":1}' turns_thought
same_prompt "/api/generate: a prompt is a user's message" '{"prompt":"Hello","options":{"num_predict":1}}' hello_off $G
same_prompt "/api/generate: with a system and an effort" '{"prompt":"c","system":"One.","think":"low","options":{"num_predict":1}}' gen_system_low $G

# --- 3. the lines: what the session is asked is what `qwen4_gpu drive` asks for the same ids
lines() { # name, a raw prompt as JSON writes it, the most new ids
  body "{\"prompt\":\"$2\",\"raw\":true,\"options\":{\"num_predict\":$3}}"; ask POST $G "$T/b.json"
  asked | grep -v '^restart$' > "$T/srv.txt"
  steps > "$T/all_ids.txt"; np=$(field prompt_eval_count); k=$(field eval_count)
  # drive is given the prompt's ids and answered what the session answered: nothing it reads for the prompt's steps but the last, then the new ids, then the id that ended it
  head -n "$np" "$T/all_ids.txt" > "$T/p_ids.txt"
  { i=1; while [ $i -lt "$np" ]; do echo 0; i=$((i + 1)); done; tail -n +$((np + 1)) "$T/all_ids.txt" | sed 's/$/e0/'; echo 410e0; } > "$T/answers.txt"
  new=$(($(wc -l < "$T/srv.txt") - np + 1))
  # shellcheck disable=SC2046
  "$Q" drive "$T" "$T/m" "$new" "$T/drv_new.txt" $(tr '\n' ' ' < "$T/p_ids.txt") < "$T/answers.txt" > "$T/drv.txt" 2> "$T/drv.err"
  if [ "$code" = 200 ] && [ "$np" -ge 2 ] && [ "$(wc -l < "$T/srv.txt" | tr -d ' ')" -ge "$np" ] && cmp -s "$T/srv.txt" "$T/drv.txt"; then echo "ok   $1: $(wc -l < "$T/srv.txt" | tr -d ' ') lines of an id and $PE values, drive's byte for byte ($k new)"
  else echo "FAIL $1: status $code, $(wc -l < "$T/srv.txt" | tr -d ' ') lines against drive's $(wc -l < "$T/drv.txt" | tr -d ' '), the first that differs $(cmp "$T/srv.txt" "$T/drv.txt" 2>&1 | head -1) $(head -c 200 "$T/drv.err")"; fail=1; fi
}
lines "a prompt and its answer" "hello world" 6
lines "a prompt whose answer an end token ends" "abc" 40
lines "an end token of the config inside the prompt: the n-grams start again after it" 'ab\u0005cd\u0005\u0005e fg' 5
lines "a prompt of one id more than an n-gram" "wxyz" 1
[ "$(awk '{ print NF }' "$T/srv.txt" | sort -u | tr '\n' ' ')" = "$((PE + 2)) " ] && echo "ok   every line is \`1\`, an id and $PE values" || { echo "FAIL a line's numbers: $(awk '{ print NF }' "$T/srv.txt" | sort -u | tr '\n' ' ')"; fail=1; }

# --- 4. an answer
reset() { printf '%s' '{"prompt":"zz","raw":true,"options":{"num_predict":1}}' > "$T/reset.json"; ask POST $G "$T/reset.json"; }   # a prompt that no other starts with
answer() { # name, the prompt's text, the most new ids: a raw prompt through /api/generate against awk
  printf '%s' "$2" > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"
  set -- "$1" "$2" "$3" $(sim "$T/p_ids.txt" "$3")
  [ $# -eq 6 ] || set -- "$1" "$2" "$3" "" "$4" "$5"
  reset
  awk -v p="$2" -v n="$3" 'BEGIN { printf "{\"prompt\":\"%s\",\"raw\":true,\"options\":{\"num_predict\":%d}}", p, n }' > "$T/b.json"
  ask POST $G "$T/b.json"
  is "$1: \`$4\`, $5 new, $6" "$(field response) $(field eval_count) $(field done_reason) $(field prompt_eval_count)" "$4 $5 $6 $(wc -l < "$T/p_ids.txt" | tr -d ' ')"
  # the prompt's last step chooses the first new id; each step after it runs on the id before, and the one that answers an end token is run too
  if [ "$6" = stop ]; then own=$5; else own=$(($5 - 1)); fi
  [ "$(steps | wc -l | tr -d ' ')" = "$(($(wc -l < "$T/p_ids.txt") + own))" ] || { echo "FAIL $1: the session ran $(steps | wc -l | tr -d ' ') steps, wanted the prompt's and $own on its own ids"; fail=1; }
}
answer "an answer to the limit" "ab" 5
answer "an answer to an end token" "abc" 40
answer "an answer of one id" "ab" 1
answer "another prompt, another answer" "hello world" 12
ends=""
for p in a b c d e f g h i j k l m n o p q r s t u v w x y z; do
  printf '%s' "$p" > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"; set -- $(sim "$T/p_ids.txt" 30); [ $# -eq 3 ] || set -- "" "$1" "$2"
  [ "$3" = stop ] || continue
  # which of the two end tokens: the id awk's last step answered
  e=$(awk "$NEXT"' { p[n++] = $1 } END { id = p[n - 1]; s = n - 1; while (1) { a = nx(id) + s % 2; if (a == 410 || a == 411) { print a; exit } id = a; s++ } }' "$T/p_ids.txt")
  case " $ends " in *" $e "*) continue ;; esac
  ends="$ends $e"; answer "an answer the end token $e ends" "$p" 30
done
is "both end tokens of the generation config end an answer" "$(echo $ends | tr ' ' '\n' | sort | tr '\n' ' ')" "410 411 "
# the chat route gives the same answer, with its own names
body '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":3}'; reset; ask POST $O "$T/b.json"
ids_of golden/qwen4_chat/hello_off.txt > "$T/p_ids.txt"; set -- $(sim "$T/p_ids.txt" 3)
[ $# -eq 3 ] || set -- "" "$1" "$2"
is "the chat route: content, finish_reason and usage" "$(field content) $(field finish_reason) $(field completion_tokens) $(field prompt_tokens) $(field total_tokens)" "$1 $3 $2 $(wc -l < "$T/p_ids.txt" | tr -d ' ') $(($(wc -l < "$T/p_ids.txt") + $2))"
# the most new ids: cut to the room left (the last step is the session's last position), with a limit past it and with Ollama's -1; and the server's own default when none is given
cut=0
for tail in "hello world" "ab" "one two" "x y z" "abc def"; do
  awk -v n=$((CTX - 12)) -v w="$tail" 'BEGIN { for (i = 0; i < n; i++) printf "a"; printf " %s", w }' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"; np=$(wc -l < "$T/p_ids.txt" | tr -d ' ')
  [ "$np" -le $CTX ] || continue
  room=$((CTX - np + 1)); set -- $(sim "$T/p_ids.txt" $room); [ $# -eq 3 ] || set -- "" "$1" "$2"
  [ "$3" = length ] || continue
  cut=1
  for lim in 5000 -1; do
    awk -v p="$(cat "$T/p.txt")" -v l="$lim" 'BEGIN { printf "{\"raw\":true,\"prompt\":\"%s\",\"options\":{\"num_predict\":%d}}", p, l }' > "$T/b.json"
    reset; ask POST $G "$T/b.json"
    is "a limit of $lim with room for $room: $room new, and the answer ends by its length" "$code $(field eval_count) $(field done_reason) $(field response)" "200 $room length $1"
  done
  break
done
[ $cut -eq 1 ] || { echo "FAIL no prompt of the five runs to the session's last position: the room left is not tested"; fail=1; }
printf 'hello world' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"; set -- $(sim "$T/p_ids.txt" 7); [ $# -eq 3 ] || set -- "" "$1" "$2"
body '{"prompt":"hello world","raw":true}'; reset; ask POST $G "$T/b.json"
is "no limit given: the server's (--max-new 7)" "$(field eval_count) $(field done_reason) $(field response)" "$2 $3 $1"
body '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":9,"max_completion_tokens":2}'; reset; ask POST $O "$T/b.json"
is "max_completion_tokens is taken over max_tokens" "$(field completion_tokens) $(field finish_reason)" "2 length"
body '{"model":"my-name","prompt":"hi","raw":true,"options":{"num_predict":1}}'; ask POST $G "$T/b.json"; is "the model's name is the request's" "$(field model)" "my-name"

# --- 5. the prefix kept, and starting again
printf 'one two three four five six' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"; np1=$(wc -l < "$T/p_ids.txt" | tr -d ' ')
whys=""
grows() { # the most new ids of a server's first request, and then a prompt that is that request's and its answer and more
  start --max-new 7 || exit 1
  body '{"prompt":"one two three four five six","raw":true,"options":{"num_predict":'"$1"'}}'; ask POST $G "$T/b.json"; first=$(field response); k1=$(field eval_count); why1=$(field done_reason)
  set -- "$1" $(sim "$T/p_ids.txt" "$1")
  is "the first request of a server (at most $1 new): no restart, the prompt from its first id, and awk's answer" "$(asked | grep -c '^restart$') $(steps | head -n "$np1" | tr '\n' ' ') $first $k1 $why1" "0 $(tr '\n' ' ' < "$T/p_ids.txt") $2 $3 $4"
  whys="$whys $why1"
  # the session ran the prompt and its answer: but for the answer's last id when the limit ended it (that id was chosen and not run), all of it when an end token did
  if [ "$why1" = stop ]; then ran=$((np1 + k1)); else ran=$((np1 + k1 - 1)); fi
  printf 'one two three four five six%s and more' "$first" > "$T/p2.txt"; ids_of "$T/p2.txt" > "$T/p2_ids.txt"; np2=$(wc -l < "$T/p2_ids.txt" | tr -d ' ')
  awk -v p="$(cat "$T/p2.txt")" 'BEGIN { printf "{\"prompt\":\"%s\",\"raw\":true,\"options\":{\"num_predict\":3}}", p }' > "$T/b.json"
  ask POST $G "$T/b.json"; set -- $(sim "$T/p2_ids.txt" 3)
  is "a prompt that goes on from it and its answer ($why1): no restart, only the ids the session has not run ($((np2 - ran)) of $np2), and awk's answer" "$(asked | grep -c '^restart$') $(steps | head -n $((np2 - ran)) | tr '\n' ' ') $(field response)" "0 $(tail -n +$((ran + 1)) "$T/p2_ids.txt" | tr '\n' ' ') $1"
  grep -q "a prompt of $np2 tokens, $ran of them kept, $2 new" "$T/err" && echo "ok   the server's line says what was kept" || { echo "FAIL the line of the request: $(tail -1 "$T/err")"; fail=1; }
  k2=$2; ans2=$1
}
grows 2
grows 4
is "one of the two answers the limit ended and one an end token" "$(echo $whys | tr ' ' '\n' | sort | tr '\n' ' ')" "length stop "
# the same request again: the session is past its prompt's last id, and cannot go back
ask POST $G "$T/b.json"
is "the same request again: a restart, the whole prompt, the same answer" "$(asked | head -1) $(steps | wc -l | tr -d ' ') $(field response)" "restart $((np2 + k2 - 1)) $ans2"
# a prompt that parts from the last one in the middle
printf 'one two three FOUR five' > "$T/p3.txt"; ids_of "$T/p3.txt" > "$T/p3_ids.txt"; np3=$(wc -l < "$T/p3_ids.txt" | tr -d ' ')
body '{"prompt":"one two three FOUR five","raw":true,"options":{"num_predict":3}}'; ask POST $G "$T/b.json"; set -- $(sim "$T/p3_ids.txt" 3)
is "a prompt that parts from the last one: a restart, its whole prompt, and awk's answer" "$(asked | head -1) $(steps | head -n "$np3" | tr '\n' ' ') $(field response)" "restart $(tr '\n' ' ' < "$T/p3_ids.txt") $1"
grep -q "a prompt of $np3 tokens, 0 of them kept" "$T/err" && echo "ok   and its line says nothing was kept" || { echo "FAIL the line of the request: $(tail -1 "$T/err")"; fail=1; }
# a prompt that is the start of what the session ran, but shorter than it
printf 'one two three' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"
body '{"prompt":"one two three FOUR five","raw":true,"options":{"num_predict":1}}'; ask POST $G "$T/b.json"
body '{"prompt":"one two three","raw":true,"options":{"num_predict":2}}'; ask POST $G "$T/b.json"; set -- $(sim "$T/p_ids.txt" 2)
is "a prompt that is a start of what the session ran: a restart, and awk's answer" "$(asked | head -1) $(field response)" "restart $1"
# a prompt that goes on from a prompt alone (an answer of one id, which is not run)
body '{"prompt":"alpha beta","raw":true,"options":{"num_predict":1}}'; ask POST $G "$T/b.json"; printf 'alpha beta' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"; npa=$(wc -l < "$T/p_ids.txt" | tr -d ' ')
body '{"prompt":"alpha beta gamma","raw":true,"options":{"num_predict":2}}'; ask POST $G "$T/b.json"; printf 'alpha beta gamma' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"; set -- $(sim "$T/p_ids.txt" 2)
is "a prompt that goes on from a prompt whose answer was one id: from that prompt's end" "$(asked | grep -c '^restart$') $(steps | head -1) $(field response)" "0 $(sed -n "$((npa + 1))p" "$T/p_ids.txt") $1"
# the chat route: a conversation that grows by a turn
body '{"messages":[{"role":"user","content":"Why?"}],"max_tokens":3}'; ask POST $O "$T/b.json"; a1=$(field content); c1=$(field completion_tokens); p1=$(field prompt_tokens); why1=$(field finish_reason)
body '{"messages":[{"role":"user","content":"Why?"},{"role":"assistant","content":"'"$a1"'"},{"role":"user","content":"And then?"}],"max_tokens":2}'; ask POST $O "$T/b.json"
if [ "$why1" = stop ]; then kept=$((p1 + c1)); else kept=$((p1 + c1 - 1)); fi
is "a conversation that grows by a turn: no restart, and the chat route says what was kept" "$(asked | grep -c '^restart$') $(field cached_tokens)" "0 $kept"

# --- 6. the reasoning, with a session that answers a table's ids by position
script() { # a prompt's ids (a file), the answer's text (a file), an id to end it with: the session's table, which answers the text's ids after the prompt and then the end
  np=$(wc -l < "$1" | tr -d ' '); ids_of "$2" > "$T/a_ids.txt"
  { i=1; while [ $i -lt "$np" ]; do echo 0; i=$((i + 1)); done; cat "$T/a_ids.txt"; echo "$3"; i=0; while [ $i -lt $CTX ]; do echo "$3"; i=$((i + 1)); done; } | head -n $CTX | awk '{ print $1 - (NR - 1) % 2 }' > "$T/x/script.txt"
}
said() { # name, the route, a body, the recorded prompt, the answer's text as the model writes it, what the body must say (fields of the body, as `text_of` gives them)
  ids_of "golden/qwen4_chat/$4.txt" > "$T/p_ids.txt"; printf '%s' "$5" > "$T/a.txt"; script "$T/p_ids.txt" "$T/a.txt" 410
  start --max-new 60 SCRIPT=1 || exit 1
  body "$3"; ask POST "$2" "$T/b.json"
  is "$1" "$code|$(text_of reasoning_content)$(text_of thinking)|$(text_of content)$(text_of response)|$(field finish_reason)$(field done_reason)" "200|$6"
}
said "reasoning off: the answer is the content, a mark of reasoning in it left as it is" $O '{"messages":[{"role":"user","content":"Hello"}]}' hello_off 'abc</think>xyz' '|abc</think>xyz|stop'
said "reasoning on: what is before </think> is the reasoning, what is after the content, each without its blanks" $O '{"messages":[{"role":"user","content":"Hello"}],"think":true}' hello_on '
 because
</think>

 so it is' 'because|so it is|stop'
printf 'abcdefgh</think>xyz' > "$T/a.txt"; ids_of "$T/a.txt" | head -4 | tr '\n' ' ' > "$T/a4.txt"; echo >> "$T/a4.txt"
cut4=$("$ROOT/build/cancho-gpu" detokenize "$TOK" "$T/a4.txt" | sed -n 's/^dec "\(.*\)"$/\1/p')
[ -n "$cut4" ] || { echo "FAIL the text of an answer's first four ids"; fail=1; }
said "reasoning on, the answer cut before </think>: all of it is reasoning" $O '{"messages":[{"role":"user","content":"Hello"}],"think":true,"max_tokens":4}' hello_on 'abcdefgh</think>xyz' "$cut4||length"
said "reasoning on, a second </think> is the content's" $O '{"messages":[{"role":"user","content":"Hello"}],"reasoning_effort":"low"}' hello_low 'a</think>b</think>c' 'a|b</think>c|stop'
said "/api/generate: the reasoning is thinking" $G '{"prompt":"Hello","think":true}' hello_on 'why</think>then' 'why|then|stop'
said "/api/generate, raw: nothing is split" $G '{"prompt":"<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>","raw":true,"think":true}' hello_on 'why</think>then' '|why</think>then|stop'
said "an assistant's text to go on from: nothing is split, reasoning on or not" $O '{"messages":[{"role":"user","content":"Say hi"},{"role":"assistant","content":"Hi, I"}],"think":true}' prefill_on ' am</think>here' '| am</think>here|stop'

# --- 7. a session that answers what is no id, and an id the tokenizer has no text for
ids_of golden/qwen4_chat/hello_off.txt > "$T/p_ids.txt"; printf 'ab' > "$T/a.txt"; script "$T/p_ids.txt" "$T/a.txt" 860
start --max-new 60 SCRIPT=1 || exit 1
body '{"messages":[{"role":"user","content":"Hello"}]}'; ask POST $O "$T/b.json"
is "an id past the tokenizer's (860 of a vocabulary of 864) ends the answer" "$code $(text_of content) $(field finish_reason) $(field completion_tokens)" "200 ab stop $(wc -l < "$T/a_ids.txt" | tr -d ' ')"
ask GET /health; is "and the server still answers" "$code" 200
script "$T/p_ids.txt" "$T/a.txt" 864
start --max-new 60 SCRIPT=1 || exit 1
ask POST $O "$T/b.json"
if [ "$code" = 200 ] && grep -q '"type":"server_error"' "$T/body" && grep -q "no id of the vocabulary" "$T/body" && grep -q "^error\[qwen4-session\]" "$T/err"; then echo "ok   a session that answers the vocabulary's size: the body says so, and the server's line has the rule"; else echo "FAIL the vocabulary's size as an answer: $code $(head -c 300 "$T/body") $(tail -2 "$T/err" | cut -c1-200)"; fail=1; fi
w=0; while kill -0 "$pid" 2>/dev/null && [ $w -lt 100 ]; do sleep 0.05; w=$((w + 1)); done
if kill -0 "$pid" 2>/dev/null; then echo "FAIL the server goes on after its session answered what is no id"; fail=1; else wait "$pid" 2>/dev/null; is "and the server stops, with status 1" "$?" 1; pid=""; fi
awk -v n=$CTX 'BEGIN { for (s = 0; s < n; s++) print 97.5 }' > "$T/x/script.txt"
start --max-new 60 SCRIPT=1 || exit 1
ask POST $O "$T/b.json"
if grep -q '"type":"server_error"' "$T/body" && grep -q "no id of the vocabulary" "$T/body"; then echo "ok   a session that answers a fraction: the body says so"; else echo "FAIL a fraction as an answer: $code $(head -c 300 "$T/body")"; fail=1; fi
stop

# --- 8. what the server does not start on
nostart() { # name, the rule, the status, a text of the message, then the server's arguments
  name=$1; rule=$2; want=$3; msg=$4; shift 4
  "$B" "$@" > "$T/ns.out" 2> "$T/ns.err" &
  np=$!; w=0; while kill -0 $np 2>/dev/null && [ $w -lt 200 ]; do sleep 0.05; w=$((w + 1)); done
  if kill -0 $np 2>/dev/null; then kill $np; wait $np 2>/dev/null; echo "FAIL $name: the server started"; fail=1; return; fi
  wait $np; st=$?
  if [ "$st" = "$want" ] && grep -q "^$rule" "$T/ns.err" && grep -q -- "$msg" "$T/ns.err"; then echo "ok   not started: $name ($rule, status $st)"; else echo "FAIL $name: status $st, $(head -c 300 "$T/ns.err")"; fail=1; fi
}
DEFS="CHX=$ROOT/tests/chx X=$T/x NS=$CTX PE=$PE"
nostart "no session file" "usage" 2 "cancho-gpu-qwen4-cpu <store> <manifest> <session file>" "$T" "$T/m"
nostart "a flag that is none" "usage" 2 "<store>" "$T" "$T/m" "$T/toy.model" --fast
nostart "a port that is no port" "usage" 2 "<store>" "$T" "$T/m" "$T/toy.model" --port 70000
nostart "no manifest" "error\[qwen4-store\]" 1 "cannot read the manifest" "$T" "$T/none" "$T/toy.model" --port $port $DEFS
store c0 e0 "" > "$T/m1"; nostart "a store with no tokenizer" "error\[qwen4-store\]" 1 "tokenizer-compat/tokenizer.json" "$T" "$T/m1" "$T/toy.model" --port $port $DEFS
store c0 "" e1 > "$T/m2"; nostart "a store with no generation config" "error\[qwen4-store\]" 1 "generation_config.json" "$T" "$T/m2" "$T/toy.model" --port $port $DEFS
printf '{"eos_token_id":[410,864]}' > "$T/blobs/sha256-e2"; store c0 e2 e1 > "$T/m3"; nostart "an end token past the vocabulary" "error\[qwen4-config\]" 1 "eos_token_id" "$T" "$T/m3" "$T/toy.model" --port $port $DEFS
printf '{"eos_token_id":[]}' > "$T/blobs/sha256-e3"; store c0 e3 e1 > "$T/m4"; nostart "no end token" "error\[qwen4-config\]" 1 "eos_token_id" "$T" "$T/m4" "$T/toy.model" --port $port $DEFS
printf '{"eos_token_id":"x"}' > "$T/blobs/sha256-e4"; store c0 e4 e1 > "$T/m5"; nostart "an end token that is a word" "error\[qwen4-config\]" 1 "eos_token_id" "$T" "$T/m5" "$T/toy.model" --port $port $DEFS
printf '[1]' > "$T/blobs/sha256-e5"; store c0 e5 e1 > "$T/m6"; nostart "a generation config that is no object" "error\[qwen4-config\]" 1 "not a JSON object" "$T" "$T/m6" "$T/toy.model" --port $port $DEFS
printf '{"eos_token_id":410}' > "$T/blobs/sha256-e6"; store c0 e6 e1 > "$T/m7"
config '"num_hidden_layers":4,' 800 3 > "$T/blobs/sha256-c5"; store c5 e6 e1 > "$T/m8"; nostart "a tokenizer of more ids than the vocabulary" "error\[qwen4-config\]" 1 "more than the 800" "$T" "$T/m8" "$T/toy.model" --port $port $DEFS
printf 'not json' > "$T/blobs/sha256-e7"; store c0 e0 e7 > "$T/m9"; nostart "a tokenizer that is no JSON" "error\[" 1 "" "$T" "$T/m9" "$T/toy.model" --port $port $DEFS
sed 's/"digest":"sha256:e1"/"digest":"md5:e1"/' "$T/m" > "$T/m10"; nostart "a tokenizer whose digest is no sha256" "error\[qwen4-store\]" 1 "not a sha256" "$T" "$T/m10" "$T/toy.model" --port $port $DEFS
manifest c0 ".ple." "" "" | awk '{ sub(/\{"layers":\[/, "{\"layers\":[{\"mediaType\":\"application/vnd.ollama.image.json\",\"digest\":\"sha256:e0\",\"size\":1,\"name\":\"generation_config.json\"},{\"mediaType\":\"application/vnd.ollama.image.json\",\"digest\":\"sha256:e1\",\"size\":1,\"name\":\"tokenizer-compat/tokenizer.json\"},"); print }' > "$T/m11"
nostart "a store with no PLE" "error\[qwen4-store\]" 1 "no layer of the store has a PLE" "$T" "$T/m11" "$T/toy.model" --port $port $DEFS
nostart "a session file whose request is not an id and a PLE row" "error\[qwen4-session\]" 1 "not an id and the $PE values" "$T" "$T/m" "$T/toy.model" --port $port CHX="$ROOT/tests/chx" X="$T/x" NS=$CTX PE=32
nostart "no session file to read" "error\[io\]" 1 "cannot read" "$T" "$T/m" "$T/none.model" --port $port $DEFS
# one end token that is a number and no list is taken
MAN="$T/m7"; start --max-new 30 || exit 1; MAN="$T/m"
for p in a b c d e f g h i j k l m n o p q r s t u v w x y z; do
  printf '%s' "$p" > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"
  e=$(awk "$NEXT"' { p[n++] = $1 } END { id = p[n - 1]; s = n - 1; k = 0; while (k < 20) { a = nx(id) + s % 2; if (a == 410 || a == 411) { print a, k; exit } id = a; s++; k++ } print 0, k }' "$T/p_ids.txt")
  case "$e" in "411 "*) ;; *) continue ;; esac
  body "{\"prompt\":\"$p\",\"raw\":true,\"options\":{\"num_predict\":$((${e#411 } + 1))}}"; ask POST $G "$T/b.json"
  is "with one end token (410) in the generation config, 411 is an id like another" "$(field eval_count) $(field done_reason)" "$((${e#411 } + 1)) length"
  break
done
stop

# --- 9. the sampler: a session that also answers candidates, and awk's draw beside the server's
# The candidates of a step whose arg max is `an`: its chunk of 64 ids and three of chunks 1 to 4 (the letters are in chunk 1). A letter's logit is one of 29 multiples of
# 0.0625 under 2 (so some are equal, and a k-th now and then has a tie), `an` itself 3, anything else -1000: a drawn id is a letter or `an`, and where `an` is an end token the draw may pass it by.
DRAW='function lg(id, an) { if (id == an) return 3; if ((id >= 65 && id <= 90) || (id >= 97 && id <= 122)) return ((id * 7 + an) % 29) * 0.0625; return -1000 }
function chunk(an, r,  c0, c, n) { c0 = int(an / 64); if (r == 0) return c0; n = 0; for (c = 1; c <= 4; c++) if (c != c0 && ++n == r) return c }
function lcg(x,  xh, xl) { xh = int(x / 65536); xl = x % 65536; return (((1103515245 * xh) % 2147483648) * 65536 + 1103515245 * xl + 12345) % 2147483648 }
function draw(an, temp, k, p, u,  n, r, j, i, b, t, ids, ys, kept, total, mass, cut, run) {
  n = 0; for (r = 0; r < 4; r++) for (j = 0; j < 64; j++) { ids[n] = 64 * chunk(an, r) + j; ys[n] = lg(ids[n], an) / temp; n++ }
  for (i = 0; i < n; i++) { b = i; for (j = i + 1; j < n; j++) if (ys[j] > ys[b] || (ys[j] == ys[b] && ids[j] < ids[b])) b = j
    t = ys[i]; ys[i] = ys[b]; ys[b] = t; t = ids[i]; ids[i] = ids[b]; ids[b] = t }
  kept = k; while (kept < n && ys[kept] == ys[k - 1]) kept++
  total = 0; for (i = 0; i < kept; i++) total += exp(ys[i] - ys[0])
  cut = 0; mass = 0; while (cut < kept && mass < p * total) { mass += exp(ys[cut] - ys[0]); cut++ }
  run = 0; for (i = 0; i < cut; i++) { run += exp(ys[i] - ys[0]); if (run > u * mass) return ids[i] }
  return ids[cut - 1]
}'
awk "$DRAW"' BEGIN { for (a = 0; a < 864; a++) for (r = 0; r < 4; r++) print 64 * chunk(a, r) - 1 }' > "$T/x/cbase.txt"
awk "$DRAW"' BEGIN { for (a = 0; a < 864; a++) for (r = 0; r < 4; r++) for (j = 0; j < 64; j++) print lg(64 * chunk(a, r) + j, a) }' > "$T/x/cand.txt"
# awk's answer to a prompt's ids (a file) with at most $2 new ids, temperature $3, the $4 largest, top-p $5 and seed $6: a line `letters count reason`
simd() { awk "$NEXT $DRAW"' { q[n++] = $1 } END { id = q[n - 1]; s = n - 1; why = "length"; out = ""; c = 0; x = seed % 2147483648; while (c < max) { an = nx(id) + s % 2; x = lcg(x); a = draw(an, temp, k, p, int(x / 128) / 16777216); if (a == 410 || a == 411) { why = "stop"; break } out = out sprintf("%c", a); c++; id = a; s++ } print out, c, why }' max="$2" temp="$3" k="$4" p="$5" seed="$6" "$1"; }
printf '{"eos_token_id":[%s,%s],"temperature":0.5,"top_k":3,"top_p":0.9}' $END1 $END2 > "$T/blobs/sha256-e7"; store c0 e7 e1 > "$T/m9"
printf 'the quick' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"
gen() { body "{\"prompt\":\"the quick\",\"raw\":true,\"options\":{\"num_predict\":12$1}}"; ask POST $G "$T/b.json"; }
drawn() { # name, the options after num_predict, then awk's temperature, k, top-p and seed
  gen "$2"; set -- "$1" $(simd "$T/p_ids.txt" 12 "$3" "$4" "$5" "$6")
  is "$1" "$code $(text_of response) $(field eval_count) $(field done_reason)" "200 $2 $3 $4"
}
start --max-new 12 CAND=1 || exit 1
if grep -q "^sampling: 4 chunks of 64 logits gathered a step; a request's top_k is 1 to that, and the file's own is 4" "$T/err"; then echo "ok   a session with candidates: the server says it samples, and with what"; else echo "FAIL the sampling server's line: $(head -3 "$T/err")"; fail=1; fi
set -- $(sim "$T/p_ids.txt" 12); greedy=$1
gen ',"temperature":0,"seed":5'; is "temperature 0 is the arg max, whatever the seed" "$(text_of response)" "$greedy"
gen ',"top_k":1,"seed":5'; is "the one largest is the arg max" "$(text_of response)" "$greedy"
drawn "a seeded request is awk's draw, id by id (the file gives a temperature of 1 and no k: the 4 chunks', no top-p)" ',"seed":1000003' 1 4 1 1000003
first=$(text_of response)
[ "$first" != "$greedy" ] && [ -n "$first" ] || { echo "FAIL the seeded answer is the arg max's: the test draws nothing"; fail=1; }
gen ',"seed":1000003'; is "the same seed, the same answer" "$(text_of response)" "$first"
drawn "another seed" ',"seed":424242' 1 4 1 424242
[ "$(text_of response)" != "$first" ] || { echo "FAIL two seeds, one answer: the test tells no seeds apart"; fail=1; }
drawn "a seed past 2^31 is taken modulo it" ',"seed":2148483651' 1 4 1 1000003
drawn "a low temperature" ',"seed":99,"temperature":0.25' 0.25 4 1 99
drawn "a high temperature" ',"seed":99,"temperature":2.5' 2.5 4 1 99
drawn "the 2 largest, and those equal to the second" ',"seed":31337,"top_k":2,"temperature":4' 4 2 1 31337
drawn "the 3 largest" ',"seed":31337,"top_k":3,"temperature":4' 4 3 1 31337
two=$(text_of response)
drawn "the 4 largest" ',"seed":31337,"top_k":4,"temperature":4' 4 4 1 31337
[ "$(text_of response)" != "$two" ] || { echo "FAIL 3 and 4 largest, one answer: the test tells no k apart"; fail=1; }
drawn "top-p 0.5" ',"seed":5550123,"top_p":0.5,"temperature":2' 2 4 0.5 5550123
half=$(text_of response)
drawn "top-p 0.9" ',"seed":5550123,"top_p":0.9,"temperature":2' 2 4 0.9 5550123
[ "$(text_of response)" != "$half" ] || { echo "FAIL top-p 0.5 and 0.9, one answer: the test tells no top-p apart"; fail=1; }
drawn "all three" ',"seed":271828,"top_p":0.8,"top_k":3,"temperature":1.5' 1.5 3 0.8 271828
gen ''; a=$code; gen ''; is "no seed: answered, each time" "$a $code" "200 200"
ids_of golden/qwen4_chat/hello_off.txt > "$T/c_ids.txt"
body '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":12,"seed":161803,"temperature":2,"top_k":3,"top_p":0.9}'; ask POST $O "$T/b.json"; set -- $(simd "$T/c_ids.txt" 12 2 3 0.9 161803)
is "the chat route takes them at the top of the request" "$code $(text_of content) $(field completion_tokens)" "200 $1 $2"
body '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":12,"seed":161803,"options":{"temperature":0}}'; ask POST $O "$T/b.json"; set -- $(simd "$T/c_ids.txt" 12 1 4 1 161803)
is "and not in options" "$code $(text_of content)" "200 $1"
body '{"prompt":"the quick","raw":true,"temperature":0,"options":{"num_predict":12,"seed":1000003}}'; ask POST $G "$T/b.json"; is "/api/generate takes them in options, and not at the top" "$(text_of response)" "$first"
refuse "a negative temperature" $G '{"prompt":"a","options":{"temperature":-0.5}}' "temperature. must be 0 to 1000"
refuse "a temperature that is a word" $G '{"prompt":"a","options":{"temperature":"hot"}}' "temperature. must be a number"
refuse "top_p 0" $G '{"prompt":"a","options":{"top_p":0}}' "top_p. must be over 0"
refuse "top_p over 1" $O '{"messages":['"$U"'],"top_p":1.5}' "top_p. must be over 0"
refuse "top_k 0" $G '{"prompt":"a","options":{"top_k":0}}' "top_k. must be 1 to 4"
refuse "top_k over the chunks gathered" $O '{"messages":['"$U"'],"top_k":5}' "top_k. must be 1 to 4"
refuse "top_k that is a fraction" $G '{"prompt":"a","options":{"top_k":2.5}}' "must be a whole number"
refuse "a seed that is a word" $G '{"prompt":"a","options":{"seed":"x"}}' "must be a whole number"
# the file's own settings
MAN="$T/m9"; start --max-new 12 CAND=1 || exit 1; MAN="$T/m"
if grep -q "the file's own is 3" "$T/err"; then echo "ok   the file's own k is said"; else echo "FAIL the file's k: $(head -3 "$T/err")"; fail=1; fi
drawn "what a request does not give is the file's (temperature 0.5, the 3 largest, top-p 0.9)" ',"seed":141421' 0.5 3 0.9 141421
own=$(text_of response)
drawn "and what it gives is its own" ',"seed":141421,"temperature":3,"top_p":1' 3 3 1 141421
drawn "and its own top_p alone" ',"seed":141421,"temperature":3,"top_p":0.3' 3 3 0.3 141421
tight=$(text_of response)
drawn "which the next request does not have: the file's again" ',"seed":141421' 0.5 3 0.9 141421
[ "$(text_of response)" = "$own" ] || { echo "FAIL the file's settings twice, two answers"; fail=1; }
drawn "nor its top_p: the file's, at the last request's temperature" ',"seed":141421,"temperature":3' 3 3 0.9 141421
[ "$(text_of response)" != "$tight" ] || { echo "FAIL top-p 0.3 and 0.9 at temperature 3, one answer: the test tells no top-p apart"; fail=1; }
stop
SDEFS="$DEFS CAND=1"
awk 'BEGIN { for (a = 0; a < 864; a++) { print 63; print 127 } }' > "$T/x/cbase2.txt"
printf '{"eos_token_id":410,"top_k":5}' > "$T/blobs/sha256-e8"; store c0 e8 e1 > "$T/m10"; nostart "a file's top_k over the chunks gathered" "error\[qwen4-config\]" 1 "a sampler this server has none of" "$T" "$T/m10" "$T/toy.model" --port $port $SDEFS
printf '{"eos_token_id":410,"temperature":"warm"}' > "$T/blobs/sha256-e9"; store c0 e9 e1 > "$T/m11"; nostart "a file's temperature that is a word" "error\[qwen4-config\]" 1 "temperature. of the model's generation_config.json is not a number" "$T" "$T/m11" "$T/toy.model" --port $port $SDEFS
printf '{"eos_token_id":410,"temperature":true}' > "$T/blobs/sha256-eb"; store c0 eb e1 > "$T/m13"; nostart "a file's temperature that is true" "error\[qwen4-config\]" 1 "temperature. of the model's generation_config.json is not a number" "$T" "$T/m13" "$T/toy.model" --port $port $SDEFS
printf '{"eos_token_id":410,"top_p":0}' > "$T/blobs/sha256-ea"; store c0 ea e1 > "$T/m12"; nostart "a file's top_p of 0" "error\[qwen4-config\]" 1 "a sampler this server has none of" "$T" "$T/m12" "$T/toy.model" --port $port $SDEFS
nostart "candidates that are not 64 for each chunk's base" "error\[qwen4-session\]" 1 "second and third answers" "$T" "$T/m" "$T/toy.model" --port $port $SDEFS KB=2 CBF=cbase2.txt

# --- 10. passes (docs/qwen4.md section 17, P4c): with the session's phase `pass` of 4, a prompt is read 4 tokens a request while a pass leaves one more of it. The lines are
# `qwen4_gpu drive-pass 4`'s byte for byte, the answers awk's (a pass adds 4 to the carried count, so a step after it answers what it does after steps: a pass that left the
# count as it was, or the state unshared, changes them), and a request that goes on from the last reads its new tokens through passes from where the session is.
start --max-new 12 PASS=1 || exit 1
if grep -q "^a prompt 4 tokens a pass while a pass leaves one more" "$T/err"; then echo "ok   a session with a phase \`pass\`: the server says it reads a prompt 4 tokens a pass"; else echo "FAIL the server's line of passes: $(head -4 "$T/err")"; fail=1; fi
plines() { # name, a raw prompt as JSON writes it, the most new ids, and how many ids the prompt is (or nothing); with PB and TB the session's
  body "{\"prompt\":\"$2\",\"raw\":true,\"options\":{\"num_predict\":$3}}"; reset; ask POST $G "$T/b.json"
  asked | grep -v '^restart$' > "$T/srv.txt"
  steps > "$T/all_ids.txt"; np=$(field prompt_eval_count)
  head -n "$np" "$T/all_ids.txt" > "$T/p_ids.txt"
  passes=$(grep -c '^pass 1 ' "$T/srv.txt"); tails=$(grep -c '^tail 1 ' "$T/srv.txt")
  # drive-pass reads a line for each pass and each tail, then as drive does
  { i=0; while [ $i -lt $((passes + tails)) ]; do echo 0; i=$((i + 1)); done; i=$((PB * passes + TB * tails + 1)); while [ $i -lt "$np" ]; do echo 0; i=$((i + 1)); done
    tail -n +$((np + 1)) "$T/all_ids.txt" | sed 's/$/e0/'; echo 410e0; } > "$T/answers.txt"
  new=$(($(wc -l < "$T/all_ids.txt") - np + 1))
  # shellcheck disable=SC2046
  "$Q" drive-pass "$T" "$T/m" "$PB,$TB" "$new" "$T/drv_new.txt" $(tr '\n' ' ' < "$T/p_ids.txt") < "$T/answers.txt" > "$T/drv.txt" 2> "$T/drv.err"
  # the counts as the rule has them: a server that never used its tail would answer rightly, and slowly
  wantp=$(((np - 1) / PB)); wantt=0; [ "$TB" -eq 0 ] || wantt=$(((np - 1) % PB / TB))
  if [ "$code" = 200 ] && [ "$np" = "${4:-$np}" ] && [ "$passes $tails" = "$wantp $wantt" ] && cmp -s "$T/srv.txt" "$T/drv.txt"; then echo "ok   $1: $np ids, $passes passes of $PB, $tails tails of $TB and $(($(wc -l < "$T/srv.txt") - passes - tails)) steps, drive-pass's lines byte for byte"
  else echo "FAIL $1: status $code, $np ids (wanted ${4:-any}), $passes passes and $tails tails (wanted $wantp and $wantt), the first line that differs from drive-pass's: $(cmp "$T/srv.txt" "$T/drv.txt" 2>&1 | head -1) $(head -c 200 "$T/drv.err")"; fail=1; fi
}
plines "the prompt abcdefghi" "abcdefghi" 4
plines "the prompt abcdefgh" "abcdefgh" 4
plines "an end token of the config inside a pass" 'ab\u0005cd\u0005\u0005e fg' 5
plines "the prompt wxyz" "wxyz" 2
answer "with passes: an answer to the limit" "hello world, all" 12
answer "with passes: an answer to an end token" "abcdefghijk" 40
# the prefix kept: the session has run the first prompt's ids, and the second's new ones go through passes from there
printf 'one two three four five six' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"; np1=$(wc -l < "$T/p_ids.txt" | tr -d ' ')
body '{"prompt":"one two three four five six","raw":true,"options":{"num_predict":1}}'; reset; ask POST $G "$T/b.json"
printf 'one two three four five six seven eight nine' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"; cp "$T/p_ids.txt" "$T/p_ids2.txt"; np2=$(wc -l < "$T/p_ids.txt" | tr -d ' ')
set -- $(sim "$T/p_ids.txt" 3); [ $# -eq 3 ] || set -- "" "$1" "$2"
body '{"prompt":"one two three four five six seven eight nine","raw":true,"options":{"num_predict":3}}'; ask POST $G "$T/b.json"
is "with passes: a request that goes on from the last restarts nothing, reads its $((np2 - np1)) new ids through passes from there, and answers awk's" "$(asked | grep -c '^restart$') $(asked | grep -c '^pass 1 ') $(field response)" "0 $(((np2 - 1 - np1) / 4)) $1"
stop
# a mutant: the pass counts in a state of its own, not the step's; the steps after it answer what they would after no pass
sed 's|    share cn.w Qcn.w|    resident Qcn.w $X/base.txt|' "$T/toy.model" > "$T/toy2.model"; MODEL="$T/toy2.model"
start --max-new 12 PASS=1 || exit 1
printf 'hello world, all' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"; set -- $(sim "$T/p_ids.txt" 12); [ $# -eq 3 ] || set -- "" "$1" "$2"
body '{"prompt":"hello world, all","raw":true,"options":{"num_predict":12}}'; reset; ask POST $G "$T/b.json"
if ! cmp -s "$T/toy.model" "$T/toy2.model" && [ "$code" = 200 ] && [ -n "$(text_of response)" ] && [ "$(asked | grep -c '^pass 1 ')" -ge 1 ] && [ "$(text_of response)" != "$1" ]; then echo "ok   the mutant is killed: a pass whose count is not the step's ($(text_of response), awk $1)"; else echo "FAIL the mutant survives or did not run: a pass whose count is not the step's: $code $(head -c 300 "$T/body") $(tail -3 "$T/err")"; fail=1; fi
stop; MODEL="$T/toy.model"
nostart "a phase \`pass\` of one token" "error\[qwen4-session\]" 1 "a pass is 2 or more" "$T" "$T/m" "$T/toy.model" --port $port $DEFS PASS=1 PB=1

# --- 11. two sizes (docs/qwen4.md section 27): passes of 8 while one leaves one more of the prompt, then tails of 4 while one does, then steps. The lines are
# `drive-pass 8,4`'s byte for byte on prompts that end at each edge, with the number of each kind of line; the answers are awk's (each phase adds its tokens to the one count).
PB=8; TB=4
start --max-new 12 PASS=1 PB=8 TB=4 || exit 1
if grep -q "^a prompt 8 tokens a pass while a pass leaves one more, then 4 a pass while that does, the rest a token a step" "$T/err"; then echo "ok   a session with a \`pass\` and a \`tail\`: the server names both sizes"; else echo "FAIL the server's line of two sizes: $(head -4 "$T/err")"; fail=1; fi
plines "4 ids, exactly a tail" "wxyz" 3 4
plines "5 ids, one more than a tail" "wxyzw" 3 5
plines "8 ids, exactly a pass" "wxyzwxyz" 3 8
plines "9 ids, one more than a pass" "wxyzwxyzw" 3 9
plines "12 ids, exactly a pass and a tail" "wxyzwxyzwxyz" 3 12
plines "13 ids, one more than both" "wxyzwxyzwxyzw" 3 13
plines "21 ids, two passes and a tail" "wxyzwxyzwxyzwxyzwxyzw" 3 21
plines "an end token of the config inside a tail" 'wxyzwxyzw\u0005\u0005zw' 3 13
answer "with a pass and a tail: an answer to the limit" "hello world, all" 12
answer "with a pass and a tail: an answer to an end token" "abcdefghijk" 40
body '{"prompt":"one two three four five six","raw":true,"options":{"num_predict":1}}'; reset; ask POST $G "$T/b.json"
set -- $(sim "$T/p_ids2.txt" 3); [ $# -eq 3 ] || set -- "" "$1" "$2"
body '{"prompt":"one two three four five six seven eight nine","raw":true,"options":{"num_predict":3}}'; ask POST $G "$T/b.json"
is "with a pass and a tail: a request that goes on from the last restarts nothing, reads its $((np2 - np1)) new ids through both from there, and answers awk's" \
  "$(asked | grep -c '^restart$') $(asked | grep -c '^pass 1 ') $(asked | grep -c '^tail 1 ') $(field response)" "0 $(((np2 - 1 - np1) / 8)) $(((np2 - 1 - np1) % 8 / 4)) $1"
stop
# a tail that fits twice in what a pass leaves
TB=3
start --max-new 12 PASS=1 PB=8 TB=3 || exit 1
plines "8 ids with a tail of 3: two tails" "wxyzwxyz" 3 8
stop
# a mutant: the tail counts in a state of its own
sed 's|    share cn.w Rcn.w|    resident Rcn.w $X/base.txt|' "$T/toy.model" > "$T/toy2.model"; MODEL="$T/toy2.model"; TB=4
start --max-new 12 PASS=1 PB=8 TB=4 || exit 1
printf 'hello world, all' > "$T/p.txt"; ids_of "$T/p.txt" > "$T/p_ids.txt"; set -- $(sim "$T/p_ids.txt" 12); [ $# -eq 3 ] || set -- "" "$1" "$2"
body '{"prompt":"hello world, all","raw":true,"options":{"num_predict":12}}'; reset; ask POST $G "$T/b.json"
if ! cmp -s "$T/toy.model" "$T/toy2.model" && [ "$code" = 200 ] && [ -n "$(text_of response)" ] && [ "$(asked | grep -c '^tail 1 ')" -ge 1 ] && [ "$(text_of response)" != "$1" ]; then echo "ok   the mutant is killed: a tail whose count is not the step's ($(text_of response), awk $1)"; else echo "FAIL the mutant survives or did not run: a tail whose count is not the step's: $code $(asked | grep -c '^tail 1 ') tails $(head -c 300 "$T/body") $(tail -3 "$T/err" | cut -c1-300)"; fail=1; fi
stop; MODEL="$T/toy.model"
nostart "a phase \`tail\` and no phase \`pass\`" "error\[qwen4-session\]" 1 "a phase .tail. and no phase .pass." "$T" "$T/m" "$T/toy.model" --port $port $DEFS TB=4
nostart "a phase \`tail\` of one token" "error\[qwen4-session\]" 1 "phase .tail. is 1 tokens: it is 2 or more" "$T" "$T/m" "$T/toy.model" --port $port $DEFS PASS=1 PB=8 TB=1
nostart "a phase \`tail\` as long as the \`pass\`" "error\[qwen4-session\]" 1 "fewer than the 4 of its phase .pass." "$T" "$T/m" "$T/toy.model" --port $port $DEFS PASS=1 PB=4 TB=4
if [ $fail -eq 0 ]; then echo "qwen4_serve: ok"; else echo "qwen4_serve: FAILED"; exit 1; fi
