#!/bin/sh
# tests/qwen4_draw.sh -- the draw of Qwen4's sampler (qwen4/qdraw.cho, docs/qwen4.md section 15) on candidates given to it, through tests/qdraw_test.cho: the edges that
# tests/qwen4_serve.sh's session does not reach (a mass exactly at top-p, a uniform number exactly at a running mass, equal entries in chunks that come in another order
# than their ids, negative logits, the last bit of a uniform number), each with the id it must give and why; then 60 draws on candidates a generator makes, against awk's
# draw of the same definition. QDRAW=<binary> tests another build and builds nothing: the mutants, by hand.
cd "$(dirname "$0")/.."
C="${CANCHO:-cancho}"
if [ -z "${QDRAW:-}" ]; then
  # shellcheck disable=SC2046
  "$C" build tests/qdraw_test.cho qwen4/qdraw.cho kolibri/kdraw.cho $(ls src/*.cho | grep -v '/main\.cho$') --std -o build/qdraw_test 2>&1 | grep -v "^ld: warning" || true
fi
B=${QDRAW:-build/qdraw_test}
[ -x "$B" ] || { echo "FAIL qwen4_draw: build"; exit 1; }
fail=0
is() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: \`$2\`, wanted \`$3\`"; fail=1; fi; }
# a chunk of 64 logits: $1 everywhere, then pairs `column value`
chunk() { awk -v rest="$*" 'BEGIN { n = split(rest, a, " "); for (j = 0; j < 64; j++) v[j] = a[1]; for (i = 2; i < n; i += 2) v[a[i]] = a[i + 1]; for (j = 0; j < 64; j++) printf "%s ", v[j] }'; }
# shellcheck disable=SC2046
{
is "a uniform number is the state's upper 24 bits" "$("$B" uniform 384) $("$B" uniform 640) $("$B" uniform 2147483647) $("$B" uniform 127)" "3 5 16777215 0"
is "the largest alone, whatever the number drawn" "$("$B" pick 1 1 1 0.999 1 -1 $(chunk -3 5 2 9 1))" 5
is "two equal entries and a number exactly at the first's mass: the first's running mass is not over it, the second is drawn" "$("$B" pick 1 2 1 0.5 1 -1 $(chunk -3 5 2 9 2))" 9
is "and a number just under it: the first" "$("$B" pick 1 2 1 0.4999999 1 -1 $(chunk -3 5 2 9 2))" 5
is "top-p exactly the first's mass: the first is the shortest beginning with it, and is drawn whatever the number" "$("$B" pick 1 2 0.5 0.75 1 -1 $(chunk -3 5 2 9 2))" 5
is "top-p just over it: both, and the number takes the second" "$("$B" pick 1 2 0.5000001 0.75 1 -1 $(chunk -3 5 2 9 2))" 9
is "equal entries are ordered by id, not by where their chunks come: the smaller id first" "$("$B" pick 1 1 1 0.25 2 63 -1 $(chunk -3 6 2) $(chunk -3 3 2))" 3
is "and the larger id after it" "$("$B" pick 1 1 1 0.75 2 63 -1 $(chunk -3 6 2) $(chunk -3 3 2))" 70
is "an entry equal to the k-th is kept with it" "$("$B" pick 1 2 1 0.9 1 -1 $(chunk -9 1 4 7 3 20 3))" 20
is "and one under the k-th is not" "$("$B" pick 1 2 1 0.9999 1 -1 $(chunk -9 1 4 7 3 20 2))" 7
is "logits under 0: the k largest all the same" "$("$B" pick 1 3 1 0.99 1 -1 $(chunk -50 2 -1 4 -2 6 -3))" 6
is "the temperature divides the logits: at 0.25 the second of 4 and 3 has under a fiftieth of the mass" "$("$B" pick 0.25 2 1 0.98 1 -1 $(chunk -9 1 4 7 3))" 1
is "and at 4 nearly half" "$("$B" pick 4 2 1 0.98 1 -1 $(chunk -9 1 4 7 3))" 7
is "an id is its chunk's base, one, and its column" "$("$B" pick 1 1 1 0 2 191 6399 $(chunk 0) $(chunk 0 63 1))" 6463
}
# 60 draws against awk: two or three chunks whose bases are not in order, logits that are multiples of 1/8 from -4 to 4 (so equal ones are many), every setting
GEN='function lcg(x,  xh, xl) { xh = int(x / 65536); xl = x % 65536; return (((1103515245 * xh) % 2147483648) * 65536 + 1103515245 * xl + 12345) % 2147483648 }
function nextv() { st = lcg(st); return int(st / 65536) }
function draw(temp, k, p, u,  i, j, b, t, kept, total, mass, cut, run) {
  for (i = 0; i < n; i++) ys[i] = vs[i] / temp
  for (i = 0; i < n; i++) { b = i; for (j = i + 1; j < n; j++) if (ys[j] > ys[b] || (ys[j] == ys[b] && ids[j] < ids[b])) b = j
    t = ys[i]; ys[i] = ys[b]; ys[b] = t; t = ids[i]; ids[i] = ids[b]; ids[b] = t }
  kept = k; while (kept < n && ys[kept] == ys[k - 1]) kept++
  total = 0; for (i = 0; i < kept; i++) total += exp(ys[i] - ys[0])
  cut = 0; mass = 0; while (cut < kept && mass < p * total) { mass += exp(ys[cut] - ys[0]); cut++ }
  run = 0; for (i = 0; i < cut; i++) { run += exp(ys[i] - ys[0]); if (run > u * mass) return ids[i] }
  return ids[cut - 1]
}
BEGIN { st = seed; nb = 2 + nextv() % 2; split("319 63 2047", bs, " "); o = nextv() % 3
  n = 0; args = ""; for (r = 0; r < nb; r++) { base[r] = bs[(r + o) % 3 + 1]; args = args " " base[r] }
  for (r = 0; r < nb; r++) for (j = 0; j < 64; j++) { vs[n] = (nextv() % 65 - 32) / 8; ids[n] = base[r] + 1 + j; args = args " " vs[n]; n++ }
  split("0.5 1 2 0.125", ts, " "); split("0.3 0.7 1 0.95", ps, " "); temp = ts[nextv() % 4 + 1]; p = ps[nextv() % 4 + 1]; k = 1 + nextv() % 40; u = nextv() % 16384 / 16384
  if (want) print draw(temp, k, p, u); else print temp, k, p, u, nb args }'
bad=0; s=1
while [ $s -le 60 ]; do
  want=$(awk -v seed=$((s * 7919)) -v want=1 "$GEN")
  # shellcheck disable=SC2046
  got=$("$B" pick $(awk -v seed=$((s * 7919)) -v want=0 "$GEN") 2>&1)
  if [ "$got" != "$want" ]; then bad=$((bad + 1)); [ $bad -gt 3 ] || echo "FAIL draw $s: $got, awk's $want ($(awk -v seed=$((s * 7919)) -v want=0 "$GEN" | cut -d' ' -f1-5))"; fi
  s=$((s + 1))
done
if [ $bad -eq 0 ]; then echo "ok   60 draws on generated candidates: awk's id each time"; else echo "FAIL $bad of 60 draws are not awk's"; fail=1; fi
# what is no draw
refuse() { name=$1; shift; "$B" "$@" > /dev/null 2> /dev/null; st=$?; if [ $st -eq 2 ]; then echo "ok   refused (usage): $name"; else echo "FAIL $name: status $st, wanted 2"; fail=1; fi; }
# shellcheck disable=SC2046
{
refuse "no command"
refuse "a temperature of 0" pick 0 1 1 0.5 1 -1 $(chunk 0)
refuse "k 0" pick 1 0 1 0.5 1 -1 $(chunk 0)
refuse "top_p 0" pick 1 1 0 0.5 1 -1 $(chunk 0)
refuse "a number drawn that is 1" pick 1 1 1 1 1 -1 $(chunk 0)
refuse "fewer logits than 64 a chunk" pick 1 1 1 0.5 1 -1 1 2 3
refuse "a logit that is a word" pick 1 1 1 0.5 1 -1 $(chunk x)
refuse "a state that is no whole number" uniform 1.5
}
if [ $fail -eq 0 ]; then echo "qwen4_draw: ok"; else echo "qwen4_draw: FAILED"; exit 1; fi
