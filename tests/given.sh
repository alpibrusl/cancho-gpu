#!/bin/sh
# tests/given.sh -- a session asked by bytes and not by a line (src/given.cho; docs/qwen4.md section 29.3), on the CPU interpreter: the answers are those of the same numbers as a
# request line of `cancho-gpu-session`, for the programs of no phase and for a phase's, and after one another; then every refusal. The Metal session's `ask_bytes` checks a request
# with the same `given.take`.
set -u
cd "$(dirname "$0")/.."
C="${CANCHO:-cancho}"
L="${1:-build/cancho-gpu-session}"
# GIVEN=<binary> tests another build of the program and builds nothing: the mutants, by hand
if [ -z "${GIVEN:-}" ]; then
  # shellcheck disable=SC2046
  "$C" build $(ls src/*.cho | grep -v '/main\.cho$') tests/given_main.cho --std -o build/given 2>&1 | grep -v "^ld: warning"
fi
B=${GIVEN:-build/given}
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'st=$?; rm -rf "$T"; exit $st' EXIT
[ -x "$B" ] && [ -x "$L" ] || { echo "FAIL given: $B or $L is not built"; exit 1; }
fail=0
CHX=$(pwd)/tests/chx
# the step's inputs are two of two numbers and a carried sum of its own; the phase's are two of four
printf '%s\n' "program a $CHX/step_add.chx n=2" "input a.w" "input a.d" \
  "phase two 2" "program b $CHX/step_add.chx n=4" "input b.d" "input b.w" "steps" "answer a.wo" "answer b.wo" > "$T/s.session"
n() { for v in "$@"; do case $v in 0) printf '\000\000\000\000' ;; 1) printf '\000\000\200\077' ;; 2) printf '\000\000\000\100' ;; 3) printf '\000\000\100\100' ;; 4) printf '\000\000\200\100' ;; 5) printf '\000\000\240\100' ;; -0.75) printf '\000\000\100\277' ;; 1e-40) printf '\302\026\001\000' ;; esac; done; }
n 1 2 4 -0.75 > "$T/a.bin"; n 5 0 1e-40 3 > "$T/a2.bin"; n 1 2 3 4 5 4 0 -0.75 > "$T/b.bin"
same() { if [ "$2" = "$3" ] && [ -n "$2" ]; then echo "ok   $1"; else echo "FAIL $1: \`$2\`, wanted \`$3\` $(head -c 300 "$T/err")"; fail=1; fi; }
line() { printf '%s\n' "$@" | "$L" "$T/s.session" 2> "$T/err"; }
by() { "$B" "$T/s.session" "$@" 2> "$T/err"; }
same "a step of four numbers" "$(by 0 "$T/a.bin")" "$(line "1 1 2 4 -0.75")"
same "a phase's request: its own inputs, in the file's order" "$(by 1 "$T/b.bin")" "$(line "two 1 1 2 3 4 5 4 0 -0.75")"
same "one after another, the phase between two steps" "$(by 0 "$T/a.bin" 1 "$T/b.bin" 0 "$T/a2.bin")" "$(line "1 1 2 4 -0.75" "two 1 1 2 3 4 5 4 0 -0.75" "1 5 0 1e-40 3")"
[ "$(by 0 "$T/a.bin")" != "$(by 0 "$T/a2.bin")" ] || { echo "FAIL two requests, one answer: the test tells nothing apart"; fail=1; }
refused() { # name, the refusal's text, the arguments
  nm=$1; want=$2; shift 2; out=$("$B" "$@" 2>&1); st=$?
  if [ $st = 1 ] && printf '%s' "$out" | grep -q "^error\[session\]: .*$want"; then echo "ok   refused: $nm"; else echo "FAIL $nm: status $st, \`$(printf '%s' "$out" | head -c 300)\`"; fail=1; fi
}
head -c 15 "$T/a.bin" > "$T/short.bin"; { cat "$T/a.bin"; n 1; } > "$T/long.bin"; : > "$T/none.bin"
refused "a byte short" "the request holds 15 bytes; the session takes 16" "$T/s.session" 0 "$T/short.bin"
refused "a number more" "the request holds 20 bytes; the session takes 16" "$T/s.session" 0 "$T/long.bin"
refused "no numbers" "the request holds 0 bytes; the session takes 16" "$T/s.session" 0 "$T/none.bin"
refused "a step's numbers for the phase" "the request holds 16 bytes; the session takes 32" "$T/s.session" 1 "$T/a.bin"
refused "a phase past the last" "names the phase 2, which the session does not have" "$T/s.session" 2 "$T/a.bin"
refused "a phase under none" "names the phase -1, which the session does not have" "$T/s.session" -1 "$T/a.bin"
sed 's/f32/f16/g' tests/chx/step_add.chx > "$T/half.chx"
if cmp -s "$T/half.chx" tests/chx/step_add.chx; then echo "FAIL step_add.chx has no f32 to change"; fail=1; fi
printf '%s\n' "program a $CHX/step_add.chx n=2" "input a.w" "input a.d" "program h $T/half.chx n=2" "input h.w" "input h.d" "steps" "answer a.wo" > "$T/h.session"
refused "an input that is not f32" "a request given as bytes is of f32, and input 3 of the session is not" "$T/h.session" 0 "$T/a.bin"
[ $fail = 0 ] && echo "given: ok"
exit $fail
