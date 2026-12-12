#!/bin/sh
# tests/names.sh [session binary] -- the session file's programs found by name through an index (src/names.cho, docs/qwen4.md section 25.3), on the CPU session (the gate) or,
# given its binary, the Metal one (by hand). Four programs make an index of 8 slots, and the names `a`, `i`, `q` and `y` (bytes 97, 105, 113, 121) all hash to slot 1: each
# is found past the others. The same session with the names `b`, `c`, `d` and `e`, which take slots of their own, answers the same. Then the refusals the index answers: a
# program named twice, and a link from a name that hashes to the same slot but is no program.
set -u
cd "$(dirname "$0")/.."
B="${1:-build/cancho-gpu-session}"
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'st=$?; rm -rf "$T"; exit $st' EXIT
fail=0
CHX=$(pwd)/tests/chx
printf '0\n' > "$T/z1.txt"
printf '1\n' > "$T/one.txt"
# P1 counts the steps; P2 sums P1's counts; P3 is P2's; P4 is P1's and one
sess() { # the four names, then the file
  printf '%s\n' "program $1 $CHX/step_add.chx n=1" "resident $1.w $T/z1.txt" "resident $1.d $T/one.txt" "carry $1.wo -> $1.w" \
    "program $2 $CHX/step_add.chx n=1" "resident $2.w $T/z1.txt" "link $1.wo -> $2.d" "carry $2.wo -> $2.w" \
    "program $3 $CHX/step_add.chx n=1" "resident $3.w $T/z1.txt" "link $2.wo -> $3.d" \
    "program $4 $CHX/step_add.chx n=1" "resident $4.w $T/one.txt" "link $1.wo -> $4.d" \
    "steps" "answer $1.wo" "answer $2.wo" "answer $3.wo" "answer $4.wo" > "$T/$5"
}
ask() { s=$1; shift; printf '%s\n' "$@" | "$B" "$T/$s" 2> "$T/err.txt" | awk '{ for (i = 1; i <= NF; i++) printf "%s%d", (i > 1 ? " " : ""), $i; printf ";" }'; }
same() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: \`$2\`, wanted \`$3\` $(head -c 300 "$T/err.txt")"; fail=1; fi; }
sess a i q y one.session
sess b c d e apart.session
same "four programs whose names hash to one slot: each found, the links and carries between them as written" "$(ask one.session 1 1 1)" "1 1 1 2;2 3 3 3;3 6 6 4;"
same "the same session, the names in slots of their own" "$(ask apart.session 1 1 1)" "1 1 1 2;2 3 3 3;3 6 6 4;"
sed 's/^program y /program q /; s/ y\./ q./g' "$T/one.session" > "$T/twice.session"
out=$(printf '1\n' | "$B" "$T/twice.session" 2>&1 > /dev/null | head -c 300)
case "$out" in "error[session]: line 12: the program \`q\` is named twice"*) echo "ok   a program named twice, past two others of its slot: refused" ;; *) echo "FAIL a program named twice: \`$out\`"; fail=1 ;; esac
sed 's/^link i\.wo -> q\.d$/link Q.wo -> q.d/' "$T/one.session" > "$T/none.session"
out=$(printf '1\n' | "$B" "$T/none.session" 2>&1 > /dev/null | head -c 300)
case "$out" in "error[session]: line 11: \`Q\` is not a program of the session"*) echo "ok   a link from a name of the same slot that is no program: refused" ;; *) echo "FAIL a name of the slot that is no program: \`$out\`"; fail=1 ;; esac
[ $fail = 0 ] && echo "names: ok"
exit $fail
