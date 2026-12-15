#!/bin/sh
# tests/overlap.sh -- which launches the Metal session marks to run beside those since the last barrier (docs/qwen4.md section 16, P3), against the mock Metal framework
# (tests/mock/libmetalgpu_mock.c, which writes `overlap` before a marked launch's line). A model file of six copies over 2 rows of 4:
#
#     A  reads a.f32                     the first launch: nothing to run beside, not marked
#     B  reads b.f32                     touches nothing of A's: marked
#     C  reads A's output                A wrote it: a barrier, and the sets start again from C
#     D  reads B's output                written before C's barrier: marked
#     E  reads the carried buffer        marked
#     F  reads f.f32, writes the carry   E read that buffer since the last barrier: a barrier
#
# and two requests, the second the same as the first. Mutants by hand: `overlaps` answering true always, or never, fails this test (section 16 says so).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
CANCHO=${CANCHO:-cancho}
CC=${CC:-cc}
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$T"' EXIT
mkdir -p build/mock
"$CANCHO" build $(ls src/*.cho | grep -v '/main\.cho$' | grep -v '/client\.cho$' | grep -v '/server\.cho$' | grep -v '/sample\.cho$' | grep -v '/chat_w1\.cho$' | grep -v '/chat\.cho$') device/metal.cho device/msession.cho device/metal-session-main.cho \
  --std --emit obj -l metalgpu -l dl -L build -o build/cancho-gpu-metal-session-mock.o > /dev/null
"$CC" -std=c11 -c tests/mock/libmetalgpu_mock.c -o build/mock/metal_mock_session.o
"$CC" build/cancho-gpu-metal-session-mock.o build/mock/metal_mock_session.o -o build/cancho-gpu-metal-session-mock -ldl -lm 2>&1 | grep -v "^ld: warning" || true
for f in a b e f; do printf '1 2 3 4 5 6 7 8\n' > "$T/$f.txt"; done
cat > "$T/o.model" <<MODEL
text CHX = tests/chx
program A \$CHX/copy_rows.chx n=2 d=4
resident A.x $T/a.txt
program B \$CHX/copy_rows.chx n=2 d=4
resident B.x $T/b.txt
program C \$CHX/copy_rows.chx n=2 d=4
link A.y -> C.x
program D \$CHX/copy_rows.chx n=2 d=4
link B.y -> D.x
program E \$CHX/copy_rows.chx n=2 d=4
resident E.x $T/e.txt
program F \$CHX/copy_rows.chx n=2 d=4
resident F.x $T/f.txt
carry F.y -> E.x
answer D.y
MODEL
fail=0
printf '\n\n' | CANCHOGPU_METAL_MOCK_LOG="$T/log" build/cancho-gpu-metal-session-mock "$T/o.model" > "$T/out.txt" 2> "$T/err.txt" || { echo "FAIL the session: $(head -c 300 "$T/err.txt")"; fail=1; }
# a launch line is `L`, a marked one `O`: the six of a request in order
got=$(awk '/^overlap/ { o = 1; next } /^launch/ { printf "%s", o ? "O" : "L"; o = 0 }' "$T/log" 2> /dev/null || true)
if [ "$got" = "LOLOOLLOLOOL" ]; then echo "ok   overlap: A first, B marked, C after a barrier, D and E marked, F after a barrier; the second request the same"
else echo "FAIL overlap: \`$got\`, wanted \`LOLOOLLOLOOL\` (L a launch after a barrier or first, O one marked to overlap)"; fail=1; fi
# the lists a choice of groups sends (docs/qwen4.md section 29.4). The mock computes nothing, so every score is 0 and the 2 groups taken are the earliest 2 of the complete ones. A phase of 4
# rows, groups of 2: repetitions 0 to 3 complete 0, 1, 1 and 2 groups (no score read, the tail what is left), 4 to 7 complete 2, 3, 3 and 4 (the scores read from 5 on).
printf '0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n' > "$T/z20.txt"; printf '0\n' > "$T/z1.txt"; printf '0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n' > "$T/z16.txt"
cat > "$T/c.model" <<MODEL
text CHX = tests/chx
program o \$CHX/step_add.chx n=1
resident o.w $T/z1.txt
resident o.d $T/z1.txt
phase rows 4
program a \$CHX/step_add.chx n=16
resident a.w $T/z16.txt
resident a.d $T/z16.txt
program b \$CHX/step_add.chx n=20
resident b.w $T/z20.txt
choose b.d by a.wo 2 0 0 index group 2
steps
answer o.wo
answer b.wo
MODEL
printf 'rows 1\nrows 1\n' | CANCHOGPU_METAL_MOCK_UPLOADS="$T/up" build/cancho-gpu-metal-session-mock "$T/c.model" > "$T/out.txt" 2> "$T/err.txt" || { echo "FAIL the session of a choice: $(head -c 300 "$T/err.txt")"; fail=1; }
got=$(awk '/-1/' "$T/up" 2> /dev/null || true)
want="0 -1 -1 -1 -1 0 1 -1 -1 -1 0 1 2 -1 -1 0 1 2 3 -1
0 1 2 3 4 0 1 2 3 -1 0 1 2 3 6 0 1 2 3 -1"
if [ "$got" = "$want" ]; then echo "ok   the lists a choice sends: 4 rows a request, each its own repetition's"
else echo "FAIL the lists a choice sends: \`$got\`, wanted \`$want\`"; fail=1; fi
[ "$fail" -eq 0 ] && echo "overlap: ok"
exit $fail
