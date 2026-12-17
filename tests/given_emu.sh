#!/bin/sh
# tests/given_emu.sh -- emitted kernels run on the emulators with inputs that are given, where the cases of tests/cases.txt run on inputs one generator makes (its f32 are
# under a half either way and its bytes 48 to 55, so an index it makes is always 0 and a byte never negative). Each run is held to the interpreter by the device program
# itself; here the difference must be nothing, or for a product no more than 1e-5 of the peak, and where awk can say the answer it does.
#  1. pick_block.chx (docs/kolibri.md section 26): blocks picked by numbers that are in range, past it on either side, and between two whole numbers;
#  2. matvec_i8_rows.chx (section 25): codes over the whole range of a signed byte, a scale a group, a scale a row; and (docs/eurollm.md section 4) ggml's Q8_0, groups of 32,
#     through it and through matmul_i8_pass.chx's 4 rows, each against awk's sums;
#  3. expert2_gu.chx, expert2_down.chx, expert2_down41.chx: a token's experts picked out of tables whose every expert is other numbers.
#  4. expert8_gu_fp4.chx, expert8_down_fp4.chx (docs/qwen4.md section 16, P1): Qwen4's eight experts picked out of twelve NVFP4 experts, every one other codes, scales and row scales.
#  5. matvec_mx8_rows.chx (docs/qwen4.md section 16, P2) and matmul_mx8_pass.chx (section 17, P4a): MXFP8, every E4M3 code that is a number twice, block scales from 2^-5 to 2^-17, against the interpreter and awk's own decode.
#  6. moe_group_rows.chx (docs/qwen4.md section 26.6): rows stored at places the kernel reads, which must be distinct; two tokens at one place are a race the emulator names.
#  7. expert_gu_grp.chx, expert_down_grp.chx (docs/qwen4-experts.md section 34, P10): chunks whose expert is past the end (`else skip`) write nothing, their rows left zeros, and a
#     mutant without `else skip` writes there.
# CUDA's emulator, then HIP's. Needs scripts/build-emu.sh and scripts/build-device.sh.
set -u
cd "$(dirname "$0")/.."
ROOT=$(pwd -P)
T=$(cd "$(mktemp -d)" && pwd -P)
trap 'rm -rf "$T"' EXIT
EMU=$ROOT/build/emu
fail=0
[ -x build/cancho-gpu-device ] && [ -f "$EMU/libcuda_emu.so" ] || { echo "FAIL given_emu: build/cancho-gpu-device or the emulators are not built"; exit 1; }
dev() { # backend, then the device program's arguments: its output in $T/out.txt
  b=$1; shift
  if [ "$b" = hip ]; then CANCHOGPU_LIBHIP=$EMU/libamdhip64_emu.so CANCHOGPU_LIBHIPRTC=$EMU/libhiprtc_emu.so CANCHOGPU_EMU_CACHE=$EMU/cache build/cancho-gpu-device run "$@" > "$T/out.txt" 2>&1
  else CANCHOGPU_LIBCUDA=$EMU/libcuda_emu.so CANCHOGPU_LIBNVRTC=$EMU/libnvrtc_emu.so CANCHOGPU_EMU_CACHE=$EMU/cache build/cancho-gpu-device run "$@" > "$T/out.txt" 2>&1; fi
}
# the device agrees with the interpreter to `tol` of the peak on every output, with no finding of the emulator
agrees() { # name, tol
  if grep -q '^compare: ' "$T/out.txt" && ! grep -qE '^(emu-race|emu-warn|error)' "$T/out.txt" && [ -z "$(sed -n 's/^compare: .* = \(.*\) of peak \(.*\)$/\1 \2/p' "$T/out.txt" | awk -v tol="$2" '$2 > 0 && $1 / $2 > tol { print "x" }')" ]; then echo "ok   $1"; else echo "FAIL $1: $(grep -E '^(compare|emu-|error)' "$T/out.txt" | head -3 | tr '\n' ';' | cut -c1-300)"; fail=1; fi
}
awk 'BEGIN { for (i = 0; i < 40; i++) printf "%d ", i; print "" }' > "$T/w.txt"
block() { awk -v b="$1" 'BEGIN { for (i = 0; i < 8; i++) printf "%d.0 ", b * 8 + i }'; }
for be in cuda hip; do
  # --- 1. pick_block: 5 blocks of 2 rows of 4, block b the numbers 8 b .. 8 b + 7
  for c in "3 1 3 1" "0 4 0 4" "9 -2 4 0" "2.7 0.2 2 0" "4.5 -0.5 4 0"; do
    set -- $c
    echo "$1 $2" > "$T/sel.txt"
    dev $be tests/chx/pick_block.chx ne=5 n=2 k=4 --in w "$T/w.txt" --in sel "$T/sel.txt" --out y
    got=$(tail -1 "$T/out.txt")
    if [ "$got" = "$(block "$3")$(block "$4" | sed 's/ $//')" ]; then echo "ok   $be: pick_block by $1 and $2: blocks $3 and $4"; else echo "FAIL $be: pick_block by $1 and $2: \`$(printf '%s' "$got" | cut -c1-120)\`"; fail=1; fi
    agrees "$be: and the interpreter says the same" 0
  done
  # --- 2. byte codes of either sign
  awk 'BEGIN { for (r = 0; r < 8; r++) for (c = 0; c < 32; c++) printf "%d ", (r * 37 + c * 61 + 5) % 256 - 128; print "" }' > "$T/wq.txt"
  awk 'BEGIN { for (r = 0; r < 8; r++) for (g = 0; g < 2; g++) printf "%s ", (1 + (r * 3 + g * 5) % 7) / 64; print "" }' > "$T/ws.txt"
  awk 'BEGIN { for (r = 0; r < 8; r++) printf "%s ", 1 + r / 4; print "" }' > "$T/wg.txt"
  awk 'BEGIN { for (c = 0; c < 32; c++) printf "%s ", ((c * 11 + 3) % 17 - 8) / 8; print "" }' > "$T/x.txt"
  dev $be tests/chx/matvec_i8_rows.chx n=8 k=32 gs=16 --in x "$T/x.txt" --in wq "$T/wq.txt" --in ws "$T/ws.txt" --in wg "$T/wg.txt" --out y
  agrees "$be: matvec_i8_rows with codes from -128 to 127 is the interpreter's" 0.00001
  want=$(awk 'BEGIN { for (r = 0; r < 8; r++) { z = 0; for (c = 0; c < 32; c++) z += (((c * 11 + 3) % 17 - 8) / 8) * ((r * 37 + c * 61 + 5) % 256 - 128) * ((1 + (r * 3 + int(c / 16) * 5) % 7) / 64) * (1 + r / 4); printf "%.3f ", z } }')
  got=$(tail -1 "$T/out.txt" | awk '{ for (i = 1; i <= NF; i++) printf "%.3f ", $i }')
  if [ "$got" = "$want" ] && grep -q -- "-" "$T/wq.txt"; then echo "ok   $be: and awk's sums of code times scale times row scale"; else echo "FAIL $be: matvec_i8_rows: \`$got\`, wanted \`$want\`"; fail=1; fi
  # --- 2b. ggml's Q8_0 (docs/eurollm.md section 4): groups of 32, row scales ones; one row, and a pass of 4 rows 2 a threadgroup
  awk 'BEGIN { for (r = 0; r < 8; r++) for (c = 0; c < 64; c++) printf "%d ", (r * 41 + c * 67 + 9) % 256 - 128; print "" }' > "$T/q8.txt"
  awk 'BEGIN { for (r = 0; r < 8; r++) for (g = 0; g < 2; g++) printf "%s ", (1 + (r * 5 + g * 3) % 11) / 128; print "" }' > "$T/s8.txt"
  awk 'BEGIN { for (r = 0; r < 8; r++) printf "1 "; print "" }' > "$T/one8.txt"
  awk 'BEGIN { for (j = 0; j < 4; j++) for (c = 0; c < 64; c++) printf "%s ", ((j * 7 + c * 13 + 1) % 19 - 9) / 8; print "" }' > "$T/x4.txt"
  q8() { awk -v m="$1" 'BEGIN { for (j = 0; j < m; j++) for (r = 0; r < 8; r++) { z = 0; for (c = 0; c < 64; c++) z += (((j * 7 + c * 13 + 1) % 19 - 9) / 8) * ((r * 41 + c * 67 + 9) % 256 - 128) * ((1 + (r * 5 + int(c / 32) * 3) % 11) / 128); printf "%.3f ", z } }'; }
  awk '{ for (i = 1; i <= 64; i++) printf "%s ", $i; print "" }' "$T/x4.txt" > "$T/x1.txt"
  dev $be tests/chx/matvec_i8_rows.chx n=8 k=64 gs=32 --in x "$T/x1.txt" --in wq "$T/q8.txt" --in ws "$T/s8.txt" --in wg "$T/one8.txt" --out y
  agrees "$be: matvec_i8_rows with groups of 32 is the interpreter's" 0.00001
  got=$(tail -1 "$T/out.txt" | awk '{ for (i = 1; i <= NF; i++) printf "%.3f ", $i }')
  if [ "$got" = "$(q8 1)" ]; then echo "ok   $be: and awk's sums of Q8_0's code times its group's scale"; else echo "FAIL $be: matvec_i8_rows gs=32: \`$got\`, wanted \`$(q8 1)\`"; fail=1; fi
  dev $be tests/chx/matmul_i8_pass.chx m=4 n=8 k=64 bm=2 gs=32 --in x "$T/x4.txt" --in wq "$T/q8.txt" --in ws "$T/s8.txt" --in wg "$T/one8.txt" --out y
  agrees "$be: matmul_i8_pass, 4 rows 2 a threadgroup, groups of 32, is the interpreter's" 0.00001
  got=$(tail -1 "$T/out.txt" | awk '{ for (i = 1; i <= NF; i++) printf "%.3f ", $i }')
  if [ "$got" = "$(q8 4)" ]; then echo "ok   $be: and awk's sums for each of the 4 rows"; else echo "FAIL $be: matmul_i8_pass: \`$(printf '%s' "$got" | cut -c1-120)\`, wanted \`$(q8 4 | cut -c1-120)\`"; fail=1; fi
  # --- 3. a token's two experts out of tables of eight, every expert other bytes: the token is row 1 of 4, its experts sel[2] and sel[3]
  awk 'BEGIN { for (r = 0; r < 256; r++) for (c = 0; c < 32; c++) printf "%d ", (int(r / 32) * 53 + r * 7 + c * 29) % 256 - 128; print "" }' > "$T/gq.txt"
  awk 'BEGIN { for (r = 0; r < 256; r++) for (c = 0; c < 32; c++) printf "%d ", (int(r / 32) * 91 + r * 3 + c * 13 + 7) % 256 - 128; print "" }' > "$T/uq.txt"
  nums() { awk -v n="$1" -v a="$2" -v b="$3" -v d="$4" 'BEGIN { for (i = 0; i < n; i++) printf "%s ", ((i * a + 3) % b - int(b / 2)) / d; print "" }'; }   # n numbers of a spread, a file
  nums 256 7 23 16 > "$T/xr.txt"; nums 512 5 9 64 > "$T/gs.txt"; nums 512 11 7 64 > "$T/us.txt"; nums 32 3 5 4 > "$T/wg32.txt"
  GU="--in x $T/xr.txt --in gq $T/gq.txt --in gs $T/gs.txt --in uq $T/uq.txt --in us $T/us.txt --in wg $T/wg32.txt"
  echo "1 2 6 3 5 0 7 4" > "$T/sel8.txt"
  dev $be tests/chx/expert2_gu.chx r=4 b=1 n=32 k=64 ne=8 $GU --in sel "$T/sel8.txt" --out y
  agrees "$be: expert2_gu with experts 6 and 3 of eight is the interpreter's" 0.00001
  cp "$T/out.txt" "$T/picked.txt"
  echo "1 2 3 6 5 0 7 4" > "$T/sel8.txt"
  dev $be tests/chx/expert2_gu.chx r=4 b=1 n=32 k=64 ne=8 $GU --in sel "$T/sel8.txt" --out y
  if [ "$(tail -1 "$T/out.txt" | awk '{ for (i = 33; i <= 64; i++) printf "%s ", $i; for (i = 1; i <= 32; i++) printf "%s ", $i }')" = "$(tail -1 "$T/picked.txt" | awk '{ for (i = 1; i <= 64; i++) printf "%s ", $i }')" ] && [ "$(tail -1 "$T/out.txt")" != "$(tail -1 "$T/picked.txt")" ]; then echo "ok   $be: with the two experts in the other order its two rows are in the other order"; else echo "FAIL $be: expert2_gu does not follow its picks"; fail=1; fi
  awk 'BEGIN { for (r = 0; r < 512; r++) for (c = 0; c < 16; c++) printf "%d ", (int(r / 64) * 67 + r * 5 + c * 23) % 256 - 128; print "" }' > "$T/dq.txt"
  echo "1 2 6 3 5 0 7 4" > "$T/sel8.txt"
  nums 64 7 23 16 > "$T/a.txt"; nums 512 5 9 64 > "$T/ds.txt"; nums 512 13 11 32 > "$T/dc.txt"; nums 64 3 5 4 > "$T/wg64.txt"; nums 8 3 7 8 > "$T/wt.txt"; nums 256 5 19 16 > "$T/m.txt"; nums 2 1 3 2 > "$T/s2.txt"
  for k in expert2_down expert2_down41; do
    DN="--in a $T/a.txt --in dq $T/dq.txt --in ds $T/ds.txt --in wg $T/wg64.txt --in wt $T/wt.txt --in m $T/m.txt"
    [ $k = expert2_down ] || DN="$DN --in s $T/s2.txt --in dc $T/dc.txt"
    dev $be tests/chx/$k.chx r=4 b=1 n=64 k=32 ne=8 $DN --in sel "$T/sel8.txt" --out mo
    agrees "$be: $k with experts 6 and 3 of eight is the interpreter's" 0.00001
    cp "$T/out.txt" "$T/picked.txt"
    echo "1 2 6 5 5 0 7 4" > "$T/sel8b.txt"
    dev $be tests/chx/$k.chx r=4 b=1 n=64 k=32 ne=8 $DN --in sel "$T/sel8b.txt" --out mo
    if [ "$(tail -1 "$T/out.txt")" != "$(tail -1 "$T/picked.txt")" ]; then echo "ok   $be: and another second expert gives another row"; else echo "FAIL $be: $k does not follow its second pick"; fail=1; fi
  done
  # --- 4. Qwen4's eight of twelve NVFP4 experts: codes over every byte, E4M3 scales of 2^-4 to 2^-1 (bytes 32 to 63, no NaN), a row scale a row of every expert
  awk 'BEGIN { for (r = 0; r < 384; r++) for (c = 0; c < 32; c++) printf "%d ", (r * 41 + c * 59 + int(r / 32) * 17) % 256 - 128; print "" }' > "$T/fq.txt"
  awk 'BEGIN { for (r = 0; r < 384; r++) for (c = 0; c < 4; c++) printf "%d ", 32 + (r * 7 + c * 11) % 32; print "" }' > "$T/fs.txt"
  nums 384 13 17 16 > "$T/fg.txt"; nums 64 7 23 16 > "$T/fx.txt"
  echo "9 2 11 0 5 7 3 10" > "$T/sel12.txt"
  FG="--in x $T/fx.txt --in q $T/fq.txt --in s $T/fs.txt --in g $T/fg.txt"
  dev $be tests/chx/expert8_gu_fp4.chx n=16 k=64 ne=12 $FG --in sel "$T/sel12.txt" --out y
  agrees "$be: expert8_gu_fp4 with eight of twelve experts is the interpreter's" 0.00001
  cp "$T/out.txt" "$T/picked.txt"
  echo "2 9 11 0 5 7 3 10" > "$T/sel12.txt"
  dev $be tests/chx/expert8_gu_fp4.chx n=16 k=64 ne=12 $FG --in sel "$T/sel12.txt" --out y
  if [ "$(tail -1 "$T/out.txt" | awk '{ for (i = 17; i <= 32; i++) printf "%s ", $i; for (i = 1; i <= 16; i++) printf "%s ", $i; for (i = 33; i <= NF; i++) printf "%s ", $i }')" = "$(tail -1 "$T/picked.txt" | awk '{ for (i = 1; i <= NF; i++) printf "%s ", $i }')" ] && [ "$(tail -1 "$T/out.txt")" != "$(tail -1 "$T/picked.txt")" ]; then echo "ok   $be: and its first two picks swapped swap its first two rows"; else echo "FAIL $be: expert8_gu_fp4 does not follow its picks"; fail=1; fi
  awk 'BEGIN { for (r = 0; r < 384; r++) for (c = 0; c < 8; c++) printf "%d ", (r * 43 + c * 31 + int(r / 32) * 29) % 256 - 128; print "" }' > "$T/dq8.txt"
  awk 'BEGIN { for (r = 0; r < 384; r++) printf "%d ", 32 + (r * 5) % 32; print "" }' > "$T/ds8.txt"
  nums 128 7 23 16 > "$T/a8.txt"; nums 384 11 13 16 > "$T/dg8.txt"; echo "0.31 0.22 0.15 0.1 0.08 0.06 0.05 0.03" > "$T/wt8.txt"; nums 32 5 19 16 > "$T/m32.txt"
  echo "9 2 11 0 5 7 3 10" > "$T/sel12.txt"
  FD="--in a $T/a8.txt --in q $T/dq8.txt --in s $T/ds8.txt --in g $T/dg8.txt --in wt $T/wt8.txt --in m $T/m32.txt"
  dev $be tests/chx/expert8_down_fp4.chx n=32 k=16 ne=12 $FD --in sel "$T/sel12.txt" --out mo
  agrees "$be: expert8_down_fp4 with eight of twelve experts is the interpreter's" 0.00001
  cp "$T/out.txt" "$T/picked.txt"
  echo "9 2 11 0 5 7 3 1" > "$T/sel12.txt"
  dev $be tests/chx/expert8_down_fp4.chx n=32 k=16 ne=12 $FD --in sel "$T/sel12.txt" --out mo
  if [ "$(tail -1 "$T/out.txt")" != "$(tail -1 "$T/picked.txt")" ]; then echo "ok   $be: and another last expert gives another row"; else echo "FAIL $be: expert8_down_fp4 does not follow its last pick"; fail=1; fi
  # --- 5. MXFP8: byte (idx * 97 + 11) % 256 at idx = r * 64 + c, every byte twice, but 0x7F and 0xFF (NaN), read as 0x7E and 0xFE; a scale a block of 32, a row scale a row
  awk 'BEGIN { for (i = 0; i < 512; i++) { b = (i * 97 + 11) % 256; if (b % 128 == 127) b--; printf "%d ", (b < 128 ? b : b - 256) } print "" }' > "$T/mq.txt"
  awk 'BEGIN { for (r = 0; r < 8; r++) for (g = 0; g < 2; g++) printf "%.17g ", 2 ^ -(5 + (r * 3 + g * 5) % 13); print "" }' > "$T/ms.txt"
  awk 'BEGIN { for (c = 0; c < 64; c++) printf "%s ", ((c * 11 + 3) % 17 - 8) / 8; print "" }' > "$T/mx.txt"
  dev $be tests/chx/matvec_mx8_rows.chx n=8 k=64 --in x "$T/mx.txt" --in wq "$T/mq.txt" --in ws "$T/ms.txt" --in wg "$T/wg.txt" --out y
  agrees "$be: matvec_mx8_rows with every E4M3 code that is a number is the interpreter's" 0.00001
  awk 'BEGIN { for (r = 0; r < 8; r++) { z = 0; for (c = 0; c < 64; c++) { b = ((r * 64 + c) * 97 + 11) % 256; if (b % 128 == 127) b--
      e = int(b / 8) % 16; f = b % 8; v = e == 0 ? f * 2 ^ -9 : (1 + f / 8) * 2 ^ (e - 7); if (b >= 128) v = -v
      z += (((c * 11 + 3) % 17 - 8) / 8) * v * 2 ^ -(5 + (r * 3 + int(c / 32) * 5) % 13) * (1 + r / 4) } printf "%.17g ", z } print "" }' > "$T/mwant.txt"
  if tail -1 "$T/out.txt" | awk -v w="$(cat "$T/mwant.txt")" '{ n = split(w, a, " "); p = 0; d = 0; for (i = 1; i <= n; i++) { if (a[i] > p) p = a[i]; if (-a[i] > p) p = -a[i]; x = $i - a[i]; if (x < 0) x = -x; if (x > d) d = x } exit !(NF == n && p > 0 && d <= 0.000001 * p) }'
  then echo "ok   $be: and awk's E4M3 decode, to 1e-6 of the peak"; else echo "FAIL $be: matvec_mx8_rows: \`$(tail -1 "$T/out.txt" | cut -c1-120)\`, wanted \`$(cut -c1-120 "$T/mwant.txt")\`"; fail=1; fi
  awk 'BEGIN { for (r = 0; r < 4; r++) for (c = 0; c < 64; c++) printf "%s ", ((c * 11 + r * 5 + 3) % 17 - 8) / 8; print "" }' > "$T/mx4.txt"
  dev $be tests/chx/matmul_mx8_pass.chx m=4 n=8 k=64 bm=2 --in x "$T/mx4.txt" --in wq "$T/mq.txt" --in ws "$T/ms.txt" --in wg "$T/wg.txt" --out y
  agrees "$be: matmul_mx8_pass over 4 rows, 2 a threadgroup, with every E4M3 code is the interpreter's" 0.00001
  # --- 6. moe_group_rows: 4 tokens' rows at 32 distinct places of 64; a place given twice is a race, which the emulator must see
  awk 'BEGIN { for (i = 0; i < 32; i++) printf "%d ", (i * 23 + 5) % 64; print "" }' > "$T/pl.txt"
  awk 'BEGIN { for (i = 0; i < 128; i++) printf "%s ", 1 + i / 8; print "" }' > "$T/gx.txt"
  dev $be tests/chx/moe_group_rows.chx r=4 c=8 n=32 --in pl "$T/pl.txt" --in x "$T/gx.txt" --out y
  agrees "$be: moe_group_rows with distinct places is the interpreter's, and no race" 0
  if tail -1 "$T/out.txt" | awk '{ n = NF; for (i = 1; i <= NF; i++) a[i - 1] = $i } END { if (n != 2048) exit 1; for (c = 0; c < 32; c++) for (j = 0; j < 32; j++) if (a[((c * 23 + 5) % 64) * 32 + j] + 0 != 1 + (int(c / 8) * 32 + j) / 8) exit 1 }'; then echo "ok   $be: and each choice's place holds its token's row"; else echo "FAIL $be: moe_group_rows put a row elsewhere: $(tail -1 "$T/out.txt" | cut -c1-200)"; fail=1; fi
  awk 'BEGIN { for (i = 0; i < 32; i++) printf "%d ", (i == 31 ? 5 : (i * 23 + 5) % 64); print "" }' > "$T/pl.txt"
  dev $be tests/chx/moe_group_rows.chx r=4 c=8 n=32 --in pl "$T/pl.txt" --in x "$T/gx.txt" --out y
  if grep -q 'emu-race' "$T/out.txt"; then echo "ok   $be: and one place given to two tokens is found as a race"; else echo "FAIL $be: two tokens at one place were not found: $(head -c 300 "$T/out.txt")"; fail=1; fi
  # --- 7. the grouped experts with chunks 1 and 3 past the end (6 of 6, 7.5 of 6; 12 of 12, 20 of 12): those rows are left as they were, zeros
  nums 2048 7 23 16 > "$T/cx.txt"; echo "5 6 2 7.5" > "$T/exg.txt"; echo "11 12 2 20" > "$T/exd.txt"
  GG="--in x $T/cx.txt --in q $T/fq.txt --in s $T/fs.txt --in g $T/fg.txt"
  sed 's/ else skip$//' tests/chx/expert_gu_grp.chx > "$T/gu_noskip.chx"; sed 's/ else skip$//' tests/chx/expert_down_grp.chx > "$T/down_noskip.chx"
  for k in gu down; do
    if [ $k = gu ]; then a="n=32 k=64 ne=6 --in ex $T/exg.txt"; else a="n=32 k=64 ne=12 --in ex $T/exd.txt"; fi
    # shellcheck disable=SC2086
    dev $be tests/chx/expert_${k}_grp.chx c=4 $a $GG --out y
    agrees "$be: expert_${k}_grp with chunks past the end is the interpreter's" 0.00001
    if tail -1 "$T/out.txt" | awk '{ z = 0; w = 0; for (i = 1; i <= NF; i++) { j = int((i - 1) / 256); if (j % 2 == 1 && $i != 0) z++; if (j % 2 == 0 && $i != 0) w++ } exit !(NF == 1024 && z == 0 && w > 0) }'; then echo "ok   $be: and its chunks past the end are left zeros"; else echo "FAIL $be: expert_${k}_grp wrote a chunk past the end: $(tail -1 "$T/out.txt" | cut -c1-200)"; fail=1; fi
    # shellcheck disable=SC2086
    dev $be "$T/${k}_noskip.chx" c=4 $a $GG --out y
    if tail -1 "$T/out.txt" | awk '{ z = 0; for (i = 257; i <= 512; i++) if ($i != 0) z++; exit !(NF == 1024 && z > 0) }'; then echo "ok   $be: and without \`else skip\` (a mutant) expert_${k}_grp writes there"; else echo "FAIL $be: the mutant of expert_${k}_grp without \`else skip\` was not killed"; fail=1; fi
  done
done
if [ $fail -ne 0 ]; then echo "FAIL given_emu"; exit 1; fi
echo "given_emu: ok"
