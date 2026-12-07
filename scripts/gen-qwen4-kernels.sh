#!/bin/sh
# scripts/gen-qwen4-kernels.sh [DIR] -- the kernels of Qwen4's step that have a parameter for each of the K experts a token takes, which a kernel file cannot say
# (docs/qwen4.md section 16, P1): written here for K = 8, the model's and the gate's toy's, into DIR (tests/chx). As Kolibri's (scripts/gen-kolibri-kernels.sh), with NVFP4:
# an expert's matrices are blocks of the layer's resident tensors, all ne experts, and the kernel picks its K by the router's choice (`pick`): the session reads nothing back.
#     expertK_gu_fp4.chx      the K experts' gate and up products (one matrix of 2 n rows an expert, gate first) and the activation, a launch
#     expertK_down_fp4.chx    their down products, weighed by the router's weights and added to a row, in slot order, a launch
#     expertK_gu_fp4_b.chx    the same two for token b of a pass of r tokens (docs/qwen4.md section 17, P4): x, sel, wt and m have a row (or K) a token, and the
#     expertK_down_fp4_b.chx  kernel reads token b's; its output is that token's alone, as the step's is
# tests/qwen4_step.sh holds the files in tests/chx to what this script writes.
set -eu
D=${1:-$(cd "$(dirname "$0")/.." && pwd -P)/tests/chx}
sched() { printf '\nschedule %s for apple-m-series { threads %s%s }\nschedule %s for nvidia-ada     { threads %s%s }\nschedule %s for amd-cdna3      { threads %s%s }\n' "$1" "$2" "$3" "$1" "$2" "$3" "$1" "$2" "$3"; }
for K in 8; do
 for F in "" _b; do
  # the form's words: a step's kernel reads the one token there is; a pass's, token b of r
  if [ -z "$F" ]; then
    par="n, k, ne"; xs="1, k"; xl="load x"; ss="${K}"; ws="${K}, 1"; ms="1, n"; mr=0; at() { echo "$1"; }
    whom="a token"; what="one token"; row="the row m"; seln="sel[e]"; sec="section 16, P1"
  else
    par="r, b, n, k, ne"; xs="r, k"; xl="load x[b, 0 ; 1, k]"; ss="r * ${K}"; ws="r * ${K}, 1"; ms="1, n"; mr=0; at() { echo "b * ${K} + $1"; }
    whom="token b of a pass of r"; what="$whom"; row="the row m (the same for every token: Qwen4 adds the shared expert after)"; seln="sel[b * ${K} + e]"; sec="section 17, P4"
  fi
  {
    echo "// Written by scripts/gen-qwen4-kernels.sh: do not edit. The $K experts $whom takes, each expert's gate and up products and the activation, as one launch (docs/qwen4.md"
    echo "// $sec): y[e] = silu(x ge^T) * (x ue^T) with NVFP4 weights (matvec_fp4_rows.chx's product), where an expert's gate and up are one matrix of 2 n rows, gate first"
    echo "// (swiglu_halves.chx's halves). The matrices are the layer's, all ne experts; expert e of the token is the one $seln names, the router's choice (moe_soft.chx's idx)."
    echo "algo expert${K}_gu_fp4${F}(${par})"
    echo "  in  x:   f32[${xs}]"
    echo "  in  q:   i8[ne * 2 * n, k / 2]"
    echo "  in  s:   i8[ne * 2 * n, k / 16]"
    echo "  in  g:   f32[ne * 2 * n]"
    echo "  in  sel: f32[${ss}]"
    echo "  out y:   f32[${K}, n]"
    echo "  tile bn"
    echo "{"
    echo "  grid i over n / bn"
    e=0; while [ $e -lt $K ]; do echo "  pick p${e} under ne from sel[$(at $e)]"; e=$((e + 1)); done
    e=0; while [ $e -lt $K ]; do
      cat <<EOF
  let x${e} = ${xl}
  let a${e} = load q[p${e} * 2 * n + i * bn, 0 ; bn, k / 2]
  let b${e} = load s[p${e} * 2 * n + i * bn, 0 ; bn, k / 16]
  let c${e} = load g[p${e} * 2 * n + i * bn ; bn]
  let d${e} = load q[p${e} * 2 * n + n + i * bn, 0 ; bn, k / 2]
  let e${e} = load s[p${e} * 2 * n + n + i * bn, 0 ; bn, k / 16]
  let f${e} = load g[p${e} * 2 * n + n + i * bn ; bn]
  let w${e} = dequant_fp4 a${e} b${e} c${e} 16
  let v${e} = dequant_fp4 d${e} e${e} f${e} 16
  let h${e} = matmul_nt &x${e} w${e}
  let u${e} = matmul_nt x${e} v${e}
  let s${e} = sigmoid &h${e}
  let t${e} = h${e} * s${e}
  store t${e} * u${e} -> y[${e}, i * bn]
EOF
      e=$((e + 1)); done
    echo "}"
    sched "expert${K}_gu_fp4${F}" 256 " bn 8"
  } > "$D/expert${K}_gu_fp4${F}.chx"
  {
    echo "// Written by scripts/gen-qwen4-kernels.sh: do not edit. The $K experts' down products of $what, each weighed by the router's weight and added to $row, in slot"
    echo "// order, as one launch (docs/qwen4.md $sec): mo = (((m + wt[0] (a[0] d0^T)) + wt[1] (a[1] d1^T)) + ...), NVFP4 weights. a is expert${K}_gu_fp4${F}.chx's output; the"
    echo "// matrices are the layer's, all ne experts, and the kernel picks the token's by sel, as expert${K}_gu_fp4${F}.chx does."
    echo "algo expert${K}_down_fp4${F}(${par})"
    echo "  in  a:   f32[${K}, k]"
    echo "  in  q:   i8[ne * n, k / 2]"
    echo "  in  s:   i8[ne * n, k / 16]"
    echo "  in  g:   f32[ne * n]"
    echo "  in  wt:  f32[${ws}]"
    echo "  in  m:   f32[${ms}]"
    echo "  in  sel: f32[${ss}]"
    echo "  out mo:  f32[1, n]"
    echo "  tile bn"
    echo "{"
    echo "  grid i over n / bn"
    e=0; while [ $e -lt $K ]; do echo "  pick p${e} under ne from sel[$(at $e)]"; e=$((e + 1)); done
    echo "  let acc0 = load m[${mr}, i * bn ; 1, bn]"
    e=0; while [ $e -lt $K ]; do
      cat <<EOF
  let x${e} = load a[${e}, 0 ; 1, k]
  let q${e} = load q[p${e} * n + i * bn, 0 ; bn, k / 2]
  let h${e} = load s[p${e} * n + i * bn, 0 ; bn, k / 16]
  let g${e} = load g[p${e} * n + i * bn ; bn]
  let w${e} = dequant_fp4 q${e} h${e} g${e} 16
  let v${e} = matmul_nt x${e} w${e}
  let c${e} = load wt[$(at $e), 0 ; 1, 1]
  let r${e} = v${e} * c${e}
  let acc$((e + 1)) = acc${e} + r${e}
EOF
      e=$((e + 1)); done
    echo "  store acc${K} -> mo[0, i * bn]"
    echo "}"
    sched "expert${K}_down_fp4${F}" 256 " bn 8"
  } > "$D/expert${K}_down_fp4${F}.chx"
 done
done
# The recurrences over the R tokens of a pass (docs/qwen4.md section 17.2b), for R = 4 (the gate's toy's pass) and 16 (the model's): one launch, the tokens in order inside it,
# each token's arithmetic the step kernel's in the step kernel's order, so a pass leaves the state that R steps leave. The state's buffer may be the output's (a carry: docs/resident.md
# section 23.4): every load of it comes before every store to it, and a threadgroup reads and writes only its own columns (rows, for the delta rule).
#     conv_step_rR.chx      conv_step.chx's convolution (taps one apart, a window of 3 rows) over R rows of x
#     conv_step_d3_rR.chx   conv_step_d3.chx's (taps three apart, a window of 9 rows), the PLE's
#     delta_step1_rR.chx    delta_step1.chx's rule over R tokens, the state carried in registers from one token to the next
# conv R NAME STEP W GAP: a convolution of four taps GAP rows apart over the sequence (the W rows of cs, then x's R rows); token t's taps are rows t, t + GAP, t + 2 GAP and x's row t.
conv() {
  R=$1; name=$2; step=$3; W=$4; G=$5
  row() { if [ "$1" -lt "$W" ]; then echo "cs[$1, i * bc ; 1, bc]"; else echo "x[$(($1 - W)), i * bc ; 1, bc]"; fi; }
  {
    echo "// Written by scripts/gen-qwen4-kernels.sh: do not edit. ${step}.chx over the $R tokens of a pass, in order, in one launch (docs/qwen4.md section 17.2b): token t's output is"
    echo "// what ${step}.chx gives it after the tokens before it, with the same sums in the same order; ns is the last $W rows of (cs, x), stored after every load of cs, so ns may be cs's buffer."
    echo "algo ${name}(c)"
    echo "  in  x:  f32[$R, c]"
    echo "  in  cs: f32[$W, c]"
    echo "  in  cw: f32[4, c]"
    echo "  out y:  f32[$R, c]"
    echo "  out ns: f32[$W, c]"
    echo "  tile bc"
    echo "{"
    echo "  grid i over c / bc"
    t=0; while [ $t -lt $R ]; do
      cat <<EOF
  let a${t}r = load $(row $t)
  let b${t}r = load $(row $((t + G)))
  let d${t}r = load $(row $((t + 2 * G)))
  let x${t}r = load x[${t}, i * bc ; 1, bc]
  let w${t}a = load cw[0, i * bc ; 1, bc]
  let w${t}b = load cw[1, i * bc ; 1, bc]
  let w${t}c = load cw[2, i * bc ; 1, bc]
  let w${t}d = load cw[3, i * bc ; 1, bc]
  let a${t} = a${t}r * w${t}a
  let b${t} = b${t}r * w${t}b
  let d${t} = d${t}r * w${t}c
  let e${t} = x${t}r * w${t}d
  let ab${t} = a${t} + b${t}
  let de${t} = d${t} + e${t}
  let t${t} = ab${t} + de${t}
  let sg${t} = sigmoid &t${t}
  store t${t} * sg${t} -> y[${t}, i * bc]
EOF
      t=$((t + 1)); done
    j=0; while [ $j -lt $W ]; do echo "  let n${j} = load $(row $((R + j)))"; j=$((j + 1)); done
    j=0; while [ $j -lt $W ]; do echo "  store n${j} -> ns[${j}, i * bc]"; j=$((j + 1)); done
    echo "}"
    sched "$name" 256 " bc 256"
  } > "$D/${name}.chx"
}
for R in 4 16; do
  conv $R "conv_step_r${R}" conv_step 3 1
  conv $R "conv_step_d3_r${R}" conv_step_d3 9 3
  {
    echo "// Written by scripts/gen-qwen4-kernels.sh: do not edit. delta_step1.chx over the $R tokens of a pass, in order, in one launch (docs/qwen4.md section 17.2b): a threadgroup's br rows"
    echo "// of head i's state are read once, carried through the tokens and written once, after the last (so may be the buffer s is read from). Token t's q, k and g are rows t nk + i,"
    echo "// its v, bt and y entries (t nk + i) 128 ..: qkv_split2_b.chx's and gates.chx's rows, token by token. Each token's arithmetic is delta_step1.chx's, in its order."
    echo "algo delta_step1_r${R}(nk)"
    echo "  in  s:  f32[nk * 128, 128]"
    echo "  in  q:  f32[$R * nk, 128]"
    echo "  in  k:  f32[$R * nk, 128]"
    echo "  in  v:  f32[$R * nk * 128]"
    echo "  in  g:  f32[$R * nk, 128]"
    echo "  in  bt: f32[$R * nk * 128]"
    echo "  out so: f32[nk * 128, 128]"
    echo "  out y:  f32[$R * nk * 128]"
    echo "  tile br"
    echo "{"
    echo "  grid i over nk, r over 128 / br"
    echo "  let sn_s = load s[i * 128 + r * br, 0 ; br, 128]"
    p=sn_s; t=0; while [ $t -lt $R ]; do
      cat <<EOF
  let kb${t}  = load k[${t} * nk + i, 0 ; 1, 128]
  let qb${t}  = load q[${t} * nk + i, 0 ; 1, 128]
  let g${t}   = load g[${t} * nk + i, 0 ; 1, 128]
  let sg${t}  = ${p} * g${t}
  let p${t}   = &sg${t} * &kb${t}
  let m${t}   = rowsum p${t}
  let v${t}   = load v[(${t} * nk + i) * 128 + r * br ; br]
  let d${t}   = v${t} - m${t}
  let b${t}   = load bt[(${t} * nk + i) * 128 + r * br ; br]
  let e${t}   = d${t} * b${t}
  let z${t}   = zeros f32[br, 128]
  let k${t}   = z${t} + kb${t}
  let u${t}   = k${t} * e${t}
  let sn${t}  = sg${t} + u${t}
  let y${t}   = &sn${t} * qb${t}
  store rowsum y${t} -> y[(${t} * nk + i) * 128 + r * br]
EOF
      p=sn${t}; t=$((t + 1)); done
    echo "  store ${p} -> so[i * 128 + r * br, 0]"
    echo "}"
    printf '\nschedule %s for apple-m-series { threads 256 br 8 }\nschedule %s for nvidia-ada     { threads 128 br 32 }\nschedule %s for amd-cdna3      { threads 128 br 32 }\n' "delta_step1_r${R}" "delta_step1_r${R}" "delta_step1_r${R}"
  } > "$D/delta_step1_r${R}.chx"
done
