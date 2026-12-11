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
# The recurrences over a pass's tokens are no longer written here: tests/chx/conv_step_r.chx, conv_step_d3_r.chx and delta_step1_r.chx carry the state through the tokens in a
# loop, one kernel for any number of them (docs/qwen4.md section 22.2).
