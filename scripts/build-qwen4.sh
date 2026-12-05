#!/bin/sh
# Build `build/qwen4_gpu`, the host side of Qwen4-35B-A3B (tests/qwen4_gpu.cho, docs/qwen4.md stage Q1), with this repository's safetensors reader: CANCHO=<pinned cancho> scripts/build-qwen4.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p build
C="${CANCHO:-cancho}"
"$C" build tests/qwen4_gpu.cho qwen4/qstore.cho src/safetensors.cho src/jstr.cho src/gguf.cho src/fileio.cho src/f32.cho src/mem.cho src/text.cho src/err.cho --std -o build/qwen4_gpu 2>&1 | grep -v "^ld: warning" || true
test -x build/qwen4_gpu
