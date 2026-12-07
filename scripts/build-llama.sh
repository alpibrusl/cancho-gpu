#!/bin/sh
# Build `build/llama_gpu`, the host side of models/llama_step.model for any `llama` GGUF (tests/llama_gpu.cho, docs/eurollm.md section 7): CANCHO=<pinned cancho> scripts/build-llama.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p build
C="${CANCHO:-cancho}"
"$C" build tests/llama_gpu.cho src/gguf.cho src/fileio.cho src/f32.cho src/mem.cho src/text.cho src/err.cho --std -o build/llama_gpu 2>&1 | grep -v "^ld: warning" || true
test -x build/llama_gpu
