#!/bin/sh
# Build `build/nemochonk_gpu`, the host side of NemoChonk-Nano-95B-A7B (tests/nemochonk_gpu.cho, docs/nemochonk.md section 9): CANCHO=<pinned cancho> scripts/build-nemochonk.sh
set -e
cd "$(dirname "$0")/.."
mkdir -p build
C="${CANCHO:-cancho}"
"$C" build tests/nemochonk_gpu.cho src/gguf.cho src/fileio.cho src/f32.cho src/mem.cho src/text.cho src/err.cho --std -o build/nemochonk_gpu 2>&1 | grep -v "^ld: warning" || true
test -x build/nemochonk_gpu
