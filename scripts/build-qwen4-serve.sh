#!/bin/sh
# Build the server of Qwen4-35B-A3B (docs/qwen4.md section 14): `cancho-gpu-qwen4-cpu` on the CPU interpreter's session, which the gate tests, and on a Mac `cancho-gpu-qwen4` on the Metal one.
#
#     CANCHO=<pinned cancho> scripts/build-qwen4-serve.sh [cpu]
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CANCHO=${CANCHO:-cancho}
CC=${CC:-clang}
mkdir -p "$ROOT/build"
# kserve is here for its HTTP, and brings Kolibri's template, tools and draws with it
K="$ROOT/llama/lchat.cho $ROOT/kolibri/kchat.cho $ROOT/kolibri/kdraw.cho $ROOT/kolibri/ktool.cho $ROOT/kolibri/kserve.cho $ROOT/qwen4/qstore.cho $ROOT/qwen4/qchat.cho $ROOT/qwen4/qdraw.cho $ROOT/qwen4/qserve.cho"
# shellcheck disable=SC2046,SC2086
"$CANCHO" build $(ls "$ROOT"/src/*.cho | grep -v '/main\.cho$') $K "$ROOT"/qwen4/serve-cpu-main.cho --std -o "$ROOT/build/cancho-gpu-qwen4-cpu" 2>&1 | grep -v "^ld: warning" || true
test -x "$ROOT/build/cancho-gpu-qwen4-cpu"
echo "built $ROOT/build/cancho-gpu-qwen4-cpu"
if [ "${1:-}" = cpu ] || [ "$(uname)" != Darwin ]; then exit 0; fi
"$CC" -fobjc-arc -fno-exceptions -fno-objc-exceptions -Wall -Wextra -Werror -c "$ROOT/shim/canchogpu-metal.mm" -o "$ROOT/build/canchogpu-metal.o"
# shellcheck disable=SC2046,SC2086
"$CANCHO" build $(ls "$ROOT"/src/*.cho | grep -v '/main\.cho$') $K "$ROOT"/device/metal.cho "$ROOT"/device/msession.cho "$ROOT"/qwen4/serve-metal-main.cho --std --emit obj -l metalgpu -l dl -L "$ROOT/build" -o "$ROOT/build/cancho-gpu-qwen4.o" 2>&1 | grep -v "^ld: warning" || true
"$CC" "$ROOT/build/cancho-gpu-qwen4.o" "$ROOT/build/canchogpu-metal.o" -o "$ROOT/build/cancho-gpu-qwen4" -framework Metal -framework Foundation -ldl 2>&1 | grep -v "^ld: warning" || true
test -x "$ROOT/build/cancho-gpu-qwen4"
echo "built $ROOT/build/cancho-gpu-qwen4"
