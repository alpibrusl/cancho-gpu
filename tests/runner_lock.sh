#!/bin/sh
# The Qwen runner takes the GPU lock (docs/one-server-media.md section 7, slice 0), against a stub server: no GPU, no model.
#
#   tests/runner_lock.sh
#
# The cases: with no lock the runner starts the server (its arguments as the front passes them) and the lock holds the runner's pid
# while it runs; a lock held by a live process is refused (exit 75, EX_TEMPFAIL) and the server is not started; a stale lock is taken over; the
# server's exit code is the runner's and the lock goes with it; TERM to the runner's process group (what the front sends) ends both
# and removes the lock. Exit 0 when every check holds.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd -P)
RUNNER=$ROOT/front/runners/qwen3.8
T=$(mktemp -d "${TMPDIR:-/tmp}/runner_lock.XXXXXX")
failed=0
check() { if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: [$2] where [$3]"; failed=1; fi; }
export CANCHO_MEDIA_CACHE="$T/cache" QWEN_STORE="$T/store" QWEN_SERVER="$T/server"
LOCK=$T/cache/gpu.lock
# the stub: writes its arguments, then waits for $T/go (or ends at once with the code in $T/code)
cat > "$T/server" <<'EOF'
#!/bin/sh
printf '%s\n' "$@" > "$STUB_DIR/args"
if [ -f "$STUB_DIR/code" ]; then exit "$(cat "$STUB_DIR/code")"; fi
i=0; while [ ! -f "$STUB_DIR/go" ] && [ $i -lt 300 ]; do perl -e 'select(undef, undef, undef, 0.1)'; i=$((i + 1)); done
exit 0
EOF
chmod +x "$T/server"
export STUB_DIR="$T"
# start the runner in a process group of its own, as the front does (`exec_spawn_detached_under`)
start() { perl -e 'setpgrp(0, 0); exec @ARGV' "$RUNNER" --port 18999 & rpid=$!; }
wait_for() { i=0; while [ ! -e "$1" ] && [ $i -lt 100 ]; do perl -e 'select(undef, undef, undef, 0.05)'; i=$((i + 1)); done; }

# 1. no lock: the server runs with the front's arguments, the lock holds the runner's pid, and goes when the server ends
start; wait_for "$T/args"
check "the server is started with the store, the kernels, --loopback and the port" "$(tr '\n' ' ' < "$T/args")" "$T/store $ROOT/tests/chx --loopback --port 18999 "
check "the lock holds the runner's pid while it runs" "$(cat "$LOCK" 2>/dev/null)" "$rpid"
touch "$T/go"; wait $rpid; rc=$?
check "the runner ends with the server's code" "$rc" 0
check "and the lock is gone" "$([ -e "$LOCK" ] && echo there || echo gone)" gone
rm -f "$T/go" "$T/args"

# 2. a lock held by a live process: refused, the server not started, the lock left as it was
perl -e 'sleep 30' & holder=$!
echo $holder > "$LOCK"
out=$("$RUNNER" --port 18999 2>&1); rc=$?
check "a live holder is refused, try again later (75)" "$rc" 75
check "with a line that names it" "$out" "qwen3.8: another GPU job is running (pid $holder): one at a time"
check "the server is not started" "$([ -e "$T/args" ] && echo started || echo no)" no
check "the lock is the holder's still" "$(cat "$LOCK")" "$holder"
kill $holder 2>/dev/null; wait $holder 2>/dev/null

# 3. a stale lock (its process gone) is taken over
echo 3 > "$T/code"
out=$("$RUNNER" --port 18999 2>&1); rc=$?
check "a stale lock is taken over and the server runs" "$([ -e "$T/args" ] && echo started || echo no)" started
check "the server's code is the runner's" "$rc" 3
check "the lock is gone after it" "$([ -e "$LOCK" ] && echo there || echo gone)" gone
rm -f "$T/code" "$T/args"

# 4. TERM to the runner's group, as the front ends a runner: both end, the lock is removed
start; wait_for "$T/args"
check "the lock is taken" "$(cat "$LOCK" 2>/dev/null)" "$rpid"
perl -e 'kill "TERM", -$ARGV[0]' "$rpid"; wait $rpid 2>/dev/null
check "TERM to the group removes the lock" "$([ -e "$LOCK" ] && echo there || echo gone)" gone
check "and no stub is left" "$(pgrep -f "$T/server" >/dev/null && echo left || echo none)" none

rm -rf "$T"
exit $failed
