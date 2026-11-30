#!/usr/bin/env bash
# SGLang server for the T3 testbed (SPEC §8 amendment 2026-11-29, P0' step 3). Every attempt is logged.
#   bash src/eval/sglang_server.sh start <attempt-name> [--dspark] [extra sglang args...]   -> prints READY <url> or FAILED
#   bash src/eval/sglang_server.sh stop <attempt-name>
# Defaults (first attempt, user decision): --mem-fraction-static 0.80 --max-running-requests 8 --context-length 16384,
# --disable-radix-cache; with --dspark: --speculative-algorithm DSPARK --speculative-draft-model-path <pinned drafter>
# --speculative-draft-attention-backend flashinfer. The baseline is the same command without --dspark.
# The server is a GPU job: it runs through runs/jobwrap.sh (lock + watchdog), one at a time.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
PORT="${WSP_SGLANG_PORT:-30000}"
URL="http://127.0.0.1:$PORT"
cmd="$1"; shift || true
name="${1:-attempt}"; shift || true
LOG="runs/p0_t3/sglang_${name}.log"; mkdir -p runs/p0_t3
TGT=$(.venv/bin/python -c "import json;print(json.load(open('runs/p0_t3_repos.json'))['LiquidAI/LFM2.5-2.6B']['path'])")
DRAFT=$(.venv/bin/python -c "import json;print(json.load(open('runs/p0_t3_repos.json'))['LiquidAI/LFM2.5-2.6B-DSpark']['path'])")
# flashinfer JIT (draft attention kernels, compiled during CUDA-graph capture) needs nvcc: WSL has no CUDA toolkit and no
# sudo here, so point CUDA_HOME at the pip toolkit inside the venv (nvidia/cu13: nvcc 13.5, include/, lib/) — attempt 1 failed
# with "Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist" (P33).
export CUDA_HOME="${CUDA_HOME:-$ROOT/.venv_sglang/lib/python3.12/site-packages/nvidia/cu13}"
export PATH="$ROOT/.venv_sglang/bin:$CUDA_HOME/bin:$PATH"
# torch's extension build links -lcudart from $CUDA_HOME/lib64; the pip runtime ships only lib/libcudart.so.13 (attempt 10:
# "/usr/bin/ld: cannot find -lcudart"). Venv-local symlinks, no sudo.
[ -e "$CUDA_HOME/lib64" ] || ln -s "$CUDA_HOME/lib" "$CUDA_HOME/lib64"
[ -e "$CUDA_HOME/lib64/libcudart.so" ] || ln -s "libcudart.so.13" "$CUDA_HOME/lib64/libcudart.so"
# flashinfer's JIT module links -lcuda (the driver library); WSL2 has it only as /usr/lib/wsl/lib/libcuda.so.1 (attempt 12:
# "/usr/bin/ld: cannot find -lcuda"). Venv-local unversioned symlink, no sudo.
[ -e /usr/lib/wsl/lib/libcuda.so.1 ] && [ ! -e "$CUDA_HOME/lib64/libcuda.so" ] && ln -s /usr/lib/wsl/lib/libcuda.so.1 "$CUDA_HOME/lib64/libcuda.so"
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"   # ninja (flashinfer JIT build runner) lives in the venv bin (attempt 2: "No such file or directory: 'ninja'")
PGID_OF_ME=$(ps -o pgid= -p $$ | tr -d ' ')
case "$cmd" in
  start)
    ARGS=(--model-path "$TGT" --host 127.0.0.1 --port "$PORT" --mem-fraction-static 0.80 --max-running-requests 8 --context-length 16384 --disable-radix-cache)
    if [ "${1:-}" = "--dspark" ]; then shift; ARGS+=(--speculative-algorithm DSPARK --speculative-draft-model-path "$DRAFT" --speculative-draft-attention-backend flashinfer); fi
    ARGS+=("$@")
    # P47: never talk to a server this script did not launch (a health check on a foreign server once passed as READY after 1 s)
    if curl -sf "$URL/health" >/dev/null 2>&1; then echo "[$(date -u +%FT%TZ)] FAILED: port $PORT already serves a server (another job?); refusing to start $name" | tee -a "$LOG"; echo "FAILED"; exit 1; fi
    echo "[$(date -u +%FT%TZ)] attempt $name: .venv_sglang/bin/python -m sglang.launch_server ${ARGS[*]}" | tee -a "$LOG"
    nohup bash runs/jobwrap.sh .venv_sglang/bin/python -m sglang.launch_server "${ARGS[@]}" >> "$LOG" 2>&1 &
    echo $! > "runs/p0_t3/sglang_${name}.pid"
    t0=$(date +%s)
    while (( $(date +%s) - t0 < ${WSP_SGLANG_START_TIMEOUT:-900} )); do
      if curl -sf "$URL/health" >/dev/null 2>&1; then echo "[$(date -u +%FT%TZ)] READY after $(( $(date +%s) - t0 )) s" | tee -a "$LOG"; echo "READY $URL"; exit 0; fi
      if ! kill -0 "$(cat "runs/p0_t3/sglang_${name}.pid" 2>/dev/null)" 2>/dev/null; then echo "[$(date -u +%FT%TZ)] FAILED: server process exited after $(( $(date +%s) - t0 )) s" | tee -a "$LOG"; echo "FAILED"; exit 1; fi
      sleep 5
    done
    echo "[$(date -u +%FT%TZ)] FAILED: not ready after ${WSP_SGLANG_START_TIMEOUT:-900} s" | tee -a "$LOG"; echo "FAILED"; exit 1 ;;
  stop)
    # P47: stop only the server started under this attempt name (its jobwrap process group), never a foreign server
    PF="runs/p0_t3/sglang_${name}.pid"
    if [ -f "$PF" ]; then JPID=$(cat "$PF"); rm -f "$PF"
      CHILD=$(pgrep -P "$JPID" -f "sglang.launch_server" | head -1)   # the python server (not jobwrap's sleep) (jobwrap starts it with setsid: it leads its own process group)
      CPGID=$(ps -o pgid= -p "$CHILD" 2>/dev/null | tr -d ' ')
      if [ -n "$CPGID" ] && [ "$CPGID" != "$PGID_OF_ME" ] && kill -0 "$CHILD" 2>/dev/null; then
        kill -TERM -- -"$CPGID" 2>/dev/null
        for i in $(seq 1 30); do kill -0 "$CHILD" 2>/dev/null || break; sleep 1; done
        kill -KILL -- -"$CPGID" 2>/dev/null
      fi
      for i in $(seq 1 10); do kill -0 "$JPID" 2>/dev/null || break; sleep 1; done   # jobwrap exits (and releases the lock) when its job is gone
      echo "[$(date -u +%FT%TZ)] stopped $name (jobwrap pid $JPID, server pgid $CPGID)" | tee -a "$LOG"; echo "STOPPED"
    else echo "[$(date -u +%FT%TZ)] no pid file for $name; nothing stopped (foreign servers are never killed here)" | tee -a "$LOG"; echo "STOPPED"; fi ;;
  *) echo "usage: $0 start|stop <attempt-name> [--dspark] [extra args]" >&2; exit 2 ;;
esac
