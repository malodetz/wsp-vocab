#!/bin/bash
# Stock LiveCodeBench evaluation of one run (SPEC §3.2): python -m lcb_runner.runner.custom_evaluator
# on runs/<run_id>/custom_outputs.json, restricted to the run's part by --start_date/--end_date (D8),
# executed in a sandbox with CWD = LCB repo root (P8): Seatbelt (src/eval/sb/eval.sb) on macOS, bubblewrap on Linux/WSL2
# (read-only filesystem except the run directory and a private /tmp, no network). WSP_EVAL_UNSANDBOXED=1 disables it.
# usage: src/eval/evaluate.sh <run_id> [num_process_evaluate=12] [timeout=6]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RUN_ID="$1"; NPROC="${2:-12}"; TIMEOUT="${3:-6}"
RUN="$RUN_ID"; [[ "$RUN_ID" != /* ]] && RUN="$ROOT/runs/$RUN_ID"   # run id under runs/ or an absolute run directory
[ -f "$RUN/custom_outputs.json" ] || { echo "missing $RUN/custom_outputs.json"; exit 1; }
read -r PART START END < <("$ROOT/.venv/bin/python" - "$RUN/config.json" "$ROOT/data/splits.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1])); part = cfg["part"]; sp = json.load(open(sys.argv[2]))["parts"][part]
print(part, sp["start_date"], sp["end_date"])
PY
)
SANDBOX=()
if [ "${WSP_EVAL_UNSANDBOXED:-0}" = "1" ]; then SBNAME="none (WSP_EVAL_UNSANDBOXED=1)"
elif [ "$(uname -s)" = "Darwin" ]; then
  PROFILE="$RUN/eval.sb"
  sed -e "s#__RUNDIR__#$RUN#g" -e "s#__HOME__#$HOME#g" "$ROOT/src/eval/sb/eval.sb" > "$PROFILE"
  SANDBOX=(sandbox-exec -f "$PROFILE"); SBNAME="sandbox-exec"
else
  command -v bwrap >/dev/null || { echo "bubblewrap (bwrap) is required on Linux/WSL2: sudo apt install bubblewrap"; exit 1; }
  # the evaluator forks worker processes (allowed); it may write only to the run dir and a private /tmp; no network.
  # v2 P0': `datasets` creates a module lock file in HF_MODULES_CACHE (read-only under bwrap -> "Read-only file system");
  # give it a per-run COPY of the (small) dataset-module cache inside the run dir instead of exposing the real cache rw.
  MODCACHE="$RUN/hf_modules_cache"
  [ -d "$MODCACHE/datasets_modules" ] || { mkdir -p "$MODCACHE"; cp -r "$HOME/.cache/huggingface/modules/datasets_modules" "$MODCACHE/" 2>/dev/null || true; }
  export HF_MODULES_CACHE="$MODCACHE"
  # same for the dataset cache (4.2 GB of arrow files): a per-run mirror with symlinks to the data and real lock files
  DSCACHE="$RUN/hf_datasets_cache"
  SRC_DS="$HOME/.cache/huggingface/datasets"
  if [ ! -d "$DSCACHE" ] && [ -d "$SRC_DS" ]; then
    mkdir -p "$DSCACHE"
    (cd "$SRC_DS" && find . -type d) | while read -r d; do mkdir -p "$DSCACHE/$d"; done
    (cd "$SRC_DS" && find . -type f) | while read -r f; do
      case "$f" in *.lock) : > "$DSCACHE/$f" ;; *) ln -s "$SRC_DS/$f" "$DSCACHE/$f" ;; esac
    done
  fi
  [ -d "$DSCACHE" ] && export HF_DATASETS_CACHE="$DSCACHE"
  SANDBOX=(bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --bind "$RUN" "$RUN" --unshare-net --unshare-pid --die-with-parent --new-session); SBNAME="bwrap"
fi
cd "$ROOT/data/lcb_raw/LiveCodeBench"
echo "[$(date -u +%FT%TZ)] evaluating $RUN_ID part=$PART [$START .. $END] nproc=$NPROC timeout=$TIMEOUT under $SBNAME" | tee -a "$RUN/eval_log.txt"
# P19: the evaluator must never run inside the editor kernel's Seatbelt sandbox (no fork/exec/network there, and
# profiles cannot be nested); the orchestrator-side extension runs this script from its own (unsandboxed) process.
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 "${SANDBOX[@]}" \
  "$ROOT/.venv_lcb/bin/python" -m lcb_runner.runner.custom_evaluator \
  --scenario codegeneration --release_version release_v6 --start_date "$START" --end_date "$END" \
  --custom_output_file "$RUN/custom_outputs.json" --num_process_evaluate "$NPROC" --timeout "$TIMEOUT" \
  >> "$RUN/eval_log.txt" 2>&1
echo "[$(date -u +%FT%TZ)] done; outputs: $(ls "$RUN" | grep -E '_output.json|_eval.json|_eval_all.json' | tr '\n' ' ')" | tee -a "$RUN/eval_log.txt"
