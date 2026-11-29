#!/bin/bash
# One arm on one part: diagnostics (if DEV-VAL), generation with the stock prompt, stock evaluation, metrics, side effects.
#   src/eval/run_arm.sh <arm> <patch_dir|base> <tokens.json|-> <part> [--max-old-tokens N] [--a0] [--skip-probes]
# Writes runs/<arm>_<part>/ (config, outputs, custom_outputs, eval files, metrics*.json, probes/, side_effects.json).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"; . .venv/bin/activate
ARM="$1"; PATCH="$2"; TOKENS="$3"; PART="$4"; shift 4
LIMIT=4096; A0=""; SKIP_PROBES=0; FAST=""; PROBES_FROM=""
while [[ $# -gt 0 ]]; do case "$1" in --max-old-tokens) LIMIT="$2"; shift 2;; --a0) A0="--a0"; shift;; --skip-probes) SKIP_PROBES=1; shift;; --fast) FAST="--subset-from-eos m0_dev_val"; shift;; --probes-from) PROBES_FROM="$2"; shift 2;; *) echo "unknown $1"; exit 1;; esac; done
if [[ "$PATCH" == "base" ]]; then ENGINE="base"; else ENGINE="patch:$PATCH"; fi
RUN="${ARM}_${PART}"; mkdir -p "runs/$RUN"
echo "[$(date -u +%FT%TZ)] run_arm $RUN engine=$ENGINE limit=$LIMIT a0=${A0:-no}" | tee -a "runs/$RUN/log.txt"
if [[ -n "$PROBES_FROM" && ! -d "runs/$RUN/probes" ]]; then mkdir -p "runs/$RUN/probes"; cp "$PROBES_FROM"/*.json "runs/$RUN/probes/" 2>/dev/null || true; fi
if [[ "$SKIP_PROBES" == 0 && "$PART" == "dev_val" && "$PATCH" != "base" ]]; then
  python src/probes/probes.py --engine "$ENGINE" --part dev_val --out "runs/$RUN/probes" >> "runs/$RUN/log.txt" 2>&1 || echo "probes failed" | tee -a "runs/$RUN/log.txt"
fi
python src/eval/runner.py --run-id "$RUN" --arm "$ARM" --engine "$ENGINE" --part "$PART" --max-old-tokens "$LIMIT" $A0 $FAST >> "runs/$RUN/log.txt" 2>&1
bash src/eval/evaluate.sh "$RUN" 12 6 >> "runs/$RUN/log.txt" 2>&1
if [[ "$PART" == "test" ]]; then BASE="m0_test"; else BASE="m0_dev_val"; fi
if [[ -f "runs/$BASE/custom_outputs_codegeneration_output_eval_all.json" ]]; then python src/eval/metrics.py "$RUN" "$BASE" | tee -a "runs/$RUN/log.txt"; else python src/eval/metrics.py "$RUN" | tee -a "runs/$RUN/log.txt"; fi
if [[ "$TOKENS" != "-" ]]; then python src/eval/side_effects.py --engine "$ENGINE" --tokens "$TOKENS" --run "$RUN" --out "runs/$RUN/side_effects.json" >> "runs/$RUN/log.txt" 2>&1 || true; fi
echo "[$(date -u +%FT%TZ)] done $RUN" | tee -a "runs/$RUN/log.txt"; date -u +%FT%TZ > "runs/$RUN/FINISHED"  # complete only now (side effects included)
