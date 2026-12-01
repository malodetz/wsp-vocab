#!/bin/bash
# P5b' step 1: input gate re-run with the P54 alignment (D36 pre-registered in SPEC §8 amendment b) on the 165 output-kept tokens,
# variants E0 and L1 only, HOLD occurrences (400/doc cap, after = 16). Smoke on 3 HOLD docs end-to-end first (process rule).
#   bash runs/p5b/step1_input_gate.sh smoke|full
cd "$(dirname "$0")/../.."
MODE=${1:-smoke}
if [ "$MODE" = smoke ]; then OUT=runs/p5b/ig_smoke; LIM="--limit-docs 3"; else OUT=runs/p5b/input_gate; LIM=""; fi
echo "[$(date -u +%FT%TZ)] step1 ($MODE) start" >> runs/p5b/step1.out
bash runs/jobwrap.sh .venv/bin/python src/gates/input_gate.py --kept-rows runs/p5/output_gate/rows_U_kept.npz --tokens runs/p3/TS3-2982/tokens.json --out $OUT --variants E0,L1 $LIM > runs/p5b/step1_$MODE.run.out 2>&1
rc=$?
echo "[$(date -u +%FT%TZ)] step1 ($MODE) done rc=$rc" >> runs/p5b/step1.out
exit $rc
