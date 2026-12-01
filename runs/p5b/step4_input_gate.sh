#!/bin/bash
# P5b' step 4 — the input gate (D31 tolerance, P54 alignment, E0/L1) on the D38 kept set -> the final set = D38 kept ∩ input-kept.
#   bash runs/p5b/step4_input_gate.sh [smoke|full]
cd "$(dirname "$0")/../.."
MODE=${1:-full}; O=runs/p5b/step4_input_gate.out
if [ "$MODE" = smoke ]; then LIM="--limit-docs 3"; OUT=runs/p5b/ig_d38_smoke; else LIM=""; OUT=runs/p5b/input_gate_d38; fi
echo "[$(date -u +%FT%TZ)] input gate on the D38 set ($MODE) start" >> $O
bash runs/jobwrap.sh .venv/bin/python src/gates/input_gate.py --kept-rows runs/p5b/plaus/gate/rows_U_kept.npz --tokens runs/p3/TS3-2982/tokens.json --out $OUT --variants E0,L1 $LIM >> runs/p5b/step4_input_gate_$MODE.run.out 2>&1
rc=$?
if [ "$MODE" = full ] && [ $rc -eq 0 ]; then
  V=$(.venv/bin/python -c "import json;print(json.load(open('$OUT/input_gate.json'))['chosen_variant'])")
  mkdir -p runs/p5b/input_gate_final && cp $OUT/tokens_surviving.json runs/p5b/input_gate_final/ && cp $OUT/rows_E_in_$V.npz runs/p5b/input_gate_final/ && cp $OUT/input_gate.json runs/p5b/input_gate_final/
  echo "[$(date -u +%FT%TZ)] final set: variant $V, $(.venv/bin/python -c "import json;print(len(json.load(open('$OUT/input_gate.json'))['surviving_ids']))") tokens" >> $O
fi
echo "[$(date -u +%FT%TZ)] input gate ($MODE) done rc=$rc" >> $O
