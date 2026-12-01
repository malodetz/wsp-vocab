#!/bin/bash
# P5b' step 4 (D38) full chain after the smoke (runs/p5b/step4_smoke.sh):
#   build (lse + cont, all 352 docs) -> refit of the R1ldaX directions (D30 arm, --save-w; P5' files untouched) -> gate -> done.
# The input gate on the kept set and the oracle are separate steps (step4_input_gate.sh / oracle_rounds.py).
cd "$(dirname "$0")/../.."
O=runs/p5b/step4.out; P=runs/p5b/plaus
echo "[$(date -u +%FT%TZ)] step4 full start" >> $O
bash runs/jobwrap.sh .venv/bin/python src/gates/plausibility_gate.py build --plaus $P >> $O 2>&1 || { echo "[$(date -u +%FT%TZ)] BUILD FAILED" >> $O; exit 1; }
bash runs/jobwrap.sh .venv/bin/python src/gates/output_gate.py evaluate --constructions R1ldaX --save-w --results-dir $P/refit >> runs/p5b/step4_refit.out 2>&1 || { echo "[$(date -u +%FT%TZ)] REFIT FAILED" >> $O; exit 1; }
bash runs/jobwrap.sh .venv/bin/python src/gates/plausibility_gate.py gate --plaus $P --out $P/gate >> runs/p5b/step4_gate.out 2>&1 || { echo "[$(date -u +%FT%TZ)] GATE FAILED" >> $O; exit 1; }
echo "[$(date -u +%FT%TZ)] step4 full done" >> $O
